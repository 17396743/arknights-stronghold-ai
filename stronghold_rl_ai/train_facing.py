"""Train a 4-way facing head with rule distillation and within-battle preferences.

Consumes the data from facing_rollout.py --collect. It never changes the V8 action
indices, actor or value function. At deployment only the small NumPy file is needed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from facing_policy import FacingPolicy, HIDDEN, N_FEATURES, SCHEMA
from facing_rollout import digest, write_json


def read_samples(folder, base):
    summary = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    stamp = summary["stamp"]
    if not stamp["public"] or not stamp["collect"] or stamp["schema"] != SCHEMA:
        raise ValueError("Expected public matched training data")
    if stamp["base"] != digest(base) or stamp["files"]["facing_policy.py"] != digest(Path(__file__).with_name("facing_policy.py")):
        raise ValueError("Different policy or feature encoder")
    blocks = {k: [] for k in ("x", "teacher", "scores", "active", "rnd", "seed")}
    seen = []
    corpus = hashlib.sha256()
    for log in sorted(folder.glob("games_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        file = log.with_name(log.name.replace("games_", "examples_")).with_suffix(".npz")
        records = json.loads(log.read_text(encoding="utf-8"))
        if records["stamp"] != stamp or records["examples_sha256"] != digest(file):
            raise ValueError(f"Training file mismatch {file}")
        corpus.update(bytes.fromhex(records["examples_sha256"]))
        seeds = [g["seed"] for g in records["games"]]
        seen.extend(seeds)
        with np.load(file, allow_pickle=False) as z:
            if not np.isin(z["seed"], seeds).all() or len(z["x"]) != records["n"]:
                raise ValueError(f"Unexpected sample IDs in {file}")
            for key in blocks:
                blocks[key].append(z[key])
    data = {k: np.concatenate(v) for k, v in blocks.items()}
    start = summary["result"]["first"]
    if seen != list(range(start, start + summary["result"]["n"])):
        raise ValueError("Seeds overlap or have gaps")
    if not np.isfinite(data["x"]).all() or not np.isfinite(data["scores"]).all():
        raise ValueError("Non-finite training data")
    if not ((data["teacher"] >= 0) & (data["teacher"] < 4)).all():
        raise ValueError("Facing label out of range")
    return data, seen, corpus.hexdigest(), stamp


def make_model():
    a, b = HIDDEN
    return nn.Sequential(nn.Linear(N_FEATURES, a), nn.ReLU(), nn.Linear(a, b),
                         nn.ReLU(), nn.Linear(b, 1))


def export(model, dst, base, x):
    weights = {}
    for i, layer in enumerate(model[::2], 1):
        weights[f"w{i}"] = layer.weight.detach().cpu().numpy().T.copy()
        weights[f"b{i}"] = layer.bias.detach().cpu().numpy().copy()
    FacingPolicy(weights).save(dst, base_path=base)
    policy = FacingPolicy.load(dst, base_path=base)
    with torch.no_grad():
        ref = model(x).squeeze(-1).cpu().numpy()
    actual = policy.logits(x.cpu().numpy())
    if not np.allclose(ref, actual, rtol=5e-5, atol=5e-5):
        raise ValueError("Exported scores diverged")
    return dict(sha256=digest(dst), decisions=len(x), max_delta=float(np.abs(ref-actual).max()),
                changed=int((ref.argmax(1) != actual.argmax(1)).sum()))


def losses(logits, target, utility, matched):
    # Teacher term is not an input. Replays of one unit share the same board, waves and seed.
    imitation = F.cross_entropy(logits, target)
    delta = utility[:, :, None] - utility[:, None, :]
    weights = (delta.clamp(min=0, max=1).sqrt() * (delta > 0.009) * matched[:, None, None])
    gap = logits[:, :, None] - logits[:, None, :]
    ranking = (weights * F.softplus(-gap)).sum() / weights.sum().clamp(min=1)
    return imitation, ranking


@torch.no_grad()
def evaluate(model, batch):
    x, labels, utility, matched = batch
    logits = model(x).squeeze(-1)
    choice = logits.argmax(1)
    teacher_score = utility.gather(1, labels[:, None]).squeeze(1)
    chosen_score = utility.gather(1, choice[:, None]).squeeze(1)
    d = (chosen_score - teacher_score)[matched]
    return dict(teacher_agreement=round((choice == labels).float().mean().item(), 6),
                matched=len(d), better=int((d > .009).sum()), worse=int((d < -.009).sum()),
                mean_utility_gain=round(d.mean().item(), 7))


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    data, seen, corpus, stamp = read_samples(args.data, args.base)
    if not 0 < args.validation < len(seen):
        raise ValueError("The validation set must contain whole episodes")
    val_first = seen[-args.validation]
    train_mask = data["seed"] < val_first
    keys = ("x", "teacher", "scores", "active")
    def subset(mask):
        return tuple(torch.as_tensor(data[k][mask], device=device) for k in keys)
    training, validation = subset(train_mask), subset(~train_mask)
    model = make_model().to(device)
    meta = dict(device=torch.cuda.get_device_name(device) if device.type=="cuda" else str(device),
                torch=str(torch.__version__), seed=args.seed, batch=args.batch,
                games=len(seen), first=seen[0], validation_first=val_first, last=seen[-1],
                corpus_sha256=corpus, source=stamp, train_sha256=digest(__file__),
                parameters=sum(p.numel() for p in model.parameters()), samples=len(data["x"]),
                matched=int(data["active"].sum()), train_samples=int(train_mask.sum()),
                useful_pairs=int((np.ptp(data["scores"], axis=1) > .009).sum()))
    print(json.dumps({k:v for k,v in meta.items() if k!="source"}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    logs = {}
    starter = None
    # Fixed endpoints, selected only by separate whole-game evaluation.
    for name, weight, rate, epochs in (("imitate", 0., 0.003, args.warmup),
                                       ("balanced", 1., 0.001, args.epochs),
                                       ("outcome", 5., 0.001, args.epochs),
                                       ("duel", 18., 0.001, args.epochs)):
        if starter is not None:
            model.load_state_dict(starter)
        opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1.e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=rate*.1)
        gen = torch.Generator(device=device).manual_seed(args.seed + (name != "imitate"))
        history = []
        for epoch in range(epochs):
            model.train()
            totals = torch.zeros(3, device=device)
            for idx in torch.randperm(len(training[0]), device=device, generator=gen).split(args.batch):
                x, labels, utility, matched = (a[idx] for a in training)
                im, rank = losses(model(x).squeeze(-1), labels, utility, matched)
                opt.zero_grad(set_to_none=True)
                (im + weight * rank).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                opt.step()
                totals += torch.stack((im.detach(), rank.detach(), im.new_ones(())))
            schedule.step()
            model.eval()
            row = evaluate(model, validation)
            v = (totals[:2]/totals[2]).tolist()
            row.update(epoch=epoch+1, imitation_loss=round(v[0], 6), pair_loss=round(v[1], 6))
            history.append(row)
        if starter is None:
            starter = copy.deepcopy(model.state_dict())
        file = args.out / (name + ".facing.npz")
        exported = export(model, file, args.base, validation[0])
        logs[name] = dict(history=history, learning_rate=rate, weight=weight, export=exported)
        print(name, history[-1], exported, flush=True)
    write_json(args.out/"training.json", dict(meta=meta, candidates=logs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=19231)
    p.add_argument("--validation", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=1024)
    args = p.parse_args()
    if min(args.warmup, args.epochs, args.batch) < 1:
        p.error("Epochs and batch size must be positive")
    train(args)


if __name__ == "__main__":
    main()
