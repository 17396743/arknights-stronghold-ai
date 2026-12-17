"""Train a narrow V8 policy or calibrate and fine-tune the V8.4 generalist."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from compact_prune import prune
from compact_rollout import SETTINGS, load_policy, sha
from env import ACT_PICK_STRAT_START, ACT_PLACE_START, V8_NUM_ACTIONS, V8_OBS_DIM
from model import StrongholdActorCritic


# Keep the 96 input tokens and all four pointer heads at both sizes. The
# 320-wide model uses 40 channels per attention head and stays below 8M.
STUDENTS = {
    "tiny": dict(hidden_dim=192, ffn_dim=768, fusion_ffn_dim=384),
    "mid8": dict(hidden_dim=320, ffn_dim=1056, fusion_ffn_dim=640),
    "pruned": dict(hidden_dim=512, ffn_dim=896, fusion_ffn_dim=384),
}


def init_student(kind, obs=None, teacher=None):
    dims = STUDENTS[kind]
    if kind == "pruned":
        if teacher is None or obs is None or teacher.hidden_dim != dims["hidden_dim"]:
            raise ValueError("Pruning requires a 512-wide teacher and calibration inputs")
        return prune(teacher, obs, ffn_dim=dims["ffn_dim"], fusion_ffn_dim=dims["fusion_ffn_dim"])
    return StrongholdActorCritic(obs_dim=V8_OBS_DIM, num_actions=V8_NUM_ACTIONS,
                                 num_blocks=4, use_hl_gauss_value=True, **dims)


def data_split(files, teacher_hash, device="cuda"):
    """Keep whole episodes together, including every correction step."""
    chunks = []
    seeds_seen = set()
    for file in files:
        meta = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["teacher_sha256"] != teacher_hash or meta["settings"] != SETTINGS:
            raise ValueError(f"Teacher or environment mismatch in {file}")
        with np.load(file) as rows:
            seeds = set(np.unique(rows["seed"]).tolist())
            if seeds_seen & seeds:
                raise ValueError("Duplicate rollout seeds")
            seeds_seen.update(seeds)
            chunks.append(tuple(torch.from_numpy(rows[k]).to(device)
                                for k in ("obs", "mask", "logits", "value", "seed")))
    obs, mask, logits, value, seeds = map(torch.cat, zip(*chunks))
    if not mask.any(1).all() or not all(x.isfinite().all() for x in (obs, logits, value)):
        raise ValueError("Missing legal actions or nonfinite inputs")
    valid = seeds % 20 == 0
    if valid.all() or not valid.any():
        raise ValueError("Need distinct training and validation seeds")
    rows = (obs.float(), mask, logits.masked_fill(~mask, -1e9), value)
    return tuple(tuple(x[sel] for x in rows) for sel in (~valid, valid))


def policy_loss(pred, value, target, teacher_value, mask, hard, temp=1.6):
    """Distill only legal actions. A single legal choice contributes zero policy loss."""
    pred = pred.float().masked_fill(~mask, -1e9)
    target = target.float().masked_fill(~mask, -1e9)
    p = F.softmax(target / temp, 1)
    kl = F.kl_div(F.log_softmax(pred / temp, 1), p, reduction="none").sum(1)
    ce = F.cross_entropy(pred, target.argmax(1), reduction="none")
    policy = (1 - hard) * temp**2 * kl + hard * ce
    # Opening choices occur once per episode. Leave the much denser tile decisions unboosted.
    weight = 1 + 5 * mask[:, ACT_PICK_STRAT_START:ACT_PLACE_START].any(1).float()
    critic = F.smooth_l1_loss(value.float() / 20, teacher_value / 20)
    return (weight * policy).mean() + 0.03 * critic


@torch.no_grad()
def validate(model, rows, batch):
    model.eval()
    x, mask, targets, value = rows
    logits, values = zip(*(model(o, m) for o, m in zip(x.split(batch), mask.split(batch))))
    pred = torch.cat(logits)
    correct = pred.argmax(1) == targets.argmax(1)
    loss = policy_loss(pred, torch.cat(values), targets, value, mask, hard=0.0)
    if not loss.isfinite():
        raise RuntimeError("Nonfinite validation loss")
    return dict(loss=float(loss), top1=float(correct.float().mean()))


def save(model, path, meta):
    dims = ("obs_dim", "num_actions", "hidden_dim", "num_blocks", "ffn_dim", "fusion_ffn_dim",
            "use_hl_gauss_value", "hl_num_bins", "use_aux_heads", "use_simba_norm")
    ckpt = {field: getattr(model, field) for field in dims}
    ckpt.update(model_state=model.state_dict(), meta=dict(**SETTINGS, **meta))
    temp = path.with_suffix(".tmp")
    torch.save(ckpt, temp)
    temp.replace(path)


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    digest = sha(args.teacher)
    files = sorted(f for folder in args.data for f in folder.glob("*.npz")
                   if not f.name.endswith(".tmp.npz") and f.with_suffix(".json").exists())
    if not files:
        raise ValueError("No completed training shards")
    train_rows, val_rows = data_split(files, digest)
    n = len(train_rows[0])
    print("Training", [f.name for f in files], n, "validation", len(val_rows[0]), flush=True)
    if args.init:
        model = load_policy(args.init)
        if model.num_blocks != 4 or any(getattr(model, k) != v for k, v in STUDENTS[args.kind].items()):
            raise ValueError("Initial policy does not match the requested student type")
    elif args.kind == "pruned":
        teacher = load_policy(args.teacher)
        idx = torch.randperm(n, device="cuda")[:min(n, 12288)]
        model = init_student(args.kind, train_rows[0][idx], teacher)
        del teacher
    else:
        model = init_student(args.kind).cuda()
    if model.param_count() > 15_000_000:
        raise ValueError("Parameter budget exceeded")
    pruned = args.kind == "pruned"
    lr = args.lr or (8e-6 if pruned else 5e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001, fused=True)
    steps = math.ceil(n / args.batch)
    warmup = max(1, min(steps, int(steps * args.epochs * 0.08)))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "best.pt"
    meta = dict(teacher_sha256=digest, kind=args.kind, seed=args.seed, epochs=args.epochs,
                train_rows=n, val_rows=len(val_rows[0]), architecture=STUDENTS[args.kind],
                lr=lr, batch=args.batch, params=model.param_count(), torch_version=str(torch.__version__),
                device=torch.cuda.get_device_name(), shards=[f.stem for f in files],
                parent_sha256=sha(args.init) if args.init else None)
    print(meta, flush=True)
    best_loss = math.inf
    history = []
    for epoch in range(args.epochs + 1):
        start = time.perf_counter()
        if epoch:
            model.train()
            for step, idx in enumerate(torch.randperm(n, device="cuda").split(args.batch)):
                k = (epoch - 1) * steps + step + 1
                t = max(0, k - warmup) / max(1, args.epochs * steps - warmup)
                optimizer.param_groups[0]["lr"] = lr * min(1, k / warmup) * (0.53 + 0.47 * math.cos(t * math.pi))
                x, mask, labels, value = (a[idx] for a in train_rows)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred, v = model(x, mask)
                loss = policy_loss(pred, v, labels, value, mask, hard=0.015 if pruned else 0.15)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        metrics = validate(model, val_rows, args.batch)
        rec = dict(epoch=epoch, **metrics, seconds=round(time.perf_counter() - start, 2))
        history.append(rec)
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            save(model, path, dict(**meta, selected=rec))
        print(rec, flush=True)
        (args.out / "history.json").write_text(json.dumps(dict(**meta, history=history), indent=2), encoding="utf-8")
    best = load_policy(path)
    best.cpu().export_onnx(path.with_suffix(".onnx"))
    print("Exported", sha(path), sha(path.with_suffix(".onnx")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher", type=Path)
    p.add_argument("--kind", choices=tuple(STUDENTS), required=True)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=4217)
    p.add_argument("--lr", type=float)
    args = p.parse_args()
    if args.epochs < 0 or args.batch < 1 or (args.lr is not None and args.lr <= 0):
        p.error("Invalid training options")
    train(args)
