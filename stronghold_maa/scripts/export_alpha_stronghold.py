"""Export the MIT AlphaStronghold v1 actor for one visible seat only.

Build-time inputs are the four Python modules from upstream 7847ac20 and the
published actor-only checkpoint. The shipped CPU model does not import PyTorch.
"""
from __future__ import annotations

import argparse
from hashlib import sha1, sha256
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import onnx
import torch
from torch import nn


BUNDLE = "coevo1_macro_v440_actor_fp16.pt"
EXPECTED = "dd2a3ff147d4862a25eba6a19de226fe4af32045fc77d8d62cb90ce76e1d309c"
MODULES = {
    "config.py": "26f204a691cf7de3d9708b674cea4698f25be8cc",
    "batching.py": "2598c5a5811ed0309ef55520b63867dff548015f",
    "model.py": "9516412d2107b04f249f8f04a530c2af4def0f1f",
    "export_rtx3070.py": "2c26fcf0403beec91fd46d96bd370831299efbf4",
}


def load_verified(src, model):
    if sha256(model.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Unexpected v440 checkpoint")
    # Check the git blobs before importing the reviewed upstream exporter.
    modules = {}
    for name, expected in MODULES.items():
        content = (src / "rl" / name).read_bytes().replace(b"\r\n", b"\n")
        oid = sha1(b"blob " + str(len(content)).encode() + b"\0" + content)
        if oid.hexdigest() != expected:
            raise ValueError("Unexpected upstream module " + name)
        modules[name] = content
    # Upstream imports rl.protocol and rl.__init__ when found. Isolate the four
    # reviewed modules so extra files in the supplied checkout cannot run.
    if any(name == "rl" or name.startswith("rl.") for name in sys.modules):
        raise ValueError("Run in a fresh interpreter")
    with tempfile.TemporaryDirectory() as temp:
        package = Path(temp) / "rl"
        package.mkdir()
        (package / "__init__.py").touch()
        for name, content in modules.items():
            (package / name).write_bytes(content)
        old = sys.path[:]
        sys.path.insert(0, temp)
        try:
            from rl.export_rtx3070 import build_actor_only_class
            from rl.config import ModelConfig
            cls = build_actor_only_class()
        finally:
            sys.path[:] = old
    ckpt = torch.load(model, map_location="cpu", weights_only=True)
    if ckpt["source_version"] != 440 or not ckpt["actor_only"]:
        raise ValueError("Requires isolated actor weights")
    model = cls(ModelConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["actor_state_dict"], strict=True)
    return model.eval()


class OneSeat(nn.Module):
    """Use the original actor layers with one variable-length, unpadded batch."""
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, rec_i, rec_f, equip_i, equip_f, owners, cand_i, cand_f, context):
        a = self.actor
        records = a._embed_records(rec_i, rec_f)
        equip = a.bind_item(a._embed_records(equip_i, equip_f))
        hidden = (records + owners @ equip)[None, :, :]
        valid = torch.ones_like(rec_i[:, 0], dtype=torch.bool)[None, :]
        for block in a.blocks:
            hidden = block(hidden, valid)
        ctx = a.final_norm(hidden[0])
        pooled = ctx.mean(dim=0) + a.decision_type_emb(context[0]) + a.mode_emb(context[1])
        candidates = (a.action_type_emb(cand_i[:, 0]) + a.cand_id_emb(cand_i[:, 3]) +
                      a.cand_num_proj(cand_f))

        def ref(col):
            idx = cand_i[:, col]
            return ctx[idx.clamp_min(0)] * (idx >= 0)[:, None].to(ctx.dtype)

        feats = torch.cat((ref(1), ref(2), candidates, pooled.expand_as(candidates)), dim=1)
        regular = a.policy_head_prep(feats)
        reward = a.policy_head_draft(feats)
        return torch.where(context[0] == 3, regular, reward).squeeze(-1)


def compact(model):
    # Keep computations in FP32. Restore checkpoint FP16 storage only where it
    # round-trips exactly, so this step incurs no additional quantisation loss.
    start = []
    for t in model.graph.initializer:
        if t.data_type != onnx.TensorProto.FLOAT:
            continue
        arr = onnx.numpy_helper.to_array(t)
        if arr.size < 512 or not np.isfinite(arr).all() or not np.array_equal(arr, arr.astype("float16")):
            continue
        key = t.name
        t.CopyFrom(onnx.numpy_helper.from_array(arr.astype("float16"), name=key + ".f16"))
        start.append(onnx.helper.make_node("Cast", [t.name], [key], to=onnx.TensorProto.FLOAT))
    original = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(start + original)
    onnx.checker.check_model(model)
    return model


def export(src, checkpoint, dest):
    actor = load_verified(src, checkpoint)
    actor.eval()
    wrapper = OneSeat(actor).eval()
    axes = {"rec_i": {0: "n"}, "rec_f": {0: "n"}, "equip_i": {0: "e"}, "equip_f": {0: "e"},
            "owners": {0: "n", 1: "e"}, "cand_i": {0: "c"}, "cand_f": {0: "c"}, "context": {}}

    def sample(n, e, c, d):
        return (torch.zeros((n, 5), dtype=torch.long), torch.randn(n, 24),
                torch.zeros((e, 5), dtype=torch.long), torch.randn(e, 24),
                torch.zeros(n, e), torch.zeros((c, 4), dtype=torch.long), torch.randn(c, 16),
                torch.tensor([d, 4], dtype=torch.long))

    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        raw = Path(tmp) / "actor.onnx"
        torch.onnx.export(wrapper, sample(17, 3, 8, 3), str(raw), opset_version=18, dynamo=False,
                          input_names=list(axes), output_names=["logits"],
                          dynamic_axes={**axes, "logits": {0: "c"}}, external_data=False)
        doc = compact(onnx.load(raw))
        onnx.save(doc, dest, save_as_external_data=False)
    print(dest.name, dest.stat().st_size, sha256(dest.read_bytes()).hexdigest())


WHEEL_SHA = "b8d7376657094402ea6c214c9017633fb015568d0242ed1cb41c19620388864d"
UPSTREAM = {
    "LICENSE": "7dac2e9fdf978298cd38c2c31c90aedada83396c7aad56b4b59901bcf4df94c0",
    "env/protocol_constants.mjs": "03ec54e89aaa912d4bf3eb563ccc247a006c73875d448dca981fe4db2db40dc2",
    "env/obs_encoder.mjs": "550f4e9d45154997b920fa4076874cac8f2cd6b2ab351fb7e811c782277bf793",
    "data/vocab.json": "78f7144ca47f96e6f4915c80f22bb6c7e5cac546b5411d01e1f110982b3d67f1",
}


def assemble(src, weights, wheel, out):
    """Create a separate directory. Never modify the input repository or a live install."""
    if sha256(wheel.read_bytes()).hexdigest() != WHEEL_SHA:
        raise ValueError("Expected the quickjs-ng 0.18.0.2 cp310-abi3-win_amd64 wheel")
    assets = {}
    for rel, expected in UPSTREAM.items():
        raw = (src / rel).read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Unexpected upstream file " + rel)
        assets[rel] = raw
    constants = assets["env/protocol_constants.mjs"].decode().split("\n", 1)[1]
    encoder = assets["env/obs_encoder.mjs"].decode()
    encoder = encoder[encoder.index("const DIR_INDEX"):encoder.index("/**\n * Pack an encoded observation")]
    frame = Path(__file__).with_name("alpha_stronghold_frame.js").read_text(encoding="utf8")
    js = ("// Adapted from bmryggdrasil/AlphaStronghold v1.0.0 (MIT, 2026). See LICENSE.\n"
          + constants.replace("export const", "const") + "\n"
          + encoder.replace("export function", "function") + "\n" + frame)
    if any(word in js for word in ("import ", "export ", "encodePrivileged")):
        raise ValueError("Unexpected encoder source")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agent.alpha_stronghold import BIN, ENGINE, check_files
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        root = Path(temporary) / "portable"
        app = root / "stronghold_maa"
        engine = app / ENGINE
        notice = root / "模型许可/AlphaStronghold"
        for path in (engine, notice, (app / BIN).parent):
            path.mkdir(parents=True)
        export(src, weights / BUNDLE, app / BIN)
        (engine / "encode.js").write_bytes(js.encode())
        (engine / "vocab.json").write_bytes(assets["data/vocab.json"])
        (engine / "LICENSE").write_bytes(assets["LICENSE"])
        (notice / "LICENSE").write_bytes(assets["LICENSE"])
        with zipfile.ZipFile(wheel) as z:
            (engine / "_quickjs.pyd").write_bytes(z.read("_quickjs.pyd"))
            license_name = "quickjs_ng-0.18.0.2.dist-info/licenses/LICENSE"
            (notice / "quickjs-ng-LICENSE.txt").write_bytes(z.read(license_name))
        license_file = Path(__file__).resolve().parents[2] / "LICENSES/QuickJS-NG-MIT.txt"
        (notice / "QuickJS-NG-MIT.txt").write_bytes(license_file.read_bytes())
        check_files(app, force=True)
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assemble(args.source.resolve(), args.weights.resolve(), args.wheel.resolve(), args.output.resolve())
