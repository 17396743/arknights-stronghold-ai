"""Solo20 权重发现、导入校验与 CPU 经济推理。

实机张量由用户本机导入的 ArkGuardRL-Core 在独立子进程内构造。
权重和原生运行库均不随源码分发，摆位与交易复核沿用现有 AlphaArk 路径。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .model_router import CORE_BOND_ID_TO_NAME, normalize_bond_key


SOLO20_COOP_MODES = frozenset({"mode_multi_normal", "mode_multi_hard", "mode_multi_abyss", "mode_multi_funny"})


def solo20_difficulty(mode: str) -> str:
    if mode != "mode_single_20" and mode not in SOLO20_COOP_MODES:
        raise ValueError(f"不支持的 Solo20 难度模式 {mode}")
    return mode


# Solo20 core 输入索引（1-based，顺序与训练期核心盟约表保持一致）
SOLO20_CORE_ORDER: tuple[str, ...] = (
    "yanShip",
    "sargonShip",
    "victoriaShip",
    "kjeragShip",
    "egirShip",
    "siracusaShip",
    "kazimierzShip",
    "ursusShip",
    "iberiaShip",
    "lethaniaShip",
)

# 候选动作类型编码（主动指令扩展行 ct=12，cd 资金列=42，价格列=43）
SOLO20_USE_CAND_TYPE = 12
SOLO20_FUNDS_COL = 42
SOLO20_FORESIGHT_BOND_IDX = 16
SOLO20_INVESTOR_BOND_IDX = 18


@dataclass(frozen=True)
class Solo20Spec:
    bond_id: str
    bond_name: str
    filename: str
    commanders: tuple[str, ...]
    squad_picks: tuple[str, ...]


SOLO20_SPECS: dict[str, Solo20Spec] = {
    "siracusaShip": Solo20Spec(
        "siracusaShip", "叙拉古", "solo20-siracusa.onnx",
        ("band_bonus", "band_bond", "band_siracusa", "band_gain"),
        ("莫菲丝", "赤刃明霄陈"),
    ),
    "yanShip": Solo20Spec(
        "yanShip", "炎", "solo20-yan.onnx",
        ("band_bonus", "band_jesica", "band_yan", "band_gain", "band_yan2", "band_mess", "band_limit", "band_closeout"),
        ("赤刃明霄陈", "莫菲丝"),
    ),
    "ursusShip": Solo20Spec(
        "ursusShip", "乌萨斯", "solo20-ursus.onnx",
        ("band_bonus", "band_mech", "band_damaztic", "band_jesica", "band_random", "band_ursus", "band_mess", "band_limit"),
        ("莫菲丝", "赤刃明霄陈"),
    ),
    "kjeragShip": Solo20Spec(
        "kjeragShip", "谢拉格", "solo20-kjerag.onnx",
        ("band_bonus", "band_kjerag", "band_damaztic", "band_kjerag2", "band_jesica", "band_pith", "band_mess", "band_support", "band_limit", "band_gain"),
        ("莫菲丝", "赤刃明霄陈"),
    ),
    "victoriaShip": Solo20Spec(
        "victoriaShip", "维多利亚", "solo20-victoria.onnx",
        ("band_bonus", "band_harold", "band_jesica", "band_damaztic", "band_mech", "band_weakness", "band_victoria", "band_prepfin"),
        ("莫菲丝", "赤刃明霄陈"),
    ),
    "sargonShip": Solo20Spec(
        "sargonShip", "萨尔贡", "solo20-sargon.onnx",
        ("band_sargon",),
        ("赤刃明霄陈", "莫菲丝"),
    ),
    "lethaniaShip": Solo20Spec(
        "lethaniaShip", "莱塔尼亚", "solo20-lethania.onnx",
        ("band_bonus", "band_jesica", "band_lethania", "band_mess", "band_random", "band_damaztic", "band_support"),
        ("莫菲丝", "赤刃明霄陈"),
    ),
}


def solo20_dir(root_dir: Path) -> Path:
    return Path(root_dir) / "models" / "solo20"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_signature(session, path: Path) -> str:
    required = {
        "ti": ("int64", [None, 17]), "tf": ("float", [None, 32]),
        "cd": ("float", [None, 92]), "ptr": ("int64", [None, 2]),
        "core": ("int64", []),
        **{k: ("int64", [None]) for k in ("ct", "cy", "ca", "cb", "ci")},
    }

    def check(rows, expected):
        if {r.name for r in rows} != set(expected):
            raise ValueError(f"{path.name} 不符合 Solo20 输入输出名称")
        for row in rows:
            dtype, shape = expected[row.name]
            if (row.type != f"tensor({dtype})" or len(row.shape) != len(shape)
                    or any(want is not None and want != got for want, got in zip(shape, row.shape))):
                raise ValueError(f"{path.name} 的 {row.name} 类型或维度不符合 Solo20 规格")

    check(session.get_inputs(), required)
    check(session.get_outputs(), {"logits": ("float", [None]), "value": ("float", [])})
    key = (session.get_modelmeta().custom_metadata_map or {}).get("core")
    canonical = next((bid for bid, spec in SOLO20_SPECS.items() if spec.filename == path.name), "")
    core = normalize_bond_key(key) if key else ""
    if core not in SOLO20_SPECS or (canonical and canonical != core):
        raise ValueError(f"{path.name} 主盟约标识无效或不匹配（core={key!r}）")
    return core


def _load_checkpoint(path: Path):
    import onnxruntime as ort

    if not path.is_file() or path.suffix.lower() != ".onnx":
        raise ValueError(f"无效的 Solo20 ONNX 文件：{path}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    try:
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(f"无法加载 Solo20 权重 {path.name}：{exc}") from exc
    return session, _check_signature(session, path)


def inspect_solo20_onnx(path: Path) -> dict[str, Any]:
    """同时核验权重类型、张量契约、文件名与模型内的盟约标识。"""
    p = Path(path).resolve()
    sess, core = _load_checkpoint(p)
    spec = SOLO20_SPECS[core]
    return {
        "bond_id": core,
        "bond_name": spec.bond_name,
        "filename": spec.filename,
        "source_path": str(p),
        "commanders": list(spec.commanders),
        "squad_picks": list(spec.squad_picks),
        "inputs": [x.name for x in sess.get_inputs()],
        "sha256": _file_sha256(p),
    }


def discover_solo20_weights(root_dir: Path) -> dict[str, dict[str, Any]]:
    """扫描 models/solo20/ 目录下已安装的 Solo20 权重（按主盟约 ID 索引）。"""
    folder = solo20_dir(root_dir)
    found: dict[str, dict[str, Any]] = {}
    if not folder.is_dir():
        return found
    for bond_id, spec in SOLO20_SPECS.items():
        path = folder / spec.filename
        if not path.is_file():
            continue
        found[bond_id] = {
            "bond_id": bond_id,
            "bond_name": spec.bond_name,
            "filename": spec.filename,
            "path": str(path),
            "commanders": list(spec.commanders),
            "squad_picks": list(spec.squad_picks),
            "size_bytes": path.stat().st_size,
        }
    return found


def import_solo20_onnx(src_path: Path, root_dir: Path) -> dict[str, Any]:
    """将用户提供的 Solo20 ONNX 校验后原子导入至 models/solo20/<标准文件名>。"""
    from .solo20_assets import import_solo20_assets

    if not Path(src_path).is_file() or Path(src_path).suffix.lower() != ".onnx":
        raise ValueError("请指定 Solo20 ONNX 文件")
    return import_solo20_assets(src_path, root_dir)[0]


def solo20_summary(root_dir: Path) -> dict[str, Any]:
    """返回供前端 /api/meta 与模型库展示的 Solo20 汇总信息。"""
    from .solo20_assets import runtime_ready

    installed = discover_solo20_weights(root_dir)
    bonds = []
    for bond_id, spec in SOLO20_SPECS.items():
        entry = installed.get(bond_id)
        bonds.append({
            "bond_id": bond_id,
            "bond_name": spec.bond_name,
            "filename": spec.filename,
            "installed": entry is not None,
            "commanders": list(spec.commanders),
            "squad_picks": list(spec.squad_picks),
            "size_bytes": entry["size_bytes"] if entry else 0,
        })
    return {
        "available": len(installed) > 0,
        "runtime_ready": runtime_ready(root_dir),
        "installed_count": len(installed),
        "total_count": len(SOLO20_SPECS),
        "installed_bonds": list(installed.keys()),
        "bonds": bonds,
    }


def append_active_command_candidates(
    inputs: dict[str, np.ndarray],
    actions: list[dict[str, Any]],
    *,
    band_id: str = "",
    cost: int = 0,
    target_uids: tuple[int, ...] = (),
    effect_id: str = "",
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """将主动指挥官指令追加为 Solo20 候选动作行（与训练期 ct=12 编码对齐）。"""
    kinds = [str(a.get("kind") or "") for a in actions]
    if "end" not in kinds:
        return inputs, list(actions)
    end_idx = kinds.index("end")
    sales = {a.get("uid"): i for i, a in enumerate(actions) if a.get("kind") == "sell"}
    cd_base = np.asarray(inputs["cd"], dtype=np.float32)
    funds = max(1.0, float(cd_base[end_idx, SOLO20_FUNDS_COL]) * 20.0)

    uses: list[tuple[int | None, dict[str, Any]]]
    if target_uids:
        uses = [
            (uid, {"kind": "command", "effectId": effect_id, "targetUid": uid})
            for uid in target_uids
        ]
    else:
        uses = [(None, {"kind": "clickCommand", "bandId": band_id, "cost": int(cost)})]

    keys = ("ct", "cy", "ca", "cb", "ci", "cd", "ptr")
    stacked = {k: [np.asarray(inputs[k])] for k in keys if k in inputs}
    out_actions = list(actions)
    for uid, act in uses:
        src = end_idx if uid is None else sales.get(uid)
        if src is None:
            continue
        for k, parts in stacked.items():
            parts.append(parts[0][src : src + 1].copy())
        if "ct" in stacked:
            stacked["ct"][-1][:] = SOLO20_USE_CAND_TYPE
        if "cd" in stacked:
            stacked["cd"][-1][:] = stacked["cd"][0][end_idx]
            stacked["cd"][-1][0, SOLO20_FUNDS_COL + 1] = float(cost) / funds
        out_actions.append(act)

    merged = dict(inputs)
    for k, parts in stacked.items():
        merged[k] = np.concatenate(parts, axis=0)
    return merged, out_actions


class Solo20PolicyRuntime:
    """运行单份 Solo20 ONNX 权重的纯 CPU 推理器。"""

    def __init__(self, checkpoint_path: Path, *, bond_id: str | None = None) -> None:
        self.checkpoint = Path(checkpoint_path).resolve()
        self.session, resolved = _load_checkpoint(self.checkpoint)
        if bond_id and normalize_bond_key(bond_id) != resolved:
            raise ValueError(f"{self.checkpoint.name} 主盟约 {resolved} 与请求 {bond_id} 不符")
        self.bond_id = resolved
        self.spec = SOLO20_SPECS[resolved]
        self.core_index = SOLO20_CORE_ORDER.index(resolved) + 1
        self.input_types = {
            x.name: (np.float32 if "float" in x.type else np.int64)
            for x in self.session.get_inputs()
        }

    def rank_inputs(
        self,
        inputs: dict[str, np.ndarray],
        *,
        doll_income: int = 0,
        doll_due: int = 0,
    ) -> dict[str, Any]:
        """执行一次前向推理并返回按 logit 降序排列的候选索引、概率与状态估值。"""
        ti = np.asarray(inputs["ti"])[:, :17]
        tf = np.array(inputs["tf"], dtype=np.float32, copy=True)
        if tf.shape[0] > 0 and tf.shape[1] >= 32:
            tf[0, 30] = float(doll_income) / 3.0
            tf[0, 31] = float(doll_due) / 5.0
        if tf.shape[1] >= 13 and ti.shape[1] >= 2:
            active = (ti[:, 0] == 3) & (tf[:, 1] > 0)
            layers = tf[:, 3] * 100.0
            tf[:, 11] = np.where(active & (ti[:, 1] == SOLO20_FORESIGHT_BOND_IDX), np.round(layers) % 10.0 / 10.0, tf[:, 11])
            tf[:, 12] = np.where(active & (ti[:, 1] == SOLO20_INVESTOR_BOND_IDX), (layers >= 99.9).astype(np.float32), tf[:, 12])

        feed_src = {
            **inputs,
            "ti": ti,
            "tf": tf,
            "core": np.array(self.core_index, dtype=np.int64),
        }
        ort_feed = {
            name: np.asarray(feed_src[name], dtype=dtype)
            for name, dtype in self.input_types.items()
        }
        logits_raw, value_raw = self.session.run(["logits", "value"], ort_feed)
        logits = np.asarray(logits_raw, dtype=np.float64).reshape(-1)
        value = float(np.asarray(value_raw, dtype=np.float64).reshape(-1)[0])
        if logits.size == 0 or logits.size != len(inputs["ct"]):
            raise RuntimeError("Solo20 输出与候选动作数量不符")
        if not (np.isfinite(logits).all() and np.isfinite(value)):
            raise RuntimeError("Solo20 模型推理输出包含非有限数值（NaN/Inf）")
        shifted = logits - logits.max()
        probs = np.exp(shifted)
        probs = probs / probs.sum()
        order = np.argsort(-logits)
        return {
            "best_index": int(order[0]),
            "best_prob": float(probs[order[0]]),
            "value": value,
            "order": [int(i) for i in order],
            "logits": [float(x) for x in logits],
            "probs": [float(x) for x in probs],
            "bond_id": self.bond_id,
            "bond_name": CORE_BOND_ID_TO_NAME.get(self.bond_id, self.bond_id),
        }
