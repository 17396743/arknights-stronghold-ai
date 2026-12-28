"""Solo20 七盟约专属 ONNX 权重发现、导入校验与纯 CPU 经济推理适配层。

设计原则：
  - 零外部 GPL 二进制依赖：不强绑 arkguardrl_core，直接由我方状态字典编码出
    Solo20 网络期望的张量签名（ti[:, :17], tf, ct, cy, ca, cb, ci, cd, ptr, core）
    并调用本机 onnxruntime（CPUExecutionProvider）推理；
  - 权重合规隔离：Solo20 权重（CC BY-NC 4.0）不内置进源码仓库，支持用户通过前端模型库
    单文件或目录导入至 models/solo20/，导入时校验 ONNX 元数据 custom_metadata_map['core']；
  - 摆位继续无缝复用我方现有 AlphaArk / 深度战斗推演摆位引擎。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from .model_router import CORE_BOND_ID_TO_NAME, normalize_bond_key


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


def inspect_solo20_onnx(path: Path) -> dict[str, Any]:
    """校验 ONNX 文件是否为合法的 Solo20 七盟约权重并返回元数据。"""
    import onnxruntime as ort

    p = Path(path).resolve()
    if not p.is_file() or p.suffix.lower() != ".onnx":
        raise ValueError(f"无效的 Solo20 ONNX 文件：{p}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
    meta = dict(sess.get_modelmeta().custom_metadata_map or {})
    core = normalize_bond_key(meta.get("core", ""))
    if core not in SOLO20_SPECS:
        # 若文件元数据缺省 core，仅当文件名精确匹配 7 份标准名时允许按文件名识别
        matched = next((bid for bid, spec in SOLO20_SPECS.items() if spec.filename == p.name), "")
        if not matched:
            raise ValueError(f"ONNX 元数据缺少合法 Solo20 主盟约标识（core={meta.get('core')!r}）")
        core = matched
    spec = SOLO20_SPECS[core]
    in_names = [x.name for x in sess.get_inputs()]
    return {
        "bond_id": core,
        "bond_name": spec.bond_name,
        "filename": spec.filename,
        "source_path": str(p),
        "commanders": list(spec.commanders),
        "squad_picks": list(spec.squad_picks),
        "inputs": in_names,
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
    info = inspect_solo20_onnx(src_path)
    dst_dir = solo20_dir(root_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / info["filename"]
    tmp = dst.with_suffix(".onnx.tmp")
    shutil.copy2(Path(src_path), tmp)
    tmp.replace(dst)
    info["path"] = str(dst)
    info["size_bytes"] = dst.stat().st_size
    return info


def solo20_summary(root_dir: Path) -> dict[str, Any]:
    """返回供前端 /api/meta 与模型库展示的 Solo20 汇总信息。"""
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
        import onnxruntime as ort

        self.checkpoint = Path(checkpoint_path).resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"缺少 Solo20 权重文件：{self.checkpoint}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.checkpoint), opts, providers=["CPUExecutionProvider"])
        meta_core = normalize_bond_key((self.session.get_modelmeta().custom_metadata_map or {}).get("core", ""))
        resolved = normalize_bond_key(bond_id or meta_core)
        if not resolved:
            resolved = next((bid for bid, sp in SOLO20_SPECS.items() if sp.filename == self.checkpoint.name), "")
        if resolved not in SOLO20_SPECS:
            raise ValueError(f"{self.checkpoint.name} 无法识别为合法 Solo20 主盟约模型")
        if meta_core and resolved != meta_core:
            raise ValueError(f"{self.checkpoint.name} 元数据主盟约 {meta_core} 与请求 {resolved} 不符")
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
        logits_raw, value_raw = self.session.run(None, ort_feed)
        logits = np.asarray(logits_raw, dtype=np.float64).reshape(-1)
        value = float(np.asarray(value_raw, dtype=np.float64).reshape(-1)[0])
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
