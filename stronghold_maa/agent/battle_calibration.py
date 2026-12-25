"""预测-实战校准账本（battle_calibration.py）。

在战斗开始前冻结最终预测，战斗结束后把同一回合的真实漏怪、击杀、掉血写回，
并提供样本量、偏差、MAE、Brier skill 与 Wilson 区间的汇总。
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Iterable, Mapping
import uuid


SCHEMA_VERSION = 1
DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parent.parent / "debug" / "battle_calibration.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def calibration_state_digest(state: Any) -> str:
    """对影响本次预测的抓包状态计算稳定指纹，防止把旧阵型的预测记到新阵型上。"""
    board_rows: list[list[Any]] = []
    raw_board = getattr(state, "board_units", None)
    if isinstance(raw_board, Mapping):
        for cell, meta in sorted(
            raw_board.items(),
            key=lambda kv: (
                _int_or_none(kv[0][0]) if isinstance(kv[0], (list, tuple)) and len(kv[0]) >= 2 else 0,
                _int_or_none(kv[0][1]) if isinstance(kv[0], (list, tuple)) and len(kv[0]) >= 2 else 0,
            ),
        ):
            m = meta if isinstance(meta, Mapping) else {}
            board_rows.append([
                int(cell[0]) if isinstance(cell, (list, tuple)) and len(cell) >= 2 else str(cell),
                int(cell[1]) if isinstance(cell, (list, tuple)) and len(cell) >= 2 else "",
                str(m.get("name") or ""),
                bool(m.get("elite", False)),
                str(m.get("facing") or ""),
                sorted(str(x) for x in (m.get("equips") or ())),
                sorted(str(x) for x in (m.get("equip_items") or ())),
            ])
    wave_enemies: list[list[Any]] = []
    raw_wave = getattr(state, "wave_enemies", None) or ()
    if isinstance(raw_wave, (list, tuple)):
        totals: dict[str, int] = {}
        for item in raw_wave:
            if not isinstance(item, Mapping):
                continue
            eid = str(item.get("id") or item.get("enemy") or "").strip()
            cnt = _int_or_none(item.get("count")) or 0
            if eid and cnt > 0:
                totals[eid] = totals.get(eid, 0) + cnt
        wave_enemies = [[k, v] for k, v in sorted(totals.items())]
    payload = {
        "round": _int_or_none(getattr(state, "round_num", None)),
        "map_id": str(getattr(state, "map_id", "") or ""),
        "hp": _num(getattr(state, "hp", None)),
        "level": _int_or_none(getattr(state, "level", None)),
        "strategy_id": str(getattr(state, "strategy_id", "") or ""),
        "covenant_layers": _jsonable(getattr(state, "covenant_layers", {}) or {}),
        "board": board_rows,
        "wave_enemy_key": str(getattr(state, "wave_enemy_key", "") or ""),
        "wave_enemies": wave_enemies,
        "has_extra_enemies": any(isinstance(row, Mapping) and row.get("extra") for row in raw_wave),
        "enemy_effects": sorted(str(x) for x in (getattr(state, "enemy_effects", ()) or ())),
        "enemy_buff_summary": _jsonable(getattr(state, "enemy_buff_summary", {}) or {}),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _prediction_to_dict(prediction: Any) -> dict[str, Any] | None:
    if prediction is None:
        return None
    to_dict = getattr(prediction, "to_dict", None)
    if callable(to_dict):
        try:
            out = to_dict()
        except Exception:
            return None
        return dict(out) if isinstance(out, Mapping) else None
    if isinstance(prediction, Mapping):
        return dict(prediction)
    return None


def _normalize_actual(result: Any) -> dict[str, Any] | None:
    if not isinstance(result, Mapping):
        return None
    round_num = _int_or_none(result.get("round_num", result.get("round")))
    if round_num is None or not 1 <= round_num <= 15:
        return None
    leaks = _int_or_none(result.get("leaks"))
    kills = _int_or_none(result.get("kills"))
    hp_loss = _int_or_none(result.get("hp_loss"))
    hp_after = _int_or_none(result.get("hp"))
    if leaks is None and hp_loss is None:
        return None
    cleared = (leaks == 0) if leaks is not None else None
    return {
        "round_num": round_num,
        "leaks": leaks,
        "kills": kills,
        "hp_loss": hp_loss,
        "hp_after": hp_after,
        "cleared": cleared,
        "source_msg": result.get("source_msg"),
        "phase": result.get("phase"),
    }


def _resolve_battle_hp(
    actual: dict[str, Any], *, hp_before: Any, observed_round: Any = None,
    observed_hp: Any = None, final: bool = False,
) -> bool:
    """战报可能早于本人的血量同步。未确认时不把旧血量写成零伤害。

    返回是否可以结算。进入下一轮后仅接受换轮时的首份同步，绝不借用后续战斗的扣血。
    """
    before = _int_or_none(hp_before)
    rnd = _int_or_none(observed_round)
    battle = actual["round_num"]
    if (actual["hp_loss"] or 0) > 0 or not (actual["leaks"] or 0) > 0:
        return True
    if before is not None:
        values = [actual["hp_after"]]
        if rnd in (battle, battle + 1):
            values.append(_int_or_none(observed_hp))
        for after in values:
            if after is not None and 0 <= after < before:
                actual.update(hp_loss=before - after, hp_after=after)
                return True
    # 漏怪数不一定等于扣血。缺失或被截断的同步只保留漏怪/击杀样本。
    actual.update(hp_loss=None, hp_after=None)
    return final or (rnd is not None and rnd > battle)


def _resolve_default_path() -> Path | None:
    raw = os.environ.get("SH_BATTLE_CALIBRATION_PATH", "").strip()
    if raw.lower() in {"0", "off", "false", "disabled", "none"}:
        return None
    if raw:
        return Path(raw)
    return DEFAULT_CALIBRATION_PATH


class BattleCalibrationLedger:
    """内存中冻结/配对，结算成功时逐行追加 JSONL；任何异常都不应影响主控制流程。"""

    def __init__(self, path: str | Path | None = None, *, session_id: str | None = None):
        env_path = _resolve_default_path() if path is None else Path(path)
        self.path = Path(env_path) if env_path is not None else None
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self._lock = threading.Lock()
        self._pending: dict[tuple[int, int], dict[str, Any]] = {}
        self._frozen: dict[tuple[int, int], dict[str, Any]] = {}
        self._settled: set[tuple[int, int]] = set()
        self.last_error = ""

    @classmethod
    def from_env(cls) -> "BattleCalibrationLedger | None":
        path = _resolve_default_path()
        if path is None:
            return None
        return cls(path)

    def observe_prediction(
        self,
        *,
        match_epoch: int,
        round_num: int,
        state_digest: str,
        prediction: Any,
        meta: Mapping[str, Any] | None = None,
    ) -> bool:
        pdict = _prediction_to_dict(prediction)
        rnd = _int_or_none(round_num)
        if pdict is None or rnd is None:
            return False
        key = (int(match_epoch), rnd)
        record = {
            "schema": SCHEMA_VERSION,
            "session_id": self.session_id,
            "match_epoch": int(match_epoch),
            "round_num": rnd,
            "state_digest": str(state_digest or ""),
            "created_at": _utc_now(),
            "prediction_context": _jsonable(dict(meta or {})),
            "prediction": pdict,
            "frozen_at": None,
            "actual": None,
            "settled_at": None,
        }
        with self._lock:
            if key in self._frozen or key in self._settled:
                return False
            self._pending[key] = record
        return True

    def freeze(self, *, match_epoch: int, round_num: int, state_digest: str) -> bool:
        rnd = _int_or_none(round_num)
        if rnd is None:
            return False
        key = (int(match_epoch), rnd)
        with self._lock:
            if key in self._frozen:
                return True
            record = self._pending.pop(key, None)
            if record is None:
                return False
            if record.get("state_digest") != str(state_digest or ""):
                self.last_error = f"R{rnd} 战斗开始时棋盘与已记录预测不一致，已丢弃该样本"
                return False
            record["frozen_at"] = _utc_now()
            self._frozen[key] = record
        return True

    def settle(
        self, *, match_epoch: int, result: Any, observed_round: Any = None,
        observed_hp: Any = None, final: bool = False,
    ) -> dict[str, Any] | None:
        actual = _normalize_actual(result)
        if actual is None:
            return None
        key = (int(match_epoch), actual["round_num"])
        with self._lock:
            record = self._frozen.get(key)
            if record is None or key in self._settled:
                return None
            if not _resolve_battle_hp(
                actual, hp_before=record["prediction_context"].get("hp"),
                observed_round=observed_round, observed_hp=observed_hp, final=final,
            ):
                return None
            self._frozen.pop(key)
            record["actual"] = actual
            record["settled_at"] = _utc_now()
            self._settled.add(key)
        self._append(record)
        return record

    def _append(self, record: Mapping[str, Any]) -> bool:
        if self.path is None:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            with self._lock:
                with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(line + "\n")
        except Exception as exc:
            self.last_error = f"校准账本写入失败: {type(exc).__name__}: {exc}"
            return False
        return True

    def discard(self) -> None:
        with self._lock:
            self._pending.clear()
            self._frozen.clear()
            self._settled.clear()


def load_records(path: str | Path | None = None) -> list[dict[str, Any]]:
    target = Path(path) if path is not None else _resolve_default_path()
    if target is None or not target.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        for line in target.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    except OSError:
        return []
    return out


def wilson_interval(successes: int, n: int, z: float = 1.96) -> list[float] | None:
    if n <= 0:
        return None
    p = max(0.0, min(1.0, successes / n))
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize_records(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    leak_pairs: list[tuple[float, float]] = []
    hp_pairs: list[tuple[float, float]] = []
    prob_rows: list[tuple[float, int]] = []
    by_match: dict[str, list[tuple[float, float]]] = defaultdict(list)
    all_clear: list[int] = []
    for record in rows:
        if not isinstance(record, Mapping):
            continue
        pred = record.get("prediction")
        actual = record.get("actual")
        if not isinstance(pred, Mapping) or not isinstance(actual, Mapping):
            continue
        pred_leaks = _num(pred.get("expected_leaks"))
        actual_leaks = _num(actual.get("leaks"))
        if pred_leaks is not None and actual_leaks is not None:
            leak_pairs.append((pred_leaks, actual_leaks))
            match = str(pred.get("wave_match") or record.get("wave_match") or "unknown")
            by_match[match].append((pred_leaks, actual_leaks))
        pred_hp = _num(pred.get("expected_hp_loss"))
        actual_hp = _num(actual.get("hp_loss"))
        if pred_hp is not None and actual_hp is not None:
            hp_pairs.append((pred_hp, actual_hp))
        cleared_raw = actual.get("cleared")
        if cleared_raw is None and actual_leaks is not None:
            cleared = 1 if actual_leaks == 0 else 0
        elif isinstance(cleared_raw, bool):
            cleared = 1 if cleared_raw else 0
        else:
            cleared = None
        if cleared is None:
            continue
        all_clear.append(cleared)
        seeds = _int_or_none(pred.get("seed_count")) or 1
        pred_win = _num(pred.get("win_prob"))
        if seeds > 1 and pred_win is not None:
            prob_rows.append((max(0.0, min(1.0, pred_win)), cleared))
    n = len(rows)
    leaks = {
        "n": len(leak_pairs),
        "pred_mean": _mean([p for p, _a in leak_pairs]),
        "actual_mean": _mean([a for _p, a in leak_pairs]),
        "mae": _mean([abs(p - a) for p, a in leak_pairs]),
        "bias": _mean([p - a for p, a in leak_pairs]),
    }
    hp_loss = {
        "n": len(hp_pairs),
        "pred_mean": _mean([p for p, _a in hp_pairs]),
        "actual_mean": _mean([a for _p, a in hp_pairs]),
        "mae": _mean([abs(p - a) for p, a in hp_pairs]),
        "bias": _mean([p - a for p, a in hp_pairs]),
    }
    clear_info: dict[str, Any] = {
        "n": len(all_clear),
        "actual_rate": round(sum(all_clear) / len(all_clear), 4) if all_clear else None,
        "actual_rate_wilson": wilson_interval(sum(all_clear), len(all_clear)) if all_clear else None,
        "probability_n": len(prob_rows),
        "brier": None,
        "brier_skill": None,
        "bins": [],
    }
    if prob_rows:
        brier = sum((p - c) ** 2 for p, c in prob_rows) / len(prob_rows)
        base_rate = sum(c for _p, c in prob_rows) / len(prob_rows)
        base_brier = sum((base_rate - c) ** 2 for _p, c in prob_rows) / len(prob_rows)
        clear_info["brier"] = round(brier, 4)
        clear_info["brier_skill"] = round(1.0 - brier / base_brier, 4) if base_brier > 0.0 else None
        bins: list[dict[str, Any]] = []
        for bucket in range(5):
            lo, hi = bucket / 5.0, (bucket + 1) / 5.0
            subset = [row for row in prob_rows if bucket == min(4, int(row[0] * 5))]
            if not subset:
                continue
            bins.append({
                "lo": lo,
                "hi": hi,
                "n": len(subset),
                "pred_mean": round(sum(p for p, _c in subset) / len(subset), 4),
                "actual_rate": round(sum(c for _p, c in subset) / len(subset), 4),
            })
        clear_info["bins"] = bins
    if n == 0:
        stage = "no_data"
        notes = ["暂无已结算样本，先完成几局验证记录链路。"]
    elif n < 30:
        stage = "smoke"
        notes = ["样本量小于 30，只能验证流程和排查明显异常，不能下准确率结论。"]
    elif n < 60:
        stage = "rough"
        notes = ["样本量小于 60，只能做粗略校准判断。"]
    else:
        stage = "calibrated"
        notes = ["样本量达到粗略校准门槛；同一局各回合相关，不要把小数位当作精确结论。"]
    by_wave = {
        key: {
            "n": len(values),
            "mae": _mean([abs(p - a) for p, a in values]),
            "bias": _mean([p - a for p, a in values]),
        }
        for key, values in sorted(by_match.items())
    }
    return {
        "samples": n,
        "stage": stage,
        "notes": notes,
        "clear": clear_info,
        "leaks": leaks,
        "hp_loss": hp_loss,
        "by_wave_match": by_wave,
    }


def summarize(path: str | Path | None = None) -> dict[str, Any]:
    return summarize_records(load_records(path))


def format_summary(summary: Mapping[str, Any]) -> str:
    samples = int(summary.get("samples") or 0)
    clear_info = summary.get("clear") or {}
    leaks = summary.get("leaks") or {}
    hp_loss = summary.get("hp_loss") or {}
    lines = [f"战斗校准账本：已结算 {samples} 条（阶段 {summary.get('stage')}）"]
    for note in summary.get("notes") or ():
        lines.append(f"提示：{note}")
    if leaks.get("n"):
        lines.append(
            f"预计漏怪：预测均值 {leaks.get('pred_mean')} / 实际均值 {leaks.get('actual_mean')} / "
            f"MAE {leaks.get('mae')} / 偏差(预测-实际) {leaks.get('bias')}"
        )
    if hp_loss.get("n"):
        lines.append(
            f"预计掉血：预测均值 {hp_loss.get('pred_mean')} / 实际均值 {hp_loss.get('actual_mean')} / "
            f"MAE {hp_loss.get('mae')} / 偏差(预测-实际) {hp_loss.get('bias')}"
        )
    if clear_info.get("n"):
        lines.append(
            f"零漏怪：实际 {clear_info.get('actual_rate')}，Wilson 95% 区间 {clear_info.get('actual_rate_wilson')}"
        )
    if clear_info.get("probability_n"):
        lines.append(
            f"概率预测：{clear_info.get('probability_n')} 条多种子样本，Brier {clear_info.get('brier')}, "
            f"Brier skill {clear_info.get('brier_skill')}"
        )
    by_wave = summary.get("by_wave_match") or {}
    if by_wave:
        parts = [f"{k}: n={v.get('n')}, MAE={v.get('mae')}, 偏差={v.get('bias')}" for k, v in by_wave.items()]
        lines.append("按波次来源分组（漏怪）：" + "；".join(parts))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="查看预测-实战校准账本统计")
    parser.add_argument("path", nargs="?", help="账本路径（默认 debug/battle_calibration.jsonl）")
    parser.add_argument("--json", action="store_true", help="输出 JSON 而不是文本")
    args = parser.parse_args(argv)
    summary = summarize(args.path)
    if args.json:
        import sys

        json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    else:
        print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
