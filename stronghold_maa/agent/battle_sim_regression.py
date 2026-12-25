"""真实录包战斗推演回归基线。

把 pcap/pcapng/jsonl 录包回放成完整回合：在开战时用当前战斗推演预测，
在战报到达时写回真实漏怪/击杀/掉血，并支持保存/对比 JSON 基线。
"""

from __future__ import annotations

from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping

from .battle_calibration import _normalize_actual, _resolve_battle_hp


BASELINE_SCHEMA = 1
_PREDICTION_COMPARE_KEYS = (
    "win_prob",
    "expected_leaks",
    "expected_hp_loss",
    "projected_hp_after",
    "projected_clear_prob",
    "combat_power_score",
    "expected_operator_deaths",
    "seed_count",
    "sim_basis",
    "wave_match",
    "win_prob_ci",
    "assumptions",
    "top_leaks",
    "operator_risks",
)
_ACTUAL_COMPARE_KEYS = ("leaks", "kills", "hp_loss", "cleared")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _strip_uri(raw: str) -> Path:
    value = str(raw or "").strip()
    for prefix in ("pcap://", "replay://"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    return Path(value)


def discover_sources(items: Iterable[str | Path]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for item in items:
        path = _strip_uri(str(item))
        if path.is_dir():
            candidates = sorted(
                p for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in (".pcap", ".pcapng", ".jsonl")
            )
        else:
            candidates = [path]
        for cand in candidates:
            resolved = cand.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            out.append(cand)
    return out


def _file_fingerprint(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def iter_source_events(source_path: Path):
    from .packet_capture import create_packet_source

    suffix = source_path.suffix.lower()
    uri = str(source_path)
    if suffix == ".jsonl":
        uri = f"replay://{source_path}"
    elif suffix in (".pcap", ".pcapng"):
        uri = f"pcap://{source_path}"
    source = create_packet_source(uri)
    source.open()
    try:
        while True:
            events = source.poll_events(timeout=0.0)
            if not events:
                break
            yield from events
    finally:
        try:
            source.close()
        except Exception:
            pass


class _DummyReplaySource:
    source_kind = "replay"

    def status(self):
        from .packet_capture import PacketIngestStatus

        return PacketIngestStatus(state="active_plaintext", source_kind="replay")

    def close(self) -> None:
        pass


class _PredictionOnlyAdvisor:
    """只暴露 predict_battle，回放时不需要生成手操建议。"""

    def __init__(self, seeds: int):
        from .battle_advisor import BattleAdvisor

        self._advisor = BattleAdvisor(default_seeds=seeds)

    def predict_battle(self, *args: Any, **kwargs: Any):
        return self._advisor.predict_battle(*args, **kwargs)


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


def build_baseline(sources: Iterable[str | Path], *, seeds: int = 3) -> dict[str, Any]:
    """回放录包，生成预测-实战基线。每个来源每个回合只保留第一条有效战报。"""
    from .battle_calibration import calibration_state_digest
    from .main import StrongholdAgentController
    from .onnx_brain import OnnxStrongholdBrain
    from .packet_fast import PacketFastController

    paths = discover_sources(sources)
    source_infos: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="battle-sim-regression-") as td:
        root = Path(td)
        owner = StrongholdAgentController(
            preview_path=root / "frame.png",
            control_path=root / "manual_control.json",
            state_path=root / "ai_memory_state.json",
            override_path=root / "memory_override.json",
            preset_path=root / "custom_presets.json",
        )
        brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
        for path in paths:
            try:
                sha, size = _file_fingerprint(path)
            except OSError as exc:
                errors.append({"source": str(path), "error": f"{type(exc).__name__}: {exc}"})
                continue
            source_id = sha[:16]
            source_infos.append({"id": source_id, "name": path.name, "size": size, "sha256": sha})
            pfc = PacketFastController(
                _DummyReplaySource(),
                owner=owner,
                brain=brain,
                advisor=_PredictionOnlyAdvisor(seeds),
            )
            pfc._calibration_ledger = None
            starts: dict[int, dict[str, Any]] = {}
            settled: set[int] = set()
            awaiting_hp: dict[str, Any] | None = None
            match_index = 1
            unpaired_results = 0
            source_records = 0
            try:
                for event in iter_source_events(path):
                    epoch = pfc.state.match_epoch
                    pfc.state.apply_event(event)
                    if epoch != pfc.state.match_epoch:
                        if starts or settled:
                            match_index += 1
                        starts.clear()
                        settled.clear()
                        awaiting_hp = None
                    if awaiting_hp is not None and event.kind in ("round_sync", "battle_start", "battle_result"):
                        pending_round = awaiting_hp["round_num"]
                        sync = event.payload or {}
                        duplicate = (event.kind == "battle_result" and
                                     _int_or_none(sync.get("round_num", sync.get("round"))) == pending_round)
                        if _resolve_battle_hp(
                            awaiting_hp, hp_before=starts[pending_round]["hp"],
                            observed_round=pfc.state.round_num,
                            observed_hp=sync.get("hp") if duplicate or event.kind == "round_sync" else None,
                            final=event.kind == "battle_start" or bool(pfc.state.is_battle),
                        ):
                            awaiting_hp = None
                    if event.kind == "battle_start":
                        round_num = _int_or_none(pfc.state.round_num)
                        if round_num is None or round_num in settled:
                            continue
                        prediction = None
                        error = ""
                        try:
                            pfc.project_to_controller(
                                phase="回归回放-开战",
                                save_snapshot=False,
                                refresh_advisor=True,
                            )
                            prediction = _prediction_to_dict(pfc.last_prediction)
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"
                        starts[round_num] = {
                            "round_num": round_num,
                            "state_digest": calibration_state_digest(pfc.state),
                            "map_id": str(pfc.state.map_id or ""),
                            "hp": _int_or_none(pfc.state.hp),
                            "wave_enemy_key": pfc.state.wave_enemy_key,
                            "wave_enemies": [dict(x) for x in pfc.state.wave_enemies],
                            "prediction": prediction,
                            "prediction_error": error,
                        }
                    elif event.kind == "battle_result":
                        actual = _normalize_actual(event.payload)
                        if actual is None:
                            continue
                        round_num = int(actual["round_num"])
                        start = starts.get(round_num)
                        if round_num in settled:
                            continue  # 重复战报不重复计数。
                        if start is None:
                            unpaired_results += 1
                            continue
                        settled.add(round_num)
                        if not _resolve_battle_hp(
                            actual, hp_before=start["hp"], observed_round=pfc.state.round_num,
                            observed_hp=pfc.state.hp if not pfc.state.is_battle else None,
                        ):
                            awaiting_hp = actual
                        records.append({
                            "match_index": match_index,
                            "source_id": source_id,
                            "source_name": path.name,
                            "round_num": round_num,
                            "state_digest": start["state_digest"],
                            "map_id": start["map_id"],
                            "hp": start["hp"],
                            "wave_enemy_key": start["wave_enemy_key"],
                            "wave_enemies": start["wave_enemies"],
                            "prediction": start["prediction"],
                            "prediction_error": start["prediction_error"],
                            "actual": actual,
                        })
                        source_records += 1
            except Exception as exc:
                errors.append({"source": path.name, "error": f"{type(exc).__name__}: {exc}"})
            if unpaired_results:
                errors.append({"source": path.name, "error": f"有 {unpaired_results} 条战报未能配对到开战预测"})
            if source_records == 0:
                errors.append({"source": path.name, "error": "没有提取到同时含开战预测和战报的完整回合"})
    return {
        "schema": BASELINE_SCHEMA,
        "created_at": _utc_now(),
        "seeds": max(1, min(30, int(seeds))),
        "sources": source_infos,
        "records": records,
        "errors": errors,
    }


def _numeric_equal(left: Any, right: Any, epsilon: float) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= epsilon
    return left == right


def _record_key(record: Mapping[str, Any]) -> tuple[str, int]:
    source_id = str(record.get("source_id") or "")
    match_index = int(record.get("match_index") or 1)
    if match_index > 1:
        source_id = f"{source_id}#{match_index}"
    return source_id, int(record.get("round_num") or 0)


def compare_baselines(
    baseline: Mapping[str, Any], current: Mapping[str, Any], *, epsilon: float = 1e-6
) -> dict[str, Any]:
    old_records = {_record_key(r): r for r in baseline.get("records", ()) if isinstance(r, Mapping)}
    new_records = {_record_key(r): r for r in current.get("records", ()) if isinstance(r, Mapping)}
    diffs: list[dict[str, Any]] = []
    missing = sorted(set(old_records) - set(new_records))
    extra = sorted(set(new_records) - set(old_records))
    compared = 0
    for key in sorted(set(old_records) & set(new_records)):
        old = old_records[key]
        new = new_records[key]
        compared += 1
        old_pred = old.get("prediction") if isinstance(old.get("prediction"), Mapping) else {}
        new_pred = new.get("prediction") if isinstance(new.get("prediction"), Mapping) else {}
        for field in _PREDICTION_COMPARE_KEYS:
            left, right = old_pred.get(field), new_pred.get(field)
            if not _numeric_equal(left, right, epsilon):
                diffs.append({"source_id": key[0], "round_num": key[1], "field": f"prediction.{field}", "expected": left, "actual": right})
        old_actual = old.get("actual") if isinstance(old.get("actual"), Mapping) else {}
        new_actual = new.get("actual") if isinstance(new.get("actual"), Mapping) else {}
        for field in _ACTUAL_COMPARE_KEYS:
            left, right = old_actual.get(field), new_actual.get(field)
            if not _numeric_equal(left, right, epsilon):
                diffs.append({"source_id": key[0], "round_num": key[1], "field": f"actual.{field}", "expected": left, "actual": right})
    return {
        "ok": bool(compared) and not (diffs or missing or extra or baseline.get("errors") or current.get("errors")),
        "errors": len(baseline.get("errors") or ()) + len(current.get("errors") or ()),
        "compared": compared,
        "diffs": diffs,
        "missing": [{"source_id": k[0], "round_num": k[1]} for k in missing],
        "extra": [{"source_id": k[0], "round_num": k[1]} for k in extra],
    }


def format_comparison(result: Mapping[str, Any]) -> str:
    lines = [
        f"回归基线对比：{result.get('compared', 0)} 条已比对，差异 {len(result.get('diffs', ())) } 条，"
        f"缺失 {len(result.get('missing', ()))} 条，新增 {len(result.get('extra', ()))} 条",
    ]
    if not result.get("compared"):
        lines.append("没有可比对的完整回合。")
    if result.get("errors"):
        lines.append(f"录包解析或回合配对错误共 {result['errors']} 条。")
    diffs = list(result.get("diffs") or ())
    for item in diffs[:20]:
        lines.append(
            f"  [{item.get('source_id')} R{item.get('round_num')}] {item.get('field')}: "
            f"基线={item.get('expected')!r} 当前={item.get('actual')!r}"
        )
    if len(diffs) > 20:
        lines.append(f"  ……另有 {len(diffs) - 20} 条差异")
    if result.get("missing"):
        lines.append(f"  缺失：{result['missing'][:10]}")
    if result.get("extra"):
        lines.append(f"  新增：{result['extra'][:10]}")
    lines.append("结论：通过" if result.get("ok") else "结论：未通过（请确认是否为预期改动；模拟器/波次逻辑变化会导致基线变化）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="真实录包战斗推演回归基线与对拍")
    parser.add_argument("sources", nargs="*", help="pcap/pcapng/jsonl 文件，或包含录包的目录；留空时使用 debug/live_capture")
    parser.add_argument("--seeds", type=int, default=3, help="每个完整波次使用的随机种子数（默认 3）")
    parser.add_argument("--write-baseline", type=Path, help="把本次生成的基线写入 JSON 文件")
    parser.add_argument("--compare", type=Path, help="与已有基线 JSON 对比")
    parser.add_argument("--epsilon", type=float, default=1e-6, help="数值对比容差")
    parser.add_argument("--json", action="store_true", help="输出本次基线 JSON 到标准输出")
    args = parser.parse_args(argv)
    if args.compare and args.write_baseline and args.compare.resolve() == args.write_baseline.resolve():
        parser.error("不能把待对比基线同时用作输出文件")
    sources = list(args.sources) or [str(Path(__file__).resolve().parent.parent / "debug" / "live_capture")]
    baseline = build_baseline(sources, seeds=args.seeds)
    if args.json:
        print(json.dumps(baseline, ensure_ascii=False, indent=2))
    else:
        print(
            f"回放基线：源 {len(baseline.get('sources', ())) } 个，完整回合 {len(baseline.get('records', ())) } 条，"
            f"种子 {baseline.get('seeds')}，错误 {len(baseline.get('errors', ())) } 条"
        )
        for item in baseline.get("errors") or ():
            print(f"  提示：[{item.get('source')}] {item.get('error')}")
    if not baseline.get("records") or baseline.get("errors"):
        if not args.json:
            print("缺少可用回合或存在解析错误，未写入新基线。")
        return 1
    if args.write_baseline:
        args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.write_baseline.with_suffix(args.write_baseline.suffix + ".tmp")
        tmp.write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(args.write_baseline)
        print(f"已写入基线：{args.write_baseline}")
    if args.compare:
        old = json.loads(args.compare.read_text(encoding="utf-8"))
        comparison = compare_baselines(old, baseline, epsilon=args.epsilon)
        print(format_comparison(comparison))
        return 0 if comparison.get("ok") else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
