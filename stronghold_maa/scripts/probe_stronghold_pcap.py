#!/usr/bin/env python3
"""
===============================================================================
卫戍协议被动抓包协议探针与基线对拍工具（probe_stronghold_pcap.py）
===============================================================================
功能：
  1. 纯被动只读扫描单个 `.pcapng`/`.pcap` 文件或目录下全部抓包样本；
  2. 复用 `agent.stronghold_proto` 的 `PcapngTailReader`、`StrongholdFlowTracker`、
     `LocalProxyFlowRouter`、`StrongholdBinaryDecoder`、`load_catalog` 进行全链路解码；
  3. 输出每份与汇总统计：
     - 捕获到的 TCP 端口及是否超出默认房间/战斗端口范围（6000–6009, 6100–6109）；
     - 全部 `c2s`/`s2c` Opcode 频次与未登记 Opcode 清单；
     - 关键帧（802/300/302/306/354/310/311/327/328/303）总帧数、成功解码数、失败样本十六进制摘要；
     - 检出的 `activity_id` / `mode_id` / `map_id` / `boss_id`；
     - 全部表外未知 ID（`unknown_chess_ids`、`unknown_item_ids`、`unknown_bond_ids`、
       `unknown_band_ids`、`unknown_enemy_ids`）；
  4. 支持 `--baseline-report <json>` 与历史基线报告做回归/增量对拍、`--json-out <path>` 落盘，
     以及 `--export-round-buffs <path>` 按 `mode_id` 与 `round_num` 聚合输出 `s2c:302`
     敌人强化词条序列及合成四元组 `[atk_mult, hp_mult, aspd_add, mspd_mult]`。
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_MAA_ROOT = _SCRIPT_DIR.parent
_WORKSPACE_ROOT = _MAA_ROOT.parent
for _p in (str(_MAA_ROOT), str(_WORKSPACE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.packet_capture import StrongholdCatalogMapper  # noqa: E402
from agent.stronghold_proto import (  # noqa: E402
    DEFAULT_BATTLE_PORTS,
    DEFAULT_ROOM_PORTS,
    KNOWN_C2S_MSGS,
    KNOWN_S2C_MSGS,
    LocalProxyFlowRouter,
    PcapngTailReader,
    ProtoFrame,
    StrongholdBinaryDecoder,
    StrongholdChessCatalog,
    StrongholdFlowTracker,
    is_loopback_ip,
    is_plausible_arknights_header,
    load_catalog,
    parse_chess_ban_pool,
    parse_chess_header,
    parse_chess_players,
    parse_diy_map,
    parse_enemy_effect_tokens,
    parse_game_phase,
    parse_layout,
    parse_layout_receipt,
    parse_player_state,
    parse_room_ban_pool,
    parse_round_result,
    parse_spawn_plan,
)

DEFAULT_ALL_PORTS: frozenset[int] = DEFAULT_ROOM_PORTS | DEFAULT_BATTLE_PORTS
KEY_FRAME_SPECS: tuple[tuple[str, int], ...] = (
    ("s2c", 802),
    ("s2c", 300),
    ("s2c", 302),
    ("s2c", 306),
    ("s2c", 354),
    ("s2c", 310),
    ("s2c", 311),
    ("c2s", 311),
    ("c2s", 327),
    ("s2c", 328),
    ("c2s", 303),
)
KEY_MSG_ORDER: tuple[int, ...] = (802, 300, 302, 306, 354, 310, 311, 327, 328, 303)
_RE_ACTIVITY_PREFIX = re.compile(r"^(act\d+autochess)_", re.IGNORECASE)


def _sort_bond_ids(values: set[int | str]) -> list[int | str]:
    return sorted(
        values,
        key=lambda x: (0, int(x), "") if isinstance(x, int) and not isinstance(x, bool) else (1, 0, str(x)),
    )


def _empty_unknown_buckets() -> dict[str, set[Any]]:
    return {
        "unknown_chess_ids": set(),
        "unknown_item_ids": set(),
        "unknown_bond_ids": set(),
        "unknown_band_ids": set(),
        "unknown_enemy_ids": set(),
        "unknown_enemy_effect_ids": set(),
    }


def _finalize_unknown_buckets(buckets: dict[str, set[Any]]) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {
        "unknown_chess_ids": sorted(int(x) for x in buckets["unknown_chess_ids"]),
        "unknown_item_ids": sorted(int(x) for x in buckets["unknown_item_ids"]),
        "unknown_bond_ids": _sort_bond_ids(buckets["unknown_bond_ids"]),
        "unknown_band_ids": sorted(str(x) for x in buckets["unknown_band_ids"]),
        "unknown_enemy_ids": sorted(str(x) for x in buckets["unknown_enemy_ids"]),
    }
    if buckets.get("unknown_enemy_effect_ids"):
        out["unknown_enemy_effect_ids"] = sorted(str(x) for x in buckets["unknown_enemy_effect_ids"])
    return out


def _merge_unknown_dict(buckets: dict[str, set[Any]], src: dict[str, list[Any]] | None) -> None:
    if not isinstance(src, dict):
        return
    for key in buckets:
        vals = src.get(key)
        if isinstance(vals, (list, tuple, set)):
            buckets[key].update(vals)


def _is_valid_silent_key_frame(frame: ProtoFrame, catalog: StrongholdChessCatalog) -> bool:
    """
    判断某些合法但按业务语义不产生标准事件的关键帧（例如房间未进 Ban 阶段、观战队友快照、
    R1 初始 0 血占位状态），避免被误判为“解码失败”。
    """
    data = frame.data
    msg = frame.msg
    if frame.dir == "s2c":
        if msg == 802:
            parsed = parse_room_ban_pool(data)
            return parsed is not None
        if msg == 300:
            return bool(
                parse_chess_header(data) is not None
                or parse_chess_ban_pool(data) is not None
                or parse_diy_map(data)
                or parse_chess_players(data)
            )
        if msg == 302:
            return parse_game_phase(data) is not None
        if msg == 306:
            return len(data) >= 14 and 1 <= data[0] <= 4 and 1 <= data[3] <= 30
        if msg == 354:
            return len(data) >= 20
        if msg == 310:
            return bool(parse_player_state(data))
        if msg == 311:
            return parse_round_result(data) is not None
        if msg == 328:
            return parse_layout_receipt(data, catalog.bond_identifiers) is not None
    else:
        if msg == 303:
            return parse_spawn_plan(data) is not None
        if msg == 327:
            return parse_layout(data) is not None
        if msg == 311:
            return parse_round_result(data) is not None
    return False


def _extract_server_port_from_flow(flow: str) -> int | None:
    if "->" not in flow:
        return None
    right = flow.split("->", 1)[1].strip()
    if ":" not in right:
        return None
    port_str = right.rsplit(":", 1)[1]
    if port_str.isdigit():
        p = int(port_str)
        if 1 <= p <= 65535:
            return p
    return None


def collect_pcap_files(target: Path) -> list[Path]:
    """收集单文件或目录下递归匹配的全部 `.pcapng` / `.pcap` 文件。"""
    p = Path(target)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"抓包路径不存在: {p}")
    files = sorted(
        {
            fp
            for ext in ("*.pcapng", "*.pcap")
            for fp in p.rglob(ext)
            if fp.is_file()
        },
        key=lambda x: str(x).lower(),
    )
    return files


def probe_single_pcap(
    pcap_path: Path,
    *,
    catalog: StrongholdChessCatalog,
    mapper: StrongholdCatalogMapper | None = None,
    max_fail_samples: int = 5,
) -> dict[str, Any]:
    """对单份 `.pcapng`/`.pcap` 文件执行完整只读探针解码并输出结构化诊断报告。"""
    reader = PcapngTailReader(pcap_path)
    segments = reader.poll_tcp_segments()

    tracker = StrongholdFlowTracker()
    proxy_router = LocalProxyFlowRouter()
    extra_router = LocalProxyFlowRouter()
    decoder = StrongholdBinaryDecoder(catalog=catalog, mapper=mapper)

    c2s_counts: Counter[int] = Counter()
    s2c_counts: Counter[int] = Counter()
    events_by_kind: Counter[str] = Counter()
    key_stats: dict[int, dict[str, Any]] = {
        m: {"total": 0, "decoded_ok": 0, "decode_failed": 0, "fail_samples": []}
        for m in KEY_MSG_ORDER
    }

    captured_game_ports: set[int] = set()
    all_low_ports: set[int] = set()
    suspect_non_default_ports: set[int] = set()
    activity_ids: set[str] = set()
    mode_ids: set[str] = set()
    map_ids: set[str] = set()
    raw_map_ids: set[str] = set()
    boss_ids: set[str] = set()
    unknown_buckets = _empty_unknown_buckets()
    round_enemy_buffs: dict[str, dict[int, dict[str, Any]]] = {}

    total_frames = 0
    total_events = 0

    for seg in segments:
        if seg.sport <= 10000:
            all_low_ports.add(int(seg.sport))
        if seg.dport <= 10000:
            all_low_ports.add(int(seg.dport))

        frames: list[ProtoFrame]
        if tracker.matches(seg):
            if seg.dport in DEFAULT_ALL_PORTS:
                captured_game_ports.add(int(seg.dport))
            if seg.sport in DEFAULT_ALL_PORTS:
                captured_game_ports.add(int(seg.sport))
            frames = tracker.push(seg)
        elif is_loopback_ip(seg.src) and is_loopback_ip(seg.dst):
            frames = proxy_router.push(seg)
            if proxy_router.last_classified:
                hint = proxy_router.last_classified.get("target_port_hint")
                if isinstance(hint, int) and 1 <= hint <= 65535:
                    captured_game_ports.add(hint)
        else:
            # 对默认端口范围之外的直连 TCP 流量做轻量只读帧头探测，及时发现新版本端口迁移
            if len(seg.payload) >= 8:
                flen, msg = struct.unpack_from("!II", seg.payload, 0)
                if is_plausible_arknights_header(msg, flen) and (msg in KNOWN_C2S_MSGS or msg in KNOWN_S2C_MSGS):
                    cand_port = min(int(seg.sport), int(seg.dport))
                    if cand_port not in DEFAULT_ALL_PORTS:
                        suspect_non_default_ports.add(cand_port)
            frames = extra_router.push(seg)
            if frames:
                for fr in frames:
                    sp = _extract_server_port_from_flow(fr.flow)
                    if sp is not None:
                        captured_game_ports.add(sp)

        for frame in frames:
            total_frames += 1
            if frame.dir == "c2s":
                c2s_counts[frame.msg] += 1
            else:
                s2c_counts[frame.msg] += 1

            # 在 s2c:300 重置对局状态前先收集上一局已累计的未知 ID 与元数据
            if frame.dir == "s2c" and frame.msg == 300:
                _merge_unknown_dict(unknown_buckets, decoder.get_unknown_ids_summary())
                hdr = parse_chess_header(frame.data)
                if hdr is not None:
                    if hdr.mode_id:
                        mode_ids.add(hdr.mode_id)
                    if hdr.map_id:
                        raw_map_ids.add(hdr.map_id)
                        m_act = _RE_ACTIVITY_PREFIX.match(hdr.map_id)
                        if m_act:
                            activity_ids.add(m_act.group(1))
                    if hdr.boss_id:
                        boss_ids.add(hdr.boss_id)
                    if hdr.hidden_boss_id:
                        boss_ids.add(hdr.hidden_boss_id)

            if frame.dir == "s2c" and frame.msg == 802:
                r802 = parse_room_ban_pool(frame.data)
                if r802 is not None and r802.mode_id:
                    mode_ids.add(r802.mode_id)
                if r802 is not None and r802.battle_addr and ":" in r802.battle_addr:
                    p_str = r802.battle_addr.rsplit(":", 1)[1]
                    if p_str.isdigit():
                        captured_game_ports.add(int(p_str))

            emitted = decoder.feed_frame(frame)
            total_events += len(emitted)
            for kind, payload, _ts in emitted:
                events_by_kind[kind] += 1
                if payload.get("mode_id"):
                    mode_ids.add(str(payload["mode_id"]))
                if payload.get("map_id"):
                    map_ids.add(str(payload["map_id"]))
                if payload.get("boss_id"):
                    boss_ids.add(str(payload["boss_id"]))
                if payload.get("hidden_boss_id"):
                    boss_ids.add(str(payload["hidden_boss_id"]))
                if isinstance(payload.get("unknown_ids"), dict):
                    _merge_unknown_dict(unknown_buckets, payload["unknown_ids"])

            if frame.dir == "s2c" and frame.msg == 302:
                eff_ids = parse_enemy_effect_tokens(frame.data)
                if eff_ids:
                    rnd_num = decoder.round_num
                    if rnd_num is None:
                        sig = parse_game_phase(frame.data)
                        if sig is not None:
                            rnd_num = sig.round
                    if isinstance(rnd_num, int) and 1 <= rnd_num <= 30:
                        mode_key = decoder.mode_id or "unknown"
                        summary = catalog.summarize_enemy_effects(eff_ids)
                        mode_bucket = round_enemy_buffs.setdefault(mode_key, {})
                        prev = mode_bucket.get(rnd_num)
                        if prev is None or int(summary["total_instances"]) >= int(prev.get("total_instances", 0)):
                            mode_bucket[rnd_num] = {
                                "round": int(rnd_num),
                                "effect_ids": list(summary["effect_ids"]),
                                "unique_effect_ids": list(summary["unique_effect_ids"]),
                                "effect_counts": dict(summary["effect_counts"]),
                                "total_instances": int(summary["total_instances"]),
                                "buff": list(summary["buff"]),
                                "atk_mult": float(summary["atk_mult"]),
                                "hp_mult": float(summary["hp_mult"]),
                                "aspd_add": float(summary["aspd_add"]),
                                "mspd_mult": float(summary["mspd_mult"]),
                                "enemy_exclude": dict(summary["enemy_exclude"]),
                                "unknown_effect_ids": list(summary["unknown_effect_ids"]),
                            }

            if (frame.dir, frame.msg) in KEY_FRAME_SPECS:
                ks = key_stats[frame.msg]
                ks["total"] += 1
                if emitted or _is_valid_silent_key_frame(frame, catalog):
                    ks["decoded_ok"] += 1
                else:
                    ks["decode_failed"] += 1
                    if len(ks["fail_samples"]) < max_fail_samples:
                        ks["fail_samples"].append(
                            {
                                "dir": frame.dir,
                                "msg": frame.msg,
                                "len": len(frame.data),
                                "head_hex": frame.data[:48].hex(),
                            }
                        )

    _merge_unknown_dict(unknown_buckets, decoder.get_unknown_ids_summary())

    all_detected_ports = sorted(captured_game_ports | suspect_non_default_ports)
    ports_outside_default = sorted(p for p in all_detected_ports if p not in DEFAULT_ALL_PORTS)

    unreg_c2s = {str(m): c for m, c in sorted(c2s_counts.items()) if m not in KNOWN_C2S_MSGS}
    unreg_s2c = {str(m): c for m, c in sorted(s2c_counts.items()) if m not in KNOWN_S2C_MSGS}

    return {
        "file": str(pcap_path),
        "size_bytes": int(pcap_path.stat().st_size) if pcap_path.is_file() else 0,
        "segments": len(segments),
        "frames": total_frames,
        "events": total_events,
        "events_by_kind": dict(sorted(events_by_kind.items())),
        "captured_tcp_ports": all_detected_ports,
        "ports_outside_default": ports_outside_default,
        "has_ports_outside_default": bool(ports_outside_default),
        "all_seen_low_ports": sorted(all_low_ports),
        "c2s_opcodes": {str(m): c for m, c in sorted(c2s_counts.items())},
        "s2c_opcodes": {str(m): c for m, c in sorted(s2c_counts.items())},
        "unregistered_c2s_opcodes": unreg_c2s,
        "unregistered_s2c_opcodes": unreg_s2c,
        "key_frames": {str(m): key_stats[m] for m in KEY_MSG_ORDER},
        "activity_ids": sorted(activity_ids),
        "mode_ids": sorted(mode_ids),
        "map_ids": sorted(map_ids),
        "raw_map_ids": sorted(raw_map_ids),
        "boss_ids": sorted(boss_ids),
        "unknown_ids": _finalize_unknown_buckets(unknown_buckets),
        "round_enemy_buffs": {
            mk: {str(r): rmap[r] for r in sorted(rmap)}
            for mk, rmap in sorted(round_enemy_buffs.items())
        },
    }


def _compute_baseline_diff(report: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """将本次探针汇总报告与历史基线报告逐项对拍，标出新增 Opcode、端口、未知 ID 及事件回归。"""
    cur_sum = report.get("summary") or {}
    base_sum = baseline.get("summary") if isinstance(baseline.get("summary"), dict) else baseline

    cur_ev = int(cur_sum.get("total_events", 0))
    base_ev = int(base_sum.get("total_events", 0))
    cur_fr = int(cur_sum.get("total_frames", 0))
    base_fr = int(base_sum.get("total_frames", 0))

    cur_c2s = set((cur_sum.get("c2s_opcodes") or {}).keys())
    base_c2s = set((base_sum.get("c2s_opcodes") or {}).keys())
    cur_s2c = set((cur_sum.get("s2c_opcodes") or {}).keys())
    base_s2c = set((base_sum.get("s2c_opcodes") or {}).keys())

    cur_ports = set(cur_sum.get("ports_outside_default") or ())
    base_ports = set(base_sum.get("ports_outside_default") or ())

    cur_unk = cur_sum.get("unknown_ids") or {}
    base_unk = base_sum.get("unknown_ids") or {}
    new_unk: dict[str, list[Any]] = {}
    for k in (
        "unknown_chess_ids",
        "unknown_item_ids",
        "unknown_bond_ids",
        "unknown_band_ids",
        "unknown_enemy_ids",
    ):
        diff_vals = [x for x in (cur_unk.get(k) or ()) if x not in set(base_unk.get(k) or ())]
        if diff_vals:
            new_unk[k] = diff_vals

    # 逐文件事件数对拍（识别同一文件事件数回退）
    base_files_raw = baseline.get("files") or {}
    base_files_norm: dict[str, dict[str, Any]] = {}
    if isinstance(base_files_raw, dict):
        for fk, fv in base_files_raw.items():
            if isinstance(fv, dict):
                base_files_norm[str(fk).replace("\\", "/")] = fv
    elif isinstance(base_files_raw, list):
        for fv in base_files_raw:
            if isinstance(fv, dict):
                rel_k = str(fv.get("rel_path") or fv.get("file") or "").replace("\\", "/")
                if rel_k:
                    base_files_norm[rel_k] = fv

    regressions: list[dict[str, Any]] = []
    file_deltas: list[dict[str, Any]] = []
    for fitem in report.get("files") or ():
        rel_k = str(fitem.get("rel_path") or fitem.get("file") or "").replace("\\", "/")
        b_item = base_files_norm.get(rel_k)
        if b_item is None:
            continue
        b_ev = int(b_item.get("events", 0))
        c_ev = int(fitem.get("events", 0))
        if c_ev != b_ev:
            entry = {"file": rel_k, "baseline_events": b_ev, "current_events": c_ev, "delta": c_ev - b_ev}
            file_deltas.append(entry)
            if c_ev < b_ev:
                regressions.append(entry)

    return {
        "frames_delta": cur_fr - base_fr,
        "events_delta": cur_ev - base_ev,
        "new_c2s_opcodes": sorted(cur_c2s - base_c2s, key=lambda s: int(s) if s.isdigit() else 999999),
        "new_s2c_opcodes": sorted(cur_s2c - base_s2c, key=lambda s: int(s) if s.isdigit() else 999999),
        "new_ports_outside_default": sorted(cur_ports - base_ports),
        "new_activity_ids": sorted(set(cur_sum.get("activity_ids") or ()) - set(base_sum.get("activity_ids") or ())),
        "new_mode_ids": sorted(set(cur_sum.get("mode_ids") or ()) - set(base_sum.get("mode_ids") or ())),
        "new_map_ids": sorted(set(cur_sum.get("map_ids") or ()) - set(base_sum.get("map_ids") or ())),
        "new_boss_ids": sorted(set(cur_sum.get("boss_ids") or ()) - set(base_sum.get("boss_ids") or ())),
        "new_unknown_ids": new_unk,
        "per_file_event_deltas": file_deltas,
        "per_file_event_regressions": regressions,
        "has_regression": bool(regressions) or (cur_ev < base_ev),
    }


def probe_pcaps(
    target: Path | str,
    *,
    proto_dir: Path | str | None = None,
    baseline_report_path: Path | str | None = None,
    max_fail_samples: int = 5,
) -> dict[str, Any]:
    """扫描单文件或目录下全部 `.pcapng`/`.pcap` 并返回完整探针与汇总报告。"""
    target_path = Path(target)
    files = collect_pcap_files(target_path)
    catalog = load_catalog(proto_dir)
    mapper = StrongholdCatalogMapper()

    base_root = target_path if target_path.is_dir() else target_path.parent
    file_reports: list[dict[str, Any]] = []

    total_segments = 0
    total_frames = 0
    total_events = 0
    events_by_kind: Counter[str] = Counter()
    c2s_opcodes: Counter[int] = Counter()
    s2c_opcodes: Counter[int] = Counter()
    captured_ports: set[int] = set()
    ports_outside_default: set[int] = set()
    all_low_ports: set[int] = set()
    activity_ids: set[str] = set()
    mode_ids: set[str] = set()
    map_ids: set[str] = set()
    raw_map_ids: set[str] = set()
    boss_ids: set[str] = set()
    unknown_buckets = _empty_unknown_buckets()
    key_frames_sum: dict[int, dict[str, Any]] = {
        m: {"total": 0, "decoded_ok": 0, "decode_failed": 0, "fail_samples": []}
        for m in KEY_MSG_ORDER
    }

    for fp in files:
        rep = probe_single_pcap(fp, catalog=catalog, mapper=mapper, max_fail_samples=max_fail_samples)
        try:
            rel = str(fp.relative_to(base_root)).replace("\\", "/")
        except ValueError:
            rel = fp.name
        rep["rel_path"] = rel
        file_reports.append(rep)

        total_segments += rep["segments"]
        total_frames += rep["frames"]
        total_events += rep["events"]
        events_by_kind.update(rep["events_by_kind"])
        for m_s, cnt in rep["c2s_opcodes"].items():
            c2s_opcodes[int(m_s)] += cnt
        for m_s, cnt in rep["s2c_opcodes"].items():
            s2c_opcodes[int(m_s)] += cnt
        captured_ports.update(rep["captured_tcp_ports"])
        ports_outside_default.update(rep["ports_outside_default"])
        all_low_ports.update(rep["all_seen_low_ports"])
        activity_ids.update(rep["activity_ids"])
        mode_ids.update(rep["mode_ids"])
        map_ids.update(rep["map_ids"])
        raw_map_ids.update(rep["raw_map_ids"])
        boss_ids.update(rep["boss_ids"])
        _merge_unknown_dict(unknown_buckets, rep["unknown_ids"])

        for m in KEY_MSG_ORDER:
            fk = rep["key_frames"][str(m)]
            ks = key_frames_sum[m]
            ks["total"] += fk["total"]
            ks["decoded_ok"] += fk["decoded_ok"]
            ks["decode_failed"] += fk["decode_failed"]
            for sample in fk["fail_samples"]:
                if len(ks["fail_samples"]) < max_fail_samples:
                    ks["fail_samples"].append({**sample, "file": rel})

    unreg_c2s = {str(m): c for m, c in sorted(c2s_opcodes.items()) if m not in KNOWN_C2S_MSGS}
    unreg_s2c = {str(m): c for m, c in sorted(s2c_opcodes.items()) if m not in KNOWN_S2C_MSGS}

    report: dict[str, Any] = {
        "schema_version": 1,
        "target": str(target_path),
        "proto_dir": str(catalog.data_dir),
        "catalog_version": catalog.version,
        "default_ports_spec": "6000-6009,6100-6109",
        "summary": {
            "file_count": len(file_reports),
            "total_segments": total_segments,
            "total_frames": total_frames,
            "total_events": total_events,
            "events_by_kind": dict(sorted(events_by_kind.items())),
            "captured_tcp_ports": sorted(captured_ports),
            "ports_outside_default": sorted(ports_outside_default),
            "has_ports_outside_default": bool(ports_outside_default),
            "all_seen_low_ports": sorted(all_low_ports),
            "c2s_opcodes": {str(m): c for m, c in sorted(c2s_opcodes.items())},
            "s2c_opcodes": {str(m): c for m, c in sorted(s2c_opcodes.items())},
            "unregistered_c2s_opcodes": unreg_c2s,
            "unregistered_s2c_opcodes": unreg_s2c,
            "key_frames": {str(m): key_frames_sum[m] for m in KEY_MSG_ORDER},
            "activity_ids": sorted(activity_ids),
            "mode_ids": sorted(mode_ids),
            "map_ids": sorted(map_ids),
            "raw_map_ids": sorted(raw_map_ids),
            "boss_ids": sorted(boss_ids),
            "unknown_ids": _finalize_unknown_buckets(unknown_buckets),
        },
        "files": file_reports,
    }

    if baseline_report_path is not None:
        bp = Path(baseline_report_path)
        baseline_doc = json.loads(bp.read_text(encoding="utf-8"))
        report["baseline_report"] = str(bp)
        report["baseline_diff"] = _compute_baseline_diff(report, baseline_doc)

    return report


def build_round_buffs_export(report: dict[str, Any]) -> dict[str, Any]:
    """
    从探针报告聚合各 `mode_id` 与各 `round_num` 的全局敌人强化词条及合成四元组
    `[atk_mult, hp_mult, aspd_add, mspd_mult]`，供模拟器同步工具 `--apply-pcap-buffs` 消费。
    """
    per_mode_rounds: dict[str, dict[int, dict[str, Any]]] = {}
    conflicts: list[dict[str, Any]] = []

    for fitem in report.get("files") or ():
        rel_path = str(fitem.get("rel_path") or fitem.get("file") or "")
        reb = fitem.get("round_enemy_buffs") or {}
        if not isinstance(reb, dict):
            continue
        for mode_id, rmap in reb.items():
            if not isinstance(rmap, dict):
                continue
            target_mode = per_mode_rounds.setdefault(str(mode_id), {})
            for r_str, entry in rmap.items():
                if not isinstance(entry, dict) or not str(r_str).isdigit():
                    continue
                r_int = int(r_str)
                cand = {**entry, "source_file": rel_path}
                prev = target_mode.get(r_int)
                if prev is None:
                    target_mode[r_int] = cand
                    continue
                if prev.get("buff") != cand.get("buff"):
                    conflicts.append(
                        {
                            "mode_id": str(mode_id),
                            "round": r_int,
                            "prev_buff": prev.get("buff"),
                            "prev_file": prev.get("source_file"),
                            "new_buff": cand.get("buff"),
                            "new_file": rel_path,
                        }
                    )
                if int(cand.get("total_instances", 0)) >= int(prev.get("total_instances", 0)):
                    target_mode[r_int] = cand

    modes_out: dict[str, Any] = {}
    buffs_out: dict[str, dict[str, list[float]]] = {}
    buffs_list_out: dict[str, list[list[float]]] = {}
    round_effects_out: dict[str, dict[str, list[str]]] = {}

    for mode_id in sorted(per_mode_rounds):
        rmap = per_mode_rounds[mode_id]
        sorted_rounds = sorted(rmap)
        unique_mode_effects: list[str] = []
        seen_eff: set[str] = set()
        rounds_doc: dict[str, Any] = {}
        mode_buff_map: dict[str, list[float]] = {}
        mode_eff_map: dict[str, list[str]] = {}
        for r in sorted_rounds:
            rec = rmap[r]
            rounds_doc[str(r)] = rec
            mode_buff_map[str(r)] = list(rec.get("buff") or [1.0, 1.0, 0.0, 1.0])
            mode_eff_map[str(r)] = list(rec.get("effect_ids") or [])
            for eid in rec.get("unique_effect_ids") or ():
                if eid not in seen_eff:
                    seen_eff.add(eid)
                    unique_mode_effects.append(eid)

        max_r = max(sorted_rounds) if sorted_rounds else 0
        is_contiguous = bool(sorted_rounds) and sorted_rounds == list(range(1, max_r + 1))
        dense_buffs: list[list[float]] | None = (
            [mode_buff_map[str(r)] for r in range(1, max_r + 1)] if is_contiguous else None
        )

        modes_out[mode_id] = {
            "round_count": len(sorted_rounds),
            "rounds_present": sorted_rounds,
            "is_contiguous_from_1": is_contiguous,
            "unique_effect_ids": unique_mode_effects,
            "buffs_by_round": dense_buffs,
            "rounds": rounds_doc,
        }
        buffs_out[mode_id] = mode_buff_map
        round_effects_out[mode_id] = mode_eff_map
        if dense_buffs is not None:
            buffs_list_out[mode_id] = dense_buffs

    return {
        "schema_version": 1,
        "target": report.get("target", ""),
        "proto_dir": report.get("proto_dir", ""),
        "catalog_version": report.get("catalog_version", ""),
        "modes": modes_out,
        "buffs": buffs_out,
        "buffs_list": buffs_list_out,
        "round_enemy_effects": round_effects_out,
        "conflicts": conflicts,
    }


def format_report_text(report: dict[str, Any]) -> str:
    """将探针报告格式化为便于人工审阅的简体中文摘要文本。"""
    s = report["summary"]
    lines: list[str] = [
        f"=== 卫戍协议抓包探针报告（字典版本: {report.get('catalog_version', '')}）===",
        f"扫描目标: {report['target']}（共 {s['file_count']} 份文件）",
        f"总计: TCP 分段 {s['total_segments']} | 二进制帧 {s['total_frames']} | 标准事件 {s['total_events']}",
        f"事件分布: {json.dumps(s['events_by_kind'], ensure_ascii=False)}",
        f"捕获游戏端口: {s['captured_tcp_ports']}（越界端口: {s['ports_outside_default'] or '无'}）",
        f"活动 ID: {s['activity_ids']} | 模式: {s['mode_ids']} | 地图: {s['map_ids']} | Boss: {s['boss_ids']}",
        f"未登记 Opcode: c2s={s['unregistered_c2s_opcodes'] or '无'} | s2c={s['unregistered_s2c_opcodes'] or '无'}",
        "关键帧解码统计（msg: 成功/总数, 失败）:",
    ]
    for m in KEY_MSG_ORDER:
        ks = s["key_frames"][str(m)]
        if ks["total"] > 0 or ks["decode_failed"] > 0:
            lines.append(f"  - msg={m}: {ks['decoded_ok']}/{ks['total']} 成功, 失败 {ks['decode_failed']}")
            for samp in ks["fail_samples"]:
                lines.append(
                    f"      失败样本: dir={samp['dir']} len={samp['len']} file={samp.get('file', '')} hex={samp['head_hex']}"
                )
    unk = s["unknown_ids"]
    non_empty_unk = {k: v for k, v in unk.items() if v}
    lines.append(f"表外未知 ID: {json.dumps(non_empty_unk, ensure_ascii=False) if non_empty_unk else '无（全部已登记）'}")
    if "baseline_diff" in report:
        bd = report["baseline_diff"]
        lines.append(
            f"基线对拍: frames_delta={bd['frames_delta']:+d} | events_delta={bd['events_delta']:+d} | "
            f"回归文件={len(bd['per_file_event_regressions'])} | 新增未知ID={bd['new_unknown_ids'] or '无'}"
        )
    return "\n".join(lines)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="卫戍协议纯被动抓包协议探针与基线对拍工具")
    parser.add_argument("--pcap", required=True, type=Path, help="单个 .pcapng/.pcap 文件或递归扫描目录")
    parser.add_argument("--proto-dir", type=Path, default=None, help="协议静态字典目录（默认 stronghold_maa/data/stronghold_proto）")
    parser.add_argument("--baseline-report", type=Path, default=None, help="历史基线 JSON 报告路径，用于逐项对拍")
    parser.add_argument("--json-out", type=Path, default=None, help="将完整 JSON 探针报告原子写入指定文件")
    parser.add_argument(
        "--export-round-buffs",
        type=Path,
        default=None,
        help="按 mode_id 与 round_num 聚合导出 s2c:302 敌人强化词条序列与合成倍率 JSON",
    )
    parser.add_argument("--max-fail-samples", type=int, default=5, help="每类关键帧最多保留的失败十六进制样本条数")
    args = parser.parse_args(argv)

    report = probe_pcaps(
        args.pcap,
        proto_dir=args.proto_dir,
        baseline_report_path=args.baseline_report,
        max_fail_samples=max(1, int(args.max_fail_samples)),
    )
    if args.json_out is not None:
        _atomic_write_json(args.json_out, report)
    if args.export_round_buffs is not None:
        buffs_doc = build_round_buffs_export(report)
        _atomic_write_json(args.export_round_buffs, buffs_doc)
    print(format_report_text(report))
    if args.export_round_buffs is not None:
        mode_summary = {
            mid: f"{minfo['round_count']}回合/{len(minfo['unique_effect_ids'])}词条"
            for mid, minfo in buffs_doc["modes"].items()
        }
        print(f"已导出回合敌人强化汇总至 {args.export_round_buffs}: {json.dumps(mode_summary, ensure_ascii=False)}")
    if "baseline_diff" in report and report["baseline_diff"].get("has_regression"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
