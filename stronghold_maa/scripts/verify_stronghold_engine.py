"""在相同输入上比较历史发行包和新编译的统一 CPU 引擎。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

MAA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAA))
from agent.engine_profiles import DAMAZTIC_SHA256, switches
from agent.brain_protocol import GameSnapshot, ProtocolError, SbpStdioClient, native_primitive
from agent.model_catalog import RUNNERS
from agent.model_registry import NATIVE_PROFILES


def digest(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def samples(key: str, standard: Path):
    victoria = key in {"victoria_v1", "alphaark_damaztic"}
    people = ("哈洛德", "凯瑟琳") if victoria else ("拉普兰德", "奥斯塔")
    band = {"siracusa_v23": "band_gain", "alphaark_carry_v4_amiya": "band_amiya"}.get(
        key, "band_damaztic" if victoria else "band_bonus")
    items = json.loads((standard / "data/items.json").read_bytes())
    cards = []
    for i in ("1_01", "1_03", "5_06"):
        item = items["chess_item_" + i + "_e_a"]
        cards.append({f: item[f] for f in ("id", "name", "tier", "desc", "isGolden")} | {"kind": "item"})
    q = dict(api=1, op="rank", round=6, level=3, money=10, hp=25, cap=6, upgrade=4,
             free=0, frozen=False, map="m02", boss="boss_1", band=band, bans=[],
             layers={"siracusaShip": 6, "victoriaShip": 7, "visiShip": 4},
             board=[dict(uid=101+j, name=n, cell=[2+j, 1+j], dir="right", items=[]) for j, n in enumerate(people)],
             bench=[], bag=[], shop=[dict(idx=i, kind="chess", name=n) for i, n in enumerate(("角峰", "灰喉", "寒檀"))],
             strategy_skill_ready=False, seed=42, include_current=True, match_identical=True)
    rich = dict(q, round=10, level=5, cap=8, money=13,
                bench=[dict(uid=201, name="渡桥", slot=0, items=[]), dict(uid=202, name="空弦", slot=2, items=[])],
                bag=[dict(uid=301, name="维式重锤", slot=0), dict(uid=302, name="博士投影", slot=1)])
    yield "status", {"op": "status", "api": 1}
    yield "catalog", {"op": "catalog", "api": 1}
    yield "economy", q
    yield "equipment", rich
    yield "skill", dict(rich, strategy_skill_ready=True, band="band_gain")
    yield "strategy-amiya", dict(q, band="band_amiya")
    yield "strategy-damaztic", dict(q, band="band_damaztic")
    yield "promo", dict(q, promo=True, width=3)
    yield "reward", dict(q, op="card", cards=cards)
    for n in (0, 299, 300, 301, 650, 999, 1099):
        yield f"layers-{n}", dict(rich, layers={k: n for k in ("visiShip", "preciShip", "swiftShip", "siracusaShip", "victoriaShip")})
    yield "link", dict(rich, board=[u | dict(name=v, elite=True) for u, v in zip(q["board"], ("渡桥", "空弦"))], bench=[])
    yield "no-link", dict(rich, no_link=True)
    yield "layout", dict(q, op="layout")
    yield "layout-full", dict(rich, op="layout", seed=2345)
    yield "diy", dict(q, op="diy")


def peak_mib(process: subprocess.Popen) -> float | None:
    """在 Windows 上读子进程整个生命周期的峰值工作集，失败不报成零。"""
    if os.name != "nt":
        return None
    import ctypes as ct
    from ctypes import wintypes as wt

    class Counters(ct.Structure):
        _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD),
                    ("peak", ct.c_size_t), ("rest", ct.c_size_t * 7)]

    data = Counters()
    data.cb = ct.sizeof(data)
    if ct.WinDLL("psapi").GetProcessMemoryInfo(
            wt.HANDLE(int(process._handle)), ct.byref(data), data.cb):
        return round(data.peak / 2 ** 20, 2)
    return None


def run(binary: Path, root: Path, requests: list, *args: str):
    env = {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "WINDIR", "TMP", "TEMP"}}
    if not args and root.name == "alphaark_bloodwolf":
        # 对照组使用旧工作台实际传入的参数，直接裸跑程序的默认值可能不同。
        env.update(SH_LAYERS_CAP999="1", ECON_NO_LINK="1")
    data = "".join(json.dumps(q, ensure_ascii=False, allow_nan=False) + "\n" for q in requests).encode("utf-8")
    start = time.monotonic()
    with subprocess.Popen([str(binary), *args], cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env=env,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        try:
            stdout, stderr = process.communicate(data, timeout=90)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise
        elapsed = round((time.monotonic() - start) * 1000, 2)
        memory = peak_mib(process)
        if process.returncode:
            raise ValueError((process.returncode, stderr.decode("utf-8", "replace")[:300]))
    out = [json.loads(line) for line in stdout.splitlines()]
    if len(out) != len(requests):
        raise ValueError("回复数量错误")
    return out, elapsed, memory


def difference(a, b, path=""):
    if type(a) is type(b) and isinstance(a, dict):
        if a.keys() != b.keys():
            return [path, sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())]
        for k in a:
            error = difference(a[k], b[k], path + "." + str(k))
            if error:
                return error
    elif type(a) is type(b) and isinstance(a, list):
        if len(a) != len(b):
            return [path + ".length", len(a), len(b)]
        for i, (x, y) in enumerate(zip(a, b)):
            error = difference(x, y, f"{path}[{i}]")
            if error:
                return error
    elif type(a) in (int, float) and type(b) in (int, float):
        if not math.isclose(a, b, abs_tol=1e-5, rel_tol=0):
            return [path, a, b]
    elif a != b or type(a) is not type(b):
        return [path, a, b]
    return None


def check_protocol(engine, key, folder, data, cases, baseline, *, legacy):
    """从同一局面生成标准协议请求。对比完整候选、原槽位、评分与摆位。"""
    argv = [engine, "--model", key] + (["--legacy"] if legacy else [])
    count = actions = 0
    with SbpStdioClient(argv, folder, startup_ms=15_000) as client:
        client.start("offline", mode="solo")
        for seq, ((name, request), ref) in enumerate(zip(cases.items(), baseline, strict=True), 1):
            if request["op"] not in ("rank", "card", "layout"):
                continue
            snap = GameSnapshot.from_native(request, seq, data_dir=data, timeout_ms=12_000)
            decision = client.decide(snap)
            got = [row.to_dict() for row in decision.candidates]
            if request["op"] == "layout":
                positions = [dict(uid=p["uid"], col=p["cell"][0], row=p["cell"][1], dir=p["dir"])
                             for p in ref["result"]["plan"]]
                want = [dict(kind="set_formation", placements=positions)]
            else:
                want = []
                for row in ref["result"]["ranked"]:
                    primitive = native_primitive(row)
                    if primitive is None:
                        raise ValueError(f"{name} 缺少协议动作映射 {row.get('kind')}")
                    want.append(dict(primitive.to_dict(), score=row["logit"]))
            if got != want:
                raise ValueError(f"{name} 的标准协议与本机输出不一致")
            count += 1
            actions += len(got)
            if got:
                client.feedback(decision, 0, True, "simulated")
    return dict(cases=count, actions=actions)


def check(key, folder, models, engine, dump=None, *, protocol=False):
    old = folder / "alphaark_cpu.exe"
    expected = DAMAZTIC_SHA256 if key == "alphaark_damaztic" else RUNNERS[NATIVE_PROFILES[key].package_id]
    if old.is_symlink() or digest(old) != expected:
        raise ValueError("旧版程序校验失败")
    cases = dict(samples(key, models / "alphaark"))
    baseline, old_ms, old_mib = run(old, folder, list(cases.values()))
    fresh, new_ms, new_mib = run(engine, folder, list(cases.values()), "--model", key, "--legacy")
    current, current_ms, current_mib = run(engine, folder, list(cases.values()), "--model", key)
    config = switches(key)
    if dump:
        dump.mkdir(parents=True, exist_ok=True)
        (dump / (key + ".json")).write_text(json.dumps(
            dict(requests=cases, old=baseline, new=fresh, latest=current), ensure_ascii=False, indent=1), encoding="utf8")
    errors = {}
    exact = 0
    changes = []
    for name, prev, cur, actual in zip(cases, baseline, fresh, current, strict=True):
        if actual.get("api") != 1 or "error" in actual or "result" not in actual:
            errors["latest-" + name] = actual.get("error", "回复格式错误")
        elif name == "status":
            status = actual["result"]
            if (status.get("legacy") is not False or status.get("profile_id") != key
                    or status.get("unified") != 1 or status.get("layer_cap") != config["feature_layer_cap"]):
                raise ValueError("新版规则没有生效")
        elif actual != cur:
            changes.append(name)
            if not config.get("legacy_rules") or name in {"catalog", "diy"}:
                errors["latest-" + name] = difference(cur, actual)
        if name != "status" and "result" in actual:
            result = actual["result"]
            if cases[name]["op"] == "rank" and not result.get("ranked"):
                errors["empty-" + name] = "空候选列表"
            if cases[name]["op"] == "layout" and not result.get("plan"):
                errors["empty-" + name] = "空摆位方案"

        if "error" in cur or "error" in prev:
            errors[name] = [prev.get("error"), cur.get("error")]
            continue
        if name == "status":
            if (cur["result"].get("profile_id") != key or cur["result"].get("unified") != 1
                    or cur["result"].get("legacy") is not True):
                raise ValueError("旧版兼容开关未生效")
            cur = {"api": cur["api"], "result": {k: cur["result"].get(k) for k in prev["result"]}}
        # OPS15 now reports the decoder on layout replies. Check those two
        # extra fields separately, then compare every original result field.
        if key in ("siracusa_v23", "victoria_v1") and cases[name]["op"] == "layout":
            info = cur["result"]
            if info.get("placement") != config["placement"] or info.get("placement_boss") is not None:
                errors[name] = "普通回合误用首领摆位"
            cur = dict(cur, result={k: v for k, v in info.items() if k not in {"placement", "placement_boss"}})
        if prev == cur:
            exact += 1
        if diff := difference(prev, cur):
            errors[name] = diff
    sbp = {}
    if protocol and not errors:
        for legacy, reply in ((False, current), (True, fresh)):
            sbp["legacy" if legacy else "latest"] = check_protocol(
                engine, key, folder, models / "alphaark/data", cases, reply, legacy=legacy)
    return dict(cases=len(cases), protocol=sbp, exact=exact, old_ms=old_ms, new_ms=new_ms, latest_ms=current_ms,
                old_mib=old_mib, new_mib=new_mib, latest_mib=current_mib, latest_changes=changes,
                differences=errors)


def check_prepfin(engine: Path, folder: Path) -> dict:
    """0.4.0 has no historical runner. Exercise both tables and end-of-prep decisions."""
    key = "alphaark_v040"
    cases = dict(samples(key, folder))
    scene = cases["layout-full"]
    cases.update(field=dict(scene, field_uid=201), swaps=dict(scene, op="swaps"),
                 boss=dict(scene, round=14), hidden=dict(scene, round=15, boss="boss_2"),
                 mates=dict(scene, op="rank", mates=[dict(cases["economy"], hp=18)]))
    errors, modes = {}, {}
    for coop in (False, True):
        mode = "coop" if coop else "solo"
        rows, ms, mib = run(engine, folder, list(cases.values()), "--model", key, *(["--coop"] if coop else []))
        modes[mode] = {"ms": ms, "peak_mib": mib}
        for (name, req), row in zip(cases.items(), rows, strict=True):
            result = row.get("result", {})
            good = row.get("api") == 1 and not row.get("error") and bool(result)
            if name == "status":
                good = good and result.get("coop") is coop and result.get("econ") == "0.4.0" and (
                    result.get("placement") == "0.3.0" and result.get("scorer") == "prepfin")
            elif req["op"] == "layout":
                expected = [201] if name == "field" else [101, 102]
                plan = result.get("plan", [])
                good = (good and sorted(p["uid"] for p in plan) == expected
                        and len({tuple(p["cell"]) for p in plan}) == len(expected)
                        and result.get("source") == ("field" if name == "field" else "prepfin"))
            elif req["op"] == "swaps":
                swaps = result.get("swaps")
                good = good and isinstance(swaps, list) and len(swaps) <= 3
                bench, board = {201, 202}, {101, 102}
                for incoming, outgoing in swaps or []:
                    good = good and incoming in bench and outgoing in board
                    bench = (bench - {incoming}) | {outgoing}
                    board = (board - {outgoing}) | {incoming}
            elif req["op"] != "catalog":
                good = good and bool(result.get("ranked")) and all(
                    math.isfinite(r["logit"]) for r in result["ranked"])
            if not good:
                errors[f"{mode}/{name}"] = row.get("error", "invalid response")
    return dict(checked=2 * len(cases), modes=modes, differences=errors)


def check_siracusa(engine: Path, folder: Path) -> dict:
    """Exercise both leader networks, including stale and missing final-core IDs."""
    from agent.siracusa_placement import LEADERS, GEN3
    for name, sha in {"placement/gen3.genrs": GEN3, **LEADERS}.items():
        if digest(folder / name) != sha:
            raise ValueError(f"叙拉古摆位摘要不符 {name}")
    key = "siracusa_v23"
    cases = dict(samples(key, folder))
    q = cases["layout-full"]
    roles = [(13, None, "gen3"), (14, "boss_1", "told1"), (14, None, "told1"),
             (15, "boss_8", "told1"), (15, "boss_15", "told1"), (15, None, "lead2"),
             (15, "boss_1", "lead2"), (15, "boss_99", "lead2"), (15, "boss_16", "told1"),
             (1, None, "gen3")]
    team = {p["uid"] for p in q["board"]}
    for coop in (False, True):
        # Unlike prepfin, OPS15 shares a single weights table in both modes.
        tasks = [dict(q, round=r, boss=b, is_coop=coop) for r, b, _ in roles]
        replies, _, _ = run(engine, folder, [cases["status"], *tasks], "--model", key)
        if not replies[0].get("result", {}).get("leader_pair"):
            raise ValueError("叙拉古未加载首领摆位配置")
        for (rnd, boss, role), row in zip(roles, replies[1:], strict=True):
            result = row.get("result", {})
            plan = result.get("plan") or []
            target = "boss_15" if role == "lead2" else boss if role == "told1" else None
            if (result.get("placement") != role or result.get("placement_boss") != target
                    or result.get("fallback") or {p["uid"] for p in plan} != team
                    or len(plan) != len(team) or len({tuple(p["cell"]) for p in plan}) != len(team)):
                raise ValueError(f"叙拉古摆位验证失败 R{rnd} {boss} {role} coop={coop}")
    return dict(checked=2 * len(roles), differences={})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--damaztic", type=Path)
    parser.add_argument("--siracusa-only", action="store_true", help="仅验证新版叙拉古三套摆位权重")
    parser.add_argument("--dump", type=Path)
    parser.add_argument("--protocol", action="store_true", help="逐条核对新旧规则的 SBP 输出")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = args.engine.resolve(strict=True)
    results = {}
    for key, profile in NATIVE_PROFILES.items():
        if args.siracusa_only and key != "siracusa_v23":
            continue
        folder = args.models / profile.package_id
        if key == "unified_metav3_carry":
            folder = folder / "carry_v61"
        if key == "alphaark_damaztic" and args.damaztic:
            folder = args.damaztic
        if key == "alphaark_damaztic" and not folder.is_dir() and not args.damaztic:
            continue
        if key == "alphaark_v040" and not folder.is_dir():
            continue
        try:
            entry = (check_siracusa(binary, folder) if args.siracusa_only else
                     check_prepfin(binary, folder) if key == "alphaark_v040" else
                     check(key, folder, args.models, binary, args.dump, protocol=args.protocol))
        except (ValueError, OSError, KeyError, ProtocolError, subprocess.SubprocessError) as error:
            entry = dict(differences={"error": str(error)})
        print(key, entry.get("exact", entry.get("checked")), str(entry["differences"])[:175], flush=True)
        results[key] = entry
    args.output.write_text(json.dumps({"engine": digest(binary), "profiles": results},
                                      ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    sys.exit(int(any(row["differences"] for row in results.values())))


if __name__ == "__main__":
    main()
