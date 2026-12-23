# -*- coding: utf-8 -*-
r"""只读双源对拍工具：并排比较视觉读屏与网络抓包结果（绝不点击游戏鼠标/键盘）。

用法（建议在管理员 PowerShell 中运行，先进入卫戍协议一局对局的休整界面）：
    .venv\Scripts\python.exe stronghold_maa\scripts\dual_source_compare.py --duration 20
    .venv\Scripts\python.exe stronghold_maa\scripts\dual_source_compare.py --once --show-json

常用排查参数：
    --ref-root D:\arknights-live-ref   参考仓路径（需包含 data/ 与已编译 sidecar）
    --backend auto|etw|npcap           抓包后端（Clash TUN 环境下默认 auto 通常选 etw）
    --iface Mihomo                     指定网卡名称（可选）
    --col-offset 3 --row-offset 5      棋盘坐标偏移（对拍确认格子对得上，不匹配再调）
    --bench-reverse                    若整备槽左右颠倒则加此参数
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_MAA_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _MAA_ROOT.parent
for p in (str(_MAA_ROOT), str(_MAA_ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _make_screenshotter(core, runtime_root):
    """复用 run_live 的设备发现/连接建立只读截图器，并用 OfflineOCR 提供 Maa 原生 OCR 上下文。

    OfflineOCR 使用仓库 resource/base 下的 Stronghold_OCR_ROI 与 PaddleOCR 模型，
    只跑图像识别、绝不连接游戏发点击或执行任务，彻底避免 context=None 时 OCR 全跳过的问题。
    """
    import tempfile
    import run_live
    from agent.roi_probe import OfflineOCR

    windows, adb_devices = run_live._discover_targets()
    kind, ctrl, code = run_live._connect_target("auto", windows, adb_devices)
    if ctrl is None:
        raise RuntimeError(f"未找到游戏窗口/设备（退出码 {code}）")
    rt_dir = runtime_root or (Path(tempfile.gettempdir()) / "stronghold-offline-ocr")
    rt_dir.mkdir(parents=True, exist_ok=True)
    ocr = OfflineOCR(str(rt_dir))
    print(f"[对拍] 已连接游戏画面通道：{kind} + Maa OCR 模型（只读截图/识别，绝不发送鼠标键盘）", flush=True)

    def grab():
        return ctrl.post_screencap().wait().get()
    return grab, ocr


def _print_table_row(label: str, vision_val, packet_val, note: str = "") -> None:
    v_s = json.dumps(vision_val, ensure_ascii=False) if not isinstance(vision_val, str) else vision_val
    p_s = json.dumps(packet_val, ensure_ascii=False) if not isinstance(packet_val, str) else packet_val
    flag = f"  <-- 不一致" if (not note and v_s != p_s) else (f"  （{note}）" if note else "")
    print(f"  {label:<16} | 视觉: {v_s}\n  {'':<16} | 抓包: {p_s}{flag}", flush=True)


def _fmt_board_records(records: dict) -> dict[str, str]:
    out = {}
    for (c, r), name in sorted(records.items()):
        out[f"({c},{r})"] = str(name)
    return out


def _fmt_packet_board(snap: dict) -> dict[str, str]:
    out = {}
    for u in snap.get("board") or []:
        tag = "*" if u.get("elite") else ""
        out[f"({u.get('col')},{u.get('row')})"] = f"{u.get('name')}{tag}"
    return dict(sorted(out.items()))


def main() -> int:
    ap = argparse.ArgumentParser(description="只读双源对拍（视觉 vs 网络抓包，不点击游戏）")
    ap.add_argument("--duration", type=float, default=20.0, help="对拍持续秒数，默认 20")
    ap.add_argument("--interval", type=float, default=2.0, help="两次对拍间隔秒数")
    ap.add_argument("--once", action="store_true", help="只抓一轮对拍后退出")
    ap.add_argument("--show-json", action="store_true", help="打印最近一次完整抓包 JSON")
    ap.add_argument("--ref-root", default=os.environ.get("STRONGHOLD_REF_ROOT", r"D:\arknights-live-ref"))
    ap.add_argument("--backend", default="auto", choices=["auto", "etw", "npcap"])
    ap.add_argument("--iface", default=None)
    ap.add_argument("--col-offset", type=int, default=3)
    ap.add_argument("--row-offset", type=int, default=5)
    ap.add_argument("--bench-reverse", action="store_true")
    ap.add_argument("--ui-scale", type=float, default=1.0)
    args = ap.parse_args()

    from agent.main import StrongholdAgentController
    from agent.packet_adapter import snapshot_to_live_screen_state
    from agent.packet_bridge import PacketBridge

    bundle = _MAA_ROOT / "packet_sidecar" / "dist" / "sidecar.cjs"
    if not bundle.is_file():
        print(f"[对拍失败] 缺少编译产物 {bundle}，请先运行 build.cjs 构建 sidecar。")
        return 2

    print(f"[对拍] 启动抓包 sidecar（backend={args.backend}, ref_root={args.ref_root}）...", flush=True)
    bridge = PacketBridge(
        ref_root=args.ref_root,
        backend=args.backend,
        iface=args.iface,
        extra_options={
            "colOffset": args.col_offset,
            "rowOffset": args.row_offset,
            "benchReverse": bool(args.bench_reverse),
        },
    )
    ok = bridge.start(startup_timeout_sec=45.0, require_snapshot=False)
    if not ok:
        print(f"[对拍失败] sidecar 启动失败：{bridge.last_error}")
        bridge.stop()
        return 3

    core = StrongholdAgentController()
    core.info_source = "auto"
    core._packet_bridge = bridge

    print("[对拍] sidecar 已启动！请确保已进入对局休整页（建议商店抽屉展开）。按 Ctrl+C 可提前结束。", flush=True)
    end_ts = time.monotonic() + args.duration
    idx = 0
    try:
        grabber, vctx = _make_screenshotter(core, None)
    except Exception as exc:
        print(f"[对拍失败] {exc}")
        bridge.stop(timeout_sec=10.0)
        return 4

    try:
        while True:
            idx += 1
            snap = bridge.get_fresh_snapshot(max_age_sec=10.0)
            try:
                img = grabber()
            except Exception as exc:
                print(f"  截图失败：{exc}")
                img = None
            print("\n" + "=" * 78, flush=True)
            print(f"第 {idx} 次对拍 | 时间 {time.strftime('%H:%M:%S')} | 截图尺寸 {getattr(img, 'shape', None)}", flush=True)
            if snap is None:
                print(f"  抓包快照为空：bridge.last_error={bridge.last_error or '(尚未收到游戏数据包，请先进入对局并操作一下商店)'}")
            if img is not None:
                try:
                    vst = core.vision.read_state(vctx, img, read_shop=True, k=args.ui_scale)
                    print(f"  视觉阶段={'休整' if vst.is_rest_phase else ('战斗' if vst.is_battle else '其他')} 回合={vst.round_num} 钱={vst.money} 本={vst.level} 升本={vst.upgrade_cost} 血={vst.hp} 刷新={vst.refresh_cost}")
                    v_shop = {str(i): (vst.shop_cards[i].name or '(已买/空)') for i in sorted(vst.shop_cards) if vst.shop_cards[i].name or not vst.shop_cards[i].bought}
                    p_shop = {str(s['slot']): s['name'] for s in sorted((snap.get('shop') or []) if snap else [], key=lambda x: int(x.get('slot', 0)))}
                    pkt_synced = bool(snap and isinstance(snap.get("round"), (int, float)) and snap.get("round", 0) >= 1 and snap.get("gold") is not None)
                    if snap and not pkt_synced:
                        print("  [抓包状态] 尚未收到本回合全量状态包（当前只抓到心跳包 msg=1/2）。", flush=True)
                        print("             原因：服务端只在进入整备或你操作商店/买卖/点准备就绪时才下发全量数据。", flush=True)
                        print("             验证方法：手动在商店点一次“刷新”（或等下一回合开始），1 秒内抓包就会刷出全部数值。", flush=True)
                    if snap and pkt_synced:
                        from agent.packet_adapter import snapshot_to_live_screen_state, build_ledger_entries
                        pst = snapshot_to_live_screen_state(snap, core.geo, w=int(img.shape[1]), h=int(img.shape[0]), k=args.ui_scale, shop_expanded=bool(vst.shop_expanded))
                        # 走主程序 read_live_state 同源抓包接管逻辑，验证“抓包拿大头+视觉补刷新费”的真实生产状态
                        merged_st = core.read_live_state(vctx, img, read_shop=True, k=args.ui_scale)
                        p_board = _fmt_packet_board(snap)
                        _print_table_row("阶段", "休整" if vst.is_rest_phase else ("战斗" if vst.is_battle else "其他"), "休整" if pst.is_rest_phase else ("战斗" if pst.is_battle else str(snap.get("phase"))))
                        _print_table_row("回合", vst.round_num, pst.round_num)
                        _print_table_row("金币", vst.money, pst.money)
                        _print_table_row("等级", vst.level, pst.level)
                        _print_table_row("升本费", vst.upgrade_cost, pst.upgrade_cost)
                        _print_table_row("血量", vst.hp, pst.hp)
                        _print_table_row("刷新费(主程序合并后)", vst.refresh_cost, merged_st.refresh_cost,
                                         note="协议不含刷新价格，由主程序定期视觉补读" if pst.refresh_cost is None else "")
                        # vision.py 中按钮写“取消/已就绪”时 is_ready=True，写“准备就绪”时 False；与协议 prepReady 同义
                        v_ready = bool(vst.is_ready)
                        _print_table_row("准备就绪", v_ready, bool(snap.get("prepReady")))
                        # pst.shop_cards 的 key 已由 adapter 映射为屏幕几何槽位（左 0 ~ 右 5），与视觉口径一致
                        p_shop_geom = {str(i): pst.shop_cards[i].name for i in sorted(pst.shop_cards) if not pst.shop_cards[i].bought and pst.shop_cards[i].name}
                        _print_table_row("商店(非空,屏幕几何槽)", dict(sorted(v_shop.items(), key=lambda kv: int(kv[0]))), p_shop_geom)
                        p_entries = build_ledger_entries(snap)
                        p_board_grid = {k2: v2 for k2, v2 in p_board.items()}
                        print(f"  {'场上干员(抓包,列行)':<16} | {json.dumps(p_board_grid, ensure_ascii=False)}  （视觉不逐格点详情认人，不作硬比对）", flush=True)
                        p_bench = {str(s): m["name"] for s, m in sorted(p_entries["bench"].items())}
                        print(f"  {'整备槽(抓包槽号)':<16} | 抓包: {json.dumps(p_bench, ensure_ascii=False)}  （视觉整备槽需控制器逐格扫头像，此处不跑）", flush=True)
                    else:
                        print(f"  视觉商店: {v_shop}")
                except Exception as exc:
                    import traceback
                    print(f"  视觉读取异常：{exc}\n{traceback.format_exc()}")
            if args.show_json and snap is not None:
                print("完整抓包快照 JSON：")
                print(json.dumps(snap, ensure_ascii=False, indent=2))
            if args.once or time.monotonic() >= end_ts:
                break
            time.sleep(max(0.5, float(args.interval)))
    except KeyboardInterrupt:
        print("\n[对拍] 用户中断，准备退出...")
    finally:
        bridge.stop(timeout_sec=10.0)
        print("[对拍] sidecar 已安全停止。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
