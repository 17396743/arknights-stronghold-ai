"""只示范协议和生命周期。示例保留已核验的本机次序，不涉及模型或设备。"""
import json
import sys

match = None
last = 0
for raw in sys.stdin.buffer:
    req = json.loads(raw.decode("utf-8"))
    if req.get("protocol") != "sbp:1":
        break
    msg = req["type"]
    out = {"protocol": "sbp:1", "request_id": req["request_id"]}
    if msg == "hello":
        out.update(type="hello_ack", engine_id="ordered_example", engine_version="1",
                   capabilities=["economy"], game_versions=["v3_1_1"],
                   trust_tier="external_plugin", supports_strategy_skill=False)
    elif msg == "session_start" and match is None:
        match, last = req["match_id"], 0
        out.update(type="session_ack", match_id=match)
    elif msg == "shutdown":
        out.update(type="shutdown_ack")
    elif match is None or req.get("match_id") != match:
        break
    elif msg == "decide":
        snap = req["snapshot"]
        seq = req["state_seq"]
        if seq <= last or seq != snap["state_seq"]:
            break
        last = seq
        # 如需模型排序，可在这里对合法列表打分。不得伪造编号或返回点击坐标。
        actions = snap.get("legal_actions") or []
        out.update(type="decision", match_id=match, state_seq=seq, candidates=actions)
    elif msg == "action_feedback":
        out.update(type="feedback_ack", match_id=match, state_seq=req["state_seq"])
    elif msg == "session_end":
        out.update(type="session_ended", match_id=match)
        match = None
    else:
        break
    sys.stdout.buffer.write((json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()
    if msg == "shutdown":
        break
