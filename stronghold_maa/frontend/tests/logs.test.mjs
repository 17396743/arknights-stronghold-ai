import test from "node:test"
import assert from "node:assert/strict"
import { LIMIT, formatLogs, matcher, mergeBatch, readBatch } from "../src/logs.ts"
import { summarize } from "../src/status.ts"

const event = (seq, text = String(seq), level = "info") => ({ seq, text, time: "14:38:09", level })
const fresh = { session: "", seq: 0 }

test("merges replayed events once and keeps only the latest 800", () => {
  const first = mergeBatch([], fresh, { logs: [event(1), event(1), event(2)], log_session: "a" })
  assert.deepEqual(first.rows.map(row => row.seq), [1, 2])
  const same = mergeBatch(first.rows, first.cursor, { logs: [event(1), event(2)], last_seq: 2 })
  assert.equal(same.rows, first.rows)
  const next = mergeBatch(first.rows, first.cursor, {
    logs: Array.from({ length: LIMIT + 50 }, (_, i) => event(i + 1)),
  })
  assert.equal(next.rows.length, LIMIT)
  assert.equal(next.rows[0].seq, 51)
  assert.deepEqual(next.cursor, { session: "a", seq: LIMIT + 50 })
})

test("restores history after a restart with overlapping sequence numbers", async () => {
  const calls = []
  const cursor = { session: "old", seq: 2 }
  const read = async since => {
    calls.push(since)
    return { log_session: "new", last_seq: 4, logs: [1, 2, 3, 4].filter(x => x > since).map(x => event(x)) }
  }
  const data = await readBatch(cursor, read)
  assert.deepEqual(calls, [2, 0])
  const next = mergeBatch([event(2, "old text")], cursor, data)
  assert.equal(next.reset, true)
  assert.deepEqual(next.rows.map(row => row.text), ["1", "2", "3", "4"])
  assert.deepEqual(next.cursor, { session: "new", seq: 4 })
})

test("failed restart replay can be retried with the same cursor", async () => {
  const cursor = { session: "old", seq: 2 }
  await assert.rejects(readBatch(cursor, async since => {
    if (!since) throw Error("offline")
    return { log_session: "new", last_seq: 2, logs: [] }
  }), /offline/)
  assert.deepEqual(cursor, { session: "old", seq: 2 })
  const next = mergeBatch([event(2)], cursor, { last_seq: 0, logs: [] })
  assert.equal(next.reset, true)
  assert.deepEqual(next.rows, [])
})

test("literal search accepts regex punctuation and retains original characters", () => {
  for (const text of ["[WARN]", ".*+", "(a|b)", "选策?", "\\", "${name}", "[", "方舟"]) {
    const re = matcher("  " + text + " ")
    assert.ok(re.test("prefix " + text + "!"))
    assert.ok(!re.test("unrelated"))
    assert.deepEqual(("X" + text + "Y").split(re), ["X", text, "Y"])
  }
  assert.equal(matcher("  "), null)
  assert.ok(matcher("onnx").test("ONNX"))
})

test("preserves timestamps and only assigns known log levels", () => {
  const { rows } = mergeBatch([], fresh, {
    logs: [event(1, "首次选策", "warn"), event(2, "<img>\n第二行", "__proto__")],
  })
  assert.equal(rows[0].decision, true)
  assert.equal(rows[1].decision, false)
  assert.equal(formatLogs(rows), "[14:38:09][warn] 首次选策\n[14:38:09][info] <img>\n第二行")
})

test("uses zero values, excludes stale readings and counts completed matches", () => {
  const metrics = { money: 32, round: 7, level: 6, hp: 1, steps: 9 }
  const mem = {
    match: { matches_finished: 14, strategy_name: "上局策略" },
    ocr: { money: 0, hp: 0, round: 9 },
    decision: { round: 7, label: "旧回合" },
  }
  const status = summarize({ metrics, ai_memory: mem })
  assert.equal(status.round, "R9")
  assert.equal(status.hp, 0)
  assert.equal(status.economy, "0 金 / 6 本")
  assert.equal(status.action, "等待启动")
  assert.equal(status.finished, 14)
  const lost = summarize({ metrics, ai_memory: { ocr: { unrecognized_check: true } } })
  assert.equal(lost.round, "-")
  assert.equal(lost.hp, "-")
  assert.equal(lost.steps, 0)
  assert.equal(summarize({ ai_memory: { ocr: { is_question_round: true } } }).round, "R?")
})

test("marks settlement reports only and keeps the last ten results in order", () => {
  const { rows } = mergeBatch([], fresh, {
    logs: [event(1, "等待结算"), event(2, "[对局结算] 第 1 局 · 模拟完成", "ok")],
  })
  assert.deepEqual(rows.map(row => row.settlement), [false, true])
  const results = Array.from({ length: 16 }, (_, i) => String(i + 1))
  const match = { match_results: results, matches_finished: 16 }
  const summary = summarize({ ai_memory: { match } })
  assert.equal(summary.finished, 16)
  assert.deepEqual(summary.recent, results.slice(-10))
  const bad = summarize({ ai_memory: {
    match: { match_results: "旧格式", matches_finished: -1 }, preview: { actions: {} },
  } })
  assert.equal(bad.finished, 0)
  assert.deepEqual(bad.recent, [])
  assert.match(bad.preview, /未执行动作/)
})

test("includes model and step actions in decisions without mixing in health and placement scores", () => {
  const lines = [
    "  [AlphaArk] R7 升至 2 本(0金) | AlphaArk 原版候选排序",
    "  [AlphaArk] R10 刷新商店(0金) | AlphaArk 原版候选排序",
    "[AlphaArk] R11 上场整备 #5「卡达」→ [1, 2] left",
    "[AlphaArk] R11 撤回场上 (4, 2)「镜匠」",
    "[AlphaArk] R11 冻结商店",
    " [AlphaArk] R? 结束采购，规划站位",
    " [Step 05] R7 钱=3 本=2 商店=[] -> 刷店",
    " [抓包读取] 生效中：R9 钱=0 本=4 场上=8人",
    " [AlphaArk 摆位] scorer 候选评分 18 组",
    " [等待休整期] 画面=1280x720",
  ]
  const { rows } = mergeBatch([], fresh, {logs: lines.map((text, i) => event(i + 1, text))})
  assert.deepEqual(rows.filter(r => r.decision).map(r => r.text), lines.slice(0, 7))
})
