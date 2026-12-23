import type { Batch } from "./logs.ts"

type Value = string | number | null
interface Readings {
  round?: Value
  level?: Value
  money?: Value
  hp?: Value
}
interface Decision {
  round?: number
  label?: string
  reason?: string
}
interface Preview {
  actions?: string[]
  decision?: Decision
  placement_note?: string
  money_after_refresh?: Value
  money?: Value
  reason?: string
}
export interface Snapshot {
  empty?: boolean
  ocr?: Readings & { unrecognized_check?: boolean, is_question_round?: boolean }
  decision?: Decision
  match?: { matches_finished?: number, match_results?: string[], strategy_name?: string, strategy_id?: string }
  preview?: Preview
}
export interface Status extends Batch {
  metrics?: Readings & { steps?: number, last_action?: string }
  ai_memory?: Snapshot
  status?: string
  config?: { mode?: string, auto_next?: boolean }
}

export function summarize(status: Status) {
  const mem = status.ai_memory?.empty ? undefined : status.ai_memory
  const ocr = mem?.ocr
  const metrics = ocr?.unrecognized_check ? undefined : status.metrics
  const value = (key: keyof Readings) => ocr?.[key] ?? metrics?.[key] ?? "-"
  const round = ocr?.is_question_round ? "?" : value("round")
  const preview = mem?.preview
  const d = preview ? preview.decision : mem?.decision
  const valid = d?.label && !ocr?.unrecognized_check && (!ocr?.round || d.round === Number(ocr.round))
  const action = valid ? (preview ? "模拟 · " : "") + d.label : (metrics?.last_action || "等待启动")
  const note = valid ? [d.label, d.reason].filter(Boolean).join(" · ") : "暂无本回合决策记录"
  const results = mem?.match?.match_results
  const history = Array.isArray(results) ? results.filter(item => typeof item === "string") : []
  const completed = mem?.match?.matches_finished ?? 0
  const finished = Number.isSafeInteger(completed) && completed > 0 ? completed : history.length
  const actions = Array.isArray(preview?.actions) ? preview.actions.join(" → ") : ""
  return {
    round: round === "-" ? "-" : "R" + round,
    hp: value("hp"),
    economy: value("money") + " 金 / " + value("level") + " 本",
    steps: metrics?.steps ?? 0,
    finished,
    recent: history.slice(-Math.min(10, finished)),
    strategy: mem?.match?.strategy_name || mem?.match?.strategy_id || "",
    action, note,
    preview: preview ? [
      "演练预览", preview.placement_note, actions || "未执行动作",
      "预计余 " + (preview.money_after_refresh ?? preview.money ?? "-") + " 金",
      preview.reason, "未操作游戏",
    ].filter(Boolean).join(" · ") : "",
  }
}
