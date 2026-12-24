export const LIMIT = 800
export const levels = { system: "系统", info: "信息", ok: "成功", warn: "警告", error: "错误" }
export type Level = keyof typeof levels
export type Filter = "all" | "decision" | "settlement" | "warn" | "error"
export interface LogEvent {
  seq: number
  time: string
  level: string
  text: string
}
export interface LogLine extends LogEvent {
  level: Level
  decision: boolean
  settlement: boolean
}
export interface Batch {
  logs?: LogEvent[]
  last_seq?: number
  log_session?: string
}
export interface Cursor {
  seq: number
  session: string
}

const decisions = /^\s*\[(?:AlphaArk|Step\s+\d+)\]\s+R(?:\d+|\?)\s|决策|策略|选策|买牌|购买|卖出|部署|撤退|升本|调度升级|穿装|选奖|奖励选择|对局结算|\[(?:action|decision)\]/i

export function restarted(cursor: Cursor, batch: Batch) {
  return Boolean(cursor.session && batch.log_session && cursor.session !== batch.log_session)
    || (batch.last_seq != null && batch.last_seq < cursor.seq)
}

// Do not advance the cursor before a replay succeeds. A failed second request
// must be retried with the previous session, even when sequence numbers overlap.
export async function readBatch<T extends Batch>(cursor: Cursor, read: (since: number) => Promise<T>) {
  const batch = await read(cursor.seq)
  if (restarted(cursor, batch) && batch.last_seq && batch.logs?.[0]?.seq !== 1) {
    return read(0)
  }
  return batch
}

export function mergeBatch(rows: LogLine[], cursor: Cursor, batch: Batch) {
  const reset = restarted(cursor, batch)
  let seq = reset ? 0 : cursor.seq
  const added: LogLine[] = []
  for (const item of batch.logs ?? []) {
    if (!Number.isSafeInteger(item.seq) || item.seq <= seq) continue
    const text = String(item.text ?? "")
    const level = Object.hasOwn(levels, item.level) ? item.level as Level : "info"
    const settlement = text.includes("[对局结算]")
    added.push({ seq: item.seq, time: String(item.time ?? ""), level, text, decision: decisions.test(text), settlement })
    seq = item.seq
  }
  if (Number.isSafeInteger(batch.last_seq)) seq = Math.max(seq, batch.last_seq!)
  return {
    rows: reset ? added.slice(-LIMIT) : (added.length ? rows.concat(added).slice(-LIMIT) : rows),
    cursor: { seq, session: batch.log_session ?? cursor.session },
    reset,
  }
}

// Literal substring search, including brackets, backslashes and Chinese text.
// Return plain text segments. The view never interprets log content as HTML.
export function matcher(query: string) {
  const needle = query.trim().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
  return needle ? new RegExp("(" + needle + ")", "iu") : null
}
export function formatLogs(rows: LogLine[]) {
  return rows.map(row => "[" + row.time + "][" + row.level + "] " + row.text).join("\n")
}
