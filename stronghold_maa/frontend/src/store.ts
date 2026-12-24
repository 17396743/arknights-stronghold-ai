import { defineStore } from "pinia"
import { computed, ref, shallowRef } from "vue"
import { matcher, mergeBatch, type Cursor, type Filter, type LogLine } from "./logs.ts"
import { summarize, type Status } from "./status.ts"

export const useConsole = defineStore("console", () => {
  const cursor = shallowRef<Cursor>({ seq: 0, session: "" })
  const rows = shallowRef<LogLine[]>([])
  const summary = shallowRef(summarize({}))
  const connected = ref(false)
  const filter = ref<Filter>("all")
  const query = ref("")
  const following = ref(true)
  const seen = ref(0)
  const cleared = ref(0)
  const pattern = computed(() => matcher(query.value))
  const available = computed(() => rows.value.filter(row => row.seq > cleared.value))
  const searched = computed(() => {
    const re = pattern.value
    return re ? available.value.filter(row => re.test(row.text) || re.test(row.time)) : available.value
  })
  const counts = computed(() => {
    const total = { all: searched.value.length, warn: 0, error: 0, decision: 0, settlement: 0 }
    for (const row of searched.value) {
      if (row.level === "warn" || row.level === "error") total[row.level]++
      if (row.decision) total.decision++
      if (row.settlement) total.settlement++
    }
    return total
  })
  const visible = computed(() => {
    switch (filter.value) {
      case "all": return searched.value
      case "decision": return searched.value.filter(row => row.decision)
      case "settlement": return searched.value.filter(row => row.settlement)
      default: return searched.value.filter(row => row.level === filter.value)
    }
  })
  const unread = computed(() => following.value ? 0 : visible.value.filter(row => row.seq > seen.value).length)
  function follow(value: boolean) {
    following.value = value
    seen.value = cursor.value.seq
  }
  function clearView() {
    // A local, reversible clear never deletes logs in a second window.
    cleared.value = cursor.value.seq
    follow(true)
  }
  function accept(data: Status) {
    const next = mergeBatch(rows.value, cursor.value, data)
    cursor.value = next.cursor
    rows.value = next.rows
    if (next.reset) {
      cleared.value = 0
      follow(true)
    }
    if (cleared.value && rows.value.length && rows.value[0].seq > cleared.value) cleared.value = 0
    connected.value = true
    summary.value = summarize(data)
    return next.reset
  }
  function resetFilters() {
    query.value = ""
    filter.value = "all"
  }
  return { cursor, rows, summary, connected, filter, query, pattern, counts, visible, available,
    following, cleared, unread, follow, clearView, resetFilters, accept }
})
