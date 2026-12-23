import { createApp, h } from "vue"
import { createPinia } from "pinia"
import LogConsole from "./LogConsole.vue"
import SessionStatus from "./SessionStatus.vue"
import { readBatch } from "./logs.ts"
import { useConsole } from "./store.ts"
import { summarize, type Snapshot, type Status } from "./status.ts"
import "./workbench.css"

const pinia = createPinia()
const store = useConsole(pinia)

export function mount(onDetails: () => void) {
  createApp({
    setup: () => () => [
      h(LogConsole),
      h(SessionStatus, { onDetails }),
    ],
  }).use(pinia).mount("#consoleApp")
}

export function readStatus(signal: AbortSignal) {
  return readBatch(store.cursor, async (since): Promise<Status> => {
    const res = await fetch("/api/status?since=" + since, { signal, cache: "no-store" })
    if (!res.ok) throw new Error(String(res.status))
    return res.json()
  })
}
export function acceptStatus(data: Status) {
  return store.accept(data)
}
export function updateMemory(ai_memory?: Snapshot) {
  store.summary = summarize({ ai_memory })
}
export function disconnect() {
  store.connected = false
}
