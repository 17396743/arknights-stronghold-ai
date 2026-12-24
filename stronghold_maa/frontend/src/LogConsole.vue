<script setup lang="ts">
import { nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue"
import { storeToRefs } from "pinia"
import { formatLogs, type Filter } from "./logs.ts"
import { useConsole } from "./store.ts"
import Icon from "./Icon.vue"
import LogLine from "./LogLine.vue"

const store = useConsole()
const { visible, counts, filter, query, pattern, following, available, unread, cleared, connected } = storeToRefs(store)
const filters: { key: Filter, label: string, hint: string }[] = [
  { key: "all", label: "全部", hint: "全部日志" },
  { key: "decision", label: "决策", hint: "按策略、购买、部署、结算等关键词筛选" },
  { key: "settlement", label: "结算", hint: "只看每局的结算报告" },
  { key: "warn", label: "警告", hint: "需要关注的记录" },
  { key: "error", label: "错误", hint: "执行失败与异常" },
]
const terminal = ref<HTMLDivElement>()
const search = ref<HTMLInputElement>()
const backup = ref<HTMLDialogElement>()
const copyText = ref("")
const copied = ref(false)
let copyTimer = 0
let observer: ResizeObserver

function scrollToEnd() {
  const el = terminal.value
  if (el && el.clientHeight && following.value) el.scrollTop = el.scrollHeight
}
function resume() {
  store.follow(true)
  scrollToEnd()
}
function onScroll() {
  const el = terminal.value
  if (!el?.clientHeight || el.scrollHeight <= el.clientHeight) return
  const atEnd = el.scrollHeight - el.clientHeight - el.scrollTop <= 4
  if (atEnd !== following.value) store.follow(atEnd)
}

// Retain the reader's position when older rows roll out of the bounded window.
watch(visible, (rows, previous) => {
  const el = terminal.value
  if (following.value) {
    void nextTick(scrollToEnd)
    return
  }
  if (!el?.clientHeight || !rows.length || !previous.length || rows[0].seq === previous[0].seq) return
  const anchor = el.querySelector<HTMLElement>('[data-seq="' + rows[0].seq + '"]')
  const first = el.firstElementChild as HTMLElement | null
  if (anchor && first) {
    const top = el.scrollTop - (anchor.offsetTop - first.offsetTop)
    void nextTick(() => { if (!following.value) el.scrollTop = Math.max(0, top) })
  }
})
watch([query, filter], () => {
  const el = terminal.value
  if (el && !following.value) el.scrollTop = 0
})
function keydown(event: KeyboardEvent) {
  if (event.defaultPrevented || event.ctrlKey || event.altKey || event.metaKey || event.key !== "/") return
  if (!terminal.value?.clientHeight || document.querySelector("dialog:modal")) return
  const el = document.activeElement as HTMLElement | null
  if (el?.matches("input, textarea, select") || el?.isContentEditable) return
  event.preventDefault()
  search.value?.focus()
  search.value?.select()
}
onMounted(() => {
  observer = new ResizeObserver(scrollToEnd)
  observer.observe(terminal.value!)
  document.addEventListener("keydown", keydown)
})
onBeforeUnmount(() => {
  observer.disconnect()
  document.removeEventListener("keydown", keydown)
  window.clearTimeout(copyTimer)
})
async function copyVisible() {
  if (!visible.value.length) return
  const text = formatLogs(visible.value)
  try {
    await navigator.clipboard.writeText(text)
  } catch {
    // Clipboard permission can be absent in a packaged WebView.
    copyText.value = text
    await nextTick()
    backup.value?.showModal()
    const field = backup.value?.querySelector("textarea")
    field?.focus()
    field?.select()
    try {
      if (!document.execCommand("copy")) return
    } catch { return }
    backup.value?.close()
  }
  copied.value = true
  window.clearTimeout(copyTimer)
  copyTimer = window.setTimeout(() => { copied.value = false }, 1800)
}
</script>

<template>
  <header class="log-head">
    <h2><span class="prompt-mark"><Icon name="terminal" /></span>实时日志</h2>
    <div class="log-actions">
      <button id="copyLogs" :disabled="!visible.length" title="复制当前筛选出的全部日志" @click="copyVisible">
        <Icon :name="copied ? 'tick' : 'copy'" />{{ copied ? "已复制" : "复制" }}
      </button>
      <button v-if="cleared" id="restoreLogs" title="恢复本窗口清屏前的记录" @click="cleared = 0"><Icon name="restore" />恢复</button>
      <button v-else id="btnDockClearLogs" :disabled="!available.length" title="仅清除当前窗口的显示，可恢复" @click="store.clearView"><Icon name="clear" />清屏</button>
    </div>
  </header>
  <div class="log-toolbar">
    <div class="log-filters" role="group" aria-label="按类型筛选日志">
      <button v-for="f in filters" :key="f.key" :data-filter="f.key" :title="f.hint"
        :aria-pressed="filter === f.key" @click="filter = f.key">
        {{ f.label }}<span>{{ counts[f.key] }}</span>
      </button>
    </div>
    <label class="log-search">
      <Icon name="search" />
      <input ref="search" id="logSearch" type="text" v-model="query" autocomplete="off" spellcheck="false"
        aria-label="搜索日志内容或时间" aria-keyshortcuts="/" placeholder="搜索内容或时间" @keydown.esc="query = ''" />
      <button v-if="query" type="button" aria-label="清除搜索" @click="query = ''; search?.focus()"><Icon name="close" /></button>
      <kbd v-else>/</kbd>
    </label>
  </div>
  <div class="log-body" :class="{ quiet: available.length < 4 && !query && filter === 'all' }">
    <div ref="terminal" id="terminal" class="terminal" role="region" tabindex="0" aria-label="运行日志" @scroll.passive="onScroll">
      <LogLine v-for="row in visible" :key="row.seq" :row="row" :pattern="pattern" />
      <div v-if="!visible.length" class="log-empty">
        <template v-if="query || filter !== 'all'">没有符合条件的日志<button @click="store.resetFilters">清除筛选</button></template>
        <template v-else-if="cleared">已清屏<button @click="cleared = 0">恢复记录</button></template>
        <template v-else>{{ connected ? "等待新的日志" : "正在连接本地服务" }}</template>
      </div>
    </div>
    <button v-if="!following" id="jumpToLatest" @click="resume"><Icon name="bottom" />{{ unread ? unread + " 条新日志" : "回到最新" }}</button>
  </div>
  <footer class="log-footer">
    <span class="log-count" role="status">{{ visible.length }}<template v-if="query || filter !== 'all'"> / {{ available.length }}</template> 条记录</span>
    <span v-if="!connected" class="reconnecting">正在重连</span>
    <button id="logFollow" :aria-pressed="following" @click="following ? store.follow(false) : resume()">
      <Icon :name="following ? 'bottom' : 'pause'" />{{ following ? "自动跟随" : "已暂停跟随" }}
    </button>
  </footer>
  <dialog id="copyFallback" ref="backup" aria-label="手动复制日志">
    <p>浏览器未允许自动复制，已选中日志，可直接复制。</p>
    <textarea readonly :value="copyText" aria-label="筛选后的日志"></textarea>
    <button class="btn" @click="backup?.close()">完成</button>
  </dialog>
</template>
