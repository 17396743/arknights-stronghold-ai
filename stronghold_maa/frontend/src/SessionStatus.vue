<script setup lang="ts">
import { storeToRefs } from "pinia"
import { useConsole } from "./store.ts"
import Icon from "./Icon.vue"

const { summary } = storeToRefs(useConsole())
defineEmits<{ details: [] }>()
</script>

<template>
  <Teleport to="#statusMetrics">
  <div class="readings" aria-label="对局状态">
    <div><small>当前回合</small><strong id="kpiRound">{{ summary.round }}</strong></div>
    <div><small>生命</small><strong id="kpiHp">{{ summary.hp }}</strong></div>
    <div><small>资金 / 调度</small><strong id="kpiMoney">{{ summary.economy }}</strong></div>
    <div><small>已结算</small><strong id="kpiMatches">{{ summary.finished }} 局</strong></div>
    <button type="button" class="latest-action" @click="$emit('details')" :title="summary.note" aria-label="最近决策，查看局内详情">
      <span><small>最近决策</small><strong id="kpiAction">{{ summary.action }}</strong></span>
      <Icon name="right" />
    </button>
  </div>
  </Teleport>
  <Teleport to="#activeStrategy">
    <span v-if="summary.strategy" :title="summary.strategy">本局策略 · {{ summary.strategy }}</span>
  </Teleport>
  <Teleport to="#matchHistory">
    <div v-if="summary.recent.length" class="match-history">
      <span>最近 {{ summary.recent.length }} 局</span>
      <span v-for="(result, index) in summary.recent" :key="index"
        :class="{ win: result === '模拟完成', loss: result === '模拟中断' }">
        第 {{ summary.finished - summary.recent.length + index + 1 }} 局 · {{ result }}
      </span>
    </div>
  </Teleport>
  <Teleport to="#decisionSummary">
    <div id="decisionNote">{{ summary.note }}</div>
    <span>本回合 <b id="kpiSteps">{{ summary.steps }}</b> 步</span>
  </Teleport>
  <Teleport to="#previewSlot">
    <div id="previewInfo" :hidden="!summary.preview">{{ summary.preview }}</div>
  </Teleport>
</template>
