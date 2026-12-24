<script setup lang="ts">
import { levels, type LogLine } from "./logs.ts"
defineProps<{ row: LogLine, pattern: RegExp | null }>()
</script>
<template>
  <div class="log-line" :class="'lvl-' + row.level" :data-seq="row.seq">
    <time class="log-time" :class="{ matched: pattern?.test(row.time) }">{{ row.time }}</time>
    <span class="log-level">{{ levels[row.level] }}</span>
    <span class="log-message"><template v-if="pattern"><template v-for="(part, i) in row.text.split(pattern)" :key="i"><mark v-if="i % 2">{{ part }}</mark><template v-else>{{ part }}</template></template></template><template v-else>{{ row.text }}</template></span>
  </div>
</template>
