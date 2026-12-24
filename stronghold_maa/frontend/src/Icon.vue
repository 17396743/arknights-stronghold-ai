<script setup lang="ts">
const paths = {
  terminal: "m4 6 6 6-6 6m9 0h7",
  search: "M17 10a7 7 0 1 0-14 0 7 7 0 1 0 14 0m-2 5 6 6",
  copy: "M8 8h12v13H8zM4 16V3h12",
  clear: "M3 6h18M9 3h6M5 6l1 15h12l1-15M10 10v7m4-7v7",
  restore: "M4 5v6h6M4 11a8 8 0 1 1 1 6",
  bottom: "M12 3v13m-5-5 5 5 5-5M5 21h14",
  pause: "M8 5v14m8-14v14",
  close: "M6 6l12 12M6 18 18 6",
  right: "m9 5 7 7-7 7",
  tick: "m4 12 5 5L20 6",
}
defineProps<{ name: keyof typeof paths }>()
</script>
<template>
  <svg class="wb-icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
    <path :d="paths[name]" />
  </svg>
</template>
