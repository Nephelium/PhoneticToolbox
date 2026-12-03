<script setup lang="ts">
import {tr} from '../i18n/index.ts';
import AiConnectionPanel from './AiConnectionPanel.vue';
</script>

<template>
<section class="settings-card ptb-ai-settings" data-ptb-ai-root data-ai-protected="true">
  <h2>{{tr('ai-assistant.settings_title')}}</h2>
  <p>{{tr('ai-assistant.settings_intro')}}</p>
  <AiConnectionPanel/>
</section>
</template>

<style scoped>
.ptb-ai-settings{display:flex;flex-direction:column;gap:12px}
.ptb-ai-settings h2{margin:0}
.ptb-ai-settings p{margin:0;color:var(--muted)}
</style>
