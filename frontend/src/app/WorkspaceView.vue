<script setup lang="ts">
import ModuleFrame from '../components/ModuleFrame.vue';
import AppIcon from '../components/AppIcon.vue';
import {tr} from '../i18n/index.ts';

defineProps<{moduleId: string}>();
const emit = defineEmits<{home: []}>();
</script>
<template>
<ModuleFrame :label="tr('workbench.unknown_module_title')" class="workspace-fallback">
  <section class="fallback-card" role="status">
    <AppIcon name="info"/>
    <h2>{{tr('workbench.unknown_module_title')}}</h2>
    <p>{{tr('workbench.unknown_module_notice', {id: moduleId})}}</p>
    <button type="button" class="primary" @click="emit('home')">{{tr('workbench.return_home')}}</button>
  </section>
</ModuleFrame>
</template>
<style scoped>
.workspace-fallback {
  display: grid;
  place-items: center;
}
.fallback-card {
  max-width: 420px;
  display: grid;
  justify-items: center;
  gap: 10px;
  padding: 24px;
  text-align: center;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
}
.fallback-card h2,
.fallback-card p {
  margin: 0;
}
.fallback-card p {
  color: var(--muted);
  line-height: 1.6;
}
</style>
