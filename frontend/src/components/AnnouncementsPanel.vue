<script setup lang="ts">
import {tr} from '../i18n/index.ts';
import ModalDialog from './ModalDialog.vue';
import type {Announcement} from '../platform/announcements.ts';
defineProps<{items:Announcement[];automatic?:boolean;unreadIds:string[];loading?:boolean}>();
const emit=defineEmits<{close:[];action:[id:string]}>();
</script>
<template>
<ModalDialog :title="tr('components.announcements')" @close="emit('close')">
<div class="announcements-panel">
<p v-if="loading&&!items.length" class="muted" role="status">{{tr('components.loading_announcements')}}</p>
<p v-else-if="!items.length" class="muted">{{tr('components.no_announcements_yet')}}</p>
<article v-for="item in items" :key="item.id" class="announcement-item">
<header><h3>{{item.title}}</h3><span v-if="unreadIds.includes(item.id)" class="announcement-unread">{{tr('components.new')}}</span></header>
<time :datetime="item.publishedAt">{{item.publishedAt.slice(0,10)}}</time>
<p class="announcement-body">{{item.body}}</p>
<div v-if="item.images?.length" class="announcement-images">
<figure v-for="img in item.images" :key="img.src" class="announcement-image"><img :src="img.src" :alt="img.alt" loading="lazy" @error="(e)=>(e.currentTarget as HTMLElement)?.closest('figure')?.remove()"/></figure>
</div>
<a v-if="item.action&&!automatic" :href="item.action.url" target="_blank" rel="noopener noreferrer" class="announcement-link" @click="emit('action',item.id)">{{item.action.label}} ↗</a>
</article>
</div>
<template #footer>
<button type="button" @click="emit('close')">{{tr('components.got_it')}}</button>
<a v-if="automatic&&items[0]?.action" :href="items[0].action.url" target="_blank" rel="noopener noreferrer" class="primary announcement-primary" @click="emit('action',items[0].id)">{{items[0].action.label}} ↗</a>
</template>
</ModalDialog>
</template>
<style scoped>
.announcements-panel{display:grid;gap:22px;min-width:0;overflow-wrap:anywhere}.announcement-item+article{border-top:1px solid var(--border);padding-top:22px}.announcement-item header{display:flex;align-items:baseline;gap:10px}.announcement-item h3{font-size:1.15rem;line-height:1.5;margin:0}.announcement-item time{display:block;margin-top:6px;color:var(--muted);font-size:.86rem}.announcement-body{white-space:pre-wrap;line-height:1.9;margin:16px 0 0}.announcement-images{display:grid;grid-template-columns:repeat(auto-fit,minmax(132px,1fr));gap:8px;margin-top:14px}.announcement-image{margin:0;padding:4px;border:1px solid var(--border);border-radius:8px;background:var(--panel);overflow:hidden}.announcement-image img{display:block;width:100%;aspect-ratio:16/10;object-fit:cover;border-radius:5px}.announcement-unread{flex:none;padding:1px 7px;border-radius:12px;background:var(--selected);color:var(--accent);font-size:.8rem}.announcement-link{display:inline-block;margin-top:14px;color:var(--accent)}.announcement-primary{display:inline-flex;align-items:center;justify-content:center;min-height:34px;border:1px solid var(--accent);border-radius:6px;padding:6px 12px;background:var(--accent);color:var(--on-accent);text-decoration:none;white-space:normal;text-align:center;overflow-wrap:anywhere}.announcement-primary:hover{filter:brightness(.94)}
:global(html[data-button-style=plain]) .announcement-primary{background:var(--panel);color:var(--text);border-color:var(--border)}
@media(max-width:540px){.announcement-item h3{font-size:1.05rem}.announcement-body{line-height:1.75}.announcement-images{grid-template-columns:1fr}.announcement-primary{max-width:100%;box-sizing:border-box}}
</style>
