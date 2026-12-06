<script setup lang="ts">
import {computed,nextTick,onMounted,onBeforeUnmount,reactive,ref,watch} from 'vue';
import {tr} from '../i18n/index.ts';
import {assistantAvatar as avatar,assistantVisible,customAvatar,wallpaper,loadAssistantAppearance,setAssistantAvatar,setAssistantWallpaper,appearanceBusy} from '../state/assistant-appearance.ts';
import AppIcon from './AppIcon.vue';
import {assistantRequest as request} from '../platform/papers.ts';
import {renderAssistantMarkdown} from '../platform/release-notes.ts';
import {usageLabel,type Metered} from '../platform/assistant-usage.ts';
type Illustration={src:string;caption:string};
type Answer={images?:Illustration[];blocks?:{text:string;images:Illustration[]}[];answer:string;chapter:string;title:string;refs:string[];figure:string};
type Turn={id:number;q:string;module?:string;a?:Answer;picture?:string;usage:string;state:'queued'|'sending'|'answered'|'failed';error?:string};
const emit=defineEmits<{source:[string,string]}>();
const props=defineProps<{settings?:boolean;module?:string}>();
const form=ref({url:'',model:'',key:'',scope:'manual',allowScreens:false,hasKey:false,remember:true});
const picture=ref('');
const note=ref(''),question=ref(''),turns=ref<Turn[]>([]),busy=ref(false),opened=ref(false);
const x=ref(22),y=ref(80),target=ref<Element|string>('body');let epoch=0,turnId=0;
const avatarInput=ref<HTMLInputElement>(),wallpaperInput=ref<HTMLInputElement>(),attachmentInput=ref<HTMLInputElement>();
const historyPane=ref<HTMLElement>(),composer=ref<HTMLTextAreaElement>();
const capturing=ref(false),attaching=ref(false);
const pending:Turn[]=[];let draining=false,drainGen=0,disposed=false;
const appearanceError=ref('');
const knowledgeScope=computed({
  get:()=>form.value.scope+(form.value.allowScreens?'-bundled':''),
  set:(choice:string)=>{
    form.value.scope=choice.startsWith('code')?'code':'manual';
    form.value.allowScreens=choice.endsWith('-bundled');
  }
});
onMounted(()=>{loadAssistantAppearance().catch(()=>{if(!disposed)appearanceError.value=tr('components.assistant.appearance_load_failed');});});
async function updateAppearance(kind:'avatar'|'wallpaper',event?:Event){
  const input=event?.target as HTMLInputElement|undefined,file=input?.files?.[0];
  if(input){input.value='';if(!file)return;}
  if(appearanceBusy.value||disposed)return;
  appearanceBusy.value=true;appearanceError.value='';
  try{
    if(kind==='avatar')await setAssistantAvatar(file);
    else await setAssistantWallpaper(file);
  }catch(e){if(!disposed)appearanceError.value=e instanceof Error?e.message:tr('components.assistant.image_save_failed');}
  finally{appearanceBusy.value=false;}
}
watch([opened,()=>turns.value.length,()=>turns.value.map(turn=>turn.state).join(','),busy],async()=>{
  await nextTick();
  if(!disposed&&historyPane.value)historyPane.value.scrollTop=historyPane.value.scrollHeight;
});
watch(assistantVisible, value=>{if(!value)opened.value=false;});
function suggest(text:string){question.value=text;composer.value?.focus();}
function reset(){picture.value='';question.value='';epoch++;drainGen++;draining=false;pending.length=0;turns.value=[];note.value='';busy.value=false;attaching.value=false;}
async function capture(){
 if(capturing.value||attaching.value||disposed)return;
 const revision=epoch;
 capturing.value=true;
 try{
  await nextTick();
  await new Promise<void>(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve())));
  if(disposed||epoch!==revision)return;
  const image=await request<string>('captureWorkbench');
  if(!disposed&&epoch===revision){picture.value=image;note.value='';}
 }catch(e){if(!disposed&&epoch===revision)note.value=String(e);}
 finally{if(!disposed){capturing.value=false;await nextTick();if(!disposed)composer.value?.focus();}}
}
function pageScale(){const s=parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--page-scale'));return Number.isFinite(s)&&s>0?s:1;}
function fullscreen(){target.value=document.fullscreenElement??'body';clamp();}
function clamp(){const s=pageScale();x.value=Math.min(Math.max(0,x.value),innerWidth/s-48);y.value=Math.min(Math.max(0,y.value),innerHeight/s-48);}
onMounted(async()=>{document.addEventListener('fullscreenchange',fullscreen);window.addEventListener('resize',clamp);window.addEventListener('assistant-settings',reset);if(props.settings){try{const loaded=await request('settings');if(!disposed)Object.assign(form.value,loaded);}catch(e){if(!disposed)note.value=String(e);}}else{x.value=innerWidth/pageScale()-70;clamp();}});
onBeforeUnmount(()=>{disposed=true;epoch++;pending.length=0;document.removeEventListener('fullscreenchange',fullscreen);window.removeEventListener('resize',clamp);window.removeEventListener('assistant-settings',reset);});
async function save(clear=false){if(disposed)return;busy.value=true;try{await request('save',{...form.value,key:clear?'':form.value.key,clear});if(disposed)return;form.value.key='';const loaded=await request('settings');if(disposed)return;Object.assign(form.value,loaded);window.dispatchEvent(new Event('assistant-settings'));note.value=tr('components.assistant.saved');}catch(e){if(!disposed)note.value=String(e);}finally{if(!disposed)busy.value=false;}}
async function test(){if(disposed)return;busy.value=true;try{const result=await request<string>('test');if(!disposed)note.value=result;}catch(e){if(!disposed)note.value=String(e);}finally{if(!disposed)busy.value=false;}}
function ask(retry?:Turn){
 const q=retry?retry.q:question.value.trim(), image=retry?retry.picture:picture.value;
 if((!q&&!image)||capturing.value||attaching.value||disposed||(retry&&retry.state!=='failed'))return;
 const turn=retry??reactive<Turn>({id:++turnId,q,module:props.module,picture:image,usage:'',state:'queued'});
 if(!retry){turns.value.push(turn);question.value='';picture.value='';}
 turn.state='queued';turn.a=undefined;turn.error=undefined;turn.usage='';note.value='';
 pending.push(turn);
 void drain();
 composer.value?.focus();
}
async function drain(){
 if(draining)return;
 const currentDrain=++drainGen;
 draining=true;busy.value=true;
 try{
  while(pending.length&&!disposed&&currentDrain===drainGen){
   const turn=pending.shift()!,revision=epoch;
   turn.state='sending';busy.value=true;
   try{
    await nextTick();
    // Paint the message before handing its image to the host.
    await new Promise<void>(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve())));
    if(disposed||epoch!==revision)continue;
    const history=turns.value.slice(0,turns.value.indexOf(turn)).filter(t=>t.state==='answered').map(t=>t.q).slice(-3);
    const result=await request<Metered<Answer>>('chat',{
     module:turn.module,question:turn.q||tr('components.assistant.explain_with_image'),image:turn.picture,_meter:true,history,
    });
    if(disposed||epoch!==revision)continue;
    turn.usage=usageLabel(result.usage);
    if(result.error||!result.value)throw Error(result.error||tr('components.assistant.no_reply_retry'));
    turn.a=result.value;turn.state='answered';
   }catch(e){if(!disposed&&epoch===revision){turn.state='failed';turn.error=String(e);}}
  }
 }finally{if(currentDrain===drainGen){draining=false;if(!disposed)busy.value=false;}}
}
function attach(file?:File){
 if(!file||capturing.value||attaching.value||disposed)return;
 if(!['image/png','image/jpeg','image/webp'].includes(file.type)||file.size>2*1024*1024){
  note.value=tr('components.assistant.invalid_image_limit');return;
 }
 const reader=new FileReader(),revision=epoch;
 attaching.value=true;
 reader.onload=()=>{if(!disposed&&epoch===revision){picture.value=String(reader.result);note.value='';}};
 reader.onerror=()=>{if(!disposed&&epoch===revision)note.value=tr('components.assistant.image_read_failed');};
 reader.onloadend=()=>{if(!disposed&&epoch===revision)attaching.value=false;};
 reader.readAsDataURL(file);
}
function paste(e:ClipboardEvent){const file=Array.from(e.clipboardData?.files??[])[0];if(file){e.preventDefault();void attach(file);}}
let drag:{x:number;y:number;dx:number;dy:number}|undefined,moved=false;
function start(e:PointerEvent){(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,dx:x.value,dy:y.value};moved=false;}
function move(e:PointerEvent){if(!drag)return;const s=pageScale(),dx=(e.clientX-drag.x)/s,dy=(e.clientY-drag.y)/s;if(Math.hypot(dx,dy)>4)moved=true;if(moved){x.value=drag.dx+dx;y.value=drag.dy+dy;clamp();}}
</script>
<template><section v-if="settings" class="settings-card ai-settings"><h3>{{tr('components.assistant.title')}}</h3>
  <label class="remember-key"><input type="checkbox" v-model="assistantVisible">{{tr('components.assistant.show_floating_button')}}</label>
  <label>{{tr('components.assistant.vision_api_url')}}<input v-model.trim="form.url" placeholder="https://api.deepseek.com/chat/completions"></label>
  <label>{{tr('components.assistant.model')}}<input v-model.trim="form.model"></label>
  <label>{{tr('components.assistant.api_key')}}<input v-model.trim="form.key" type="password" autocomplete="off" :placeholder="tr(form.hasKey?'components.assistant.key_saved_placeholder':'components.assistant.key_input_placeholder')"></label>
  <label class="remember-key"><input type="checkbox" v-model="form.remember">{{tr('components.assistant.remember_key_dpapi')}}</label>
  <label>{{tr('components.assistant.knowledge_scope')}}<select v-model="knowledgeScope">
    <option value="manual">{{tr('components.assistant.scope_manual')}}</option>
    <option value="manual-bundled">{{tr('components.assistant.scope_manual_bundled')}}</option>
    <option value="code">{{tr('components.assistant.scope_code')}}</option>
    <option value="code-bundled">{{tr('components.assistant.scope_code_bundled')}}</option>
  </select></label>
  <div><button :disabled="busy" @click="save()">{{tr('components.assistant.save_settings')}}</button> <button :disabled="busy" @click="test">{{tr('components.assistant.test_vision')}}</button> <button :disabled="busy" @click="save(true)">{{tr('components.assistant.clear_key')}}</button></div>
  <p v-if="note" role="status">{{note}}</p>
  <div class="appearance-row">
    <img class="icon-preview" :src="avatar" alt="">
    <div><strong>{{tr('components.assistant.button_icon')}}</strong><div class="appearance-actions">
      <button :disabled="appearanceBusy" @click="avatarInput?.click()">{{tr('components.assistant.choose_icon_image')}}</button>
      <button v-if="customAvatar" :disabled="appearanceBusy" @click="updateAppearance('avatar')">{{tr('components.assistant.restore_app_icon')}}</button>
    </div></div>
    <input ref="avatarInput" hidden class="avatar-file" type="file" accept=".png,.jpg,.jpeg,.webp,.ico" @change="updateAppearance('avatar',$event)">
  </div>
  <div class="appearance-row">
    <div class="wall-preview"><img v-if="wallpaper" :src="wallpaper" alt=""><AppIcon v-else name="image"/></div>
    <div><strong>{{tr('components.assistant.chat_wallpaper')}}</strong><div class="appearance-actions">
      <button :disabled="appearanceBusy" @click="wallpaperInput?.click()">{{tr('components.assistant.choose_wallpaper_image')}}</button>
      <button v-if="wallpaper" :disabled="appearanceBusy" @click="updateAppearance('wallpaper')">{{tr('components.assistant.remove_wallpaper')}}</button>
    </div></div>
    <input ref="wallpaperInput" hidden class="wallpaper-file" type="file" accept="image/png,image/jpeg,image/webp" @change="updateAppearance('wallpaper',$event)">
  </div>
  <small v-if="appearanceError" role="alert">{{appearanceError}}</small>
</section>
<Teleport v-else :to="target">
  <button v-show="assistantVisible&&!capturing" type="button" class="ai-float" :style="{left:x+'px',top:y+'px'}" :aria-label="tr('components.assistant.drag_to_move_aria')" :aria-expanded="opened" :title="tr('components.assistant.title')"
    @pointerdown="start" @pointermove="move" @pointerup="drag=undefined" @pointercancel="drag=undefined"
    @click="if(!moved)opened=!opened;moved=false"><img :src="avatar" alt="" draggable="false"></button>
  <section v-if="opened" v-show="!capturing" class="ai-chat" role="dialog" :aria-label="tr('components.assistant.title')" data-background-surface @paste="paste"
    :style="{'--anchor-x':x+'px','--anchor-y':(y+50)+'px'}" @keydown.esc.stop="opened=false">
    <header class="chat-head">
      <img class="chat-avatar" :src="avatar" alt="">
      <strong>{{tr('components.assistant.title')}}</strong>
      <button type="button" :disabled="busy||(!turns.length&&!question&&!picture&&!note)" @click="reset">{{tr('components.assistant.clear_context')}}</button>
      <button class="dismiss" :aria-label="tr('components.assistant.collapse')" :title="tr('components.assistant.collapse')" @click="opened=false"><AppIcon name="close"/><span class="sr-only">{{tr('components.assistant.collapse')}}</span></button>
    </header>
    <div ref="historyPane" class="ai-history" :class="{'has-wallpaper':wallpaper}" :style="wallpaper?{backgroundImage:'linear-gradient(var(--wall-veil),var(--wall-veil)),url('+wallpaper+')'}:undefined">
      <div v-if="!turns.length&&!busy" class="chat-start">
        <AppIcon name="book"/><strong>{{tr('components.assistant.greeting')}}</strong>
        <div class="suggestions"><button @click="suggest(tr('components.assistant.suggest_usage'))">{{tr('components.assistant.suggest_usage')}}</button><button @click="suggest(tr('components.assistant.suggest_params_prompt'))">{{tr('components.assistant.suggest_params_label')}}</button></div>
      </div>
      <article v-for="turn in turns" :key="turn.id">
        <div class="user-message"><span v-if="turn.q">{{turn.q}}</span><img v-if="turn.picture" :src="turn.picture" :alt="tr('components.assistant.user_image_alt')"></div>
        <div v-if="turn.a" class="reply"><section v-for="(block,index) in turn.a.blocks?.length?turn.a.blocks:[{text:turn.a.answer,images:turn.a.images??[]}]" :key="index" class="answer-block">
          <div class="answer-markdown" v-html="renderAssistantMarkdown(block.text)"/>
          <figure v-for="image in block.images" :key="image.src"><img :src="image.src" :alt="image.caption"><figcaption>{{image.caption}}</figcaption></figure>
          </section>
          <button v-if="turn.a.chapter" class="source-link" @click="emit('source',turn.a.chapter,turn.a.figure)"><AppIcon name="book"/>{{tr('components.assistant.read_manual_source',{title:turn.a.title})}}</button>
          <small>{{turn.usage}}</small>
        </div>
        <p v-else-if="turn.state==='queued'" class="reply-queued" role="status">{{tr('components.assistant.queued_status')}}</p>
        <p v-else-if="turn.state==='sending'" class="reply-pending" role="status">{{tr('components.assistant.sending_status')}}</p>
        <div v-if="turn.state==='failed'" class="reply-error" role="alert"><p>{{turn.error}}</p><small v-if="turn.usage">{{turn.usage}}</small><button @click="ask(turn)">{{tr('components.assistant.retry')}}</button></div>
      </article>
    </div>
    <div class="composer">
      <div v-if="picture" class="attachment"><img class="attach-thumb" :src="picture" :alt="tr('components.assistant.pending_image_alt')"><button @click="picture=''">{{tr('components.assistant.remove')}}</button></div>
      <textarea ref="composer" v-model="question" :aria-label="tr('components.assistant.question_aria')" :placeholder="tr('components.assistant.question_placeholder')" @keydown.ctrl.enter.prevent="ask()"/>
      <div class="compose-actions"><span class="ai-upload"><button type="button" :disabled="capturing||attaching" @click="attachmentInput?.click()">{{tr('components.assistant.add_image')}}</button>
        <input ref="attachmentInput" hidden :disabled="capturing||attaching" type="file" accept="image/jpeg,image/png,image/webp" @change="attach(($event.target as HTMLInputElement).files?.[0]);($event.target as HTMLInputElement).value=''"></span>
        <button type="button" :disabled="capturing||attaching" :title="tr('components.assistant.capture_title')" @click="capture">{{tr('components.assistant.capture')}}</button>
        <button class="send primary" :disabled="capturing||attaching||(!question.trim()&&!picture)" title="Ctrl + Enter" @click="ask()">{{tr('components.assistant.send')}}<AppIcon name="arrow"/></button></div>
    </div>
    <small v-if="note" class="chat-error" role="status">{{note}}</small>
  </section>
</Teleport></template>
<style scoped>
.ai-settings,.ai-settings label{display:grid;gap:8px}.ai-settings{max-width:640px}
.ai-float,.ai-chat{position:fixed;z-index:10000;box-sizing:border-box;color:var(--text);background:var(--panel);border:1px solid var(--border)}
button.ai-float{width:44px;height:44px;padding:3px;border-radius:13px;touch-action:none;cursor:grab;box-shadow:0 3px 12px #0003;display:grid;place-items:center}
.ai-float:active{cursor:grabbing}.ai-float img,.chat-avatar{display:block;width:100%;height:100%;object-fit:contain;border-radius:9px;pointer-events:none}
.ai-chat{--chat-w:min(410px,calc(100vw / var(--page-scale,1) - 16px));--chat-h:min(465px,calc(100dvh / var(--page-scale,1) - 16px));width:var(--chat-w);height:var(--chat-h);left:clamp(8px,var(--anchor-x),calc(100vw / var(--page-scale,1) - var(--chat-w) - 8px));top:clamp(8px,var(--anchor-y),calc(100dvh / var(--page-scale,1) - var(--chat-h) - 8px));border-radius:17px;box-shadow:var(--shadow);display:flex;flex-direction:column;overflow:hidden;text-align:start;line-height:1.5}
.chat-head{display:flex;align-items:center;gap:10px;padding:12px 15px;border-bottom:1px solid var(--border);flex:none}.chat-head strong{margin-inline-end:auto}.chat-head .chat-avatar{width:34px;height:34px}.ai-chat button.dismiss{display:grid;place-items:center;width:32px;height:32px;padding:6px;background:transparent;border:0;box-shadow:none}.ai-chat svg{width:17px;height:17px;flex:none}
.ai-upload button,.attachment button{color:var(--muted);font-size:.85em;border:0;box-shadow:none;background:transparent}
.ai-history{flex:1;min-height:0;overflow:auto;padding:14px 16px;overscroll-behavior:contain;overflow-wrap:anywhere}
.chat-start{min-height:100%;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px}.chat-start>svg{width:27px;height:27px;color:var(--accent)}.suggestions{display:flex;gap:6px;flex-wrap:wrap;justify-content:center}.suggestions button{border-radius:14px;padding:4px 9px;font-size:.82em;background:var(--panel);color:var(--muted)}
.user-message{margin:2px 0 12px auto;width:fit-content;max-width:86%;padding:8px 12px;background:var(--selected);border-radius:13px 13px 3px 13px;white-space:pre-wrap}.ai-history img{display:block;max-width:100%;max-height:190px;object-fit:contain;border-radius:7px}.ai-history figure{margin:9px 0}.reply{margin:0 0 18px}.reply small,.reply details,.reply figcaption{font-size:.8em;color:var(--muted)}.source-link{display:inline-flex;align-items:center;gap:5px;margin:5px 0}.answer-markdown :deep(:first-child){margin-top:0}.answer-markdown :deep(pre){overflow:auto}
.composer{margin:0 12px 12px;padding:8px;border:1px solid var(--border);border-radius:12px;background:var(--app);flex:none}.composer:focus-within{border-color:var(--accent)}.composer textarea{display:block;box-sizing:border-box;width:100%;min-height:52px;resize:none;padding:5px 6px;background:transparent;color:var(--text);border:0;outline:0;box-shadow:none;font:inherit}.compose-actions,.attachment{display:flex;align-items:center;gap:8px}.compose-actions{justify-content:space-between}.send{display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border-radius:9px}.attach-thumb{width:42px;height:42px;object-fit:cover;border-radius:6px}.chat-error{color:var(--danger);margin:0 14px 8px;overflow-wrap:anywhere}.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
</style>
<style scoped>
.ai-settings .remember-key{display:flex;align-items:center;gap:8px}
.appearance-row{display:flex;align-items:center;gap:14px;padding-block:12px 6px;border-top:1px solid var(--border)}
.appearance-actions{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
.icon-preview,.wall-preview{width:54px;height:54px;flex:none;border-radius:10px;object-fit:contain}
.wall-preview{display:grid;place-items:center;background:var(--app);color:var(--muted);border:1px solid var(--border);overflow:hidden}
.wall-preview img{width:100%;height:100%;object-fit:cover}
.wall-preview svg{width:20px;height:20px}
.has-wallpaper{--wall-veil:color-mix(in srgb,var(--panel) 48%,transparent);background-size:cover;background-position:center}
.has-wallpaper :is(.reply,.reply-pending,.reply-queued,.reply-error,.chat-start>strong),.has-wallpaper>p{background:var(--panel);padding:6px 10px;border-radius:8px}
.reply-pending,.reply-queued{color:var(--muted);margin:0 0 18px}.reply-error{color:var(--danger);margin:0 0 18px}.reply-error p{margin-block:0 .4rem}.reply-error small{display:block;font-size:.8em}
</style>
