<script setup lang="ts">
import {webSettingsError,retryWebSettings} from '../state/web-settings.ts';
import {installBackgroundAppearance} from '../state/background.ts';
import { ref,computed,watch,onMounted,onUnmounted,nextTick,defineAsyncComponent,h } from 'vue';
import { groups,groupIcons,modules as registeredModules,isModuleId,type ModuleId } from './registry.ts';
import { MODULE_DESCRIPTORS,closeModalCopy,statusBarText,storageStatusText,navGroupsForSidebar,runModuleSaveOnClose,saveAllModulesBeforeLeave,type ModuleSaveHost } from './module-descriptors.ts';
import { host,workspace,states,saveDraft } from '../state/workspace.ts';
import { stop } from '../state/audio.ts';
import ModuleFrame from '../components/ModuleFrame.vue';
import WebModuleSeal from '../components/WebModuleSeal.vue';
import HelpPage from './HelpPage.vue';
import AssistantPanel from '../components/AssistantPanel.vue';
import StorageSettings from '../components/StorageSettings.vue';
import IconSettings from '../components/IconSettings.vue';
import AudioSettings from '../components/AudioSettings.vue';
import AnnouncementsPanel from '../components/AnnouncementsPanel.vue';
import {useWorkbenchAnnouncements} from './use-announcements.ts';
import {loadAuditionSettings} from '../state/audition.ts';
import {applicationIcon as logo,homeIconScale} from '../state/app-icon.ts';
import {storageAvailable} from '../platform/storage.ts';
import UpdatePanel from '../components/UpdatePanel.vue';
import FeedbackPanel from '../components/FeedbackPanel.vue';
import {officialWebsite} from '../platform/feedback-profile.ts';
import FeedbackNotice from '../components/FeedbackNotice.vue';
import UpdateNotice from '../components/UpdateNotice.vue';
import {onUpdatePrepareClose,onUpdateCloseCancelled,replyUpdateClose,type UpdateCheck} from '../platform/updates.ts';
import {captureOwner} from '../platform/capture-lease.ts';
import {moduleHelpTarget,isModuleHelpLabel} from '../manual/help-navigation.ts';
import {manualIntroduction} from './manual-project.ts';
import type {ManualTarget} from '../manual/types.ts';
import FontLicenses from '../components/FontLicenses.vue';
import '../design/buttons.css';
import {installButtonAppearance} from '../state/buttons.ts';
import {installWaveformAppearance} from '../state/waveform-color.ts';
import {vResizablePanels} from '../layout/resizablePanels.ts';
import {integratedTitlebar,desktopMaximized,desktopWindowAction} from '../platform/desktop.ts';
import AudioTransport from '../components/AudioTransport.vue';
import AppIcon from '../components/AppIcon.vue';
import ModalDialog from '../components/ModalDialog.vue';
import MethodReferences from '../components/MethodReferences.vue';
import WorkspaceView from './WorkspaceView.vue';
import version from '../version.json';
import VocalTractPage from '../modules/vocal-tract/VocalTractPage.vue';
import ParameterEstimationPage from '../modules/parameter-estimation/ParameterEstimationPage.vue';
import ParameterDisplayPage from '../modules/parameter-display/ParameterDisplayPage.vue';
import EggAnalysisPage from '../modules/egg-analysis/EggAnalysisPage.vue';
import PitchManipulationPage from '../modules/pitch-manipulation/PitchManipulationPage.vue';
import LpcSpectrumPage from '../modules/lpc-spectrum/LpcSpectrumPage.vue';
import AnnotationPage from '../modules/annotation/AnnotationPage.vue';
import Spec2WavPage from '../modules/spectrogram-to-audio/Spec2WavPage.vue';
import ModuleStatus from '../components/ModuleStatus.vue';
import {m01State,saveM01,forgetM01} from '../modules/parameter-estimation/store.ts';
import {dirty} from '../modules/parameter-estimation/state.ts';
import {previewFiles,type ResearchContext} from '../platform/research.ts';
import {desktopFiles} from '../platform/desktop.ts';
import {installWebFeedback} from '../platform/feedback-web.ts';
import FontSettings from '../components/FontSettings.vue';
import LanguageSwitch from '../components/LanguageSwitch.vue';
import {tr,message,messageRef} from '../i18n/index.ts';
import {localized,uiErrorMessage} from '../modules/module-localization.ts';
import {selectFontOwner} from '../state/fonts.ts';
import {installPageZoom} from '../state/pageZoom.ts';
import {installDesktopViewport} from '../state/desktop-viewport.ts';
import AppearanceSettings from '../components/AppearanceSettings.vue';
import {installPalettes,normalizePalette,normalizeMode,type ThemeMode} from '../state/appearance.ts';

const asyncPage=(loader:()=>Promise<any>,loadingKey:Parameters<typeof tr>[0],errorKey:Parameters<typeof tr>[0])=>defineAsyncComponent({loader,loadingComponent:{setup:()=>()=>h(ModuleStatus,{kind:'loading',message:tr(loadingKey)})},errorComponent:{setup:()=>()=>h(ModuleStatus,{kind:'error',message:tr(errorKey)})}});
const PerceptionPage=asyncPage(()=>import('../modules/perception/PerceptionPage.vue'),'workbench.loading_perceptual_experiments','workbench.experiment_resources_could_not_be_loaded_check_the_connection');
const RecordingPage=asyncPage(()=>import('../modules/recording/RecordingPage.vue'),'workbench.loading_the_recording_workspace','workbench.the_recording_workspace_could_not_be_loaded_reopen_this');
const IpaPlusPage=asyncPage(()=>import('../modules/ipa-plus/IpaPlusPage.vue'),'workbench.loading_ipa_chart_plus','workbench.the_symbol_and_font_resources_could_not_be_loaded');
const LipExtractionPage=asyncPage(()=>import('../modules/lip-extraction/LipExtractionPage.vue'),'workbench.loading_lip_tracking','workbench.the_lip_tracking_page_could_not_be_loaded_restart');
const MandarinIpaPage=asyncPage(()=>import('../modules/mandarin-ipa/MandarinIpaPage.vue'),'workbench.loading_chinese_to_ipa_transcription','workbench.chinese_to_ipa_transcription_could_not_be_loaded_check');
const GeolinguisticsPage=defineAsyncComponent(()=>import('../modules/geolinguistics/GeolinguisticsPage.vue'));
const PaperReadingPage=defineAsyncComponent(()=>import('../modules/paper-reading/PaperReadingPage.vue'));
const PhonologyInductionPage=defineAsyncComponent(()=>import('../modules/phonology-induction/PhonologyInductionPage.vue'));
const MfaAlignmentPage=defineAsyncComponent(()=>import('../modules/mfa/MfaAlignmentPage.vue'));
const SpeechSynthesisPage=defineAsyncComponent(()=>import('../modules/speech-synthesis/SpeechSynthesisPage.vue'));
const PhonationSynthesisPage=defineAsyncComponent(()=>import('../modules/phonation-synthesis/PhonationSynthesisPage.vue'));
const MediaConverterPage=defineAsyncComponent(()=>import('../modules/media-converter/MediaConverterPage.vue'));

const modules=registeredModules;
const m02Page=ref<{save:()=>boolean}>();
const m03Page=ref<{save:()=>boolean}>();
const m04Page=ref<{save:()=>boolean}>();
const m05Page=ref<{save:()=>Promise<boolean>}>();const m05Dirty=ref(false);
const m06Page=ref<{save:()=>Promise<boolean>;hasPendingSave:()=>boolean;discardPendingSave:()=>void}>();
const m07Page=ref<{save:()=>boolean}>();
const m08Page=ref<{save:()=>boolean}>();
const m09Page=ref<{save:()=>boolean}>();
const m10Dirty=ref(false);
const m11Page=ref<{save:()=>boolean}>();const m11Dirty=ref(false);
const m12Page=ref<{save:()=>Promise<boolean>}>();
const m13Page=ref<{save:()=>boolean}>();const m13Dirty=ref(false);
const m14Page=ref<{save:()=>boolean}>();const m14Dirty=ref(false);
const m15Page=ref<{save:()=>Promise<boolean>;updateBlocked:()=>boolean}>();const m15Dirty=ref(false),m15Focus=ref(false);
const m16Page=ref<{save:()=>Promise<boolean>;beforeClose:()=>Promise<boolean>;isRecording:()=>boolean}>();const m16Dirty=ref(false),m16Recording=ref(false);
const m17Page=ref<{save:()=>Promise<boolean>}>();const m17Dirty=ref(false);
const m19Page=ref<InstanceType<typeof GeolinguisticsPage>>();const m19Dirty=ref(false);
const settingsPage=ref<{save:()=>Promise<boolean>}>(),settingsDirty=ref(false);
function recordingChanged(value:boolean){m16Recording.value=value;if(value)stop();}

installPalettes();
installButtonAppearance();
installWaveformAppearance();
installPageZoom();
installBackgroundAppearance();
{const scale=host.projects.read<unknown>('homeIconScale',100);homeIconScale.value=typeof scale==='number'&&Number.isFinite(scale)?Math.max(50,Math.min(300,Math.round(scale))):100;}

const props=defineProps<{research?:ResearchContext}>();const emit=defineEmits<{leaveProject:[]}>();
const defaultContext:ResearchContext={key:'local:M01',get label(){return desktopFiles?tr('workbench.local_folder'):tr('workbench.local_preview');},files:desktopFiles??previewFiles()};
const researchContext=computed(()=>props.research??defaultContext);
let releaseDesktopViewport:(()=>void)|undefined;
onMounted(()=>{if(researchContext.value.files.kind==='server')releaseDesktopViewport=installDesktopViewport();});
onUnmounted(()=>releaseDesktopViewport?.());
let releaseWebFeedback:(()=>void)|undefined;
watch(()=>researchContext.value.ownerId,owner=>{releaseWebFeedback?.();releaseWebFeedback=researchContext.value.files.kind==='server'&&owner?installWebFeedback(owner,()=>props.research?.files.feedbackCsrf?.()??''):undefined;},{immediate:true});
onUnmounted(()=>releaseWebFeedback?.());
watch(()=>props.research?.ownerId,owner=>{loadAuditionSettings();void selectFontOwner(owner);},{immediate:true});

const previewKey=(id:string)=>props.research?researchContext.value.key.replace(/:M01$/,':'+id):id;
const m01=computed(()=>m01State(researchContext.value.key));
const settingsSections=localized(()=>[{id:'appearance',label:tr('workbench.appearance')},{id:'fonts',label:tr('workbench.fonts')},{id:'icons',label:tr('workbench.icons')},{id:'audio',label:tr('workbench.audio')},{id:'storage',label:tr('workbench.local_storage_and_automatic_cleanup')},...(host.kind==='desktop'?[{id:'assistant',label:tr('workbench.ai_assistant')} as const]:[])] as const);
const settingsSection=ref<(typeof settingsSections)[number]['id']>('appearance');
function navigateSettings(event:KeyboardEvent,index:number){
 const offset=event.key==='ArrowRight'?1:event.key==='ArrowLeft'?-1:0;
 if(!offset&&event.key!=='Home'&&event.key!=='End')return;
 event.preventDefault();
 const next=event.key==='Home'?0:event.key==='End'?settingsSections.length-1:(index+offset+settingsSections.length)%settingsSections.length;
 settingsSection.value=settingsSections[next]!.id;
 (event.currentTarget as HTMLElement).parentElement?.querySelectorAll<HTMLButtonElement>('[role=tab]')[next]?.focus();
}
const tabTitle=(id:string)=>id==='home'?tr('workbench.home'):id==='converter'?tr('modules.media-converter.title'):id==='settings'?tr('workbench.settings'):id==='help'?tr('workbench.user_guide'):modules.find(m=>m.id===id)?.title??id;

const moduleDirty=(id:string)=>{
 if(id==='settings')return settingsDirty.value;
 if(!isModuleId(id))return !!states[previewKey(id)]?.dirty;
 const source=MODULE_DESCRIPTORS[id].dirtySource;
 if(source==='none')return false;
 if(source==='m01')return dirty(m01.value);
 if(source==='workspace')return !!states[previewKey(id)]?.dirty;
 if(source==='workspace_or_pending')return !!states[previewKey(id)]?.dirty||!!m06Page.value?.hasPendingSave();
 if(id==='M16')return m16Dirty.value||m16Recording.value;
 if(id==='M19')return m19Dirty.value;
 if(id==='M17')return m17Dirty.value;
 if(id==='M05')return m05Dirty.value;
 if(id==='M11')return m11Dirty.value;
 if(id==='M15')return m15Dirty.value;
 if(id==='M14')return m14Dirty.value;
 if(id==='M13')return m13Dirty.value;
 return id==='M10'?m10Dirty.value:false;
};

const initialModule=modules.find(m=>location.hash==='#'+m.id)?.id;
const active=ref(initialModule??'home'),tabs=ref<string[]>(initialModule?['home',initialModule]:['home']),query=ref('');
const narrowMedia=matchMedia('(max-width:900px)'),narrow=ref(narrowMedia.matches);
const narrowExpanded=ref(false),wideCollapsed=ref(host.projects.read('collapsed',false));
const collapsed=computed({
 get:()=>narrow.value?!narrowExpanded.value:wideCollapsed.value,
 set:(value:boolean)=>{if(narrow.value)narrowExpanded.value=!value;else wideCollapsed.value=value;},
});
function updateSidebarWidth(){narrow.value=narrowMedia.matches;narrowExpanded.value=false;}
narrowMedia.addEventListener('change',updateSidebarWidth);
onUnmounted(()=>narrowMedia.removeEventListener('change',updateSidebarWidth));
const theme=ref<ThemeMode>(normalizeMode(host.projects.read('theme','system')));
const palette=ref(normalizePalette(host.projects.read('palette',null)));
const system=matchMedia('(prefers-color-scheme: dark)');
const applyTheme=()=>{if(m15Focus.value)return;document.documentElement.dataset.palette=palette.value;document.documentElement.dataset.theme=theme.value==='system'?(system.matches?'dark':'light'):theme.value;};
watch(m15Focus,v=>{if(!v)applyTheme();});
watch([theme,palette],()=>{applyTheme();host.projects.write('theme',theme.value);host.projects.write('palette',palette.value);},{immediate:true});watch(wideCollapsed,v=>host.projects.write('collapsed',v));
system.addEventListener('change',applyTheme);onUnmounted(()=>system.removeEventListener('change',applyTheme));

const storedRecent=host.projects.read<unknown>('recent',[]);const recent=ref((Array.isArray(storedRecent)?storedRecent:[]).filter(id=>modules.some(m=>m.id===id)).slice(0,5));
const current=computed(()=>modules.find(m=>m.id===active.value));
const visible=computed(()=>modules.filter(m=>(m.title+' '+m.description+' '+m.id).toLowerCase().includes(query.value.trim().toLowerCase())));
const navModules=computed(()=>collapsed.value?modules:visible.value);
const sidebarGroups=computed(()=>navGroupsForSidebar(groups,modules,navModules.value,collapsed.value));
function searchKey(event:KeyboardEvent){
 if(event.isComposing||event.keyCode===229||!query.value)return;
 if(event.key==='Escape'){
  event.preventDefault();event.stopPropagation();query.value='';return;
 }
 const first=sidebarGroups.value[0]?.items[0];
 if(!first||!query.value.trim())return;
 if(event.key==='ArrowDown'){
  event.preventDefault();
  document.querySelector<HTMLButtonElement>(`#tool-sidebar button[data-module-id="${first.id}"]`)?.focus();
 }else if(event.key==='Enter'&&visible.value.length===1){
  event.preventDefault();open(first.id);
  void nextTick(()=>document.getElementById('tab-'+first.id)?.focus());
 }
}
const unknownTab=computed(()=>active.value!=='home'&&active.value!=='settings'&&active.value!=='help'&&active.value!=='converter'&&!isModuleId(active.value));
const showGlobalTransport=computed(()=>!!current.value&&MODULE_DESCRIPTORS[current.value.id].usesGlobalTransport);
const statusText=computed(()=>statusBarText(current.value?.id,researchContext.value.files.kind==='server'));
const storageText=computed(()=>storageStatusText(active.value,!!props.research));

const manualTarget=ref<ManualTarget>(),manualRequest=ref(0),manualOrigin=ref<string>();
function openManual(moduleId?:string,targetId?:string){if(m15Focus.value)return;manualOrigin.value=moduleId&&modules.some(m=>m.id===moduleId)?moduleId:undefined;manualTarget.value=moduleHelpTarget(moduleId,targetId,manualIntroduction(host.kind));manualRequest.value++;open('help');}
function contextualHelp(event:MouseEvent){const button=event.target instanceof Element?event.target.closest('button'):null;if(current.value&&button&&!button.disabled&&(button.dataset.action==='module-help'||isModuleHelpLabel(button.textContent??''))){event.preventDefault();event.stopPropagation();openManual(current.value.id);}}
function openAssistantSource(chapterId:string,targetId:string){manualOrigin.value=current.value?.id;manualTarget.value={chapterId,targetId};manualRequest.value++;open('help');}
function returnFromManual(){if(manualOrigin.value)open(manualOrigin.value);}

const modal=ref(''),closing=ref(''),notice=messageRef(''),closingBusy=ref(false);const referencesId=ref<string|undefined>();
const closeDialog=computed(()=>closing.value?closeModalCopy(closing.value,!!m06Page.value?.hasPendingSave(),modules.find(m=>m.id===closing.value)?.title??''):null);

const updateCheck=ref<UpdateCheck>();
const updateClosing=ref(''),updateReady=ref(false);
const {items:announcementItems,automatic:automaticAnnouncement,center:announcementCenter,ready:announcementsReady,unreadIds:unreadAnnouncementIds,open:openAnnouncements,close:closeAnnouncements,action:announcementAction}=useWorkbenchAnnouncements({appVersion:version.app_version,isDesktop:host.kind==='desktop',active,modal,closing,closingBusy,updateClosing,m16Recording,m15Focus,isBlocked:()=>!!captureOwner()||!!m15Page.value?.updateBlocked()});
function cancelClose(){closing.value='';if(updateClosing.value){replyUpdateClose(updateClosing.value,false);updateClosing.value='';updateReady.value=false;}}
function continueUpdateClose(){
 if(!updateClosing.value||closingBusy.value||updateReady.value)return;
 const next=tabs.value.find(id=>moduleDirty(id));
 if(next){active.value=next;closing.value=next;return;}
 stop();updateReady.value=true;replyUpdateClose(updateClosing.value,true);
}
const stopUpdateClose=onUpdatePrepareClose(token=>{
 if(captureOwner()||m16Recording.value||m15Focus.value||m15Page.value?.updateBlocked()){
  replyUpdateClose(token,false,tr('workbench.stop_recording_or_finish_the_perceptual_experiment_before_exiting'));return;
 }
 if(closing.value||closingBusy.value||updateClosing.value){replyUpdateClose(token,false,tr('workbench.resolve_the_current_save_dialog_before_exiting'));return;}
 updateClosing.value=token;updateReady.value=false;modal.value='';continueUpdateClose();
});
const stopUpdateCancel=onUpdateCloseCancelled(token=>{if(updateClosing.value===token){updateClosing.value='';updateReady.value=false;closing.value='';}});
watch([closing,closingBusy],()=>{if(updateClosing.value&&!closing.value&&!closingBusy.value)void nextTick(continueUpdateClose);});
onUnmounted(()=>{if(updateClosing.value)replyUpdateClose(updateClosing.value,false);stopUpdateClose();stopUpdateCancel();});

function open(id:string){
 if(m15Focus.value)return;stop();
 narrowExpanded.value=false;
 if(!tabs.value.includes(id))tabs.value.push(id);
 active.value=id;
 void nextTick(()=>document.getElementById('tab-'+id)?.scrollIntoView({block:'nearest',inline:'nearest'}));
 if(isModuleId(id)){
  if(MODULE_DESCRIPTORS[id].usesWorkspace)workspace(previewKey(id));
  recent.value=[id,...recent.value.filter(x=>x!==id)].slice(0,5);
  host.projects.write('recent',recent.value);
 }
}
function resetDirtyFlag(id:string){
 if(id==='M16'){m16Dirty.value=false;m16Recording.value=false;}
 else if(id==='M17')m17Dirty.value=false;
 else if(id==='M19')m19Dirty.value=false;
 else if(id==='settings')settingsDirty.value=false;
 else if(id==='M05')m05Dirty.value=false;
 else if(id==='M11')m11Dirty.value=false;
 else if(id==='M15'){m15Dirty.value=false;m15Focus.value=false;}
 else if(id==='M14')m14Dirty.value=false;
 else if(id==='M13')m13Dirty.value=false;
 else if(id==='M10')m10Dirty.value=false;
}
function remove(id:string){
 stop();resetDirtyFlag(id);
 const index=tabs.value.indexOf(id);tabs.value=tabs.value.filter(x=>x!==id);
 if(id==='M01')forgetM01(researchContext.value.key);
 else if(isModuleId(id)&&MODULE_DESCRIPTORS[id].usesWorkspace)delete states[previewKey(id)];
 if(active.value===id)active.value=tabs.value[Math.max(0,index-1)];
 closing.value='';void nextTick(()=>document.getElementById('tab-'+active.value)?.focus());
}

function pageRefFor(id:ModuleId|'settings'){
 switch(id){
  case 'M02':return m02Page.value;case 'M03':return m03Page.value;case 'M04':return m04Page.value;
  case 'M05':return m05Page.value;case 'M06':return m06Page.value;case 'M07':return m07Page.value;
  case 'M08':return m08Page.value;case 'M09':return m09Page.value;case 'M11':return m11Page.value;
  case 'M12':return m12Page.value;case 'M13':return m13Page.value;case 'M14':return m14Page.value;
  case 'M15':return m15Page.value;case 'M16':return m16Page.value;case 'M17':return m17Page.value;
  case 'M19':return m19Page.value;case 'settings':return settingsPage.value;default:return undefined;
 }
}
function createSaveHost():ModuleSaveHost{
 return {
  isDirty:id=>moduleDirty(id),
  saveM01:()=>saveM01(researchContext.value.key),
  m01DrawerOpen:()=>!!m01.value.drawer,
  saveFallbackDraft:id=>saveDraft(previewKey(id)),
  savePage:id=>pageRefFor(id)?.save(),
  beforeClosePage:()=>m16Page.value?.beforeClose(),
  hasMountedPage:id=>!!pageRefFor(id),
  cancelClose,
  setNotice:value=>{notice.value=value;},
 };
}

async function finishRecordingClose(){
 if(closingBusy.value)return;
 closingBusy.value=true;notice.value='';
 try{if(await runModuleSaveOnClose('M16',createSaveHost()))remove('M16');}
 finally{closingBusy.value=false;}
}
function close(id:string){
 notice.value='';
 if(isModuleId(id)&&MODULE_DESCRIPTORS[id].alwaysRunBeforeClose){closing.value=id;if(!moduleDirty(id))void finishRecordingClose();return;}
 if(moduleDirty(id))closing.value=id;else remove(id);
}
async function discardClose(){
 if(closing.value==='M16'){await finishRecordingClose();return;}
 if(closing.value==='M06'){try{m06Page.value?.discardPendingSave();}catch(error){notice.value=error instanceof Error?uiErrorMessage(error):message('workbench.unsaved_results_are_still_available_return_to_the_tool');return;}}
 remove(closing.value);
}
async function saveClose(){
 if(!closing.value||closingBusy.value)return;
 const target=closing.value;
 if(target==='M16'){await finishRecordingClose();return;}
 closingBusy.value=true;notice.value='';
 try{if(await runModuleSaveOnClose(target,createSaveHost()))remove(target);}
 finally{closingBusy.value=false;}
}
async function leaveProject(){
 if(closingBusy.value||m15Focus.value)return;
 closingBusy.value=true;
 try{if(await saveAllModulesBeforeLeave(createSaveHost()))emit('leaveProject');}
 finally{closingBusy.value=false;}
}

function refs(id?:string){referencesId.value=id;modal.value='references';}
function titleDrag(event:PointerEvent){if(event.button===0&&!(event.target as HTMLElement).closest('button,input,a,[role=separator]'))desktopWindowAction('move');}
function titleDoubleClick(event:MouseEvent){if(!(event.target as HTMLElement).closest('button,input,a'))desktopWindowAction('maximize');}
function tabKey(event:KeyboardEvent){let n=tabs.value.indexOf(active.value);if(event.key==='ArrowRight')n=(n+1)%tabs.value.length;else if(event.key==='ArrowLeft')n=(n-1+tabs.value.length)%tabs.value.length;else if(event.key==='Home')n=0;else if(event.key==='End')n=tabs.value.length-1;else return;event.preventDefault();open(tabs.value[n]);void nextTick(()=>document.getElementById('tab-'+active.value)?.focus());}
function beforeUnload(event:BeforeUnloadEvent){if(dirty(m01.value)||tabs.value.some(id=>moduleDirty(id))){event.preventDefault();event.returnValue='';}}
onMounted(()=>window.addEventListener('beforeunload',beforeUnload));onUnmounted(()=>window.removeEventListener('beforeunload',beforeUnload));
const modalTitle=computed(()=>({update:updateCheck.value?.candidate?tr('workbench.a_new_version_is_available'):tr('workbench.check_for_updates'),about:tr('workbench.about_phonetictoolbox'),feedback:tr('workbench.feedback'),references:tr('workbench.software_and_academic_acknowledgements'),'font-license':tr('workbench.bundled_font_licenses')}[modal.value]||''));
</script>
<template>
<p v-if="webSettingsError" role="alert" class="web-settings-error">{{webSettingsError}} <button @click="retryWebSettings().catch(()=>{})">{{tr('workbench.retry_saving')}}</button></p>
<p v-if="notice&&!(closing&&closeDialog)" role="alert" class="web-settings-error">{{notice}} <button type="button" @click="notice=''">×</button></p>
<a href="#main-content" class="skip-link">{{tr('workbench.skip_to_workspace')}}</a>
<div class="app-shell" :class="{collapsed,'integrated-titlebar':integratedTitlebar}" :inert="updateReady" v-resizable-panels="{key:research?.ownerId?'server:'+research.ownerId+':navigation':'navigation',center:'.main-shell',centerMin:540,disabled:collapsed||narrow,panels:[{selector:'.sidebar',side:'left',label:tr('workbench.tool_navigation'),initial:224,min:184,max:360}]}">
<aside id="tool-sidebar" class="sidebar" :aria-label="tr('workbench.tool_navigation')">
<div v-if="host.kind!=='desktop'||integratedTitlebar" class="brand" @pointerdown="integratedTitlebar&&titleDrag($event)" @dblclick="integratedTitlebar&&titleDoubleClick($event)">
<img :src="logo" :alt="tr('workbench.phonetictoolbox_application_icon')"/>
<span>PhoneticToolbox<small>{{tr('workbench.a_phonetics_research_toolbox')}}</small>
</span>
</div>
<div class="sidebar-search-row">
<label class="search-box">
<AppIcon name="search"/>
<input v-model="query" type="search" :aria-label="tr('workbench.search_tools')" :placeholder="tr('workbench.search_tools_56')" @keydown="searchKey"/>
</label>
<button type="button" class="sidebar-toggle" :aria-label="collapsed?tr('workbench.expand_sidebar'):tr('workbench.collapse_sidebar')" :title="collapsed?tr('workbench.expand_sidebar'):tr('workbench.collapse_sidebar')" :aria-expanded="!collapsed" aria-controls="tool-sidebar" @click="collapsed=!collapsed">
<span aria-hidden="true">{{collapsed?'›':'‹'}}</span>
</button>
</div>
<nav>
<button class="nav-item" :class="{selected:active==='home'}" :aria-current="active==='home'?'page':undefined" :aria-label="tr('workbench.home')" :title="tr('workbench.home')" @click="open('home')">
<AppIcon name="home"/>
<span>{{tr('workbench.home')}}</span>
</button>
<button class="nav-item" :class="{selected:active==='converter'}" :aria-current="active==='converter'?'page':undefined" :aria-label="tr('modules.media-converter.title')" :title="tr('modules.media-converter.title')" @click="open('converter')">
<AppIcon name="convert"/>
<span>{{tr('modules.media-converter.title')}}</span>
</button>
<section v-for="entry in sidebarGroups" :key="entry.group" class="nav-group">
<h2>{{entry.group}}</h2>
<button v-for="m in entry.items" :key="m.id" :data-module-id="m.id" class="nav-item" :class="{selected:active===m.id}" :aria-current="active===m.id?'page':undefined" :aria-label="m.title" :title="m.title" @click="open(m.id)">
<AppIcon :name="m.icon"/>
<span>{{m.title}}</span>
</button>
</section>
<p v-if="!collapsed&&!visible.length" class="empty-small" role="status">{{tr('workbench.no_matching_tools')}}</p>
</nav>
<div class="sidebar-bottom">
<button type="button" class="announcement-entry" :title="tr('workbench.announcements')" @click="openAnnouncements"><AppIcon name="info"/><span>{{tr('workbench.announcements')}}</span><small v-if="unreadAnnouncementIds.length" :aria-label="tr('workbench.unread_announcements')">{{unreadAnnouncementIds.length}}</small></button>
<div class="utility-grid">
<button v-for="[key,label,icon] in [['settings',tr('workbench.settings'),'settings'],['help',tr('workbench.user_guide'),'book'],['about',tr('workbench.about'),'info'],['update',tr('workbench.check_for_updates'),'update']]" :key="key" :title="label" @click="key==='help'?openManual(current?.id):key==='settings'?open(key):modal=key">
<AppIcon :name="icon"/>
<span>{{label}}</span>
</button>
</div>
</div>
</aside>
<div class="main-shell" @pointerdown.capture="narrowExpanded=false" @focusin="narrowExpanded=false">
<header class="topbar" @pointerdown="integratedTitlebar&&titleDrag($event)" @dblclick="integratedTitlebar&&titleDoubleClick($event)">
<div class="workspace-tabs" role="tablist" :aria-label="tr('workbench.workspace_tabs')">
<div v-for="id in tabs" :key="id" class="tab-wrap" :class="{active:active===id}">
<button :id="'tab-'+id" role="tab" :aria-selected="active===id" :tabindex="active===id?0:-1" aria-controls="main-content" @click="open(id)" @keydown="tabKey">
<AppIcon v-if="id==='home'" name="home"/>{{tabTitle(id)}}<span v-if="moduleDirty(id)" :aria-label="tr('workbench.unsaved')">•</span>
</button>
<button v-if="id!=='home'" class="tab-close" :aria-label="tr('workbench.close')+tabTitle(id)" @click="close(id)">
<AppIcon name="close"/>
</button>
</div>
</div>
<button v-if="research" class="project-return primary" :title="tr('workbench.download_results_manage_files_and_storage')+research.label" :disabled="closingBusy" @click="leaveProject"><AppIcon name="folder"/><span>{{tr('workbench.files_and_storage')}}</span></button>
<button v-if="m16Recording" class="host-badge recording-indicator" :aria-label="tr('workbench.recording_in_progress_return_to_recording')" @click="open('M16')">{{tr('workbench.recording')}}</button>
<span v-if="!research" class="host-badge">{{host.kind==='desktop'?tr('workbench.local_desktop'):tr('workbench.browser_preview')}}</span>
<LanguageSwitch/>
<div v-if="integratedTitlebar" class="window-controls" :aria-label="tr('workbench.window_controls')">
<button :aria-label="tr('workbench.minimize_window')" @click="desktopWindowAction('minimize')"><span aria-hidden="true">─</span></button>
<button :aria-label="desktopMaximized?tr('workbench.restore_window'):tr('workbench.maximize_window')" @click="desktopWindowAction('maximize')"><svg viewBox="0 0 16 16" aria-hidden="true"><path v-if="desktopMaximized" d="M5 3h8v8M3 5h8v8H3z"/><rect v-else x="3" y="3" width="10" height="10"/></svg></button>
<button class="window-close" :aria-label="tr('workbench.close_window')" @click="desktopWindowAction('close')"><AppIcon name="close"/></button>
</div>
</header>
<main id="main-content" :class="{'pane-home':active==='home','pane-manual':active==='help','pane-workspace':isModuleId(active)}" tabindex="-1" role="tabpanel" :aria-labelledby="'tab-'+active" @click.capture="contextualHelp">
<div v-if="active==='home'" class="home-page">
<header class="welcome">
<div class="welcome-copy">
<img :src="logo" alt="" :style="{'--home-icon-scale':homeIconScale/100}"/>
<div>
<p class="eyebrow">PHONETIC TOOLBOX {{version.app_version}}</p>
<h1>{{tr('workbench.start_here')}}</h1>
<p>{{tr('workbench.choose_a_tool_to_analyze_synthesize_and_experiment_with')}}</p>
</div>
</div>
<button class="home-credits" @click="refs()">{{tr('workbench.software_and_academic_acknowledgements')}}</button>
</header>
<button class="guide-banner converter-banner" @click="open('converter')">
<AppIcon name="convert"/>
<span>{{tr('modules.media-converter.home_entry_title')}}<strong>{{tr('modules.media-converter.home_entry_desc')}}</strong></span>
<span>{{tr('modules.media-converter.home_entry_action')}}</span>
</button>
<div class="section-title">
<h2>{{tr('workbench.all_tools')}}</h2>
</div>
<div class="tool-groups">
<section v-for="(group,index) in groups" :key="group" class="tool-group" :class="'group-'+index">
<header>
<AppIcon :name="groupIcons[index]"/>
<h2>{{group}}</h2>
</header>
<button v-for="m in modules.filter(m=>m.group===index)" :key="m.id" :data-module-id="m.id" @click="open(m.id)">
<AppIcon :name="m.icon"/>
<span>
<strong>{{m.title}}</strong>
<small>{{m.description}}</small>
</span>
<AppIcon name="arrow"/>
</button>
</section>
</div>
<section class="recent-panel">
<div class="section-title">
<h2>
<AppIcon name="clock"/>{{tr('workbench.recently_used')}}</h2>
<span>{{tr('workbench.tools_opened_on_this_device')}}</span>
</div>
<div v-if="!recent.length" class="recent-empty">
<AppIcon name="file"/>
<span>{{tr('workbench.no_recent_tools_yet')}}</span>
<small>{{tr('workbench.tools_you_open_will_appear_here_as_shortcuts')}}</small>
</div>
<div v-else class="recent-list">
<button v-for="id in recent" :key="id" @click="open(id)">
<AppIcon :name="modules.find(m=>m.id===id)?.icon"/>{{modules.find(m=>m.id===id)?.title}}<AppIcon name="arrow"/>
</button>
</div>
</section>
<button class="guide-banner" @click="openManual()">
<AppIcon name="help"/>
<span>{{tr('workbench.first_time_here')}}<strong>{{tr('workbench.learn_the_basics_of_the_workspace')}}</strong>
</span>
<span>{{tr('workbench.open_help')}}</span>
</button>
</div>
<WorkspaceView v-else-if="unknownTab" :module-id="active" @home="open('home')"/>
<ParameterEstimationPage v-if="tabs.includes('M01')" v-show="active==='M01'" :key="researchContext.key" :context="researchContext" :active="active==='M01'" @references="refs('M01')" @help="openManual('M01')"/>
<ParameterDisplayPage v-if="tabs.includes('M02')" v-show="active==='M02'" ref="m02Page" :key="researchContext.key+':M02'" :active="active==='M02'" :context="researchContext" :state-key="previewKey('M02')" @references="refs('M02')" @help="openManual('M02')" @close="close('M02')"/>
<AnnotationPage v-if="tabs.includes('M12')" v-show="active==='M12'" ref="m12Page" :key="researchContext.key+':M12'" :active="active==='M12'" :context="researchContext" :state-key="previewKey('M12')" @references="refs('M12')" @help="openManual('M12')" @close="close('M12')"/>
<EggAnalysisPage v-if="tabs.includes('M03')" v-show="active==='M03'" ref="m03Page" :key="researchContext.key+':M03'" :active="active==='M03'" :context="researchContext" :state-key="previewKey('M03')" @references="refs('M03')" @close="close('M03')"/>
<PhonationSynthesisPage v-if="tabs.includes('M07')" v-show="active==='M07'" ref="m07Page" :key="researchContext.key+':M07'" :active="active==='M07'" :context="researchContext" :state-key="previewKey('M07')" @references="refs('M07')"/>
<SpeechSynthesisPage v-if="tabs.includes('M06')" v-show="active==='M06'" ref="m06Page" :key="researchContext.key+':M06'" :active="active==='M06'" :context="researchContext" :state-key="previewKey('M06')" @references="refs('M06')"/>
<PitchManipulationPage v-if="tabs.includes('M08')" v-show="active==='M08'" ref="m08Page" :key="researchContext.key+':M08'" :active="active==='M08'" :context="researchContext" :state-key="previewKey('M08')" @references="refs('M08')"/>
<LpcSpectrumPage v-if="tabs.includes('M04')" v-show="active==='M04'" ref="m04Page" :key="researchContext.key+':M04'" :active="active==='M04'" :context="researchContext" :state-key="previewKey('M04')" @references="refs('M04')" @help="openManual('M04')" @close="close('M04')"/>
<Spec2WavPage ref="m09Page" v-if="tabs.includes('M09')" v-show="active==='M09'" :key="researchContext.key+':M09'" :context="researchContext" :active="active==='M09'" :state-key="previewKey('M09')" @references="refs('M09')" @help="openManual('M09')" @close="close('M09')"/>
<LipExtractionPage v-if="tabs.includes('M05')" v-show="active==='M05'" ref="m05Page" :key="researchContext.key+':M05'" :state-key="previewKey('M05')" :port="researchContext.files?.m05" :active="active==='M05'" @references="refs('M05')" @dirty="m05Dirty=$event"/>
<WebModuleSeal v-if="tabs.includes('M11') && researchContext.files.kind==='server'" v-show="active==='M11'" sealed :title="tr('workbench.mfa_forced_alignment')" :reason="tr('workbench.online_alignment_is_not_currently_available_because_of_server')" @help="openManual('M11')"><MfaAlignmentPage :context="researchContext" :state-key="previewKey('M11')" :active="false" presentation-only/></WebModuleSeal>
<MfaAlignmentPage v-if="tabs.includes('M11') && researchContext.files.kind!=='server'" v-show="active==='M11'" ref="m11Page" :key="researchContext.key+':M11'" :state-key="previewKey('M11')" :context="researchContext" :active="active==='M11'" @references="refs('M11')" @dirty="m11Dirty=$event"/>
<PhonologyInductionPage v-if="tabs.includes('M14')" v-show="active==='M14'" ref="m14Page" :key="researchContext.key+':M14'" :state-key="previewKey('M14')" :context="researchContext" :active="active==='M14'" @references="refs('M14')" @dirty="m14Dirty=$event"/>
<MandarinIpaPage v-if="tabs.includes('M13')" v-show="active==='M13'" ref="m13Page" :key="researchContext.key+':M13'" :state-key="previewKey('M13')" @references="refs('M13')" @help="openManual('M13')" @dirty="m13Dirty=$event"/>
<RecordingPage v-if="tabs.includes('M16')" v-show="active==='M16'" ref="m16Page" :key="researchContext.key" :context="researchContext" :state-key="research ? previewKey('M16') : 'local:M16'" :active="active==='M16'" @dirty="m16Dirty=$event" @recording="recordingChanged" @references="refs('M16')" @help="openManual('M16')"/>
<GeolinguisticsPage v-if="tabs.includes('M19')" v-show="active==='M19'" ref="m19Page" :key="researchContext.key+':M19'" :state-key="previewKey('M19')" :active="active==='M19'" @dirty="m19Dirty=$event" @references="refs('M19')" @help="openManual('M19')"/>
<PaperReadingPage v-if="tabs.includes('M18')" v-show="active==='M18'" :key="researchContext.key+':M18'" :state-key="previewKey('M18')" :port="researchContext.files.papers" :active="active==='M18'" @help="openManual('M18')"/>
<IpaPlusPage v-if="tabs.includes('M17')" v-show="active==='M17'" ref="m17Page" :key="previewKey('M17')" :state-key="research ? previewKey('M17') : 'local:M17'" :active="active==='M17'" @dirty="m17Dirty=$event" @references="refs('M17')"/>
<PerceptionPage v-if="tabs.includes('M15')" v-show="active==='M15'" ref="m15Page" :key="previewKey('M15')" :storage-scope="research ? previewKey('M15') : undefined" :active="active==='M15'" @dirty="m15Dirty=$event" @focus="m15Focus=$event" @references="refs('M15')"/>
<VocalTractPage :key="researchContext.key+':M10'" :context="researchContext" :state-key="previewKey('M10')" v-if="tabs.includes('M10')" v-show="active==='M10'" :active="active==='M10'" @references="refs('M10')" @help="openManual('M10')" @close="close('M10')" @dirty="m10Dirty=$event"/>
<ModuleFrame v-if="tabs.includes('settings')" v-show="active==='settings'" :label="tr('workbench.workspace_settings')" class="settings-page">
<div class="settings-navigation" role="tablist" :aria-label="tr('workbench.settings_categories')">
<button v-for="(section,index) in settingsSections" :id="'settings-tab-'+section.id" :key="section.id" type="button" role="tab" :aria-selected="settingsSection===section.id" :aria-controls="'settings-panel-'+section.id" :tabindex="settingsSection===section.id?0:-1" @click="settingsSection=section.id" @keydown="navigateSettings($event,index)">{{section.label}}</button>
</div>
<div id="settings-panel-appearance" v-show="settingsSection==='appearance'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-appearance" tabindex="0"><AppearanceSettings v-model:mode="theme" v-model:palette="palette"/></div>
<div id="settings-panel-fonts" v-show="settingsSection==='fonts'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-fonts" tabindex="0"><FontSettings ref="settingsPage" @dirty="settingsDirty=$event"/></div>
<div id="settings-panel-icons" v-show="settingsSection==='icons'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-icons" tabindex="0"><IconSettings :active="settingsSection==='icons'"/></div>
<div v-if="settingsSection==='assistant'" id="settings-panel-assistant" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-assistant" tabindex="0"><AssistantPanel settings/></div>
<div id="settings-panel-audio" v-show="settingsSection==='audio'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-audio" tabindex="0"><AudioSettings/></div>
<div id="settings-panel-storage" v-show="settingsSection==='storage'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-storage" tabindex="0"><StorageSettings v-if="storageAvailable"/><p v-else class="settings-card muted" role="status">{{tr('workbench.local_storage_management_and_automatic_cleanup_are_available_in')}}</p></div>
</ModuleFrame>
<HelpPage v-if="tabs.includes('help')" v-show="active==='help'" :active="active==='help'" :target="manualTarget" :request-key="manualRequest" :playback-allowed="!m16Recording&&!m15Focus" :return-label="manualOrigin?tr('workbench.return_to')+tabTitle(manualOrigin):undefined" @return-tool="returnFromManual"/>
<MediaConverterPage v-if="tabs.includes('converter')" v-show="active==='converter'" :key="researchContext.key+':converter'" :context="researchContext" :active="active==='converter'"/>
</main>
<AssistantPanel v-if="host.kind==='desktop'&&!m15Focus" :module="active" @source="openAssistantSource"/>
<div v-if="showGlobalTransport&&current" class="global-transport">
<AudioTransport :state="current.id==='M01'?m01.wave:workspace(previewKey(current.id))" :active="true"/>
</div>
<div class="statusbar">
<span><span class="status-dot"/>{{statusText}}</span>
<span>{{storageText}}</span>
</div>
</div>
</div>
<ModalDialog v-if="closing&&closeDialog" :variant="research?'confirm':undefined" :title="closeDialog.title" :close-disabled="closingBusy" @close="cancelClose">
<p>{{closeDialog.body}}</p>
<p v-if="closeDialog.extraBody">{{closeDialog.extraBody}}</p>
<p v-if="notice" role="alert">{{notice}}</p>
<template #footer>
<button :disabled="closingBusy" @click="cancelClose">{{tr('workbench.cancel_closing')}}</button>
<button v-if="closeDialog.showDiscard" :disabled="closingBusy" @click="discardClose">{{closeDialog.discardLabel}}</button>
<button class="primary" :disabled="closingBusy" @click="saveClose">{{closingBusy?tr('workbench.saving'):closeDialog.saveLabel}}</button>
</template>
</ModalDialog>
<AnnouncementsPanel v-if="automaticAnnouncement||announcementCenter" :items="automaticAnnouncement?[automaticAnnouncement]:announcementItems" :automatic="!!automaticAnnouncement" :loading="!announcementsReady" :unread-ids="unreadAnnouncementIds" @close="closeAnnouncements" @action="announcementAction"/>
<UpdateNotice v-if="!m15Focus&&!m16Recording" @checked="updateCheck=$event" @open="modal='update'"/>
<FeedbackNotice v-if="!m15Focus&&!m16Recording" @open="modal='feedback'"/>
<ModalDialog v-if="modal" :title="modalTitle" :wide="modal==='references'||modal==='update'||modal==='feedback'" :variant="modal==='update'?'update':modal==='feedback'?'feedback':undefined" @close="modal=''">
<template v-if="modal==='update'">
<UpdatePanel :initial-result="updateCheck" @checked="updateCheck=$event"/>
</template>
<template v-else-if="modal==='about'">
<div class="about-brand">
<img :src="logo" :alt="tr('workbench.application_icon')"/>
<h3>PhoneticToolbox {{version.app_version}}</h3>
</div>
<p>{{tr('workbench.a_research_workspace_for_speech_analysis_synthesis_annotation_and')}}</p>
<p class="muted">{{tr('workbench.interface_preview_shared_frontend_and_scientific_core_each_tool')}}</p>
<div class="about-actions">
<a :href="officialWebsite" target="_blank" rel="noopener noreferrer" class="about-website primary">{{tr('workbench.official_website')}}</a>
<button class="primary" @click="modal='feedback'">{{tr('workbench.feedback')}}</button>
<button class="primary" @click="refs()">{{tr('workbench.software_and_academic_acknowledgements')}}</button>
<button class="primary" @click="modal='font-license'">{{tr('workbench.bundled_font_licenses')}}</button>
</div>
</template>
<FeedbackPanel v-else-if="modal==='feedback'" :account-linked="researchContext.files.kind==='server'"/>
<FontLicenses v-else-if="modal==='font-license'"/>
<MethodReferences v-else-if="modal==='references'" :module-id="referencesId"/>
</ModalDialog>
</template>
<style scoped>
.announcement-entry{display:flex;align-items:center;gap:10px;width:100%;padding:9px 12px;margin-bottom:8px;border:1px solid var(--border);border-radius:var(--radius);background:var(--panel);color:var(--text);text-align:left}.announcement-entry svg{width:18px;height:18px;flex:none}.announcement-entry small{margin-left:auto;min-width:20px;text-align:center;border-radius:12px;background:var(--selected);color:var(--accent)}.app-shell.collapsed .announcement-entry{position:relative}.app-shell.collapsed .announcement-entry span{display:none}.app-shell.collapsed .announcement-entry small{position:absolute;top:5px;right:5px;min-width:7px;width:7px;height:7px;padding:0;font-size:0;overflow:hidden}
@media(max-width:720px){.app-shell.collapsed .announcement-entry{justify-content:center;padding:7px}}
.web-settings-error{position:fixed;bottom:12px;left:50%;transform:translateX(-50%);z-index:1200;max-width:calc(100vw - 32px);padding:10px 16px;border:1px solid var(--danger);border-radius:6px;background:var(--panel);color:var(--text);box-shadow:var(--shadow);}
.about-website.primary{background:var(--accent);border-color:var(--accent);color:var(--on-accent)}
.about-website.primary:hover{background:var(--accent);color:var(--on-accent);filter:brightness(.94)}
:global(html[data-button-style=plain]) .about-website.primary{background:var(--panel);color:var(--text);border-color:var(--border);filter:none}
:global(html[data-button-style=plain]) .about-website.primary:hover{border-color:var(--accent)}
.recording-indicator {color:var(--danger,#b63838);border:1px solid currentColor;border-radius:6px;background:var(--panel);white-space:nowrap;cursor:pointer;}
.pane-manual{overflow:hidden;display:flex;flex-direction:column;min-height:0}
.pane-manual>:deep(.manual-reader){flex:1;min-height:0}
.module-manual-entry{flex:none;min-height:28px;padding:4px 8px;margin-bottom:6px;font-size:.857143rem}
@media(max-width:700px){.module-manual-entry{max-width:64px;overflow:hidden;font-size:0}.module-manual-entry svg{width:16px;height:16px}}
</style>
