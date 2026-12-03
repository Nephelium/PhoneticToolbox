<script setup lang="ts">
import {webSettingsError,retryWebSettings} from '../state/web-settings.ts';
import {installBackgroundAppearance} from '../state/background.ts';
import { ref,computed,watch,onMounted,onUnmounted,nextTick } from 'vue';import { groups,modules as registeredModules } from './registry.ts';import { host,workspace,states,saveDraft } from '../state/workspace.ts';import { stop } from '../state/audio.ts';
import ModuleFrame from '../components/ModuleFrame.vue';
import WebModuleSeal from '../components/WebModuleSeal.vue';
import HelpPage from './HelpPage.vue';
import StorageSettings from '../components/StorageSettings.vue';
import IconSettings from '../components/IconSettings.vue';
import AudioSettings from '../components/AudioSettings.vue';
import AnnouncementsPanel from '../components/AnnouncementsPanel.vue';
import {announcements,announcementPlatform,type Announcement} from '../platform/announcements.ts';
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
import AudioTransport from '../components/AudioTransport.vue';import AppIcon from '../components/AppIcon.vue';import ModalDialog from '../components/ModalDialog.vue';import MethodReferences from '../components/MethodReferences.vue';import WorkspaceView from './WorkspaceView.vue';import version from '../version.json';
import VocalTractPage from '../modules/vocal-tract/VocalTractPage.vue';
import ParameterEstimationPage from '../modules/parameter-estimation/ParameterEstimationPage.vue';
import ParameterDisplayPage from '../modules/parameter-display/ParameterDisplayPage.vue';
import EggAnalysisPage from '../modules/egg-analysis/EggAnalysisPage.vue';
import PitchManipulationPage from '../modules/pitch-manipulation/PitchManipulationPage.vue';
import LpcSpectrumPage from '../modules/lpc-spectrum/LpcSpectrumPage.vue';
import AnnotationPage from '../modules/annotation/AnnotationPage.vue';
import Spec2WavPage from '../modules/spectrogram-to-audio/Spec2WavPage.vue';
import {defineAsyncComponent,h} from 'vue';
import ModuleStatus from '../components/ModuleStatus.vue';
const PerceptionPage=defineAsyncComponent({loader:()=>import('../modules/perception/PerceptionPage.vue'),loadingComponent:{setup:()=>()=>h(ModuleStatus,{kind:'loading',message:tr('workbench.loading_perceptual_experiments')})},errorComponent:{setup:()=>()=>h(ModuleStatus,{kind:'error',message:tr('workbench.experiment_resources_could_not_be_loaded_check_the_connection')})}});
const m15Page=ref<{save:()=>Promise<boolean>;updateBlocked:()=>boolean}>();const m15Dirty=ref(false),m15Focus=ref(false);
const RecordingPage=defineAsyncComponent({loader:()=>import('../modules/recording/RecordingPage.vue'),loadingComponent:{setup:()=>()=>h(ModuleStatus,{kind:'loading',message:tr('workbench.loading_the_recording_workspace')})},errorComponent:{setup:()=>()=>h(ModuleStatus,{kind:'error',message:tr('workbench.the_recording_workspace_could_not_be_loaded_reopen_this')})}});
const GeolinguisticsPage=defineAsyncComponent(()=>import('../modules/geolinguistics/GeolinguisticsPage.vue'));
const m19Page=ref<InstanceType<typeof GeolinguisticsPage>>(),m19Dirty=ref(false);
const modules=registeredModules;
const PaperReadingPage=defineAsyncComponent(()=>import('../modules/paper-reading/PaperReadingPage.vue'));
const IpaPlusPage=defineAsyncComponent({loader:()=>import('../modules/ipa-plus/IpaPlusPage.vue'),loadingComponent:{setup:()=>()=>h(ModuleStatus,{kind:'loading',message:tr('workbench.loading_ipa_chart_plus')})},errorComponent:{setup:()=>()=>h(ModuleStatus,{kind:'error',message:tr('workbench.the_symbol_and_font_resources_could_not_be_loaded')})}});
const m16Page=ref<{save:()=>Promise<boolean>;beforeClose:()=>Promise<boolean>;isRecording:()=>boolean}>();
const m17Page=ref<{save:()=>Promise<boolean>}>();
const m16Dirty=ref(false),m16Recording=ref(false),m17Dirty=ref(false);
function recordingChanged(value:boolean){m16Recording.value=value;if(value)stop();}
const PhonologyInductionPage=defineAsyncComponent(()=>import('../modules/phonology-induction/PhonologyInductionPage.vue'));
const m14Page=ref<{save:()=>boolean}>();const m14Dirty=ref(false);
const LipExtractionPage=defineAsyncComponent({loader:()=>import('../modules/lip-extraction/LipExtractionPage.vue'),loadingComponent:{setup:()=>()=>h(ModuleStatus,{kind:'loading',message:tr('workbench.loading_lip_tracking')})},errorComponent:{setup:()=>()=>h(ModuleStatus,{kind:'error',message:tr('workbench.the_lip_tracking_page_could_not_be_loaded_restart')})}});
const m05Page=ref<{save:()=>Promise<boolean>}>();const m05Dirty=ref(false);
const MfaAlignmentPage=defineAsyncComponent(()=>import('../modules/mfa/MfaAlignmentPage.vue'));
const m11Page=ref<{save:()=>boolean}>();const m11Dirty=ref(false);
const MandarinIpaPage=defineAsyncComponent({
  loader:()=>import('../modules/mandarin-ipa/MandarinIpaPage.vue'),
  loadingComponent:{setup:()=>()=>h(ModuleStatus,{kind:'loading',message:tr('workbench.loading_chinese_to_ipa_transcription')})},
  errorComponent:{setup:()=>()=>h(ModuleStatus,{kind:'error',message:tr('workbench.chinese_to_ipa_transcription_could_not_be_loaded_check')})},
});
import {m01State,saveM01,forgetM01} from '../modules/parameter-estimation/store.ts';
import {dirty} from '../modules/parameter-estimation/state.ts';
import {previewFiles,type ResearchContext} from '../platform/research.ts';
import {desktopFiles} from '../platform/desktop.ts';
import {installWebFeedback} from '../platform/feedback-web.ts';
import FontSettings from '../components/FontSettings.vue';
import LanguageSwitch from '../components/LanguageSwitch.vue';
import LanguageSettings from '../components/LanguageSettings.vue';
import AiAssistantBubble from '../components/AiAssistantBubble.vue';
import AiSettings from '../components/AiSettings.vue';
import {tr,message,messageRef,locale,setLocale,isAppLocale} from '../i18n/index.ts';
import {
  aiState,
  disposeAiStore,
  initAiStore,
  syncCurrentContextToDesktop,
} from '../ai/store.ts';
import {setAppStateProvider} from '../ai/context-collector.ts';
import {setAppControlCallbacks} from '../ai/action-executor.ts';
import {localized,uiErrorMessage} from '../modules/module-localization.ts';
import {selectFontOwner} from '../state/fonts.ts';
import {installPageZoom} from '../state/pageZoom.ts';
import {installDesktopViewport} from '../state/desktop-viewport.ts';
import AppearanceSettings from '../components/AppearanceSettings.vue';
import {installPalettes,normalizePalette,normalizeMode,type ThemeMode} from '../state/appearance.ts';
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
const m10Dirty=ref(false);
const settingsPage=ref<{save:()=>Promise<boolean>}>(),settingsDirty=ref(false);
const settingsSections=localized(()=>[{id:'language',label:tr('common.language.label')},{id:'appearance',label:tr('workbench.appearance')},{id:'fonts',label:tr('workbench.fonts')},{id:'icons',label:tr('workbench.icons')},{id:'audio',label:tr('workbench.audio')},{id:'ai',label:tr('ai-assistant.settings_tab')},{id:'storage',label:tr('workbench.local_storage_and_automatic_cleanup')}] as const);
const settingsSection=ref<(typeof settingsSections)[number]['id']>('appearance');
function openSettingsAi(){settingsSection.value='ai';open('settings');}
function navigateSettings(event:KeyboardEvent,index:number){
 const offset=event.key==='ArrowRight'?1:event.key==='ArrowLeft'?-1:0;
 if(!offset&&event.key!=='Home'&&event.key!=='End')return;
 event.preventDefault();
 const next=event.key==='Home'?0:event.key==='End'?settingsSections.length-1:(index+offset+settingsSections.length)%settingsSections.length;
 settingsSection.value=settingsSections[next]!.id;
 (event.currentTarget as HTMLElement).parentElement?.querySelectorAll<HTMLButtonElement>('[role=tab]')[next]?.focus();
}
const tabTitle=(id:string)=>id==='home'?tr('workbench.home'):id==='settings'?tr('workbench.settings'):id==='help'?tr('workbench.user_guide'):modules.find(m=>m.id===id)?.title??id;
const m03Page=ref<{save:()=>boolean}>();
const SpeechSynthesisPage=defineAsyncComponent(()=>import('../modules/speech-synthesis/SpeechSynthesisPage.vue'));
const PhonationSynthesisPage=defineAsyncComponent(()=>import('../modules/phonation-synthesis/PhonationSynthesisPage.vue'));
const m07Page=ref<{save:()=>boolean}>();
const m06Page=ref<{save:()=>Promise<boolean>;hasPendingSave:()=>boolean;discardPendingSave:()=>void}>();
const m08Page=ref<{save:()=>boolean}>();
const m09Page=ref<{save:()=>boolean}>();
const m04Page=ref<{save:()=>boolean}>();
const m12Page=ref<{save:()=>Promise<boolean>}>();
const m02Page=ref<{save:()=>boolean}>();
const m13Page=ref<{save:()=>boolean}>();
const m13Dirty=ref(false);
const moduleDirty=(id:string)=>id==='settings'?settingsDirty.value:id==='M16'?m16Dirty.value||m16Recording.value:id==='M19'?m19Dirty.value:id==='M17'?m17Dirty.value:id==='M05'?m05Dirty.value:id==='M11'?m11Dirty.value:id==='M15'?m15Dirty.value:id==='M14'?m14Dirty.value:id==='M13'?m13Dirty.value:id==='M10'?m10Dirty.value:id==='M01'?dirty(m01.value):id==='M06'?!!states[previewKey(id)]?.dirty||!!m06Page.value?.hasPendingSave():!!states[previewKey(id)]?.dirty;
const initialModule=modules.find(m=>location.hash==='#'+m.id)?.id;
const active=ref(initialModule??'home'),tabs=ref<string[]>(initialModule?['home',initialModule]:['home']),query=ref('');const collapsed=ref(host.projects.read('collapsed',false));
const theme=ref<ThemeMode>(normalizeMode(host.projects.read('theme','system')));
const palette=ref(normalizePalette(host.projects.read('palette',null)));
const system=matchMedia('(prefers-color-scheme: dark)');
const applyTheme=()=>{if(m15Focus.value)return;document.documentElement.dataset.palette=palette.value;document.documentElement.dataset.theme=theme.value==='system'?(system.matches?'dark':'light'):theme.value;};
watch(m15Focus,v=>{if(!v)applyTheme();});
watch([theme,palette],()=>{applyTheme();host.projects.write('theme',theme.value);host.projects.write('palette',palette.value);},{immediate:true});watch(collapsed,v=>host.projects.write('collapsed',v));
system.addEventListener('change',applyTheme);onUnmounted(()=>system.removeEventListener('change',applyTheme));
const storedRecent=host.projects.read<unknown>('recent',[]);const recent=ref((Array.isArray(storedRecent)?storedRecent:[]).filter(id=>modules.some(m=>m.id===id)).slice(0,5));
const current=computed(()=>modules.find(m=>m.id===active.value));const visible=computed(()=>modules.filter(m=>(m.title+' '+m.description+' '+m.id).toLowerCase().includes(query.value.trim().toLowerCase())));
const manualTarget=ref<ManualTarget>(),manualRequest=ref(0),manualOrigin=ref<string>();
function openManual(moduleId?:string,targetId?:string){if(m15Focus.value)return;manualOrigin.value=moduleId&&modules.some(m=>m.id===moduleId)?moduleId:undefined;manualTarget.value=moduleHelpTarget(moduleId,targetId,manualIntroduction(host.kind));manualRequest.value++;open('help');}
function contextualHelp(event:MouseEvent){const button=event.target instanceof Element?event.target.closest('button'):null;if(current.value&&button&&!button.disabled&&(button.dataset.action==='module-help'||isModuleHelpLabel(button.textContent??''))){event.preventDefault();event.stopPropagation();openManual(current.value.id);}}
function returnFromManual(){if(manualOrigin.value)open(manualOrigin.value);}
const modal=ref(''),closing=ref(''),notice=messageRef(''),closingBusy=ref(false);const referencesId=ref<string|undefined>();
const announcementService=announcements(version.app_version,announcementPlatform(host.kind==='desktop',navigator.userAgent));
const announcementItems=ref<Announcement[]>([]),automaticAnnouncement=ref<Announcement>(),announcementCenter=ref(false),announcementsReady=ref(false),announcementRevision=ref(0);
const unreadAnnouncementIds=computed(()=>{void announcementRevision.value;return announcementItems.value.filter(item=>!announcementService.isRead(item.id)).map(item=>item.id);});
let announcementClaiming=false,announcementMounted=false,announcementTimer:ReturnType<typeof setTimeout>|undefined,announcementObserver:MutationObserver|undefined,unsubscribeAnnouncements:(()=>void)|undefined;
function announcementTaskSafe(){return active.value==='home'&&!modal.value&&!closing.value&&!closingBusy.value&&!updateClosing.value&&!m16Recording.value&&!m15Focus.value&&!captureOwner()&&!m15Page.value?.updateBlocked()&&!document.hidden;}
function stopAnnouncementWaiters(){announcementObserver?.disconnect();clearTimeout(announcementTimer);announcementTimer=undefined;}
function announcementCandidate(){return announcementMounted&&active.value==='home'&&!document.hidden&&!automaticAnnouncement.value&&!announcementCenter.value&&announcementsReady.value&&unreadAnnouncementIds.value.length>0&&announcementService.automaticAvailable;}
function waitForAnnouncementSafety(){
 if(!announcementCandidate())return;
 if(document.querySelector('dialog[open],[aria-modal="true"]')){announcementObserver??=new MutationObserver(()=>void checkAnnouncements());announcementObserver.observe(document.body,{childList:true,subtree:true,attributes:true,attributeFilter:['open','aria-modal']});}
 if(captureOwner()||m15Page.value?.updateBlocked())announcementTimer=setTimeout(()=>void checkAnnouncements(),750);
}
async function checkAnnouncements(){
 if(!announcementMounted)return;
 stopAnnouncementWaiters();
 if(automaticAnnouncement.value&&!announcementTaskSafe()){automaticAnnouncement.value=undefined;announcementService.release();}
 if(announcementClaiming||!announcementCandidate())return;
 if(!announcementTaskSafe()||document.querySelector('dialog[open],[aria-modal="true"]')){waitForAnnouncementSafety();return;}
 announcementClaiming=true;
 try{const item=await announcementService.claimNext();if(!item)return;if(!announcementMounted||!announcementTaskSafe()||announcementCenter.value||document.querySelector('dialog[open],[aria-modal="true"]')){announcementService.release();return;}automaticAnnouncement.value=item;}
 finally{announcementClaiming=false;waitForAnnouncementSafety();}
}
function refreshAnnouncements(){announcementItems.value=announcementService.items;announcementsReady.value=announcementService.ready;announcementRevision.value++;void checkAnnouncements();}
function closeAnnouncements(){const ids=automaticAnnouncement.value?[automaticAnnouncement.value.id]:announcementItems.value.map(item=>item.id);automaticAnnouncement.value=undefined;announcementCenter.value=false;announcementService.acknowledge(ids);}
function announcementAction(id:string){announcementService.acknowledge([id]);if(automaticAnnouncement.value?.id===id)automaticAnnouncement.value=undefined;}
function openAnnouncements(){if(m15Focus.value)return;announcementCenter.value=true;stopAnnouncementWaiters();refreshAnnouncements();}
function announcementPageHidden(){automaticAnnouncement.value=undefined;announcementService.release();stopAnnouncementWaiters();}
function announcementStorageChanged(event:StorageEvent){if(event.key?.startsWith('ptb.v3.announcements.'))refreshAnnouncements();}
onMounted(()=>{
 announcementMounted=true;unsubscribeAnnouncements=announcementService.subscribe(refreshAnnouncements);refreshAnnouncements();void announcementService.load();
 window.addEventListener('storage',announcementStorageChanged);window.addEventListener('pagehide',announcementPageHidden);window.addEventListener('pageshow',refreshAnnouncements);document.addEventListener('visibilitychange',refreshAnnouncements);
});
watch([active,modal,closing,closingBusy,m16Recording,m15Focus],()=>void checkAnnouncements(),{flush:'post'});
onUnmounted(()=>{announcementMounted=false;unsubscribeAnnouncements?.();stopAnnouncementWaiters();window.removeEventListener('storage',announcementStorageChanged);window.removeEventListener('pagehide',announcementPageHidden);window.removeEventListener('pageshow',refreshAnnouncements);document.removeEventListener('visibilitychange',refreshAnnouncements);announcementService.release();});
const updateCheck=ref<UpdateCheck>();
const updateClosing=ref(''),updateReady=ref(false);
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
function open(id:string){if(m15Focus.value)return;stop();if(!tabs.value.includes(id))tabs.value.push(id);active.value=id;void nextTick(()=>document.getElementById('tab-'+id)?.scrollIntoView({block:'nearest',inline:'nearest'}));if(modules.some(m=>m.id===id)){if(!['M01','M16','M17','M18','M19'].includes(id))workspace(previewKey(id));recent.value=[id,...recent.value.filter(x=>x!==id)].slice(0,5);host.projects.write('recent',recent.value);}}
function remove(id:string){stop();if(id==='M16'){m16Dirty.value=false;m16Recording.value=false;}if(id==='M17')m17Dirty.value=false;if(id==='M19')m19Dirty.value=false;if(id==='settings')settingsDirty.value=false;if(id==='M05')m05Dirty.value=false;if(id==='M11')m11Dirty.value=false;if(id==='M15'){m15Dirty.value=false;m15Focus.value=false;}if(id==='M14')m14Dirty.value=false;if(id==='M13')m13Dirty.value=false;if(id==='M10')m10Dirty.value=false;const index=tabs.value.indexOf(id);tabs.value=tabs.value.filter(x=>x!==id);if(id==='M01')forgetM01(researchContext.value.key);else if(modules.some(m=>m.id===id))delete states[previewKey(id)];if(active.value===id)active.value=tabs.value[Math.max(0,index-1)];closing.value='';void nextTick(()=>document.getElementById('tab-'+active.value)?.focus());}
async function finishRecordingClose(){
 if(closingBusy.value)return;
 closingBusy.value=true;notice.value='';
 try{if((!m16Page.value&&!moduleDirty('M16'))||await m16Page.value?.beforeClose())remove('M16');else notice.value=message('workbench.the_recording_or_project_has_not_been_saved_return');}
 catch(error){notice.value=error instanceof Error?uiErrorMessage(error):message('workbench.the_recording_could_not_be_saved_this_page_remains');}
 finally{closingBusy.value=false;}
}
function close(id:string){notice.value='';if(id==='M16'){closing.value=id;if(!moduleDirty(id))void finishRecordingClose();return;}if(moduleDirty(id))closing.value=id;else remove(id);}
async function discardClose(){if(closing.value==='M16'){await finishRecordingClose();return;}if(closing.value==='M06'){try{m06Page.value?.discardPendingSave();}catch(error){notice.value=error instanceof Error?uiErrorMessage(error):message('workbench.unsaved_results_are_still_available_return_to_the_tool');return;}}remove(closing.value);}

async function saveClose(){if(closing.value==='M19'){if(closingBusy.value)return;closingBusy.value=true;try{if(await m19Page.value?.save())remove('M19');else notice.value=message('workbench.the_map_project_has_not_been_saved_retry_or');}finally{closingBusy.value=false;}return;}if(closing.value==='M09'){cancelClose();return;}if(closing.value==='M16'){await finishRecordingClose();return;}if(closing.value==='M17'){if(closingBusy.value)return;closingBusy.value=true;try{if(await m17Page.value?.save())remove('M17');else notice.value=message('workbench.the_symbol_draft_could_not_be_saved_your_text');}catch(error){notice.value=error instanceof Error?uiErrorMessage(error):message('workbench.the_symbol_draft_could_not_be_saved');}finally{closingBusy.value=false;}return;}if(closing.value==='settings'){if(closingBusy.value)return;closingBusy.value=true;try{if(await settingsPage.value?.save())remove('settings');else notice.value=message('workbench.the_font_settings_could_not_be_applied_your_settings');}finally{closingBusy.value=false;}return;}if(closing.value==='M07'){if(m07Page.value?.save())remove('M07');else notice.value=message('workbench.the_phonation_continuum_draft_has_not_been_saved_complete');return;}if(closing.value==='M05'){if(closingBusy.value)return;closingBusy.value=true;try{if(await m05Page.value?.save())remove('M05');else notice.value=message('workbench.the_recording_or_results_have_not_been_saved_return');}finally{closingBusy.value=false;}return;}if(closing.value==='M11'){if(m11Page.value?.save())remove('M11');else notice.value=message('workbench.the_mfa_settings_have_not_been_saved_wait_for');return;}if(closing.value==='M15'){if(closingBusy.value)return;closingBusy.value=true;try{if(await m15Page.value?.save())remove('M15');else notice.value=message('workbench.pause_the_experiment_save_the_project_and_export_the');}finally{closingBusy.value=false;}return;}if(closing.value==='M06'){if(closingBusy.value)return;closingBusy.value=true;try{if(await m06Page.value?.save())remove('M06');else notice.value=message('workbench.the_acoustic_settings_or_synthesized_results_have_not_been');}finally{closingBusy.value=false;}return;}if(closing.value==='M14'){if(m14Page.value?.save())remove('M14');else notice.value=message('workbench.the_phonological_analysis_draft_could_not_be_saved_finish');return;}if(closing.value==='M08'){if(m08Page.value?.save())remove('M08');else notice.value=message('workbench.the_time_pitch_draft_could_not_be_saved_this');return;}if(closing.value==='M13'){if(m13Page.value?.save())remove('M13');else notice.value=message('workbench.the_transcription_draft_could_not_be_saved_your_text');return;}if(closing.value==='M12'){if(closingBusy.value)return;closingBusy.value=true;try{if(await m12Page.value?.save())remove('M12');else notice.value=message('workbench.the_annotations_or_lip_sync_offset_could_not_be');}finally{closingBusy.value=false;}return;}if(closing.value==='M04'){if(m04Page.value?.save())remove('M04');else notice.value=message('workbench.the_lpc_settings_draft_is_invalid_or_could_not');return;}if(closing.value==='M03'){if(m03Page.value?.save())remove('M03');else notice.value=message('workbench.the_parameter_draft_could_not_be_saved_this_tab');return;}if(closing.value==='M02'){if(m02Page.value?.save())remove('M02');return;}if(closing.value==='M10'){notice.value=message('workbench.return_to_the_keyframes_and_save_or_cancel_the');return;}if(closing.value==='M01'&&m01.value.drawer){notice.value=message('workbench.apply_or_cancel_the_edits_in_the_parameter_settings');return;}if(closing.value==='M01'?saveM01(researchContext.value.key):saveDraft(previewKey(closing.value)))remove(closing.value);else notice.value=message('workbench.the_local_draft_could_not_be_saved_this_tab');}
async function leaveProject(){if(closingBusy.value||m15Focus.value)return;closingBusy.value=true;try{if(m16Page.value&&!await m16Page.value.beforeClose())return;if(moduleDirty('M17')&&!await m17Page.value?.save())return;if(settingsDirty.value&&!await settingsPage.value?.save())return;if(moduleDirty('M07')&&!m07Page.value?.save())return;if(moduleDirty('M05')&&!await m05Page.value?.save())return;if(moduleDirty('M11')&&!m11Page.value?.save())return;if(moduleDirty('M15')&&!await m15Page.value?.save())return;if(moduleDirty('M06')&&!await m06Page.value?.save())return;if(moduleDirty('M14')&&!m14Page.value?.save())return;if(moduleDirty('M08')&&!m08Page.value?.save())return;if(moduleDirty('M13')&&!m13Page.value?.save())return;if(moduleDirty('M09')&&!m09Page.value?.save())return;if(m12Page.value&&!await m12Page.value.save())return;emit('leaveProject');}finally{closingBusy.value=false;}}
function refs(id?:string){referencesId.value=id;modal.value='references';}
function titleDrag(event:PointerEvent){if(event.button===0&&!(event.target as HTMLElement).closest('button,input,a,[role=separator]'))desktopWindowAction('move');}
function titleDoubleClick(event:MouseEvent){if(!(event.target as HTMLElement).closest('button,input,a'))desktopWindowAction('maximize');}
function tabKey(event:KeyboardEvent){let n=tabs.value.indexOf(active.value);if(event.key==='ArrowRight')n=(n+1)%tabs.value.length;else if(event.key==='ArrowLeft')n=(n-1+tabs.value.length)%tabs.value.length;else if(event.key==='Home')n=0;else if(event.key==='End')n=tabs.value.length-1;else return;event.preventDefault();open(tabs.value[n]);void nextTick(()=>document.getElementById('tab-'+active.value)?.focus());}
function beforeUnload(event:BeforeUnloadEvent){if(dirty(m01.value)||tabs.value.some(id=>moduleDirty(id))){event.preventDefault();event.returnValue='';}}
onMounted(()=>window.addEventListener('beforeunload',beforeUnload));onUnmounted(()=>window.removeEventListener('beforeunload',beforeUnload));
const aiDiagnostics=ref<string[]>([]);
function recordAiDiagnostic(entry:string){if(!entry)return;aiDiagnostics.value=[...aiDiagnostics.value.slice(-14),entry];}
function onAiWindowError(event:ErrorEvent){recordAiDiagnostic(`window.error: ${event.message||'unknown'}`);}
function onAiRejection(event:PromiseRejectionEvent){recordAiDiagnostic(`unhandledrejection: ${String(event.reason||'unknown')}`);}
onMounted(()=>{
 window.addEventListener('error',onAiWindowError);
 window.addEventListener('unhandledrejection',onAiRejection);
 setAppStateProvider(()=>({
  activeId:active.value,
  activeTitle:tabTitle(active.value),
  activeTabId:active.value,
  openTabs:tabs.value.map(id=>({id,title:tabTitle(id)})),
  theme:theme.value,
  palette:palette.value,
  locale:locale.value,
  permissionMode:aiState.permissionMode,
  diagnostics:[...(webSettingsError.value?[String(webSettingsError.value)]:[]),...(notice.value?[String(notice.value)]:[]),...aiDiagnostics.value],
 }));
 setAppControlCallbacks({
  openTarget:target=>{
   const clean=target.trim();
   const lower=clean.toLowerCase();
   if(lower==='home'){open('home');return {ok:true,message:'Opened home.'};}
   if(lower==='settings'){open('settings');return {ok:true,message:'Opened settings.'};}
   if(lower==='help'){openManual(current.value?.id);return {ok:true,message:'Opened help.'};}
   const matched=modules.find(m=>m.id.toLowerCase()===lower);
   if(matched){open(matched.id);return {ok:true,message:`Opened ${matched.id} (${matched.title}).`};}
   return {ok:false,message:`Unknown target module: ${target}`};
  },
  setSetting:async args=>{
   const applied:string[]=[];
   if(args.theme==='light'||args.theme==='dark'||args.theme==='system'){theme.value=args.theme;applied.push(`theme=${args.theme}`);}
   if(args.palette){palette.value=normalizePalette(args.palette);applied.push(`palette=${palette.value}`);}
   if(args.locale&&isAppLocale(args.locale)){await setLocale(args.locale);applied.push(`locale=${args.locale}`);}
   if(args.settingsSection){
    const valid=settingsSections.find(s=>s.id===args.settingsSection);
    if(valid){settingsSection.value=valid.id;open('settings');applied.push(`settingsSection=${valid.id}`);}
   }
   return applied.length?{ok:true,message:`Applied ${applied.join(', ')}.`}:{ok:false,message:'No valid settings specified.'};
  },
  getDiagnostics:()=>[...(webSettingsError.value?[String(webSettingsError.value)]:[]),...(notice.value?[String(notice.value)]:[]),...aiDiagnostics.value],
 });
 initAiStore();
});
watch([active,tabs],()=>syncCurrentContextToDesktop(),{flush:'post'});
onUnmounted(()=>{
 window.removeEventListener('error',onAiWindowError);
 window.removeEventListener('unhandledrejection',onAiRejection);
 disposeAiStore();
});
const modalTitle=computed(()=>({update:updateCheck.value?.candidate?tr('workbench.a_new_version_is_available'):tr('workbench.check_for_updates'),about:tr('workbench.about_phonetictoolbox'),feedback:tr('workbench.feedback'),references:tr('workbench.software_and_academic_acknowledgements'),'font-license':tr('workbench.bundled_font_licenses')}[modal.value]||''));
</script>
<template>
<p v-if="webSettingsError" role="alert" class="web-settings-error">{{webSettingsError}} <button @click="retryWebSettings().catch(()=>{})">{{tr('workbench.retry_saving')}}</button></p>
<a href="#main-content" class="skip-link">{{tr('workbench.skip_to_workspace')}}</a>
<div class="app-shell" :class="{collapsed,'integrated-titlebar':integratedTitlebar}" :inert="updateReady" v-resizable-panels="{key:research?.ownerId?'server:'+research.ownerId+':navigation':'navigation',center:'.main-shell',centerMin:540,disabled:collapsed,panels:[{selector:'.sidebar',side:'left',label:tr('workbench.tool_navigation'),initial:224,min:184,max:360}]}">
<aside id="tool-sidebar" class="sidebar" :aria-label="tr('workbench.tool_navigation')">
<div v-if="host.kind!=='desktop'||integratedTitlebar" class="brand" @pointerdown="integratedTitlebar&&titleDrag($event)" @dblclick="integratedTitlebar&&titleDoubleClick($event)">
<img :src="logo" :alt="tr('workbench.phonetictoolbox_application_icon')"/>
<span>PhoneticToolbox<small>{{tr('workbench.a_phonetics_research_toolbox')}}</small>
</span>
</div>
<div class="sidebar-search-row">
<label class="search-box">
<AppIcon name="search"/>
<input v-model="query" :aria-label="tr('workbench.search_tools')" :placeholder="tr('workbench.search_tools_56')"/>
</label>
<button type="button" class="sidebar-toggle" :aria-label="collapsed?tr('workbench.expand_sidebar'):tr('workbench.collapse_sidebar')" :title="collapsed?tr('workbench.expand_sidebar'):tr('workbench.collapse_sidebar')" :aria-expanded="!collapsed" aria-controls="tool-sidebar" @click="collapsed=!collapsed">
<span aria-hidden="true">{{collapsed?'›':'‹'}}</span>
</button>
</div>
<nav>
<button class="nav-item" :class="{selected:active==='home'}" :title="tr('workbench.home')" @click="open('home')">
<AppIcon name="home"/>
<span>{{tr('workbench.home')}}</span>
</button>
<section v-for="(group,index) in groups" :key="group" class="nav-group">
<h2>{{group}}</h2>
<button v-for="m in visible.filter(m=>m.group===index)" :key="m.id" :data-module-id="m.id" class="nav-item" :class="{selected:active===m.id}" :title="m.title" @click="open(m.id)">
<AppIcon :name="m.icon"/>
<span>{{m.title}}</span>
</button>
</section>
<p v-if="!visible.length" class="empty-small">{{tr('workbench.no_matching_tools')}}</p>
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
<div class="main-shell">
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
<main id="main-content" :class="{'pane-home':active==='home','pane-manual':active==='help','pane-workspace':['M01','M02','M03','M04','M05','M06','M07','M08','M09','M10','M11','M12','M13','M14','M15','M16','M17','M18','M19'].includes(active)}" tabindex="-1" role="tabpanel" :aria-labelledby="'tab-'+active" @click.capture="contextualHelp">
<div v-if="active==='home'" class="home-page">
<header class="welcome">
<div class="welcome-copy">
<img :src="logo" alt="" :style="{'--home-icon-scale':homeIconScale/100}"/>
<div>
<p class="eyebrow">PHONETIC TOOLBOX 3.0</p>
<h1>{{tr('workbench.start_here')}}</h1>
<p>{{tr('workbench.choose_a_tool_to_analyze_synthesize_and_experiment_with')}}</p>
</div>
</div>
<button class="home-credits" @click="refs()">{{tr('workbench.software_and_academic_acknowledgements')}}</button>
</header>
<div class="section-title">
<h2>{{tr('workbench.all_tools')}}</h2>
</div>
<div class="tool-groups">
<section v-for="(group,index) in groups" :key="group" class="tool-group" :class="'group-'+index">
<header>
<AppIcon :name="['analysis','synthesis','align','library'][index]"/>
<h2>{{group}}</h2>
<small>0{{index+1}}</small>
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
<WorkspaceView v-else-if="current&&!['M01','M02','M03','M04','M05','M06','M07','M08','M09','M10','M11','M12','M13','M14','M15','M16','M17','M18','M19'].includes(current.id)" :key="current.id" :module="current" :state-key="previewKey(current.id)" @references="refs(current?.id)"/>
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
<VocalTractPage :context="researchContext" :state-key="previewKey('M10')" v-if="tabs.includes('M10')" v-show="active==='M10'" :active="active==='M10'" @references="refs('M10')" @help="openManual('M10')" @close="close('M10')" @dirty="m10Dirty=$event"/>
<ModuleFrame v-if="tabs.includes('settings')" v-show="active==='settings'" :label="tr('workbench.workspace_settings')" class="settings-page">
<div class="settings-navigation" role="tablist" :aria-label="tr('workbench.settings_categories')">
<button v-for="(section,index) in settingsSections" :id="'settings-tab-'+section.id" :key="section.id" type="button" role="tab" :aria-selected="settingsSection===section.id" :aria-controls="'settings-panel-'+section.id" :tabindex="settingsSection===section.id?0:-1" @click="settingsSection=section.id" @keydown="navigateSettings($event,index)">{{section.label}}</button>
</div>
<div id="settings-panel-appearance" v-show="settingsSection==='appearance'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-appearance" tabindex="0"><AppearanceSettings v-model:mode="theme" v-model:palette="palette"/></div>
<div id="settings-panel-language" v-show="settingsSection==='language'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-language" tabindex="0"><LanguageSettings/></div>
<div id="settings-panel-fonts" v-show="settingsSection==='fonts'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-fonts" tabindex="0"><FontSettings ref="settingsPage" @dirty="settingsDirty=$event"/></div>
<div id="settings-panel-icons" v-show="settingsSection==='icons'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-icons" tabindex="0"><IconSettings :active="settingsSection==='icons'"/></div>
<div id="settings-panel-audio" v-show="settingsSection==='audio'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-audio" tabindex="0"><AudioSettings/></div>
<div id="settings-panel-ai" v-show="settingsSection==='ai'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-ai" tabindex="0"><AiSettings/></div>
<div id="settings-panel-storage" v-show="settingsSection==='storage'" class="settings-panel" role="tabpanel" aria-labelledby="settings-tab-storage" tabindex="0"><StorageSettings v-if="storageAvailable"/><p v-else class="settings-card muted" role="status">{{tr('workbench.local_storage_management_and_automatic_cleanup_are_available_in')}}</p></div>
</ModuleFrame>
<HelpPage v-if="tabs.includes('help')" v-show="active==='help'" :active="active==='help'" :target="manualTarget" :request-key="manualRequest" :playback-allowed="!m16Recording&&!m15Focus" :return-label="manualOrigin?tr('workbench.return_to')+tabTitle(manualOrigin):undefined" @return-tool="returnFromManual"/>
</main>
<div v-if="current&&!['M03','M04','M05','M06','M07','M08','M10','M11','M12','M13','M14','M15','M16','M17','M18','M19'].includes(current.id)" class="global-transport">
<AudioTransport :state="current.id==='M01'?m01.wave:workspace(previewKey(current.id))" :active="true"/>
</div>
<div class="statusbar">
<span>
<span class="status-dot"/>{{current?.id==='M19'?tr('workbench.language_maps_feature_distributions_and_local_research_projects'):current?.id==='M18'?tr('workbench.phonetics_paper_reader_distributed_papers_and_local_reading'):current?.id==='M16'?(researchContext.files.kind==='server'?tr('workbench.recording_browser_capture_and_project_uploads'):tr('workbench.recording_local_capture_and_recoverable_editing')):current?.id==='M17'?tr('workbench.ipa_chart_plus_local_input_and_fixed_symbol_fonts'):current?.id==='M05'?tr('workbench.lip_tracking_live_preview_and_video_analysis'):current?.id==='M11'?tr('workbench.mfa_forced_alignment_of_audio_and_existing_text'):current?.id==='M15'?tr('workbench.perceptual_experiments_client_side_execution_and_local_recovery'):current?.id==='M01'?tr('workbench.parameter_estimation_files_playback_and_tasks'):current?.id==='M02'?tr('workbench.parameter_display_original_frames_and_multiple_plots'):current?.id==='M03'?tr('workbench.egg_contact_quotient_and_glottal_events'):current?.id==='M07'?tr('workbench.phonation_synthesis_lpc_residual_continua'):current?.id==='M06'?tr('workbench.acoustic_synthesis_parameter_curves_and_audio_synthesis'):current?.id==='M08'?tr('workbench.time_and_pitch_manipulation_f0_editing_and_audio_synthesis'):current?.id==='M04'?tr('workbench.lpc_linear_prediction_spectral_envelope'):current?.id==='M09'?tr('workbench.spectrogram_to_audio_image_reconstruction_and_spectral_drawing'):current?.id==='M10'?tr('workbench.articulatory_synthesis_vtl_2_4'):current?.id==='M12'?tr('workbench.annotation_alignment_independent_textgrid_and_lip_offset_saving'):current?.id==='M14'?tr('workbench.phonological_analysis_tables_grouping_and_three_file_export'):current?.id==='M13'?tr('workbench.chinese_to_ipa_transcription_local_character_mapping_and_offline'):current?tr('workbench.ready_choose_a_file_to_begin'):tr('workbench.ready_choose_a_tool_to_begin')}}</span>
<span>{{research&&active==='M18'?tr('workbench.papers_and_annotations_are_saved_in_the_current_workspace'):research&&active!=='M17'?tr('workbench.project_resources_for_the_current_account'):tr('workbench.local_files_no_automatic_upload')}}</span>
</div>
</div>
</div>
<ModalDialog v-if="closing" :variant="research?'confirm':undefined" :title="closing==='M09'?tr('workbench.the_drawing_has_not_been_converted_to_audio'):closing==='M16'?tr('workbench.save_the_recording_project_and_close'):closing==='M17'?tr('workbench.save_the_symbol_draft'):closing==='settings'?tr('workbench.apply_font_settings'):closing==='M15'?tr('workbench.save_the_experiment_and_export_the_results'):closing==='M12'?tr('workbench.save_annotation_changes'):closing==='M13'?tr('workbench.save_the_transcription_draft'):tr('workbench.save_the_parameter_draft')" :close-disabled="closingBusy" @close="cancelClose">
<p v-if="closing==='M09'">{{tr('workbench.the_current_drawing_has_not_been_submitted_return_to')}}</p>
<p v-else-if="closing==='M16'">{{tr('workbench.closing_will_stop_recording_and_save_the_project_original')}}</p>
<p v-else-if="closing==='M17'">{{tr('workbench.the_symbol_text_or_layout_has_not_been_saved')}}</p>
<p v-else-if="closing==='settings'">{{tr('workbench.font_edits_have_not_been_applied_apply_them_and')}}</p>
<p v-else-if="closing==='M12'">{{tr('workbench.the_annotations_or_lip_sync_offset_have_not_been')}}</p>
<p v-else-if="closing==='M13'">{{tr('workbench.the_text_pronunciation_choices_or_layout_have_not_been')}}</p>
<p v-else-if="closing==='M06'&&m06Page?.hasPendingSave()">{{tr('workbench.synthesized_results_have_not_been_saved_saving_first_retries')}}</p>
<p v-else-if="closing==='M15'">{{tr('workbench.settings_stimuli_and_results_are_stored_in_this_browser')}}</p>
<p v-else>{{tr('workbench.unsavedModuleDraft',{title:modules.find(m=>m.id===closing)?.title??''})}}</p>
<p v-if="closing==='M15'">{{tr('workbench.experiment_results_must_be_exported_to_a_file_this')}}</p>
<p v-if="notice" role="alert">{{notice}}</p>
<template #footer>
<button :disabled="closingBusy" @click="cancelClose">{{tr('workbench.cancel_closing')}}</button>
<button v-if="closing!=='M16'" :disabled="closingBusy" @click="discardClose">{{closing==='M09'?tr('workbench.discard_drawing_and_close'):closing==='settings'?tr('workbench.discard_font_edits_and_close'):closing==='M12'?tr('workbench.discard_changes_and_close'):closing==='M06'&&m06Page?.hasPendingSave()?tr('workbench.discard_results_and_draft_then_close'):tr('workbench.discard_draft_and_close')}}</button>
<button class="primary" :disabled="closingBusy" @click="saveClose">{{closingBusy?tr('workbench.saving'):closing==='M09'?tr('workbench.return_to_drawing'):closing==='M16'?tr('workbench.stop_save_the_project_and_close'):closing==='settings'?tr('workbench.apply_fonts_and_close'):closing==='M12'?tr('workbench.save_changes_and_close'):closing==='M06'&&m06Page?.hasPendingSave()?tr('workbench.save_results_and_draft_then_close'):tr('workbench.save_draft_and_close')}}</button>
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
<h3>PhoneticToolbox 3.0</h3>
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
<AiAssistantBubble @open-settings="openSettingsAi"/>
</template>
<style scoped>
.announcement-entry{display:flex;align-items:center;gap:10px;width:100%;padding:9px 12px;margin-bottom:8px;border:1px solid var(--border);border-radius:var(--radius);background:var(--panel);color:var(--text);text-align:left}.announcement-entry svg{width:18px;height:18px;flex:none}.announcement-entry small{margin-left:auto;min-width:20px;text-align:center;border-radius:12px;background:var(--selected);color:var(--accent)}.app-shell.collapsed .announcement-entry span,.app-shell.collapsed .announcement-entry small{display:none}
@media(max-width:720px){.announcement-entry{justify-content:center;padding:7px}.announcement-entry span,.announcement-entry small{display:none}}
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
