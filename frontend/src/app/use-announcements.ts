import {computed,onMounted,onUnmounted,ref,watch,type Ref} from 'vue';
import {announcements,announcementPlatform,type Announcement} from '../platform/announcements.ts';

export interface AnnouncementsControllerOptions {
 appVersion:string;
 isDesktop:boolean;
 active:Ref<string>;
 modal:Ref<string>;
 closing:Ref<string>;
 closingBusy:Ref<boolean>;
 updateClosing:Ref<string>;
 m16Recording:Ref<boolean>;
 m15Focus:Ref<boolean>;
 isBlocked:()=>boolean;
}

export function announcementTaskSafe(
 options:Pick<AnnouncementsControllerOptions,'active'|'modal'|'closing'|'closingBusy'|'updateClosing'|'m16Recording'|'m15Focus'|'isBlocked'>,
 doc:{hidden:boolean}=document,
){
 return options.active.value==='home'&&!options.modal.value&&!options.closing.value&&!options.closingBusy.value&&!options.updateClosing.value&&!options.m16Recording.value&&!options.m15Focus.value&&!options.isBlocked()&&!doc.hidden;
}

export function useWorkbenchAnnouncements(options:AnnouncementsControllerOptions){
 const service=announcements(options.appVersion,announcementPlatform(options.isDesktop,navigator.userAgent));
 const items=ref<Announcement[]>([]);
 const automatic=ref<Announcement>();
 const center=ref(false);
 const ready=ref(false);
 const revision=ref(0);
 const unreadIds=computed(()=>{
  void revision.value;
  return items.value.filter(item=>!service.isRead(item.id)).map(item=>item.id);
 });

 let claiming=false;
 let mounted=false;
 let timer:ReturnType<typeof setTimeout>|undefined;
 let observer:MutationObserver|undefined;
 let unsubscribe:(()=>void)|undefined;

 const taskSafe=()=>announcementTaskSafe(options);
 function stopWaiters(){
  observer?.disconnect();
  clearTimeout(timer);
  timer=undefined;
 }
 function candidate(){
  return mounted&&options.active.value==='home'&&!document.hidden&&!automatic.value&&!center.value&&ready.value&&unreadIds.value.length>0&&service.automaticAvailable;
 }
 function waitForSafety(){
  if(!candidate())return;
  if(document.querySelector('dialog[open],[aria-modal="true"]')){
   observer??=new MutationObserver(()=>void check());
   observer.observe(document.body,{childList:true,subtree:true,attributes:true,attributeFilter:['open','aria-modal']});
  }
  if(options.isBlocked())timer=setTimeout(()=>void check(),750);
 }
 async function check(){
  if(!mounted)return;
  stopWaiters();
  if(automatic.value&&!taskSafe()){automatic.value=undefined;service.release();}
  if(claiming||!candidate())return;
  if(!taskSafe()||document.querySelector('dialog[open],[aria-modal="true"]')){waitForSafety();return;}
  claiming=true;
  try{
   const item=await service.claimNext();
   if(!item)return;
   if(!mounted||!taskSafe()||center.value||document.querySelector('dialog[open],[aria-modal="true"]')){service.release();return;}
   if(service.acknowledge([item.id]))automatic.value=item;
  }finally{
   claiming=false;
   waitForSafety();
  }
 }
 function refresh(){
  items.value=service.items;
  ready.value=service.ready;
  revision.value++;
  void check();
 }
 function close(){
  const ids=automatic.value?[automatic.value.id]:items.value.map(item=>item.id);
  automatic.value=undefined;
  center.value=false;
  service.acknowledge(ids);
 }
 function action(id:string){
  service.acknowledge([id]);
  if(automatic.value?.id===id)automatic.value=undefined;
 }
 function open(){
  if(options.m15Focus.value)return;
  center.value=true;
  stopWaiters();
  refresh();
 }
 function pageHidden(){
  automatic.value=undefined;
  service.release();
  stopWaiters();
 }
 function storageChanged(event:StorageEvent){
  if(event.key?.startsWith('ptb.v3.announcements.'))refresh();
 }

 onMounted(()=>{
  mounted=true;
  unsubscribe=service.subscribe(refresh);
  refresh();
  void service.load();
  window.addEventListener('storage',storageChanged);
  window.addEventListener('pagehide',pageHidden);
  window.addEventListener('pageshow',refresh);
  document.addEventListener('visibilitychange',refresh);
 });
 watch([options.active,options.modal,options.closing,options.closingBusy,options.m16Recording,options.m15Focus],()=>void check(),{flush:'post'});
 onUnmounted(()=>{
  mounted=false;
  unsubscribe?.();
  stopWaiters();
  window.removeEventListener('storage',storageChanged);
  window.removeEventListener('pagehide',pageHidden);
  window.removeEventListener('pageshow',refresh);
  document.removeEventListener('visibilitychange',refresh);
  service.release();
 });

 return {items,automatic,center,ready,unreadIds,open,close,action};
}
