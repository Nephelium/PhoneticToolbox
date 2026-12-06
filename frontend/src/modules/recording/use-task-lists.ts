import {ref,toRaw,type Ref} from 'vue';
import type {Project,Task,TaskList} from './types.ts';
import {tr} from '../../i18n/index.ts';

export function useRecordingTaskLists(
 project:Readonly<Ref<Project|null>>, locked:Readonly<Ref<boolean>>,
 persistTasks:(tasks:Task[],lists:TaskList[],active:string)=>Promise<void>,
 selectTask:(id:string)=>Promise<void>, action:(work:()=>Promise<void>)=>Promise<void>,
){
 const tasksDraft=ref<Task[]>([]),taskLists=ref<TaskList[]>([]),activeListId=ref('');

 function restoreLists(saved:Project|null){
  const lists=structuredClone(toRaw(saved?.task_lists??[]));
  if(!lists.length && saved?.tasks.length){
   lists.push({id:'list-1',name:saved.label||tr('modules.recording.task_list_default'),tasks:structuredClone(toRaw(saved.tasks))});
  }
  const selected=lists.find(list=>list.id===saved?.active_task_list)??lists[0];
  taskLists.value=lists;
  activeListId.value=selected?.id??'';
  tasksDraft.value=structuredClone(selected?.tasks??[]);
 }

 function syncActiveList(){
  const current=taskLists.value.find(list=>list.id===activeListId.value);
  const tasks=structuredClone(toRaw(tasksDraft.value));
  if(current)current.tasks=tasks;
  else if(tasks.length){
   activeListId.value='list-1';
   taskLists.value=[{id:'list-1',name:project.value?.label||tr('modules.recording.task_list_default'),tasks}];
  }
 }
 async function switchTaskList(event:Event){
  const select=event.target as HTMLSelectElement;
  const id=select.value;
  select.value=activeListId.value;
  if(locked.value||id===activeListId.value)return;
  const target=taskLists.value.find(list=>list.id===id);
  if(!target)return;
  const lists=taskLists.value.map(list=>list.id===activeListId.value?{...list,tasks:tasksDraft.value}:list);
  await action(async()=>{await persistTasks(target.tasks,lists,id);await selectTask(target.tasks[0]?.id??'');});
 }
 async function removeTaskList(){
  if(locked.value||taskLists.value.length<=1)return;
  const index=taskLists.value.findIndex(list=>list.id===activeListId.value);
  const lists=taskLists.value.filter(list=>list.id!==activeListId.value);
  const next=lists[Math.min(index,lists.length-1)];
  await action(async()=>{await persistTasks(next.tasks,lists,next.id);await selectTask(next.tasks[0]?.id??'');});
 }

 async function importTasks(imported:Task[],name:string,asNewList:boolean){
  let active=activeListId.value;
  let lists=taskLists.value.map(list=>list.id===active?{...list,tasks:tasksDraft.value}:list);
  if(asNewList||!lists.length){
   let id=lists.length+1;
   while(lists.some(list=>list.id===`list-${id}`))id++;
   active=`list-${id}`;
   lists=[...lists,{id:active,name,tasks:imported}];
  }else lists=lists.map(list=>list.id===active?{...list,tasks:imported}:list);
  await persistTasks(imported,lists,active);
 }
 return {tasksDraft,taskLists,activeListId,restoreLists,syncActiveList,switchTaskList,removeTaskList,importTasks};
}
