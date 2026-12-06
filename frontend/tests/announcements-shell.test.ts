import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {parse} from '@vue/compiler-sfc';
import ts from 'typescript';
import {announcementTaskSafe} from '../src/app/use-announcements.ts';
// Execute the actual AppShell -> useWorkbenchAnnouncements home guard, including tasks running while their tab is hidden.
test('actual AppShell home guard defers notices for capture, running experiments, saves, updates and hidden documents',()=>{
 const raw=readFileSync(new URL('../src/app/AppShell.vue',import.meta.url),'utf8'),script=parse(raw).descriptor.scriptSetup!.content;
 const file=ts.createSourceFile('AppShell.vue',script,ts.ScriptTarget.Latest,true,ts.ScriptKind.TS);
 let hookOptions:ts.ObjectLiteralExpression|undefined;
 const visit=(node:ts.Node)=>{
  if(hookOptions)return;
  if(ts.isCallExpression(node)&&ts.isIdentifier(node.expression)&&node.expression.text==='useWorkbenchAnnouncements'&&ts.isObjectLiteralExpression(node.arguments[0])){
   hookOptions=node.arguments[0];
   return;
  }
  ts.forEachChild(node,visit);
 };
 visit(file);
 assert(hookOptions,'AppShell must wire useWorkbenchAnnouncements');
 const names=['active','modal','closing','closingBusy','updateClosing','m16Recording','m15Focus'] as const;
 const propMap=new Map<string,ts.ObjectLiteralElementLike>();
 for(const prop of hookOptions.properties){
  const key=prop.name&&ts.isIdentifier(prop.name)?prop.name.text:'';
  if(key)propMap.set(key,prop);
 }
 for(const name of names){
  const prop=propMap.get(name);
  assert(prop,'useWorkbenchAnnouncements missing '+name);
  if(ts.isPropertyAssignment(prop))assert(ts.isIdentifier(prop.initializer)&&prop.initializer.text===name);
 }
 const blockedProp=propMap.get('isBlocked');
 assert(blockedProp&&ts.isPropertyAssignment(blockedProp));
 const env:any=Object.fromEntries(names.map(name=>[name,{value:name==='active'?'home':['closingBusy','m16Recording','m15Focus'].includes(name)?false:''}]));
 let capture:string|undefined,experiment=false;
 const compiledBlocked=ts.transpileModule('return '+blockedProp.initializer.getText(file),{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.None}}).outputText;
 env.isBlocked=new Function('captureOwner','m15Page',compiledBlocked)(()=>capture,{value:{updateBlocked:()=>experiment}});
 const doc={hidden:false};
 const safe=()=>announcementTaskSafe(env,doc);
 assert.equal(safe(),true);
 for(const name of names){const previous=env[name].value;env[name].value=name==='active'?'M15':typeof previous==='boolean'?true:'owned-busy';assert.equal(safe(),false,name);env[name].value=previous;}
 capture='M16';assert.equal(safe(),false);capture='M05';assert.equal(safe(),false);capture=undefined;
 experiment=true;assert.equal(safe(),false,'experiment still running after returning home');experiment=false;doc.hidden=true;assert.equal(safe(),false);doc.hidden=false;assert.equal(safe(),true);
});
