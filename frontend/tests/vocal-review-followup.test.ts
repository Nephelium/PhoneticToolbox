import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
const display=(value:unknown):string=>{while(typeof value==='function')value=value();return String(value??'');};

test('side-region buttons update section, profiles, viewer and chart without a geometry request',()=>{
 const app=readFileSync(new URL('../public/vocal-tract/app.js',import.meta.url),'utf8');
 const handler=app.split(/\r?\n/).find(line=>line.startsWith("document.querySelectorAll('[data-side-region]')"));
 const select=app.slice(app.indexOf('function selectSection(index){'),app.indexOf('function selectArea('));
 const buttons=[1,2,3].map(n=>({dataset:{sideRegion:String(n)},classList:{toggle(){}},onclick:()=>{}}));
 const elements:any={sliceRange:{value:3},slicePosition:{textContent:''}};
 const state={section:3,centerline:Array.from({length:12},(_,i)=>[i,0,i]),airway_sections:Array.from({length:12},(_,i)=>({upper:[i+1],lower:[i]})),upper:[4],lower:[3]};
 let draws=0,charts=0,requests=0;
 // Source-only updates create a new snapshot while retaining viewer geometry.
 const viewerState=structuredClone(state);
 const context={$:(id:string)=>elements[id],bindText:(node:any,value:unknown)=>{node.textContent=display(value);},selectedSide:2,snapshot:state,dirty:false,queuePose:()=>requests++,drawCharts:()=>charts++,document:{querySelectorAll:()=>buttons},viewer:{state:viewerState,draw2D:()=>draws++,handles:()=>[1,2,3].map((n,i)=>({name:'side'+n,p:[7-i,0]}))}};
 vm.runInNewContext(select+'\n'+handler,context);
 for(const [i,b] of buttons.entries()){b.onclick();const section=7-i;assert.equal(state.section,section);assert.equal(viewerState.section,section);assert.equal(+elements.sliceRange.value,section);assert.deepEqual(state.upper,[section+1]);assert.deepEqual(state.lower,[section]);assert.deepEqual(viewerState.upper,state.upper);assert.deepEqual(viewerState.lower,state.lower);assert.equal(elements.slicePosition.textContent,section.toFixed(1)+' cm');}
 assert.equal(draws,3);assert.equal(charts,3);assert.equal(requests,0);
});
