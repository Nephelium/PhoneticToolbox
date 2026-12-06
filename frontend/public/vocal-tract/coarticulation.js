import {bindText,msg} from './i18n.mjs';

const label=key=>msg('modules.vocal-tract-frame.coarticulation.'+key);

export function influenceSlider(key,value,onChange){
  const row=document.createElement('label'),caption=document.createElement('span');
  const input=document.createElement('input'),output=document.createElement('output');
  input.type='range';input.min='0';input.max='100';input.step='1';
  input.dataset.influence=key;row.className='influence-slider';
  bindText(caption,()=>label(key));
  const set=n=>{input.value=String(n);output.value=n+'%';};
  set(value);
  input.oninput=()=>{output.value=input.value+'%';};
  input.onchange=()=>onChange(input.valueAsNumber);
  row.append(caption,input,output);
  return {row,input,set};
}

export function poseClass(frame,classes,keep='̞̝'){
  if(!classes||frame.silent||frame.aspiration)return;
  return [frame.name,frame.preset].filter(Boolean).map(source=>{
    const name=source.split('·').at(-1).trim().replace(/^[\[/]|[\]/]$/gu,'')
      .replace(/^@(?:jd2|w02):/u,'').normalize('NFD');
    if(keep.includes('ʼ')&&/[̚ʼ]/u.test(name))return 'other';
    const bare=[...name].filter(c=>keep.includes(c)||!/[\p{Mn}\p{Lm}]/u.test(c)).join('');
    return Object.hasOwn(classes,name)?classes[name]:Object.hasOwn(classes,bare)?classes[bare]:null;
  }).find(Boolean);
}

export function frameInfluence(frame,classes,disabled,weights,setWeights){
  const kind=poseClass(frame,classes);
  if(!kind)return;
  const vowel=kind==='vowel'||kind==='approximant';
  const details=document.createElement('details'),summary=document.createElement('summary');
  details.className='frame-influence';details.dataset.targetClass=vowel?'vowel':'consonant';
  bindText(summary,()=>label('heading'));details.append(summary);
  let current=weights??[50,50];
  for(const [index,key] of (vowel?['precedingPhone','followingPhone']:['before','after']).entries()){
    const slider=influenceSlider(key,current[index],value=>{
      current=[...current];current[index]=value;setWeights(current);
    });
    slider.input.disabled=disabled;details.append(slider.row);
  }
  return details;
}
