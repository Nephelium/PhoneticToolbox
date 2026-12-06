import {uiError,uiErrorMessage,uiMessage,joinMessages} from '../module-localization.ts';
import {localized} from '../module-localization.ts';
import {tr,type MessageDescriptor} from '../../i18n/index.ts';
import catalog from './catalog.json' with {type:'json'};
export interface Curve {points:[number,number][];override:number|null}
export const f0Methods=localized(()=>({praat_cc:tr("modules.speech-synthesis.praat_cross_correlation_cc"),praat_ac:tr("modules.speech-synthesis.praat_autocorrelation_ac"),reaper:'REAPER',swift:'SwiftF0'} as const));
export interface Config {schema_version:'m06/2';duration:number;sample_rate:number;sequence:string;fade_in:number;fade_out:number;smooth:number;f0_range:[number,number];f0_method:keyof typeof f0Methods;curves:Record<string,Curve>;silence:[number,number][];boundaries:number[];f0_transform:{preset:'假声'|'嘎裂'|null;offset_hz:number}}
export const parameters:Record<string,[number,number,number,string]>=Object.fromEntries(Object.entries(catalog.parameters).map(([n,v])=>[n,[Number(v[0]),Number(v[1]),Number(v[2]),String(v[3])]]));
export const vowels=catalog.vowels;export const presets=catalog.presets as Record<string,Record<string,number>>;
export const defaults=():Config=>JSON.parse(JSON.stringify(catalog.defaults));
export const clone=(c:Config)=>JSON.parse(JSON.stringify(c)) as Config;
export const unavailableParameters=new Set(['A1','A2','A3','A4','A5']);
export const preferenceKeys=['duration','sample_rate','fade_in','fade_out','smooth','f0_range','f0_method','f0_transform'] as const;
export function configPreferences(c:Config){return JSON.parse(JSON.stringify({...Object.fromEntries(preferenceKeys.map(k=>[k,c[k]])),curveOverrides:Object.fromEntries(Object.entries(c.curves).map(([k,v])=>[k,v.override]))})) as Pick<Config,typeof preferenceKeys[number]>&{curveOverrides:Record<string,number|null>};}
/** Hydrate preferences transactionally; curve-dependent metadata is rebuilt. */
export function restorePreferences(current:Config,settings:ReturnType<typeof configPreferences>):Config{
 const next=clone(valid(clone(current)));
 resize(next,settings.duration);
 for(const key of ['sample_rate','fade_in','fade_out','smooth','f0_method'] as const)Object.assign(next,{[key]:settings[key]});
 const transform=settings.f0_transform;
 if(!transform||![null,'假声','嘎裂'].includes(transform.preset))throw uiError(uiMessage("modules.speech-synthesis.invalid_f0_shift_settings"));
 const sourceCurves=clone(next).curves;
 preset(next,transform.preset??'常态浊声');
 for(const key of Object.keys(next.curves))if(key!=='F0')next.curves[key]=sourceCurves[key];
 f0Range(next,...settings.f0_range);
 for(const [key,value] of Object.entries(settings.curveOverrides))if(next.curves[key])next.curves[key].override=value;
 return valid(next);
}
function editable(name:string){if(unavailableParameters.has(name))throw uiError(joinMessages(name,uiMessage("modules.speech-synthesis.cannot_be_edited_in_the_current_cascade_synthesis")));}
function editValue(name:string,value:number){if(name==='HNR'&&(value<0||value>60))throw uiError(uiMessage("modules.speech-synthesis.hnr_editing_range_is_0_60_db"));return value;}
export function editLimits(c:Config,name:string):number[]{return name==='F0'?c.f0_range:name==='HNR'?[0,60]:parameters[name].slice(1,3) as number[];}
export function number(value:unknown,label:string|MessageDescriptor){if(value===''||value===null||!Number.isFinite(Number(value)))throw uiError(joinMessages(label,uiMessage("modules.speech-synthesis.requires_a_finite_number")));return Number(value);}
export function valid(c:Config):Config {
 if((c.schema_version as string)==='m06/1')throw uiError(uiMessage("modules.speech-synthesis.this_file_uses_the_old_av_scale_and_cannot"));
 if(c.schema_version!=='m06/2'||Object.keys(c.curves).sort().join()!=Object.keys(parameters).sort().join())throw uiError(uiMessage("modules.speech-synthesis.parameter_fields_are_incomplete"));
 if(!Object.hasOwn(c,'f0_method'))c.f0_method='praat_cc';
 const legacy=c as Config & {render?:{method?:string}};
 if(Object.hasOwn(c,'render')){if(legacy.render?.method!=='klatt')throw uiError(uiMessage("modules.speech-synthesis.this_file_uses_a_removed_resynthesis_method_the_original"));delete legacy.render;}
 if((c.f0_method as string)==='harvest')throw uiError(uiMessage("modules.speech-synthesis.harvest_was_removed_use_a_praat_or_reaper_parameter"));
 if(!Object.hasOwn(f0Methods,c.f0_method))throw uiError(uiMessage("modules.speech-synthesis.invalid_f0_extraction_algorithm"));
 if(!Number.isFinite(c.duration)||c.duration<.1||c.duration>100)throw uiError(uiMessage("modules.speech-synthesis.total_duration_must_be_0_1_100_seconds"));
 if(!Number.isInteger(c.sample_rate)||c.sample_rate<8000||c.sample_rate>192000)throw uiError(uiMessage("modules.speech-synthesis.invalid_sample_rate"));
 if(!Array.isArray(c.f0_range)||c.f0_range.length!==2||!c.f0_range.every(Number.isFinite)||c.f0_range[0]<1||c.f0_range[1]>3000||c.f0_range[0]>=c.f0_range[1])throw uiError(uiMessage("modules.speech-synthesis.invalid_f0_range"));
 const transform=c.f0_transform;
 if(!transform||![null,'假声','嘎裂'].includes(transform.preset)||!Number.isFinite(transform.offset_hz)||Math.abs(transform.offset_hz)>2999||transform.preset===null&&transform.offset_hz!==0||transform.preset==='假声'&&transform.offset_hz<0||transform.preset==='嘎裂'&&transform.offset_hz>0)throw uiError(uiMessage("modules.speech-synthesis.invalid_f0_shift_state"));
 for(const [k,lo,hi] of [['fade_in',0,1000],['fade_out',0,1000],['smooth',1,50]] as const)if(!Number.isInteger(c[k])||c[k]<lo||c[k]>hi)throw uiError(joinMessages(k,uiMessage("modules.speech-synthesis.is_out_of_range")));
 for(const [n,curve] of Object.entries(c.curves)){
  if(!Array.isArray(curve.points)||!curve.points.length||curve.points.length>10001||curve.points.some((p,i)=>p.length!==2||!p.every(Number.isFinite)||p[0]<0||p[0]>c.duration||i>0&&p[0]<curve.points[i-1][0]))throw uiError(joinMessages(n,uiMessage("modules.speech-synthesis.has_an_invalid_curve")));
  const [lo,hi]=n==='F0'?c.f0_range:parameters[n].slice(1,3) as number[];
  if(curve.points.some(([,v])=>v<lo||v>hi))throw uiError(joinMessages(n,uiMessage("modules.speech-synthesis.has_curve_values_out_of_range")));
  if(n==='F0'&&curve.points.some(([,v])=>v-transform.offset_hz<1||v-transform.offset_hz>3000))throw uiError(uiMessage("modules.speech-synthesis.base_f0_curve_is_out_of_range"));
  if(curve.override!==null&&(!Number.isFinite(curve.override)||curve.override<lo||curve.override>hi))throw uiError(joinMessages(n,uiMessage("modules.speech-synthesis.has_an_override_out_of_range")));
  if(n==='F0'&&curve.override!==null&&(curve.override-transform.offset_hz<1||curve.override-transform.offset_hz>3000))throw uiError(uiMessage("modules.speech-synthesis.base_f0_curve_is_out_of_range"));
 }
 if(typeof c.sequence!=='string'||c.sequence.length>2048)throw uiError(uiMessage("modules.speech-synthesis.ipa_sequence_is_too_long"));
 if(!Array.isArray(c.silence)||c.silence.some(p=>p.length!==2||!p.every(Number.isFinite)||p[0]<0||p[1]>c.duration||p[0]>=p[1]))throw uiError(uiMessage("modules.speech-synthesis.invalid_silent_interval"));
 if(!Array.isArray(c.boundaries)||c.boundaries.some(t=>!Number.isFinite(t)||t<0||t>c.duration))throw uiError(uiMessage("modules.speech-synthesis.invalid_vowel_boundary"));
 return c;
}
export function ipa(text:string){if(!text.trim())throw uiError(uiMessage("modules.speech-synthesis.enter_a_vowel_sequence"));let prev=false;for(const [i,ch] of [...text].entries()){if(ch.toLowerCase() in vowels||ch===' ')prev=true;else if('+-*/'.includes(ch)&&prev)continue;else throw uiError(uiMessage("modules.speech-synthesis.invalid_ipa_character_at_position_value_value",{v0:(i+1),v1:(ch)}));}}
export function override(c:Config,name:string,text:string){
 editable(name);
 const curve=c.curves[name];if(!text.trim()){curve.override=null;return;}
 const factor=name==='Shimmer'?100:1,scalar=Number(text);
 if(Number.isFinite(scalar)){const next=clone(c);next.curves[name].override=editValue(name,scalar/factor);valid(next);curve.override=scalar/factor;return;}
 const parts=text.replaceAll('，',',').replaceAll('；',';').split(';'),points:[number,number][]=[];
 for(const [i,part] of parts.entries()){
  const values=part.trim().split(/[,\s]+/).map(x=>editValue(name,number(x,name)/factor)),a=i*c.duration/parts.length,b=(i+1)*c.duration/parts.length;
  if(values.length===1)points.push([a,values[0]],[b,values[0]]);
  else values.forEach((v,j)=>points.push([a+j/(values.length-1)*(b-a),v]));
 }
 const next=clone(c);next.curves[name]={points,override:null};valid(next);curve.points=points;curve.override=null;
}
export function resize(c:Config,duration:number){number(duration,uiMessage("modules.speech-synthesis.total_duration"));if(duration<.1||duration>100)throw uiError(uiMessage("modules.speech-synthesis.total_duration_must_be_0_1_100_seconds"));const ratio=duration/c.duration;for(const curve of Object.values(c.curves))curve.points=curve.points.map(([t,v])=>[t*ratio,v]);c.silence=c.silence.map(([a,b])=>[a*ratio,b*ratio]);c.boundaries=c.boundaries.map(t=>t*ratio);c.duration=duration;}
export function f0Range(c:Config,low:number,high:number){const next=clone(c);next.f0_range=[low,high];for(const curve of [next.curves.F0]){curve.points=curve.points.map(([t,v])=>[t,Math.min(high,Math.max(low,v))]);if(curve.override!==null)curve.override=Math.min(high,Math.max(low,curve.override));}valid(next);Object.assign(c,next);}
export function preset(c:Config,name:string){
 if(!presets[name])throw uiError(uiMessage("modules.speech-synthesis.unknown_preset"));
 const next=clone(c),previous=next.f0_transform,curve=next.curves.F0;
 const target=name==='假声'||name==='嘎裂'?name:null;
 if(target!==previous.preset){
  const effective: [number,number][]=curve.override===null?curve.points:[[0,curve.override],[c.duration,curve.override]];
  const base=effective.map(([t,v])=>[t,v-previous.offset_hz] as [number,number]);
  const values=base.map(([,v])=>v),minimum=Math.min(...values),maximum=Math.max(...values);
  // Time-weighted mean, including endpoint extension and zero-length steps.
  let integral=base[0][0]*base[0][1]+(c.duration-base.at(-1)![0])*base.at(-1)![1];
  for(let i=1;i<base.length;i++)integral+=(base[i][0]-base[i-1][0])*(base[i][1]+base[i-1][1])/2;
  const mean=integral/c.duration;
  let offset=target==='假声'?Math.max(0,300-mean):target==='嘎裂'?Math.min(0,70-mean):0;
  offset=Math.max(Math.min(0,20-minimum),Math.min(3000-maximum,offset));
  curve.points=base.map(([t,v])=>[t,v+offset]);curve.override=null;
  // Keep the existing axis whenever possible so the shift is visible on screen.
  // Expand only for points that would otherwise fall outside the plot.
  next.f0_range=[Math.max(1,Math.min(minimum+offset,next.f0_range[0])),Math.min(3000,Math.max(maximum+offset,next.f0_range[1]))];
  next.f0_transform={preset:target,offset_hz:offset};
 }
 for(const [key,value] of Object.entries(presets[name]))next.curves[key].override=value;
 valid(next);Object.assign(c,next);
}
export function draw(c:Config,name:string,a:number,b:number,value:number,reset=false){editable(name);const curve=c.curves[name];if(curve.override!==null)throw uiError(uiMessage("modules.speech-synthesis.clear_the_override_before_editing_the_curve"));const lo=Math.max(0,Math.min(c.duration,a,b)),hi=Math.max(0,Math.min(c.duration,Math.max(a,b))),range=editLimits(c,name);const lower=name==='F0'?Math.max(range[0],1+c.f0_transform.offset_hz):range[0],upper=name==='F0'?Math.min(range[1],3000+c.f0_transform.offset_hz):range[1];const v=Math.min(upper,Math.max(lower,reset?parameters[name][0]+(name==='F0'?c.f0_transform.offset_hz:0):value));curve.points=[...curve.points.filter(([t])=>t<lo||t>hi),[lo,v] as [number,number],[hi,v] as [number,number]].sort((a,b)=>a[0]-b[0]);}
function csvCell(v:unknown){return '"'+String(v).replaceAll('"','""')+'"';}
export function exportParams(c:Config){valid(c);const rows:unknown[][]=[['Parameter','Time','Value','Global'],['__DURATION__',c.duration,0,false],['__VOWEL_INPUT__',0,c.sequence,false],['__SLOPE_UNIT__',0,parameters.Slope[3],false],['__PTB_CONFIG__',0,JSON.stringify(c),false]];for(const [n,curve] of Object.entries(c.curves)){if(curve.override!==null)rows.push([n,0,curve.override,true]);else for(const [t,v] of curve.points)rows.push([n,t,v,false]);}return rows.map(r=>r.map(csvCell).join(',')).join('\r\n');}
function csv(text:string){const rows:string[][]=[];let row:string[]=[],cell='',quoted=false;for(let i=0;i<text.length;i++){const ch=text[i];if(ch==='"'){if(quoted&&text[i+1]==='"'){cell+='"';i++;}else quoted=!quoted;}else if(!quoted&&ch===','){row.push(cell);cell='';}else if(!quoted&&(ch==='\n'||ch==='\r')){if(ch==='\r'&&text[i+1]==='\n')i++;row.push(cell);rows.push(row);row=[];cell='';}else cell+=ch;}if(quoted)throw uiError(uiMessage("modules.speech-synthesis.unclosed_csv_quote"));if(cell||row.length){row.push(cell);rows.push(row);}return rows;}
export function importParams(text:string){if(new TextEncoder().encode(text).length>8_000_000)throw uiError(uiMessage("modules.speech-synthesis.parameter_file_exceeds_8_mb"));text=text.replace(/^\ufeff/,'');if(text.trim().startsWith('{')){const value=JSON.parse(text);return valid(['m06/1','m06/2'].includes(value?.schema_version)&&value.config?value.config:value);}const rows=csv(text);if(rows.shift()?.join(',')!=='Parameter,Time,Value,Global')throw uiError(uiMessage("modules.speech-synthesis.invalid_csv_header"));const full=rows.filter(r=>r[0]==='__PTB_CONFIG__');if(full.length>1)throw uiError(uiMessage("modules.speech-synthesis.duplicate_complete_snapshot"));if(full.length)return valid(JSON.parse(full[0][2]));throw uiError(uiMessage("modules.speech-synthesis.legacy_csv_lacks_the_new_scale_metadata_the_original"));
}

export const isCurrent=(submittedRevision:number,currentRevision:number,ticket:number,currentTicket:number)=>submittedRevision===currentRevision&&ticket===currentTicket;

/** UI labels are separate from persisted phonation preset identifiers. */
const presetLabelKeys:Record<string,string>={"常态浊声":"modules.speech-synthesis.presets.modal","耳语":"modules.speech-synthesis.presets.whisper","气声":"modules.speech-synthesis.presets.breathy","嘎裂":"modules.speech-synthesis.presets.creaky","假声":"modules.speech-synthesis.presets.falsetto"};
export const presetLabel=(id:string)=>presetLabelKeys[id]?tr(presetLabelKeys[id]):id;

export const presetMessage=(id:string)=>presetLabelKeys[id]?uiMessage(presetLabelKeys[id]):id;
