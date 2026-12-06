import {tr} from '../i18n/index.ts';

export interface Usage {
 total:number;calls:number;reported:number;legacy?:boolean;
 input?:number;inputReported?:number;output?:number;outputReported?:number;
 cached?:number;cacheInput?:number;cacheReported?:number;
}
export interface Metered<T>{value?:T;error?:string;usage:Usage}
export const emptyUsage=():Usage=>({total:0,calls:0,reported:0});
export function usageLabel(u:Usage){
 if(!u.calls)return tr(u.legacy?'platform.usage.legacy_unrecorded':'platform.usage.zero');
 const field=(count:number|undefined,reported=0)=>{
  if(!reported||count===undefined)return tr('platform.usage.unreported');
  return count.toLocaleString()+(reported<u.calls?tr('platform.usage.partial'):'');
 };
 const parts=[
  tr('platform.usage.input',{value:field(u.input,u.inputReported)}),
  tr('platform.usage.output',{value:field(u.output,u.outputReported)}),
 ];
 if(u.reported)parts.push(tr('platform.usage.total',{value:field(u.total,u.reported)}));
 if(u.cacheInput&&u.cacheReported){
  const rate=((u.cached??0)/u.cacheInput*100).toLocaleString(undefined,{maximumFractionDigits:1});
  parts.push(tr('platform.usage.cache_hit_rate',{rate,suffix:u.cacheReported<u.calls?tr('platform.usage.partial_requests'):''}));
 }else parts.push(tr(u.cacheReported===u.calls?'platform.usage.cache_no_countable':'platform.usage.cache_unreported'));
 if(u.legacy)parts.push(tr('platform.usage.legacy_unrecorded'));
 return parts.join(' · ');
}
