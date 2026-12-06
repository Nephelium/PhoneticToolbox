import {tr} from '../i18n/index.ts';

export async function downloadFactoryPack(speaker:string,kind:string){
  if(!['JD2','JD2-2D','W02','W02-2D'].includes(speaker)||!['ipa','pinyin'].includes(kind))throw new Error('Invalid factory library');
  const url='https://www.phonetictoolbox.com/app/vocal-tract/factory/'+speaker+'/'+kind+'.json';
  const response=await fetch(url,{credentials:'omit',redirect:'error',cache:'no-store',signal:AbortSignal.timeout(20_000)});
  if(!response.ok||!response.body)throw new Error(tr('platform.server_data_cannot_be_downloaded_right_now_retry_later'));
  const reader=response.body.getReader(),chunks:Uint8Array<ArrayBuffer>[]=[];
  let size=0;
  try{
    for(;;){
      const {value,done}=await reader.read();
      if(done)break;
      size+=value.byteLength;
      if(size>8_000_000)throw new Error(tr('platform.the_downloaded_data_has_an_unexpected_size_try_again'));
      chunks.push(value as Uint8Array<ArrayBuffer>);
    }
  }catch(error){await reader.cancel().catch(()=>{});throw error;}finally{reader.releaseLock();}
  const pack=JSON.parse(await new Blob(chunks).text());
  if(pack?.speaker!==speaker||pack?.format!=='phonetic-toolbox-vocal-presets')throw new Error(tr('platform.the_downloaded_data_has_an_unexpected_size_try_again'));
  return pack;
}
