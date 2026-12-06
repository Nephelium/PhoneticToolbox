"""Owned local processing subprocess and streaming export worker functions."""
from __future__ import annotations
import copy
import csv
import hashlib
import os
import tempfile
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from phonetic_core.recording import noise_profile, denoise, gain_audio
from phonetic_core.recording.edits import frames, select
from .storage import read_range, iter_audio, save_pcm, atomic_json, safe_name, uid, validate_span


def export_items(project, body):
    """Resolve the five UI scopes without changing heads, tasks or selections."""
    mode=body.get('mode','current')
    if mode not in ('current','selection','selected','all','versions'):raise ValueError('导出范围无效')
    takes=project['takes']
    if mode in ('current','selection'):
        takes=[t for t in takes if t['id']==body.get('id')]
        if not takes:raise ValueError('请先选择一段录音')
    elif mode=='selected':
        chosen={project['selected'].get(t['id']) for t in project['tasks'] if t.get('enabled',True) and not t.get('skipped')}
        takes=[t for t in takes if t['id'] in chosen]
    items=[]
    for take in takes:
        versions=take['versions'] if mode=='versions' else [take['versions'][0 if body.get('raw') else take['head']]]
        for source in versions:
            version=copy.deepcopy(source)
            if mode=='selection':
                start,end=body.get('start'),body.get('end')
                if not isinstance(start,int) or not isinstance(end,int) or not 0<=start<end<=frames(version['spans']):raise ValueError('导出选区超出所选版本或为空')
                version['spans']=select(version['spans'],start,end)
            if not frames(version['spans']):continue
            task=take.get('task_snapshot') or {}
            items.append({**copy.deepcopy(take),'version':version,'name':task.get('filename_stem') or task.get('title') or '自由录音'})
    if not items:raise ValueError('没有可导出的录音或选区')
    return items


def save_free_wave(root, take, target):
    """Publish one current edit atomically after checking the WAV header."""
    target = Path(target)
    if target.suffix.lower() != '.wav' or target.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('请选择工程外的 WAV 文件')
    spans = take['versions'][take['head']]['spans']
    config = take['config']
    count = frames(spans)
    if not count or count * config['channels'] * 4 > 0xffffffff - 128:
        raise ValueError('录音为空或超过单个 WAV 文件容量')
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.partial', delete=False) as partial:
        path = Path(partial.name)
    try:
        with sf.SoundFile(path, 'w', samplerate=config['sample_rate'], channels=config['channels'],
                          format='WAV', subtype='FLOAT') as wav:
            for block in iter_audio(root, spans):
                wav.write(block)
        info = sf.info(path)
        if (info.frames, info.channels, info.samplerate) != (count, config['channels'], config['sample_rate']):
            raise ValueError('导出文件回读格式验证失败')
        os.replace(path, target)
    finally:
        path.unlink(missing_ok=True)


def process_audio(root,request,result_path,cancel_path):
    """Only this subprocess computes denoise; parent publishes after verification."""
    try:
        if os.name=='nt':
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x00004000)
        else:
            try:os.nice(5)
            except OSError:pass
        root = Path(root)
        source = request['spans']
        total = frames(source)
        cfg = request['config']
        channels = cfg['channels']
        eligible=[i for i,r in enumerate(cfg['roles']) if r=='microphone'];mic=request.get('channels',eligible)
        if not isinstance(mic,list) or len(set(mic))!=len(mic) or any(i not in eligible for i in mic):raise ValueError('处理通道必须是用户选择的音频角色，EGG 不允许处理')
        if not mic:raise ValueError('当前录音没有麦克风通道；EGG 通道禁止降噪和数字增益处理')
        profile=None;meta={}
        neural=request['kind']=='denoise' and request.get('method')=='dpdfnet'
        if neural:
            from ptb_worker.neural_runtime import enhance,manifest
            def check():
                if Path(cancel_path).exists():
                    raise InterruptedError('模型降噪已取消')
            max_frames=min(cfg['sample_rate']*1800,512*1024*1024//max(1,channels*4))
            if total<=0 or total>max_frames:
                raise ValueError('模型降噪超过有界音频时长或内存预算（最多 30 分钟且不超过 512 MiB），请先分段处理')
            model_item=next((c for c in manifest()['components'] if c.get('id')=='dpdfnet'),None)
            if model_item is None:
                raise ValueError('模型清单缺少 dpdfnet 配置')
            x=read_range(root,source,0,total,limit=max_frames)
            y=enhance(x,cfg['sample_rate'],mic,check=check,
                progress=lambda value:atomic_json(result_path,{'state':'running','progress':value}))
            untouched=[i for i in range(channels) if i not in mic]
            if y.shape!=x.shape or not np.isfinite(y).all() or (untouched and not np.array_equal(x[:,untouched],y[:,untouched])):
                raise ValueError('模型降噪声道、有限值或帧数验证失败')
            spans=[]
            for start in range(0,total,131072):
                check()
                span=save_pcm(root,f"derived/{request['id']}/{len(spans):06d}.f32",y[start:start+131072])
                validate_span(root,span,hash_check=True)
                spans.append(span)
            meta=dict(algorithm='DPDFNet2-48k-HR',model=model_item,processed_channels=mic,
                      resampling='scipy-resample-poly',delay_compensation_samples_48k=1920,original_frames=total)
            atomic_json(result_path,{'state':'complete','spans':spans,'metadata':meta,'frames':total})
            return
        if request['kind']=='denoise':
            noise=request.get('noise')
            if request.get('auto_noise') or noise is None:
                from phonetic_core.recording import auto_noise_profile
                raw=read_range(root,source,0,min(total,cfg['sample_rate']*120),limit=cfg['sample_rate']*120)
                profile,meta=auto_noise_profile(raw[:,mic[0]])
                meta.update({'strength':request['strength'],'auto_noise':True,'processed_channels':mic,'boundary':'1024-frame halo; 131072-frame core blocks; zero pad at outer endpoints'})
            else:
                raw=read_range(root,noise['spans'],noise['start'],noise['end'],limit=cfg['sample_rate']*60)
                profile,meta=noise_profile(raw[:,noise['channel']])
                meta.update({'strength':request['strength'],'noise':noise,'processed_channels':mic,'boundary':'1024-frame halo; 131072-frame core blocks; zero pad at outer endpoints'})
        else:meta={'algorithm':'linear-gain/1','gain_db':request['gain_db'],'processed_channels':mic}
        spans=[];block_frames=131072;halo=1024
        for start in range(0,total,block_frames):
            if Path(cancel_path).exists():raise InterruptedError('处理已取消，原始和当前版本保留')
            end=min(total,start+block_frames);left=max(0,start-halo);right=min(total,end+halo)
            x=read_range(root,source,left,right,limit=block_frames+2*halo)
            y=denoise(x,profile,mic,request['strength']) if profile is not None else gain_audio(x,request['gain_db'],mic)
            y=y[start-left:end-left]
            original=x[start-left:end-left]
            untouched=[i for i in range(channels) if i not in mic]
            if y.shape!=original.shape or not np.isfinite(y).all() or (untouched and not np.array_equal(y[:,untouched],original[:,untouched])):
                raise ValueError('处理输出帧长或 EGG 不变量验证失败')
            span=save_pcm(root,f"derived/{request['id']}/{len(spans):06d}.f32",y)
            validate_span(root,span,hash_check=True);spans.append(span)
            atomic_json(result_path,{'state':'running','progress':end/max(1,total)})
        atomic_json(result_path,{'state':'complete','spans':spans,'metadata':meta,'frames':total})
    except BaseException as exc:
        atomic_json(result_path,{'state':'cancelled' if isinstance(exc,InterruptedError) else 'failed','error':str(exc)})


def _readable_timestamp(value):
    digits=''.join(ch for ch in str(value or '')[:19] if ch.isdigit())
    return f'{digits[:8]}-{digits[8:14]}' if len(digits)>=14 else digits


def _unique_export_name(item,index,include_index,stem_counts,used_names):
    stem=safe_name(item.get('name') or 'recording')
    kind=safe_name(item.get('version',{}).get('kind') or 'raw')
    if include_index:
        base=f'{index+1:04d}_{stem}_{kind}'
    elif stem_counts.get(stem,1)<=1:
        base=stem
    else:
        ts=_readable_timestamp(item.get('started_at') or item.get('version',{}).get('created_at'))
        parts=[stem]
        if ts:parts.append(ts)
        if stem_counts.get(f'{stem}::{ts}',0)>1 or not ts:parts.append(kind)
        base='_'.join(parts)
    candidate=base;suffix=2
    while candidate in used_names:
        candidate=f'{base}_{suffix}';suffix+=1
    used_names.add(candidate)
    return candidate


def export_audio(root,items,target,subtype,result_path,cancel_path,*,max_frames=16_000_000,task_summary=None,include_index=True):
    """At most 256 MiB per 4-channel float WAV; long outputs remain segmented."""
    output=[];target=Path(target)
    batch=target/('录音导出-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uid()[:6])
    try:
        target.mkdir(parents=True,exist_ok=True);batch.mkdir()
        if subtype not in ('FLOAT','PCM_24','PCM_16'):raise ValueError('不支持的 WAV 格式')
        stem_counts={};used_names=set()
        for item in items:
            s=safe_name(item.get('name') or 'recording');ts=_readable_timestamp(item.get('started_at') or item.get('version',{}).get('created_at'))
            stem_counts[s]=stem_counts.get(s,0)+1
            stem_counts[f'{s}::{ts}']=stem_counts.get(f'{s}::{ts}',0)+1
        for index,item in enumerate(items):
            if Path(cancel_path).exists():break
            entry={'take_id':item['id'],'task_snapshot':item.get('task_snapshot'),'version_id':item['version']['id'],'status':'failed','files':[],
                   'sample_rate':item['config']['sample_rate'],'roles':item['config']['roles'],'subtype':subtype,'quality':item.get('quality'),
                   'processing':item['version'].get('metadata',{}),'frame_count':frames(item['version']['spans'])}
            try:
                cfg=item['config'];spans=item['version']['spans'];total=frames(spans)
                # PCM is never silently clipped; caller can explicitly apply a gain version.
                if subtype!='FLOAT':
                    for block in iter_audio(root,spans):
                        positive_limit=1-2**(-15 if subtype=='PCM_16' else -23)
                        if np.max(block,initial=0)>positive_limit or np.min(block,initial=0)<-1:raise ValueError('PCM 导出超过目标量化格式范围，请选择 float32 或先显式减小数字增益')
                chunk_limit=min(max_frames,256*1024*1024//(cfg['channels']*4))
                base_name=_unique_export_name(item,index,include_index,stem_counts,used_names)
                for part,start in enumerate(range(0,total,chunk_limit)):
                    if Path(cancel_path).exists():raise InterruptedError('批量导出已取消，已完成文件保留')
                    end=min(total,start+chunk_limit);name=base_name
                    if total>chunk_limit:name+=f'_part{part+1:04d}'
                    path=batch/(name+'.wav')
                    partial=path.with_name(path.name+'.partial')
                    entry.setdefault('partial_files',[]).append(partial.name)
                    # Exclusive open plus an explicit file descriptor prevents overwrite races.
                    with partial.open('xb') as file_handle:
                        with sf.SoundFile(file_handle,mode='w',samplerate=cfg['sample_rate'],channels=cfg['channels'],format='WAV',subtype=subtype,closefd=False) as handle:
                            for block in iter_audio(root,select(spans,start,end)):
                                if Path(cancel_path).exists():raise InterruptedError('导出已取消')
                                handle.write(block)
                        file_handle.flush();os.fsync(file_handle.fileno())
                    info=sf.info(partial)
                    if info.frames!=end-start or info.samplerate!=cfg['sample_rate'] or info.channels!=cfg['channels'] or info.subtype!=subtype:raise ValueError('导出文件回读格式验证失败')
                    digest=hashlib.sha256()
                    with partial.open('rb') as handle:
                        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
                    if not partial.resolve().is_relative_to(batch.resolve()) or not path.resolve().is_relative_to(batch.resolve()) or path.exists():raise ValueError('导出发布路径无效或已占用')
                    partial.rename(path)
                    entry['partial_files'].remove(partial.name)
                    entry['files'].append({'name':path.name,'start_frame':start,'end_frame':end,'sha256':digest.hexdigest()})
                entry['status']='exported'
            except BaseException as exc:entry['error']=str(exc)
            output.append(entry)
            atomic_json(result_path,{'state':'running','progress':(index+1)/max(1,len(items)),'items':output,'directory_name':batch.name})
        for item in items[len(output):]:output.append({'take_id':item['id'],'status':'cancelled','files':[]})
        manifest={'schema_version':'ptb-recording-export/1','items':output,'task_summary':task_summary or []}
        atomic_json(batch/'manifest.json',manifest)
        with (batch/'manifest.csv').open('x',encoding='utf-8-sig',newline='') as handle:
            writer=csv.writer(handle);writer.writerow(['take_id','task_id','prompt','version','status','file','start_frame','end_frame','sha256','error'])
            for item in output:
                task=item.get('task_snapshot') or {}
                def safe(value):
                    text=str(value or '')
                    return "'"+text if text.startswith(('=','+','-','@','\t','\r')) else text
                for file in item['files'] or [{}]:writer.writerow([item['take_id'],safe(task.get('id')),safe(task.get('prompt')),item.get('version_id',''),item['status'],file.get('name',''),file.get('start_frame',''),file.get('end_frame',''),file.get('sha256',''),safe(item.get('error'))])
            for task in task_summary or []:
                if task['status']!='selected':writer.writerow(['',safe(task['id']),safe(task.get('prompt')),'',task['status'],'','','','',''])
        state='cancelled' if Path(cancel_path).exists() else 'complete'
        atomic_json(result_path,{'state':state,'items':output,'directory_name':batch.name,'success_count':sum(x['status']=='exported' for x in output),'total':len(items)})
    except BaseException as exc:atomic_json(result_path,{'state':'failed','items':output,'error':str(exc),'directory_name':batch.name})
