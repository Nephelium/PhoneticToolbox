"""Explicit five-route export, preserving the first three frozen listening tracks."""
from pathlib import Path
import argparse, hashlib, io, json, math, sys
from website_audio_baseline import SITE, ROOT, SETTINGS, verify as verify_basic
from build_website_four_comparison import PARAMETER_SHA
from build_website_gl_comparison import REPAIR_SHA, VOCODER_SHA

LOCK = 'assets/spectrogram-examples/five-way-baseline.json'
KINDS = ('before', 'accelerated', 'predicted', 'pulse', 'after')
LABELS = ('原始 GL', '动量加速 GL', '预测参数 + 动量 GL',
          '预测参数 + 青木初始化 + 动量 GL', '青木初始化动量 GL + NAFNet + BigVGAN')
DISPLAY = dict(sample_rate=24000, window_ms=10, window='Hann', hop=36,
               nfft=1024, dynamic_range_db=60, level='equal playback RMS; shared peak reference per example')

def sha(data): return hashlib.sha256(data).hexdigest()
def read(path): return json.loads(path.read_text('utf-8'))
def write(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', 'utf-8')

def verify(site=SITE):
    basic=verify_basic(site); comparison=read(site/'assets/spectrogram-examples/comparison.json'); lock=read(site/LOCK)
    assert comparison['comparison_schema']=='ptb-five-way/1' and lock['schema']=='ptb-five-way-baseline/1'
    assert comparison['source_report_sha256']==sha(json.dumps(lock,sort_keys=True).encode())
    assert lock['previous_four_way_lock_sha256']==sha((site/'assets/spectrogram-examples/four-way-baseline.json').read_bytes())
    previous=read(site/'assets/spectrogram-examples/four-way-baseline.json')
    assert lock['parameter_model']==previous['parameter_model'] and lock['parameter_model']['sha256']==PARAMETER_SHA
    assert lock['repair']==dict(sha256=REPAIR_SHA,step=6000) and lock['vocoder']==dict(sha256=VOCODER_SHA)
    assert lock['display']==DISPLAY and len(lock['cases'])==len(comparison['pairs'])==6
    rows={r['file']:r for r in read(site/'assets/audio/provenance.json')['files']}
    for name,digest in lock['preserved_audio'].items():
        assert sha((site/'assets/audio'/name).read_bytes())==digest==rows[name]['sha256'],name
    for pair in comparison['pairs']:
        case=lock['cases'][pair['id']]; old=previous['cases'][pair['id']]
        assert pair['input_sha256']==case['input_sha256']==old['input_sha256']==basic['cases'][pair['id']]['input_sha256']
        prediction=pair['parameter_prediction']; assert prediction==old['parameter_prediction']==case['parameter_prediction']
        assert case['spectrograms']==pair['spectrograms']
        assert pair['applied_window_ms']==math.floor(prediction['window_ms']+.5)==prediction['applied_window_ms']
        settings=dict(SETTINGS,momentum=.99,window_ms=pair['applied_window_ms'],dynamic_range_db=prediction['dynamic_range_db'])
        pulse_settings=dict(settings,phase_initialization='aoki-pulse')
        assert pair['predicted_settings']==settings and pair['pulse_settings']==pulse_settings
        assert pair['accelerated_settings']==dict(pair['before_defaults'],momentum=.99)
        for kind in KINDS:
            name=pair[kind]; row=rows[name]; params=row['parameters']; saved=case[kind]
            assert name==saved['file'] and sha((site/'assets/audio'/name).read_bytes())==saved['sha256']==pair[kind+'_sha256']==row['sha256']
            assert row['sample_rate']==24000 and abs(row['duration']-pair['seconds'])<1/24000
            base_gl={k:SETTINGS[k] for k in ('sampling_rate','nfft','hop','iterations','momentum','seed','phase_initialization')}
            assert params['gl']==(base_gl if kind=='before' else dict(SETTINGS,momentum=.99) if kind=='accelerated' else settings if kind=='predicted' else pulse_settings)
            assert params['pulse_initialization'] is (kind in ('pulse','after'))
            assert params['mel_repair'] is (kind=='after') and params['vocoder'] is (kind=='after')
            if kind in KINDS[:3]: assert saved==old[kind]
            if kind in ('predicted','pulse','after'):
                assert params['parameter_prediction']==prediction and params['parameter_model_sha256']==PARAMETER_SHA
                assert params['magnitude_sha256']==old['predicted_magnitude_sha256']
            else: assert params['parameter_prediction'] is False
            if kind in ('pulse','after'):
                assert params['pulse_source_sha256']==case['pulse_source_sha256'] and params['pulse_peak_count']==case['pulse_peak_count']>0
            image=pair['spectrograms'][kind]
            assert image['audio_sha256']==row['sha256'] and image['sha256']==sha((site/image['image']).read_bytes())
            assert image['display']==DISPLAY and image['frequency_range']==pair['frequency_range']
        neural=rows[pair['after']]['parameters']
        assert neural['vocoder_input_file']==pair['pulse'] and neural['vocoder_input_sha256']==pair['pulse_sha256']
        assert neural['repair_model_sha256']==REPAIR_SHA and neural['repair_model_step']==6000 and neural['vocoder_model_sha256']==VOCODER_SHA
        levels=[rows[pair[k]]['rms']*pair['playback_volumes'][pair[k][:-4]] for k in KINDS]
        assert set(pair['playback_volumes'])=={pair[k][:-4] for k in KINDS}
        assert max(levels)-min(levels)<1e-10 and all(0<v<=1 for v in pair['playback_volumes'].values())
    return lock

def generate(args):
    assert not (SITE/LOCK).exists(), 'Five-way exports are frozen; verify instead of regenerating'
    from build_website_four_comparison import verify as verify_four
    previous=verify_four()
    import numpy as np
    from PIL import Image
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    import torch
    assert sha(args.repair.read_bytes())==REPAIR_SHA and torch.load(args.repair,map_location='cpu',weights_only=True)['step']==6000
    assert sha((args.vocoder/'bigvgan_generator.pt').read_bytes())==VOCODER_SHA
    assert torch.cuda.is_available(), 'CUDA required; no implicit CPU fallback'
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(args.research_scripts.resolve())); sys.path.insert(0,str(ROOT/'backend/src/ptb_worker'))
    from aoki_phase_reconstruction import pulse_source, reconstruct
    from compare_five_pulse_vocoders import calibrated_spectrum
    from diagnose_aoki_image import decode
    from m09_pipeline_child import repair
    from vocoder_child import synthesize
    comparison=read(SITE/'assets/spectrogram-examples/comparison.json'); provenance=read(SITE/'assets/audio/provenance.json')
    basic=verify_basic(); rows={r['file']:r for r in provenance['files']}; preserved={n:sha((SITE/'assets/audio'/n).read_bytes()) for n in rows}
    lock=dict(schema='ptb-five-way-baseline/1',previous_four_way_lock_sha256=sha((SITE/'assets/spectrogram-examples/four-way-baseline.json').read_bytes()),
              parameter_model=previous['parameter_model'],repair=previous['repair'],vocoder=previous['vocoder'],preserved_audio=preserved,
              device=torch.cuda.get_device_name(0),display=DISPLAY,cases={},implementation={},
              authorization='2026-10-18: preserve first three routes; fourth predicted parameters + Aoki + momentum .99; fifth same fourth PCM -> NAFNet80 -> BigVGAN')
    for name in ['aoki_phase_reconstruction.py','compare_five_pulse_vocoders.py','diagnose_aoki_image.py']:
        lock['implementation'][name]=sha((args.research_scripts/name).read_bytes())
        assert lock['implementation'][name]==previous['implementation'][name]
    for name in ['m09_pipeline_child.py','vocoder_child.py','m09_neural_models.py']:
        lock['implementation'][name]=sha((ROOT/'backend/src/ptb_worker'/name).read_bytes())
        assert lock['implementation'][name]==previous['implementation'][name]
    rms=lambda a:float(np.sqrt(np.mean(np.asarray(a,dtype=np.float64)**2)))
    def encode(wave,count):
        assert np.isfinite(wave).all() and abs(len(wave)-count)<=2 and rms(wave)>1e-7
        wave=np.pad(wave,(0,max(0,count-len(wave))),mode='edge')[:count]
        gain=min(.08/rms(wave),.95/max(float(np.abs(wave).max()),1e-12))
        stream=io.BytesIO(); wavfile.write(stream,24000,np.int16(np.clip(wave*gain,-1,1)*32767)); payload=stream.getvalue()
        sr,pcm=wavfile.read(io.BytesIO(payload)); values=pcm.astype(np.float64)/32768
        assert sr==24000 and len(pcm)==count and pcm.ndim==1 and np.isfinite(values).all()
        return payload,values,dict(sample_rate=sr,duration=count/sr,peak=float(np.abs(values).max()),rms=rms(values),presentation_gain=gain,
            waveform=[round(float(np.abs(c).max()),4) for c in np.array_split(values,72)])
    pending=[]
    for pair in comparison['pairs']:
        old=previous['cases'][pair['id']]; prediction=pair['parameter_prediction']; window_ms=pair['applied_window_ms']; win=window_ms*16
        assert window_ms==math.floor(prediction['window_ms']+.5) and 24<win<=512
        gray=np.asarray(Image.open(SITE/basic['cases'][pair['id']]['input_file']).convert('L'))
        amplitude=decode(gray,prediction['dynamic_range_db'])
        magnitude,times,length=calibrated_spectrum(amplitude,pair['seconds'],*pair['frequency_range'],hop=24)
        assert sha(magnitude.tobytes())==old['predicted_magnitude_sha256']
        excitation,meta=pulse_source(amplitude,times,16000,length); assert len(meta['peak_times'])>0
        sources=torch.from_numpy(excitation[None]).to('cuda'); tensor=torch.from_numpy(magnitude[None]).to('cuda')
        waves,curve=reconstruct(tensor,win,24,length,iterations=32,momentum=.99,sources=sources,seed=20261015)
        count=round(pair['seconds']*24000); payload,pcm,stats=encode(resample_poly(waves[32][0],3,2),count)
        pulse_name='spectrum-predicted-aoki-fast-32i-'+pair['id']+'.wav'; after_name='spectrum-predicted-aoki-vocoder-32i-'+pair['id']+'.wav'
        neural,inference=synthesize(pcm,24000,args.vocoder,feature_transform=lambda features,h:repair(features,dict(freq_start=pair['frequency_range'][0],freq_end=pair['frequency_range'][1]),h,checkpoint=args.repair),device='cuda')
        assert inference['inference_device']=='cuda'; neural_payload,_,neural_stats=encode(neural,count)
        settings=dict(pair['predicted_settings'],phase_initialization='aoki-pulse')
        common=dict(gl=settings,input_sha256=pair['input_sha256'],parameter_prediction=prediction,parameter_model_sha256=PARAMETER_SHA,
                    pulse_initialization=True,pulse_source_sha256=sha(excitation.tobytes()),pulse_peak_count=len(meta['peak_times']),
                    magnitude_sha256=old['predicted_magnitude_sha256'],source=rows[pair['before']]['parameters']['source'])
        for name,data,info,params,desc in [
            (pulse_name,payload,stats,dict(common,route='预测窗宽/dB → 青木脉冲初始化 → 动量 Griffin–Lim',mel_repair=False,vocoder=False,convergence=curve),LABELS[3]),
            (after_name,neural_payload,neural_stats,dict(common,route='同一预测参数青木动量 GL PCM → NAFNet80 → BigVGAN',mel_repair=True,vocoder=True,
             vocoder_input_file=pulse_name,vocoder_input_sha256=sha(payload),repair_model_sha256=REPAIR_SHA,repair_model_step=6000,vocoder_model_sha256=VOCODER_SHA,inference=inference),LABELS[4])]:
            destination=SITE/'assets/audio'/name; assert name not in rows and not destination.exists(), 'Refusing to replace audio: '+name
            params['presentation_gain']=info.pop('presentation_gain')
            row=dict(rows[pair['before']],file=name,sha256=sha(data),parameters=params,description=pair['id']+' · '+desc,**info)
            provenance['files'].append(row); rows[name]=row; pending.append((destination,data))
        pair['four_way_history']={k:pair[k] for k in ('after','after_sha256','playback_volumes')}
        pair.update(pulse=pulse_name,pulse_sha256=sha(payload),after=after_name,after_sha256=sha(neural_payload),pulse_settings=settings)
        target=min(rows[pair[k]]['rms'] for k in KINDS); pair['playback_volumes']={pair[k][:-4]:target/rows[pair[k]]['rms'] for k in KINDS}
        lock['cases'][pair['id']]=dict(input_sha256=pair['input_sha256'],parameter_prediction=prediction,pulse_source_sha256=common['pulse_source_sha256'],pulse_peak_count=common['pulse_peak_count'],
                                     **{k:dict(file=pair[k],sha256=pair[k+'_sha256']) for k in KINDS})
        print('FIVE_WAY '+pair['id']+' '+str(window_ms)+' ms / pulses '+str(common['pulse_peak_count']),flush=True)
    assert len(pending)==12 and all(sha((SITE/'assets/audio'/n).read_bytes())==d for n,d in preserved.items())
    payloads={p.name:data for p,data in pending}
    # View all five actual outputs with identical analysis and a shared dB reference.
    import librosa
    for pair in comparison['pairs']:
        spectra={}
        for kind in KINDS:
            name=pair[kind]; sr,pcm=wavfile.read(io.BytesIO(payloads[name] if name in payloads else (SITE/'assets/audio'/name).read_bytes()))
            assert sr==24000
            wave=pcm.astype(np.float64)/32768*pair['playback_volumes'][name[:-4]]
            spectrum=np.abs(librosa.stft(wave,n_fft=DISPLAY['nfft'],hop_length=DISPLAY['hop'],win_length=240,window='hann'))
            frequencies=librosa.fft_frequencies(sr=sr,n_fft=DISPLAY['nfft'])
            spectra[kind]=spectrum[(frequencies>=pair['frequency_range'][0])&(frequencies<=pair['frequency_range'][1])]
        reference=max(float(x.max()) for x in spectra.values()); pair['spectrograms']={}
        for kind,spectrum in spectra.items():
            db=20*np.log10(np.maximum(spectrum,reference*1e-6)/reference)
            pixels=np.uint8(np.clip(-db/60,0,1)*255)[::-1]
            picture=Image.fromarray(pixels).resize((768,104),Image.Resampling.LANCZOS)
            stream=io.BytesIO(); picture.save(stream,format='PNG'); data=stream.getvalue()
            name='assets/spectrogram-examples/five-'+pair['id']+'-'+kind+'.png'; assert not (SITE/name).exists()
            pending.append((SITE/name,data)); pair['spectrograms'][kind]=dict(image=name,sha256=sha(data),audio_sha256=pair[kind+'_sha256'],display=DISPLAY,
                frequency_range=pair['frequency_range'],reference_magnitude=reference,width=768,height=104)
        lock['cases'][pair['id']]['spectrograms']=pair['spectrograms']
    for path,data in pending:path.write_bytes(data)
    comparison.update(comparison_schema='ptb-five-way/1',source_report_sha256=sha(json.dumps(lock,sort_keys=True).encode()),
        processing='五路32次：原始GL、固定参数动量GL、预测参数动量GL、预测参数青木初始化动量GL、同一第四路PCM接80带NAFNet与BigVGAN。前三路沿用原字节，等RMS播放衰减。')
    for path,value in [(SITE/'assets/audio/provenance.json',provenance),(SITE/'assets/spectrogram-examples/comparison.json',comparison),(SITE/LOCK,lock)]:write(path,value)
    verify(); print(json.dumps(dict(success=True,cases=6,tracks=30,new_audio=12,spectrograms=30,preserved_audio=len(preserved),device=lock['device'])))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--generate',action='store_true'); parser.add_argument('--site',type=Path,default=SITE)
    for name in ('research-scripts','repair','vocoder'):parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    if args.generate:
        assert args.site==SITE and all(getattr(args,k) for k in ('research_scripts','repair','vocoder')); generate(args)
    else:verify(args.site); print(json.dumps(dict(success=True,cases=6,tracks=30)))
