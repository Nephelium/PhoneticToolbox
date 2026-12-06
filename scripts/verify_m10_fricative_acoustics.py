"""Measure short sustained built-ins without writing audio or using a device."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np
from scipy.signal import butter, correlate, find_peaks, sosfiltfilt, welch
from scipy.io import wavfile

from workbench_source import ROOT, bind_sources


VOICED_FRICATIVES=('β','v','ð','z̪','z','z̠','ʒ','ʐ','ʑ','ʝ','ɣ','ʁ','ʕ','ʢ','ɦ','ɮ̪','ɮ','ɮ̠')
SYMBOLS=('s','ʃ','f','ɬ','l',*VOICED_FRICATIVES)


def metrics(audio, sample_rate, reference_f0):
    # Discard onset transients. Thirty exact 120-Hz cycles remain at 48 kHz.
    y=np.array(audio[-round(sample_rate*.25):],dtype=float,copy=True)
    y-=y.mean()
    low=sosfiltfilt(butter(4,[70,900],fs=sample_rate,btype='bandpass',output='sos'),y)
    def acf(x):
        full=correlate(x,x,method='fft',mode='full')[len(x)-1:]
        return full/np.maximum(full[0],1e-30)
    ac=acf(low)
    minimum,maximum=round(sample_rate/350),round(sample_rate/60)
    peaks,_=find_peaks(ac[minimum:maximum+1])
    peaks=peaks+minimum
    peak=int(max(peaks,key=lambda p:ac[p])) if peaks.size else minimum+int(np.argmax(ac[minimum:maximum+1]))
    at_reference=round(sample_rate/reference_f0)
    # Remove the coherent period-averaged waveform. Remaining high-band power
    # is a noise proxy, independent of simply finding high harmonic energy.
    period=round(sample_rate/reference_f0)
    cycles=y[-(len(y)//period)*period:].reshape(-1,period)
    coherent=cycles.mean(axis=0)
    harmonics=np.fft.rfft(coherent)/period
    low_power=2*float(np.sum(abs(harmonics[1:7])**2))
    residual=(cycles-coherent).ravel()
    frequency,power=welch(y,fs=sample_rate,nperseg=2048,noverlap=1024)
    _,noise=welch(residual,fs=sample_rate,nperseg=2048,noverlap=1024)
    high=(frequency>=3000)&(frequency<=12000)
    upper=(frequency>=6000)&(frequency<=12000)
    broad=(frequency>=800)&(frequency<=12000)
    middle=(frequency>=800)&(frequency<3000)
    denominator=max(float(power.sum()),1e-30)
    weight=noise[high]
    noise_power=float(noise[high].sum())*(frequency[1]-frequency[0])
    return dict(coherent_h1_h6_dbfs=float(10*np.log10(max(low_power,1e-30))),
                residual_3_12khz_dbfs=float(10*np.log10(max(noise_power,1e-30))),
                rms=float(np.sqrt(np.mean(y*y))),low_acf_peak=float(ac[peak]),
                f0_acf_hz=float(sample_rate/peak),low_acf_at_reference=float(ac[at_reference]),
                raw_acf_at_reference=float(acf(y)[at_reference]),
                power_3_12khz=float(power[high].sum()),fraction_3_12khz=float(power[high].sum()/denominator),
                fraction_6_12khz=float(power[upper].sum()/denominator),
                residual_power_3_12khz=float(noise[high].sum()),
                residual_power_0p8_12khz=float(noise[broad].sum()),
                residual_power_0p8_3khz=float(noise[middle].sum()),
                residual_fraction_3_12khz=float(noise[high].sum()/denominator),
                residual_centroid_3_12khz=float((frequency[high]*weight).sum()/max(float(weight.sum()),1e-30)),
                residual_flatness_3_12khz=float(np.exp(np.log(np.maximum(weight,1e-30)).mean())/max(float(weight.mean()),1e-30)))


def frontend_catalog(engine):
    source="""
import {readFileSync} from 'node:fs';
import {applyBuiltinDefaults,builtinCatalog} from './frontend/public/vocal-tract/presets.js';
const meta=JSON.parse(readFileSync(0,'utf8'));
applyBuiltinDefaults(meta,JSON.parse(readFileSync('./frontend/public/vocal-tract/default-presets.json','utf8')));
process.stdout.write(JSON.stringify(builtinCatalog(meta)));
"""
    metadata={**engine.metadata(),'default_f0':engine.default_f0}
    result=subprocess.run(['node','--input-type=module','-e',source],input=json.dumps(metadata),
                          cwd=ROOT,text=True,encoding='utf-8',capture_output=True,check=True,timeout=30)
    return {item['name']:item for item in json.loads(result.stdout)}


def previous_starter(engine, symbol, current):
    """Restore the controls changed since the preceding JD2 voiced-fricative bank."""
    original=deepcopy(current)
    source={'ʢ':(800.,.2,3.),'ɦ':(800.,.65,6.)}.get(symbol,(1450.,.45,5.))
    original['source'].update(zip(('pressure_pa','opening_mm','posterior_gap_mm2'),source))
    geometry={
        'z':{'TS3':.32}, 'ʒ':{'TTY':.5938,'TBY':1.26},
        'ɮ':{'TBY':-.2881,'TCY':-2.4763,'TS3':-.8},
        'ɮ̪':{'TBY':-.2881,'TCY':-2.4763,'TS3':-.35},
        'ɮ̠':{'TBY':.371,'TS3':-.35},
    }
    for name,value in geometry.get(symbol,{}).items():
        original['params'][engine.names.index(name)]=value
    return original


def listening_comparison(engine, catalog, destination=None):
    """Measure every voiced starter. Optionally write /z ʒ v ɮ/ in A/B order."""
    clips={};levels={}
    for symbol in VOICED_FRICATIVES:
        pair={}
        for label,pose in [('previous',previous_starter(engine,symbol,catalog[symbol])),('current',catalog[symbol])]:
            engine.set_manual_root(pose.get('manual_root',False))
            tube=engine.prepare_tube(pose['params'],**{k:pose[k] for k in ('lip_width','larynx_height','tongue_shape','lip_shape')})
            glottis=engine.glottis(pose['f0'],source=pose['source'])
            engine.reset_tube(tube,glottis)
            audio=engine.block_tube(tube,glottis,round(.70*engine.sr))
            pair[label]=metrics(audio,engine.sr,pose['f0'])
            if destination and symbol in ('z','ʒ','v','ɮ'):
                fade=np.linspace(0,1,round(.01*engine.sr))
                audio[:len(fade)]*=fade;audio[-len(fade):]*=fade[::-1]
                clips[symbol,label]=audio
        old,new=pair['previous'],pair['current']
        pair['noise_delta_db']=new['residual_3_12khz_dbfs']-old['residual_3_12khz_dbfs']
        pair['harmonic_delta_db']=new['coherent_h1_h6_dbfs']-old['coherent_h1_h6_dbfs']
        assert new['low_acf_at_reference']>.70 and abs(new['f0_acf_hz']-120.)<4.,(symbol,new)
        if symbol in ('z','ʒ','v','ɮ'):
            assert pair['noise_delta_db']>3. and pair['harmonic_delta_db']>-4.,(symbol,pair)
        if symbol.startswith('ɮ'):
            p=catalog[symbol]
            state=engine.snapshot(p['params'],.75,p['lip_width'],p['larynx_height'],p['tongue_shape'],p['lip_shape'])
            sections=[s for s in state['airway_sections'] if state['centerline'][s['index']][2]>11 and s['area']>.01 and
                      (s['upper'][48] is None or s['upper'][48]-s['lower'][48]<1e-5)]
            assert sections,(symbol,'missing anterior midline contact with open lateral passage')
            pair['midline_closed_with_lateral_area_cm2']=[s['area'] for s in sections]
        levels[symbol]=pair
    if destination:
        samples=np.concatenate([clip for symbol in ('z','ʒ','v','ɮ') for clip in
            (clips[symbol,'previous'],np.zeros(round(.18*engine.sr)),clips[symbol,'current'],np.zeros(round(.45*engine.sr)))])
        destination.parent.mkdir(parents=True,exist_ok=True)
        wavfile.write(destination,engine.sr,np.int16(np.round(samples*(.8*32767/np.max(np.abs(samples))))))
    return levels


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--listening-wav',type=Path,help='Write an equal-gain JD2 comparison for listening')
    parser.add_argument('--speaker',action='append',choices=('JD2','JD2-2D'))
    args=parser.parse_args();bind_sources()
    from phonetic_core.vocal_tract.engine import Engine
    from phonetic_core.vocal_tract.source import validate_source
    report={'duration_s':.4,'paired_duration_s':.70,'analysis_last_s':.25,'models':{},
            'scope':'Raw native VTL tube synthesis; measurements precede audition gain. Optional listening WAV uses one shared gain.'}
    with zipfile.ZipFile(ROOT/'resources/vocal_tract/sources/VTL2.4-API-source.zip') as archive:
        header=archive.read('Developer/Sources/Tube.h').decode('utf-8')
        report['tube_articulator_enum']=header.split('enum Articulator',1)[1].split('};',1)[0].strip()
    for speaker in args.speaker or ('JD2','JD2-2D'):
        engine=Engine(speaker,resource_dir=ROOT/'resources/vocal_tract/native')
        try:
            catalog=frontend_catalog(engine);rows={}
            engine.configure_perturbation(None)
            for symbol in SYMBOLS:
                pose=catalog[symbol];source=validate_source(pose.get('source'),engine.source_presets)
                settings=engine.glottis(pose['f0'],source=source)
                pair={}
                for label,tract in [('target',pose),('a_same_source',catalog['a'])]:
                    engine.set_manual_root(tract.get('manual_root',False))
                    tube=engine.prepare_tube(tract['params'],tract.get('lip_width',1.),tract.get('larynx_height',0.),tract.get('tongue_shape'),tract.get('lip_shape'))
                    engine.reset_tube(tube,settings)
                    audio=engine.block_tube(tube,settings,round(.4*engine.sr))
                    assert np.isfinite(audio).all()
                    pair[label]=metrics(audio,engine.sr,pose['f0'])
                    if label=='target':
                        areas=tube['areas'];k=16+int(np.argmin(areas[16:]));at=np.cumsum(tube['lengths'])-.5*tube['lengths']
                        pair['tube']=dict(oral_min_cm2=float(areas[k]),at_cm=float(at[k]),articulator_at_min=int(tube['articulators'][k]),articulator_counts={str(int(a)):int((tube['articulators']==a).sum()) for a in np.unique(tube['articulators'])})
                numerator=pair['target']['residual_power_3_12khz'];denominator=pair['a_same_source']['residual_power_3_12khz']
                pair['residual_high_vs_a_db']=float(10*np.log10(max(numerator,1e-30)/max(denominator,1e-30)))
                for band in ('0p8_12khz','0p8_3khz'):
                    numerator=pair['target']['residual_power_'+band];denominator=pair['a_same_source']['residual_power_'+band]
                    pair['residual_'+band+'_vs_a_db']=float(10*np.log10(max(numerator,1e-30)/max(denominator,1e-30)))
                pair['source']=source;pair['requested_f0_hz']=pose['f0'];rows[symbol]=pair
            report['models'][speaker]={'geometry_method':engine.geometry_method,'symbols':rows}
            report['models'][speaker]['paired_fricatives']=listening_comparison(
                engine,catalog,args.listening_wav if speaker=='JD2' else None)
        finally:engine.close()
    raw=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(raw,encoding='utf-8')
    print(raw)


if __name__=='__main__':main()
