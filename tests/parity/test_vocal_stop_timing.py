"""Actual native PCM and control landmarks for signed VOT."""
import json
from pathlib import Path
import numpy as np
import pytest
from phonetic_core.vocal_tract.engine import Engine
from phonetic_core.vocal_tract.animation import prepare_animation
from phonetic_core.vocal_tract.trajectory import validate_frames,sample_trajectory
from phonetic_core.vocal_tract.source import validate_source

ROOT=Path(__file__).resolve().parents[2]

def frames(engine,vot,closure=.15,release=.008,aspiration=0):
    base=json.loads((ROOT/'frontend/public/vocal-tract/default-presets.json').read_text('utf-8'))['presets']['t'] if engine.speaker in ('JD2','JD2-2D') else {'params':engine.presets['t']}
    a=dict(params=engine.presets['a'],name='a',lip_width=1.,f0=120.,duration=.2,source=validate_source(None,engine.source_presets))
    stop={**base,'name':'t','lip_width':1.,'f0':120.,'source':validate_source(None,engine.source_presets),'duration':closure+release+aspiration,
          'stop_timing':dict(closure=closure,release=release,aspiration=aspiration,vot=vot)}
    return validate_frames(engine,[stop,a])

@pytest.fixture(params=['JD2','W02'])
def engine(request):
    e=Engine(request.param,resource_dir=ROOT/'resources/vocal_tract/native')
    yield e
    e.close()

def test_negative_vot_has_native_periodic_prevoicing_and_preserves_closure(engine):
    negative=frames(engine,-.1)
    positive=frames(engine,.008)
    original=json.dumps(negative)
    y=prepare_animation(engine,negative,pictures_enabled=False)['audio']
    unvoiced=prepare_animation(engine,positive,pictures_enabled=False)['audio']
    start,end=round(.075*engine.sr),round(.14*engine.sr)
    x=y[start:end];noise=unvoiced[start:end];period=round(engine.sr/120)
    correlation=np.corrcoef(x[:-period],x[period:])[0,1]
    assert correlation>.8,correlation
    assert np.sqrt(np.mean(x*x))>10*np.sqrt(np.mean(noise*noise))
    assert np.sqrt(np.mean(x*x))>.05*np.sqrt(np.mean(y[round(.21*engine.sr):round(.3*engine.sr)]**2))
    presets=engine.source_presets
    assert sample_trajectory(negative,.02,presets=presets)['source']['opening_mm']==0
    assert sample_trajectory(negative,.02,presets=presets)['source']['vibration']==0
    assert sample_trajectory(negative,.1,presets=presets)['params']==negative[0]['params']
    assert sample_trajectory(negative,.1,presets=presets)['source']['vibration']==1
    assert len(y)==round(.358*engine.sr)
    assert json.dumps(negative)==original

def test_positive_onset_at_frame_end_does_not_voice_the_preceding_native_block(engine,monkeypatch):
    f=frames(engine,.05,aspiration=.042)
    presets=engine.source_presets
    # Before the onset the glottis is the speaker's voiceless-plosive shape. Its
    # relative amplitude is negative, which the native model treats as no vibration.
    assert sample_trajectory(f,.2,presets=presets)['source']['vibration']<=1e-12
    assert sample_trajectory(f,.201,presets=presets)['source']['vibration']==pytest.approx(.5)
    assert sample_trajectory(f,.202,presets=presets)['source']['vibration']==1
    calls=[];offset=0;block=engine.block_tube
    def record(tube,g,n=960):
        nonlocal offset
        calls.append((offset,offset+n,float(g[engine.gnames.index('rel_amp')])));offset+=n
        return block(tube,g,n)
    monkeypatch.setattr(engine,'block_tube',record)
    clip=prepare_animation(engine,f,pictures_enabled=False)
    onset=round(.2*engine.sr)
    assert all(v<=1e-10 for a,b,v in calls if b<=onset)
    assert any(v==1 and b==onset+96 for a,b,v in calls)
    assert len(clip['audio'])==round(.4*engine.sr)

def test_minimum_timing_and_continuous_release_landmarks(engine):
    f=frames(engine,-.01,closure=.01,release=.001)
    assert f[0]['duration']==pytest.approx(.011)
    presets=engine.source_presets
    assert sample_trajectory(f,.009,presets=presets)['params']==f[0]['params']
    np.testing.assert_allclose(sample_trajectory(f,.011,presets=presets)['params'],f[1]['params'],rtol=0,atol=1e-12)
    assert sample_trajectory(f,.009,presets=presets)['source']['vibration']==1
    y=prepare_animation(engine,f,pictures_enabled=False)['audio']
    assert len(y)==round(.211*engine.sr) and np.isfinite(y).all()

def test_stop_start_splits_native_blocks_without_early_prephonatory_adduction(engine,monkeypatch):
    f=frames(engine,-.1);lead={**f[1],'duration':.203};f=[lead,*f]
    calls=[];offset=0;block=engine.block_tube
    def record(tube,g,n=960):
        nonlocal offset
        calls.append((offset,offset+n,float(g[engine.gnames.index('rel_amp')])));offset+=n
        return block(tube,g,n)
    monkeypatch.setattr(engine,'block_tube',record)
    prepare_animation(engine,f,pictures_enabled=False)
    boundary=round(.203*engine.sr)
    assert any(b==boundary and a<b and v==1 for a,b,v in calls)
    assert any(a==b==boundary and v==0 for a,b,v in calls)
    assert not any(a<boundary<b for a,b,v in calls)

def test_old_timing_documents_and_packs_remain_readable(engine):
    from phonetic_core.vocal_tract.document import make_document,sequence_document
    from phonetic_core.vocal_tract.preset_pack import make_pack,validate_pack
    f=frames(engine,-.1,aspiration=.042)
    doc=make_document(engine,f,[]);assert doc['stop_timing_method']=='m10/stop-timing/2'
    old={**doc,'stop_timing_method':'m10/stop-timing/1'}
    restored=sequence_document(engine,old);assert restored['frames']==doc['frames']
    assert '前浊' in restored['geometry_notice']
    pack=make_pack(engine,{'presets':[f[0]]});assert pack['stop_timing_method']=='m10/stop-timing/2'
    pack.pop('stop_timing_method');assert '前浊' in validate_pack(engine,pack)['geometry_notice']
    with pytest.raises(ValueError):sequence_document(engine,{**doc,'stop_timing_method':'future'})


@pytest.mark.parametrize('speaker',['JD2','JD2-2D'])
def test_generated_aspirated_stops_keep_one_vot_and_a_release_posture_on_the_beat(speaker):
    from types import SimpleNamespace
    from phonetic_core.vocal_tract.document import make_document,sequence_document
    from phonetic_core.vocal_tract.session import Runtime
    engine=Engine(speaker,resource_dir=ROOT/'resources/vocal_tract/native')
    try:
        runtime=Runtime(engine,None,SimpleNamespace())
        poses={'t':engine.presets['t'],'a':engine.presets['a']}
        catalog=[dict(name=name,params=p,lip_width=1.,f0=120.,duration=.2,source=validate_source(None,engine.source_presets)) for name,p in poses.items()]
        score={'bpm':96,'notes':[{'midi':50,'beats':1,'carry':False}],'vibrato':False}
        def generate(aspirated):
            return runtime.invoke('sequence/ipa',dict(text='t a',presets=catalog,score=score,stop_timing=True,
                plans=[[{'symbol':'t','aspirated':aspirated},{'symbol':'a','nucleus':True}]]))['motion']
        plain=generate(False);sung=generate(True)
        f=sung['frames'][0];timing=f['stop_timing']
        assert plain['duration']==sung['duration']==.625
        assert plain['frames'][0]['stop_timing']['vot']<.035 and timing['vot']>.09
        assert f['name']=='tʰ' and not any(p.get('aspiration') for p in sung['frames'])
        assert sample_trajectory(sung['frames'],.10,presets=engine.source_presets)['source']['vibration']<=0
        assert sample_trajectory(sung['frames'],.18,presets=engine.source_presets)['source']['vibration']==1
        assert not np.allclose(f['params'],f['stop_release']['params'])
        doc=make_document(engine,sung['frames'],sung['curve'])
        assert sequence_document(engine,doc)['frames'][0]['stop_release']==f['stop_release']
        raw=runtime.invoke('sequence/ipa',dict(text='tʰa',presets=catalog,stop_timing=True))
        assert not raw['missing'] and raw['frames'][0]['stop_timing']==timing
        authored={'closure':.08,'release':.006,'vot':.03,'aspiration':.024}
        catalog[0].update(stop_timing=authored,duration=.11)
        manual=generate(True)['frames'][0]
        assert manual['stop_timing']==authored and 'stop_release' not in manual
    finally:
        engine.close()


def test_silence_restart_builds_pressure_without_an_impulse(engine, monkeypatch):
    vowel = frames(engine, .008)[-1]
    sequence = [vowel, {**vowel, 'silent': True, 'duration': .073}, vowel]
    onset = round((vowel['duration'] + .073) * engine.sr)
    block = engine.block_tube
    cursor = 0
    pressures = []

    def record(tube, source, count=960):
        nonlocal cursor
        if onset <= cursor < onset + round(.036 * engine.sr):
            pressures.append((cursor, count, source[1]))
        cursor += count
        return block(tube, source, count)

    monkeypatch.setattr(engine, 'block_tube', record)
    wave = prepare_animation(engine, sequence, pictures_enabled=False)['audio']
    assert not np.any(wave[round(vowel['duration'] * engine.sr):onset])
    restart = [p for start, count, p in pressures if count > 0]
    assert len(restart) >= 8
    assert 0 < restart[0] < .05 * restart[-1]
    assert np.all(np.diff(restart) >= 0)
    assert np.max(abs(wave[onset:onset + round(.01 * engine.sr)])) < .15 * np.max(abs(wave[onset:]))


def test_acoustic_timing_of_740ms_vot_against_matched_controls():
    engine=Engine('JD2-2D',resource_dir=ROOT/'resources/vocal_tract/native')
    sr=engine.sr
    try:
        def render(closure,release,aspiration,vot):
            poses=frames(engine,vot/1000,closure/1000,release/1000,aspiration/1000)
            return prepare_animation(engine,poses,pictures_enabled=False)['audio'].astype(float)

        def window(wave,start_ms,end_ms):
            return wave[round(sr*start_ms/1000):round(sr*end_ms/1000)]

        def rms(x):
            return np.sqrt(np.mean(x*x))

        def burst_peak(wave,start_ms):
            # Strongest 2 ms window within the first 40 ms after opening.
            return max(range(start_ms,start_ms+40),key=lambda t:rms(window(wave,t,t+2)))

        def periodic_end(wave):
            # Endpoint of first 30 ms window with substantial periodic energy at 120 Hz.
            period=round(sr/120)
            threshold=.25*rms(wave[-round(.1*sr):])
            for t in range(30,round(len(wave)*1000/sr)):
                x=window(wave,t-30,t)
                if rms(x)>threshold and np.corrcoef(x[:-period],x[period:])[0,1]>.8:
                    return t
            raise AssertionError('No sustained vowel detected in rendered PCM')

        long=render(60,8,732,740)
        later_burst=render(160,8,632,640)
        slower_opening=render(60,40,700,740)
        early_voice=render(60,8,732,40)
        short=render(60,8,32,40)
        poses=frames(engine,.740,.060,.008,.732)
        rest={**poses[1],'silent':True,'duration':.8}
        silent=prepare_animation(engine,[rest,poses[1]],pictures_enabled=False)['audio']

        assert len(long)==len(early_voice)==len(later_burst)==len(slower_opening)==len(silent)==sr
        assert len(short)==round(.3*sr)
        assert not np.any(window(silent,0,800))
        assert 60<=burst_peak(long,60)<68
        assert 160<=burst_peak(later_burst,160)<168
        assert burst_peak(slower_opening,60)>burst_peak(long,60)+3
        assert rms(window(long,60,68))>8*rms(window(later_burst,60,68))
        for start in (180,380,680):
            aspiration=window(long,start,start+80)
            period=round(sr/120)
            assert rms(aspiration)>1e-5
            assert abs(np.corrcoef(aspiration[:-period],aspiration[period:])[0,1])<.4
        assert 800<=periodic_end(long)<=840
        assert 100<=periodic_end(early_voice)<=140
        assert abs(periodic_end(short)-periodic_end(early_voice))<=4
        assert 680<=periodic_end(long)-periodic_end(short)<=720
    finally:
        engine.close()

def test_short_kana_stop_notes_keep_native_release_and_authored_timings(engine):
    from types import SimpleNamespace
    from phonetic_core.vocal_tract.session import Runtime
    runtime=Runtime(engine,None,SimpleNamespace(source=None))
    catalog=[dict(params=v,name=k,f0=160.,duration=.2) for k,v in engine.presets.items()]
    catalog.extend(dict(p,duration=.2) for p in engine.starter_poses.values())
    for consonant,vowel,lyric in [('d','a','だ'),('p','i','ぴ'),('b','a','ば')]:
        plans=[[{'symbol':consonant,'text':lyric},{'symbol':vowel,'text':lyric,'nucleus':True}]]
        body=dict(text=f'{consonant} {vowel}',plans=plans,presets=catalog,stop_timing=True,
                  score={'bpm':148,'vibrato':False,'notes':[{'midi':62,'beats':.25,'carry':False}]})
        result=runtime.invoke('sequence/ipa',body)
        motion=result['motion'];stop,nucleus=motion['frames']
        old=result['frames'][0];scale=stop['duration']/old['duration']
        assert 0<scale<1 and nucleus['duration']>=.05-1e-10
        timing=stop['stop_timing']
        for key,value in old['stop_timing'].items():
            assert timing[key]==pytest.approx(value*scale)
        assert timing['closure']>=.01 and timing['release']>=.001
        presets=engine.source_presets
        closure=sample_trajectory(motion['frames'],timing['closure']/2,presets=presets)
        after=sample_trajectory(motion['frames'],stop['duration']+.005,presets=presets)
        np.testing.assert_allclose(closure['params'],stop['params'])
        if engine.speaker=='JD2':
            assert not np.allclose(after['params'],nucleus['params'])
            settled=sample_trajectory(motion['frames'],stop['duration']+nucleus['duration']*.5,presets=presets)
            np.testing.assert_allclose(settled['params'],nucleus['params'])
            legacy=[{k:v for k,v in stop.items() if k!='stop_release'},nucleus]
            np.testing.assert_allclose(sample_trajectory(legacy,stop['duration']+.005,presets=presets)['params'],nucleus['params'])
        else:
            np.testing.assert_allclose(after['params'],nucleus['params'])
        def tube_areas(pose):
            engine.set_manual_root(pose.get('manual_root',False))
            return engine.prepare_tube(pose['params'],pose['lip_width'],pose.get('larynx_height',0),
                                       pose.get('tongue_shape'),pose.get('lip_shape'))['areas']
        closed=tube_areas(closure);site=12+int(closed[12:].argmin())
        assert closed[site]<.002 and tube_areas(after)[site]>.1
        audio=prepare_animation(engine,motion['frames'],pictures_enabled=False,pitch_curve=motion['curve'])['audio']
        assert len(audio)==round(60/148*.25*engine.sr)
        assert np.isfinite(audio).all() and np.ptp(audio)>0
        fixed=dict(old,stop_timing=dict(old['stop_timing']))
        refused=runtime.invoke('sequence/ipa',{**body,'presets':[*catalog,fixed]})
        assert refused['score_issue']['key']=='song_short'
        assert refused['frames'][0]['stop_timing']==old['stop_timing']
