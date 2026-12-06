"""Real private worker, no device output; independent temporary profile."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import pytest
from ptb_desktop.vocal_tract.client import VocalTractClient

ROOT=Path(__file__).resolve().parents[2]

def test_worker_persistence_cancel_restart_and_owned_shutdown(tmp_path):
    c=VocalTractClient(ROOT/'resources/vocal_tract/native',tmp_path,playback_allowed=False)
    try:
        meta=c.invoke('meta');p=meta['presets']['l']
        f={'params':p,'duration':.15,'f0':125,'lip_width':1,'name':'/l/ 录制','manual_root':False}
        assert c.invoke('keyframes',{'frames':[f]*50})['saved']==50
        assert len(c.invoke('keyframes/load')['frames'])==50
        state=c.invoke('pose',{'params':p,'revision':1,'section':109})
        assert state['oral_min_area']>.1
        with pytest.raises(RuntimeError,match='过期'):c.invoke('pose',{'params':p,'revision':1})
        with ThreadPoolExecutor(2) as pool:
            job=pool.submit(c.invoke,'animation/prepare',{'frames':[dict(f,duration=3)]*4})
            time.sleep(.15);c.invoke('animation/stop')
            with pytest.raises(RuntimeError,match='取消'):job.result(timeout=10)
        process=c.process;c.close();assert process.poll() is not None
        assert c.invoke('keyframes/load')['frames'][0]['name']=='/l/ 录制'
        with pytest.raises(RuntimeError,match='禁止'):c.invoke('live',{'active':True})
    finally:c.close()

def test_queued_render_cannot_revive_after_stop(tmp_path):
    from ptb_desktop.vocal_tract.runtime import Runtime
    r=Runtime(ROOT/'resources/vocal_tract/native',tmp_path,playback_allowed=False)
    try:
        queued=r.cancel_generation;r.invoke('deactivate')
        with pytest.raises(ValueError,match='排队'):r.invoke('preview',{},generation=queued)
        assert r.live.active is False
    finally:r.close()


def test_two_windows_do_not_share_native_state_or_profile(tmp_path):
    clients=[VocalTractClient(ROOT/'resources/vocal_tract/native',tmp_path/str(i),playback_allowed=False) for i in range(2)]
    try:
        with ThreadPoolExecutor(2) as pool:
            metadata=list(pool.map(lambda c:c.invoke('meta'),clients))
        assert clients[0].process.pid!=clients[1].process.pid
        frame={'params':metadata[0]['presets']['l'],'name':'first window','duration':.2}
        clients[0].invoke('keyframes',{'frames':[frame]})
        assert clients[1].invoke('keyframes/load')['frames']==[]
        a=clients[0].invoke('pose',{'params':metadata[0]['presets']['l'],'revision':1})
        b=clients[1].invoke('pose',{'params':metadata[1]['presets']['t'],'revision':1})
        assert a['oral_min_area']>.1 and b['oral_min_area']<.001
    finally:
        for client in clients:client.close()

def test_dense_editor_sections_audio_and_model_state(tmp_path):
    import base64
    import io
    import json
    import wave
    import zlib
    import numpy as np
    c=VocalTractClient(ROOT/'resources/vocal_tract/native',tmp_path,playback_allowed=False)
    try:
        c.invoke('speaker/select',{'speaker':'W02'});meta=c.invoke('meta')
        controls=meta['presets']
        probes=[{'params':controls['a'],'larynx_height':0.},{'params':controls['i'],'larynx_height':0.}]
        blob=c.invoke('inversion/geometry',{'speaker':'W02','poses':probes,'display':True})['display']
        batch=json.loads(zlib.decompress(base64.b64decode(blob)))
        assert batch['samples']==[[0,0],[1,1]]
        assert batch['poses'][0]['walls']!=batch['poses'][1]['walls']
        assert all(p['walls'] and p['contours']['tongue'] for p in batch['poses'])
        count=3200
        ref=(.2*np.sin(np.arange(count)*2*np.pi*160/16000)).astype('<f4')
        request={'speaker':'W02','sampleCount':count,'samples':base64.b64encode(ref).decode(),
                 'method':'sentence-edited','controls':[None]+[controls['a']]*15,
                 'silence':[True]+[False]*15,'noise':[False]*16,
                 'pitchHz':[160.],'pitchTimes':[0.],'source':[800,.2,3,800]}
        def render():
            response=c.invoke('inversion/audio',request)
            with wave.open(io.BytesIO(base64.b64decode(response['wav']))) as wav:
                assert wav.getframerate()==48000 and wav.getnframes()==count*3
                return np.frombuffer(wav.readframes(wav.getnframes()),'<i2')
        previous=render();request['controls'][8]=controls['i'];edited=render()
        assert np.ptp(edited.astype(float))>200 and not np.array_equal(previous,edited)
        assert c.invoke('meta')['section_count']==meta['section_count']
        assert c.invoke('keyframes/load')['frames']==[]
        with pytest.raises(RuntimeError):
            c.invoke('inversion/geometry',{'speaker':'JD2','poses':probes,'display':True})
    finally:c.close()

def test_desktop_bridge_replies_to_oversize_vocal_request():
    import json
    from types import SimpleNamespace
    from ptb_desktop.host import Bridge
    replies=[]
    host=SimpleNamespace(window=None,vocalReady=SimpleNamespace(emit=lambda token,raw:replies.append((token,json.loads(raw)))))
    Bridge.vocal(host,'owned-request','x'*8_000_001)
    token,reply=replies[0]
    assert token=='owned-request' and not reply['ok']
    assert reply['display']['key']=='native.errors.vocalTract.gestureMessageLimit'

@pytest.mark.parametrize('method', ['recording-edited', 'candidate', 'sentence-edited'])
def test_scored_inversion_changes_pitch_and_duration_on_common_word_clock(tmp_path, method):
    import base64
    import io
    import wave
    import numpy as np
    import parselmouth

    client=VocalTractClient(ROOT/'resources/vocal_tract/native',tmp_path,playback_allowed=False)
    try:
        rate=48000
        n=rate
        # Two .4-s voiced intervals separated by .2 s of silence. The score adds
        # .2 s to word one and .01 s + one sample to word two.
        knots=[0,19200,28800,n]
        target=[0,28800,38400,58081]
        t=np.arange(n)/rate
        recording=.2*np.sin(2*np.pi*160*t)
        recording[knots[1]:knots[2]]=0.
        hop=200 if method=='sentence-edited' else 320
        times=np.arange(0,16000,hop)/16000
        silent=(times>=.4)&(times<.6)
        reference=np.where(silent,0.,160.)
        edited=np.where(times<.4,240.,reference)
        request={'speaker':'JD2','sampleCount':16000,'method':method,'score':{
            'stepSeconds':hop/16000,'pitchHz':edited.tolist(),'referencePitch':reference.tolist(),
            'sourceSamples':knots,'targetSamples':target}}
        if method=='recording-edited':
            pcm24=np.rint(recording*8388607).astype('<i4').view('u1').reshape(-1,4)[:,:3]
            request.update(samples=base64.b64encode(pcm24.tobytes()).decode(),scale=1.,sampleFormat='s24le')
        else:
            vowel=client.invoke('meta')['presets']['a']
            if method=='sentence-edited':
                request.update(samples=base64.b64encode(recording[::3].astype('<f4')).decode(),
                    controls=[vowel]*len(times),silence=silent.tolist(),noise=silent.tolist(),
                    pitchTimes=[0.],pitchHz=[160.],source=[800,.2,3,800])
            else:
                request.update(path=np.where(silent,-1,0).tolist(),pitch=reference.tolist(),
                    poses=[{'params':vowel,'larynx_height':0.}],power5ms=None)
        response=client.invoke('inversion/audio',request)
        with wave.open(io.BytesIO(base64.b64decode(response['wav']))) as wav:
            assert wav.getframerate()==rate and wav.getnframes()==target[-1]
            y=np.frombuffer(wav.readframes(wav.getnframes()),'<i2').astype(float)
        for start,end,expected in [(.1,.53,240.),(.85,1.13,160.)]:
            tone=parselmouth.Sound(y[round(start*rate):round(end*rate)],rate)
            f=tone.to_pitch(pitch_floor=70,pitch_ceiling=500).selected_array['frequency']
            assert abs(np.median(f[f>0])-expected)<4
        assert np.max(abs(y[round(.67*rate):round(.73*rate)])) < .025*np.max(abs(y))
    finally:
        client.close()

def test_subrange_picture_offsets_end_exactly_at_the_last_audio_sample(tmp_path):
    """An interval late in a clip must also satisfy Web Animations' offsets <= 1."""
    client=VocalTractClient(ROOT/'resources/vocal_tract/native',tmp_path,playback_allowed=False)
    try:
        client.invoke('speaker/select',{'speaker':'W02'})
        pose={'params':client.invoke('meta')['presets']['a'],'duration':2.95,'f0':160}
        start,end=524316,551715
        result=client.invoke('animation/prepare',{'frames':[pose]*4,'playback_range':[start/48000,end/48000]})
        times=result['times']
        assert 0==times[0] and times[-1]==result['duration']==(end-start)/48000
        assert all(0<=a<=b<=result['duration'] for a,b in zip(times,times[1:]))
    finally:
        client.close()

@pytest.mark.parametrize("speaker",["JD2","JD2-2D","W02","W02-2D"])
def test_reference_formants_match_live_without_revising_pose(tmp_path,speaker):
    from ptb_desktop.vocal_tract.runtime import Runtime
    r=Runtime(ROOT/'resources/vocal_tract/native',tmp_path,playback_allowed=False)
    try:
        r.invoke('speaker/select',{'speaker':speaker})
        meta=r.invoke('meta')
        poses=[{'params':meta['presets'][symbol],'lip_width':1.05} for symbol in ('a','l')]
        expected=[r.invoke('pose',{**pose,'revision':idx+1}) for idx,pose in enumerate(poses)]
        request={'poses':poses,'speaker':speaker,'section_count':meta['section_count']}
        state=r.state()
        got=r.invoke('formants/reference',request)
        assert got['resonances']==[p['resonances'][:2] for p in expected]
        assert got['nasalPorts']==pytest.approx([p['nasal']['port_area'] for p in expected])
        with pytest.raises(ValueError):
            r.invoke('formants/reference',{**request,'poses':[poses[0],dict(poses[1],lip_width=2)]})
        assert r.state()==state
        assert r.engine._current_tube()['areas']==pytest.approx(r.live.tube['areas'])
    finally:r.close()
