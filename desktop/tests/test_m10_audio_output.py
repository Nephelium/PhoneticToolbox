"""M10 playback keeps its PCM clock while adapting shared WASAPI endpoints."""
from types import SimpleNamespace

import numpy as np
import pytest

from ptb_desktop.vocal_tract import audio_output as audio


@pytest.mark.parametrize('host,rate,channels', [
    ('Windows WASAPI', 44100, 2), ('Windows WASAPI', 48000, 1),
    ('ALSA', 48000, 2),
])
@pytest.mark.parametrize('enabled', [True,False])
@pytest.mark.parametrize('mode', ['test', 'preview', 'animation'])
def test_buffer_playback_preserves_samples_and_clock(monkeypatch, host, rate, channels, mode, enabled):
    engine=SimpleNamespace(sr=48000,default_f0=120.,params=np.zeros(19),glottis=lambda *a,**k:None)
    device={'id':host+'|test','index':7,'name':'test','channels':channels}
    monkeypatch.setattr(audio,'output_devices',lambda:[device])
    monkeypatch.setattr(audio.sd,'WasapiSettings',lambda **kw:SimpleNamespace(**kw))
    writes=[]
    class Stream:
        latency=.04
        def __init__(self,**kw):
            assert kw['device']==7 and kw['samplerate']==48000
            extra=kw['extra_settings']
            if host=='Windows WASAPI':
                assert extra.auto_convert and not extra.exclusive
            else:assert extra is None
            if rate!=kw['samplerate'] and not (extra and extra.auto_convert):
                raise RuntimeError('Invalid sample rate')
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def write(self,block):writes.append(block.copy());return False
    monkeypatch.setattr(audio.sd,'OutputStream',Stream)
    player=audio.LiveAudio(engine,playback_allowed=True)
    player.auto_gain=enabled
    samples=np.linspace(-.05,.05,1440)
    player.start(samples,mode=mode)
    player.thread.join(2)
    assert not player.thread.is_alive() and player.completed and player.error is None
    assert player.position()==pytest.approx(.03)
    actual=np.concatenate(writes)
    expected=(audio.audition_samples(np.pad(samples,(0,480)),.8,0)*(min(32,10**(-1/20)/max(abs(audio.audition_samples(samples,1,0)))) if enabled else 1)).astype(np.float32)
    assert actual.shape==(1920,channels)
    for ch in range(channels):np.testing.assert_array_equal(actual[:,ch],expected)
    assert engine.sr==48000


def test_output_start_failure_is_visible_and_thread_stops(monkeypatch):
    device={'id':'Windows WASAPI|test','index':7,'name':'test','channels':2}
    monkeypatch.setattr(audio,'output_devices',lambda:[device])
    monkeypatch.setattr(audio.sd,'WasapiSettings',lambda **kw:None)
    def fail(**kw):raise RuntimeError('device disconnected during opening')
    monkeypatch.setattr(audio.sd,'OutputStream',fail)
    engine=SimpleNamespace(sr=48000,default_f0=120.,params=np.zeros(19),glottis=lambda *a,**k:None)
    player=audio.LiveAudio(engine,playback_allowed=True)
    player.start(np.zeros(960));player.thread.join(2)
    assert not player.active and not player.completed
    assert player.error=='device disconnected during opening'
    player.stop()


def test_disconnected_saved_output_falls_back_without_rewriting_preference(monkeypatch,tmp_path):
    import json
    device={'id':'Windows WASAPI|current','index':7,'name':'current','channels':2}
    monkeypatch.setattr(audio,'output_devices',lambda:[device])
    engine=SimpleNamespace(sr=48000,default_f0=120.,params=np.zeros(19))
    config=tmp_path/'audio-settings.json'
    original=json.dumps({'device':'Windows WASAPI|disconnected','volume':.37,'gain_db':3})
    config.write_text(original,encoding='utf-8')
    player=audio.LiveAudio(engine,playback_allowed=True,config_path=config)
    assert player.device_key==device['id'] and player.device_fallback
    assert player.volume==.37 and player.gain_db==3
    assert config.read_text(encoding='utf-8')==original
    player.configure(device=device['id'])
    assert not player.device_fallback


def test_output_lost_after_startup_resolves_before_opening_and_no_devices_is_explicit(monkeypatch):
    device={'id':'Windows WASAPI|current','index':7,'name':'current','channels':2}
    monkeypatch.setattr(audio,'output_devices',lambda:[device])
    engine=SimpleNamespace(sr=48000,default_f0=120.,params=np.zeros(19))
    player=audio.LiveAudio(engine,playback_allowed=True)
    player.device_key='Windows WASAPI|disconnected'
    player._resolve_device([device])
    assert player.device_key==device['id'] and player.device_fallback
    monkeypatch.setattr(audio,'output_devices',lambda:[])
    with pytest.raises(ValueError,match='音频输出设备'):player.start(np.zeros(960))
    assert not player.active and player.thread is None and player.error
