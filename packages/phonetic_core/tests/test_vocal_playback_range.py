"""Native range rendering keeps absolute controls but only synthesizes selected samples."""
import json
import zlib
from pathlib import Path
import numpy as np
import pytest
from phonetic_core.vocal_tract.engine import Engine
from phonetic_core.vocal_tract.animation import prepare_animation,validate_playback_range
from phonetic_core.vocal_tract.trajectory import validate_frames,validate_pitch_curve

ROOT=Path(__file__).resolve().parents[3]

@pytest.fixture
def engine():
    e=Engine('JD2-2D',resource_dir=ROOT/'resources/vocal_tract/native')
    yield e
    e.close()

def frame(e,**extra):
    return dict(params=e.presets['a'],f0=120,lip_width=1,duration=.4,name='a',**extra)

def test_range_synthesizes_only_selected_samples_with_absolute_pitch_and_geometry(engine,monkeypatch):
    frames=[frame(engine,text='啊',text_group=0),frame(engine,silent=True)]
    before=json.dumps(frames,default=list);sizes=[];block=engine.block_tube
    def count(t,g,n=960):
        sizes.append(n);return block(t,g,n)
    monkeypatch.setattr(engine,'block_tube',count)
    result=prepare_animation(engine,frames,pitch_curve=[[0,120],[1,440]],playback_range=[.2,.6])
    assert sum(sizes)==19200
    assert len(result['audio'])==19200 and result['duration']==.4
    assert result['source_start']==.2 and result['times'][0]==0
    assert result['times'][-1]==pytest.approx(.4)
    assert np.all(result['audio'][9600:]==0)
    assert np.isfinite(result['audio']).all() and np.max(np.abs(result['audio'][:9600]))>0
    first=json.loads(zlib.decompress(result['pictures'][0]))
    assert first['f0']==pytest.approx(200)
    assert result['timeline'][0]['f0']==pytest.approx(200)
    assert result['timeline'][-1]['f0'] is None
    assert json.dumps(frames,default=list)==before

def test_planar_minute_and_word_labels_survive_validation_without_rendering_a_minute(engine):
    f=frame(engine,text='歌',text_group=7);f['duration']=60
    valid=validate_frames(engine,[f]);assert valid[0]['duration']==60 and valid[0]['text']=='歌'
    assert valid[0]['text_group']==7
    f['duration']=60.001
    with pytest.raises(ValueError):validate_frames(engine,[f])
    f['duration']=4;engine.speaker='JD2'
    with pytest.raises(ValueError):validate_frames(engine,[f])

def test_high_pitch_is_real_native_control_and_b5_is_rejected(engine):
    assert engine.glottis(440)[0]==440
    assert engine.glottis(600)[0]==600
    with pytest.raises(ValueError):engine.glottis(987.7666)
    assert validate_pitch_curve([[0,440],[1,600]])==[[0,440],[1,600]]
    f=frame(engine);f.update(f0=440,duration=.3)
    y=prepare_animation(engine,[f],pictures_enabled=False)['audio'][4800:12000]
    # An independent periodicity check near A4, measured from the output PCM.
    lags=range(100,120);corr=[np.dot(y[:-lag],y[lag:])/(np.linalg.norm(y[:-lag])*np.linalg.norm(y[lag:])) for lag in lags]
    measured=engine.sr/list(lags)[int(np.argmax(corr))]
    assert abs(measured-440)<5

@pytest.mark.parametrize('value',[[.4,.2],[-1,.2],[0,2],[.1,.1],[0,float('nan')],['0',.2],[0,.000001]])
def test_invalid_ranges_are_rejected(engine,value):
    with pytest.raises(ValueError):validate_playback_range(value,[frame(engine)],engine.sr)
