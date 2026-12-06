import numpy as np
import pytest
from phonetic_core.recording import meter,noise_profile,auto_noise_profile,denoise,auto_denoise,gain_audio,select,remove,insert,frames

def test_meter_raw_and_digital_clipping_separate():
    x=np.array([[.9,-1.0],[.1,.5]],np.float32);m=meter(x,6)
    assert m['raw_clip']==[0,1];assert m['digital_clip']==[1,1];assert m['near_full_scale']==[0,1]
    assert np.array_equal(x,np.array([[.9,-1.],[.1,.5]],np.float32))

@pytest.mark.parametrize('a,b',[(-1,2),(0,11),(5,4),(1.1,2),(True,2)])
def test_invalid_selection(a,b):
    with pytest.raises(ValueError):select([{'start':0,'end':10}],a,b)

def test_selection_across_boundaries_exact():
    s=[{'file':'a','start':10,'end':20},{'file':'b','start':5,'end':15}]
    assert select(s,9,11)==[{'file':'a','start':19,'end':20},{'file':'b','start':5,'end':6}]
    assert frames(remove(s,0,1))==19;assert frames(insert(s,0,select(s,0,1)))==21;assert s[0]['start']==10

def test_noise_rejects_silence_short_and_nonfinite():
    for x in (np.zeros(4000),np.ones(100),np.full(4000,np.nan)):
        with pytest.raises(ValueError):noise_profile(x)

def test_denoise_keeps_all_unselected_channels_exact():
    rng=np.random.default_rng(5);x=rng.normal(0,.02,(12000,3)).astype(np.float32);original=x.copy();profile,_=noise_profile(x[:4000,0]);y=denoise(x,profile,[0]);assert np.array_equal(y[:,1:],x[:,1:]);assert np.array_equal(original,x);assert np.isfinite(y).all();assert y.shape==x.shape

def test_gain_is_explicit_and_does_not_touch_egg():
    x=np.ones((10,2),np.float32)*.5;y=gain_audio(x,6,[0]);assert np.array_equal(x[:,1],y[:,1]);assert y[0,0]>.99;assert x[0,0]==.5

def test_dual_audio_channels_both_processed_when_explicitly_selected():
    rng=np.random.default_rng(11);x=rng.normal(0,.01,(8000,2)).astype(np.float32);profile,_=noise_profile(x[:4000,0]);y=denoise(x,profile,[0,1]);assert not np.array_equal(x[:,0],y[:,0]);assert not np.array_equal(x[:,1],y[:,1]);z=gain_audio(x,6,[0,1]);assert np.allclose(z,x*10**.3);assert y.shape==x.shape


def test_auto_denoise_attenuates_noise_and_preserves_unselected():
    rng = np.random.default_rng(17)
    t = np.arange(16000) / 16000.0
    speech = np.zeros_like(t)
    speech[4000:12000] = 0.35 * np.sin(2 * np.pi * 220 * t[4000:12000])
    noise = rng.normal(0, 0.03, len(t))
    ch0 = (speech + noise).astype(np.float32)
    ch1 = rng.normal(0, 0.02, len(t)).astype(np.float32)
    x = np.column_stack((ch0, ch1))
    y, details = auto_denoise(x, channels=[0], strength=1.2)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
    assert np.array_equal(y[:, 1], x[:, 1])
    assert 0 in details and details[0]['noise_estimation'] == 'auto-quiet-frames'
    noise_rms_before = float(np.sqrt(np.mean(x[:3000, 0] ** 2)))
    noise_rms_after = float(np.sqrt(np.mean(y[:3000, 0] ** 2)))
    assert noise_rms_after < noise_rms_before * 0.5
    with pytest.raises(ValueError):
        auto_noise_profile(np.zeros(4000, dtype=np.float32))
