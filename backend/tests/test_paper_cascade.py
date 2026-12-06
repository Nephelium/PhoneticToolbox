import hashlib
import json

import numpy as np
import pytest

from ptb_worker import paper_cascade,paper_reconstruction


@pytest.mark.parametrize('known',[False,True])
def test_cascade_conditions_distinguish_user_values_from_estimates(monkeypatch,known):
    prediction=dict(win_length_ms=10,dynamic_range_db=60,min_db=-60,max_db=0)
    monkeypatch.setattr(paper_reconstruction,'predict',lambda *args:prediction)
    received=[]
    monkeypatch.setitem(paper_reconstruction.RECONSTRUCTORS,'amplitude_aoki_mel',
        lambda image,calibration,effective:received.append(effective) or 'audio')
    original,result=paper_reconstruction.reconstruct(np.zeros((8,12),np.uint8),{},'amplitude_aoki_mel',
        window=14 if known else None,db_range=48 if known else None)
    assert original==prediction and result=='audio'
    assert received[0]['window_known'] is known and received[0]['dynamic_known'] is known
    assert received[0]['win_length_ms']==(14 if known else 10)
    assert received[0]['dynamic_range_db']==(48 if known else 60)
    assert 'window_known' not in prediction


@pytest.mark.parametrize('seconds,upper',[(.01,5000),(31,5000),(1,10000)])
def test_cascade_rejects_unsupported_duration_and_band_before_loading_models(monkeypatch,seconds,upper):
    monkeypatch.setattr(paper_cascade,'binding',lambda:pytest.fail('unsupported input reached model loading'))
    with pytest.raises(ValueError,match='0.05–30'):
        paper_cascade.reconstruct(np.zeros((8,12),np.uint8),dict(time_start=0,time_end=seconds,freq_end=upper),{})


def test_cascade_source_or_model_change_is_rejected(tmp_path,monkeypatch):
    root=tmp_path/'research';(root/'scripts').mkdir(parents=True)
    source=root/'scripts'/'inference.py';source.write_text('original',encoding='utf8')
    binary=tmp_path/'model';binary.write_bytes(b'model')
    sha=hashlib.sha256(b'model').hexdigest()
    payload=dict(schema='ptb-paper-cascade/1',research_root=str(root),sources={'inference.py':hashlib.sha256(b'original').hexdigest()},
                 amplitude=dict(path=str(binary),sha256=sha),nafnet=dict(path=str(binary),sha256=sha),python=dict(path=str(binary),sha256=sha))
    path=tmp_path/'current.json';path.write_text(json.dumps(payload),encoding='utf8')
    monkeypatch.setenv('PTB_PAPER_CASCADE_CONFIG',str(path))
    assert paper_cascade.binding()['sources']
    source.write_text('changed',encoding='utf8')
    with pytest.raises(ValueError,match='源码已变化'):paper_cascade.binding()
    path.write_text('{',encoding='utf8')
    with pytest.raises(ValueError,match='文件不完整'):paper_cascade.binding()
