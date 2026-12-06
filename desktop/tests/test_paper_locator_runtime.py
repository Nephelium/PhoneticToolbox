"""The shared locator must retain its calibrated operating-point sidecar."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from ptb_desktop import paper_locator
from ptb_worker import model_runtime,neural_runtime


@pytest.fixture
def runtime(tmp_path,monkeypatch):
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path))
    binding=tmp_path/'PhoneticToolbox/paper-locator/5783.json';binding.parent.mkdir(parents=True)
    binding.write_text(json.dumps(dict(python='old-python',weights='old-weights',entry='inference.py',pdf_tool_dirs=[])),encoding='utf-8')
    cache=tmp_path/'cache';cache.mkdir()
    weights=cache/'locator.pt';weights.write_bytes(b'pinned test checkpoint')
    weights_sha=hashlib.sha256(weights.read_bytes()).hexdigest()
    policy=cache/'operating-point.json';policy.write_text(json.dumps(dict(weights_sha256=weights_sha,threshold=.1,padding='fixed')),encoding='utf-8')
    monkeypatch.setattr(paper_locator,'WEIGHTS_SHA256',weights_sha)
    monkeypatch.setattr(paper_locator,'POLICY_SHA256',hashlib.sha256(policy.read_bytes()).hexdigest())
    python=tmp_path/'shared-python.exe'
    monkeypatch.setattr(model_runtime,'interpreter',lambda **kwargs:(python,'cpu'))
    components={'paper_locator':weights,'paper_locator_policy':policy}
    monkeypatch.setattr(neural_runtime,'component',lambda kind,**kwargs:components[kind])
    return weights,policy,python


def test_cached_locator_uses_shared_python_and_matching_adjacent_policy(runtime,monkeypatch):
    weights,policy,python=runtime;calls=[];run_kwargs=[]
    def run(command,**kwargs):
        calls.append(command);run_kwargs.append(kwargs)
        assert policy==weights.with_name('operating-point.json') and policy.is_file()
        return SimpleNamespace(returncode=0,stdout=json.dumps([dict(page=1,minimum_plot_pixels=[64,44],candidates=[])]))
    monkeypatch.setattr(paper_locator.subprocess,'run',run)
    assert paper_locator.detect_page('synthetic.pdf',1)==[]
    assert calls[0][0]==str(python) and calls[0][calls[0].index('--weights')+1]==str(weights)
    assert run_kwargs[0].get('stdin') is paper_locator.subprocess.DEVNULL


def test_locator_maps_timeout_and_oserror_to_paper_error(runtime,monkeypatch):
    def fail_timeout(*args,**kwargs):
        raise paper_locator.subprocess.TimeoutExpired('locator',180)
    monkeypatch.setattr(paper_locator.subprocess,'run',fail_timeout)
    with pytest.raises(paper_locator.PaperError,match='超时'):
        paper_locator.detect_page('synthetic.pdf',1)

    def fail_os(*args,**kwargs):
        raise FileNotFoundError('missing python')
    monkeypatch.setattr(paper_locator.subprocess,'run',fail_os)
    with pytest.raises(paper_locator.PaperError,match='无法启动'):
        paper_locator.detect_page('synthetic.pdf',1)


def test_changed_locator_policy_is_rejected_before_inference(runtime,monkeypatch):
    runtime[1].write_text('{"threshold":0.9}',encoding='utf-8')
    monkeypatch.setattr(paper_locator.subprocess,'run',lambda *args,**kwargs:pytest.fail('changed calibration reached inference'))
    with pytest.raises(paper_locator.PaperError,match='校准配置校验失败'):
        paper_locator.detect_page('synthetic.pdf',1)
