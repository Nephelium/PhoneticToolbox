"""Optional weights remain pinned and reusable without network access."""
import hashlib
import io
import json
from pathlib import Path

import pytest

from ptb_worker import neural_runtime


def test_rgb_weights_download_then_reload_offline(tmp_path, monkeypatch):
    from ptb_worker import m09_parameters as parameters
    source = Path(__file__).resolve().parents[2] / 'packages/phonetic_core/src/phonetic_core/spec2wav/data'
    raw = (source / (parameters.MODEL + '.npz')).read_bytes()
    info = json.loads((source / (parameters.MODEL + '.json')).read_text('utf8'))
    package = tmp_path / 'package'
    data = package / 'data'
    data.mkdir(parents=True)
    (data / (parameters.MODEL + '.json')).write_text(json.dumps(info), 'utf8')
    monkeypatch.setattr(parameters, 'files', lambda name: package)
    monkeypatch.setenv('PTB_NEURAL_ROOT', str(tmp_path / 'components'))
    item = dict(runtime='host-numpy',id='spec2wav_parameters', version='fixture', file=parameters.MODEL + '.npz',
                bytes=len(raw), sha256=info['sha256'], url='https://example.invalid/pinned-model')
    monkeypatch.setattr(neural_runtime, 'manifest', lambda: dict(components=[item]))
    calls = []
    monkeypatch.setattr(neural_runtime.urllib.request, 'urlopen', lambda *a, **k: calls.append(a[0]) or io.BytesIO(raw))
    parameters.weights.cache_clear()
    parameters.model_info.cache_clear()
    try:
        first = parameters.weights()
        assert first and all(not value.flags.writeable for value in first.values())
        assert calls == [item['url']]
        parameters.weights.cache_clear()
        def offline(*args, **kwargs):
            raise AssertionError('A verified model must work offline')
        monkeypatch.setattr(neural_runtime.urllib.request, 'urlopen', offline)
        second = parameters.weights()
        assert first.keys() == second.keys()
        assert all((first[key] == second[key]).all() for key in first)
    finally:
        parameters.weights.cache_clear()
        parameters.model_info.cache_clear()


@pytest.mark.parametrize('payload', [b'bad', b'correct-extra', b'CORRECT'])
def test_incomplete_or_corrupt_download_does_not_replace_cache(tmp_path, monkeypatch, payload):
    item = dict(runtime='host-numpy',id='fixture', version='v1', file='model.bin', bytes=7,
                sha256=hashlib.sha256(b'correct').hexdigest(), url='https://example.invalid/model')
    monkeypatch.setenv('PTB_NEURAL_ROOT', str(tmp_path))
    monkeypatch.setattr(neural_runtime, 'manifest', lambda: dict(components=[item]))
    monkeypatch.setattr(neural_runtime.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(payload))
    target = tmp_path / 'v1/model.bin'
    target.parent.mkdir()
    target.write_bytes(b'previous-invalid')
    with pytest.raises(ValueError):
        neural_runtime.component('fixture')
    assert target.read_bytes() == b'previous-invalid'
    assert not list(target.parent.glob('*.partial'))


def test_damaged_cache_is_redownloaded_and_reverified(tmp_path, monkeypatch):
    raw = b'correct'
    item = dict(runtime='host-numpy',id='fixture', version='v1', file='model.bin', bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(), url='https://example.invalid/model')
    monkeypatch.setenv('PTB_NEURAL_ROOT', str(tmp_path))
    monkeypatch.setattr(neural_runtime, 'manifest', lambda: dict(components=[item]))
    monkeypatch.setattr(neural_runtime.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(raw))
    target = tmp_path / 'v1/model.bin'
    target.parent.mkdir()
    target.write_bytes(b'CORRECT')
    assert neural_runtime.component('fixture').read_bytes() == raw
