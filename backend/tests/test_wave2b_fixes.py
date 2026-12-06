"""Targeted Wave 2B regression tests for backend contracts, M01/M05/M07/M09/M16 workers."""
import io
import json
import subprocess
import wave

import numpy as np
import pytest

from ptb_api.m09_components import component_failure_code
from ptb_api.preferences import FIELDS, validate_values
from ptb_api.spec2wav_models import Spec2WavConfig
from ptb_worker import acoustic_errors, model_runtime, neural_runtime, paper_cascade
from ptb_worker.acoustic_stream_child import _merge_backend_observations


def test_preferences_accepts_m19_and_new_m01_m03_m08_m16_fields():
    assert 'M19' in FIELDS
    validate_values('M19', {'panelWidths': {'left': 300}})
    validate_values('M01', {'egg': {'enabled': True, 'values': {'f0_method': 'praat/2', 'egg_channel': 0}}})
    validate_values('M03', {'keep_swift_f0': True, 'egg_f0_method': 'praat/2', 'batchConfig': {'mode': 'batch', 'keep_swift_f0': False, 'egg_f0_method': 'praat/2'}})
    validate_values('M08', {'f0_method': 'swift'})
    validate_values('M16', {'denoiseMethod': 'dpdfnet'})


def test_spec2wav_amplitude_pipeline_range_prevalidation():
    default_cfg = Spec2WavConfig(algorithm='amplitude_pipeline')
    assert default_cfg.freq_end == 8000
    assert default_cfg.n_iter == 64
    assert default_cfg.phase_initialization == 'pulse'
    with pytest.raises(ValueError, match='8000 Hz'):
        Spec2WavConfig(algorithm='amplitude_pipeline', freq_end=9000)
    with pytest.raises(ValueError, match='0.05'):
        Spec2WavConfig(algorithm='amplitude_pipeline', time_start=0.0, time_end=0.02, freq_end=8000)


def test_cascade_and_component_errors_preserve_public_codes():
    assert 'm09_shared_runtime_missing' in acoustic_errors.ACOUSTIC_ERRORS
    assert acoustic_errors.public_error(ValueError('m09_shared_runtime_missing')) == 'm09_shared_runtime_missing'
    err = paper_cascade.CascadeError('missing cascade', 'm09_vocoder_missing')
    assert acoustic_errors.public_error(err) == 'm09_vocoder_missing'
    timeout_err = subprocess.TimeoutExpired(cmd=['python'], timeout=120)
    assert component_failure_code(timeout_err) == 'm09_download_timeout'


def test_model_runtime_ensure_falls_back_to_install_for_model_only_vocoder(tmp_path, monkeypatch):
    component_dir = tmp_path / 'vocoder'
    (component_dir / 'model').mkdir(parents=True)
    # No env/python.exe (model-only component) and no shared current() interpreter
    installed_called = []
    fake_python = tmp_path / 'managed' / 'python.exe'
    fake_python.parent.mkdir(parents=True)
    fake_python.write_bytes(b'py')
    state = {'ready': False}

    def fake_current():
        return None if not state['ready'] else {'path': str(fake_python)}

    def fake_install():
        installed_called.append(True)
        state['ready'] = True

    monkeypatch.setattr(model_runtime, 'current', fake_current)
    monkeypatch.setattr(model_runtime, 'interpreter', lambda **kw: (fake_python, 'cpu'))
    from ptb_worker import vocoder_components
    monkeypatch.setattr(vocoder_components, 'installed', lambda: component_dir)
    monkeypatch.setattr(vocoder_components, 'install', fake_install)

    resolved = model_runtime.ensure()
    assert resolved == fake_python
    assert installed_called == [True]


def test_neural_runtime_no_download_guard_and_component_lookup(tmp_path, monkeypatch):
    monkeypatch.setenv('PTB_NEURAL_ROOT', str(tmp_path))
    item = neural_runtime.component_entry('dpdfnet')
    assert item['id'] == 'dpdfnet'
    assert neural_runtime.has_local_component('dpdfnet') is False
    with pytest.raises(ValueError, match='neural_component_unavailable'):
        neural_runtime.component('dpdfnet', allow_download=False)


def test_merge_backend_observations_deduplicates_and_merges_tracks():
    events = [
        {'stage': 'reaper', 'actual': 'native_reaper', 'reason': None},
        {'stage': 'reaper', 'actual': 'native_reaper', 'reason': None},
        {
            'stage': 'egg_praat',
            'actual': 'Praat AC on filtered EGG',
            'owned_start_s': 20.0,
            'owned_end_s': 21.0,
            'times_s': [19.99, 20.0, 20.5, 21.0],
            'f0_hz': [99.0, 100.0, 101.0, 102.0],
        },
        {
            'stage': 'egg_praat',
            'actual': 'Praat AC on filtered EGG',
            'owned_start_s': 0.0,
            'owned_end_s': 20.0,
            'times_s': [0.025, 19.975, 20.025],
            'f0_hz': [110.0, 111.0, 112.0],
        },
        {
            'stage': 'swift',
            'actual': 'swift-f0/0.3.0',
            'owned_start_s': 0.0,
            'owned_end_s': 20.0,
            'times_s': [0.0, 19.984],
            'f0_hz': [200.0, 201.0],
            'confidence': [0.95, 0.96],
        },
        {
            'stage': 'swift',
            'actual': 'swift-f0/0.3.0',
            'owned_start_s': 20.0,
            'owned_end_s': 21.0,
            'times_s': [20.0, 20.992],
            'f0_hz': [202.0, 203.0],
            'confidence': [0.97, 0.98],
        },
    ]
    merged = _merge_backend_observations(events)
    by_stage = {e['stage']: e for e in merged}
    assert len(merged) == 3
    assert by_stage['egg_praat']['times_s'] == [0.025, 19.975, 20.0, 20.5]
    assert by_stage['egg_praat']['f0_hz'] == [110.0, 111.0, 100.0, 101.0]
    assert by_stage['egg_praat']['owned_start_s'] == 0.0
    assert by_stage['egg_praat']['owned_end_s'] == 21.0
    assert by_stage['swift']['times_s'] == [0.0, 19.984, 20.0, 20.992]
    assert by_stage['swift']['confidence'] == [0.95, 0.96, 0.97, 0.98]


def test_m05_alignment_rejects_non_pcm16_wav(tmp_path):
    from ptb_worker.m05_alignment import suggest_offset
    wav_path = tmp_path / 'audio_recording.wav'
    with wave.open(str(wav_path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(1)
        handle.setframerate(8000)
        handle.writeframes(bytes([128] * 800))
    res = suggest_offset(tmp_path, {'audio': {'present': True}})
    assert res['available'] is False
    assert res['reason'] == 'legacy_estimator_requires_pcm16'


def test_m05_alignment_reports_structured_unavailability_and_valid_offset(tmp_path):
    from ptb_worker.m05_alignment import suggest_offset

    sr = 8000
    t_audio = np.arange(sr * 3, dtype=np.float64) / sr
    silent_wav = tmp_path / 'audio_recording.wav'
    with wave.open(str(silent_wav), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(np.zeros(sr * 3, dtype='<i2').tobytes())
    lip_times = np.linspace(0.0, 3.0, 91)
    lip_open = 0.2 + 0.1 * np.sin(2.0 * np.pi * lip_times)
    frames_path = tmp_path / 'frames.jsonl'
    frames_path.write_text(
        '\n'.join(
            json.dumps({'index': i, 'time_s': float(t), 'detected': True, 'points': None, 'metrics': {'open': float(v)}})
            for i, (t, v) in enumerate(zip(lip_times, lip_open, strict=True))
        ) + '\n',
        encoding='utf-8',
    )
    res_silent = suggest_offset(tmp_path, {'audio': {'present': True}})
    assert res_silent['available'] is False
    assert res_silent['offset_seconds'] is None
    assert res_silent['reason'] == 'silent_audio'
    assert res_silent['method'] == 'lip_audio_offset/2'

    # Valid correlated envelope with +0.25s offset (lip delayed relative to audio)
    env = np.exp(-0.5 * ((t_audio - 1.2) / 0.12) ** 2) + 0.8 * np.exp(-0.5 * ((t_audio - 2.1) / 0.1) ** 2)
    pcm = (env * np.sin(2.0 * np.pi * 440.0 * t_audio) * 20000.0).astype('<i2')
    with wave.open(str(silent_wav), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())
    lip_open_corr = np.exp(-0.5 * (((lip_times + 0.25) - 1.2) / 0.12) ** 2) + 0.8 * np.exp(-0.5 * (((lip_times + 0.25) - 2.1) / 0.1) ** 2)
    frames_path.write_text(
        '\n'.join(
            json.dumps({'index': i, 'time_s': float(t), 'detected': True, 'points': None, 'metrics': {'open': float(v)}})
            for i, (t, v) in enumerate(zip(lip_times, lip_open_corr, strict=True))
        ) + '\n',
        encoding='utf-8',
    )
    res_valid = suggest_offset(tmp_path, {'audio': {'present': True}})
    assert res_valid['available'] is True
    assert res_valid['reason'] is None
    assert abs(res_valid['offset_seconds'] - 0.25) <= 0.02
    assert res_valid['score'] is not None and res_valid['score'] > 0.5
    assert res_valid['applied'] is False


def test_m07_science_appends_swift_source_id(monkeypatch):
    from types import SimpleNamespace
    from ptb_worker import m07_science

    sr = 11025
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = (0.3 * np.sin(2.0 * np.pi * 150.0 * t) * 32767.0).astype('<i2')
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(sig.tobytes())
    raw = buf.getvalue()
    digest = m07_science.sha(raw)
    ref = {'asset_id': '00000000-0000-4000-8000-000000000001', 'sha256': digest}
    req = {
        'project_id': '00000000-0000-4000-8000-000000000002',
        'idempotency_key': 'idem-m07-swift-1',
        'action': 'analyze',
        'source': ref,
        'target': ref,
        'analysis': {'f0_backend': 'swift'},
    }
    monkeypatch.setattr(
        neural_runtime,
        'swift',
        lambda audio, f0_min, f0_max: SimpleNamespace(
            times=np.linspace(0.0, 0.5, 50),
            values=np.full(50, 150.0, dtype=np.float64),
        ),
    )
    files = dict(m07_science.compute({'request': req}, {'source': raw, 'target': raw}))
    meta = json.loads(files['m07.ptb.json'].decode('utf-8'))
    assert 'SRC-SWIFTF0' in meta['source_ids']


def test_recording_child_dpdfnet_metadata_and_progress(monkeypatch):
    import soundfile as sf
    from ptb_worker import recording_child

    buf = io.BytesIO()
    sf.write(buf, np.zeros((1600, 2), dtype=np.float32), 16000, format='WAV', subtype='FLOAT')
    raw = buf.getvalue()
    seen = {}

    def fake_enhance(audio, rate, channels, *, check=None, progress=None, allow_download=True):
        seen['check'] = check
        seen['progress'] = progress
        seen['allow_download'] = allow_download
        check()
        progress(0.5)
        return audio.copy()

    monkeypatch.setattr(neural_runtime, 'enhance', fake_enhance)
    marks = []
    _, meta = recording_child.compute(
        [raw],
        {
            'action': 'denoise',
            'method': 'dpdfnet',
            'roles': ['microphone', 'egg'],
            'channels': [0],
            'strength': 1.0,
            'gain_db': 0.0,
            'subtype': 'FLOAT',
        },
        check=lambda: marks.append('checked'),
        progress=lambda v: marks.append(('prog', v)),
    )
    assert meta['source_ids'] == ['SRC-DPDFNET', 'SRC-PRAAT']
    assert meta['model']['id'] == 'dpdfnet'
    assert marks == ['checked', ('prog', 0.5)]
