"""Tests for silent media conversion, PyAV media bridge, and auto-denoise paths."""
import base64
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
import pytest
import soundfile as sf

from ptb_desktop.annotation import AnnotationFiles
from ptb_desktop.file_provider import FileAccessError, FileProvider
from ptb_desktop.media_bridge import MediaBridge, denoise_wav_file
from ptb_worker.recording_child import compute as recording_compute
from ptb_api.recording_models import RecordingConfig


def _m05_python():
    env = os.environ.get('PTB_M05_PYTHON')
    if env and Path(env).is_file():
        return env
    candidate = Path(__file__).resolve().parents[2] / '.venv' / 'm05' / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    return str(candidate) if candidate.is_file() else sys.executable


def _make_wav_bytes(path: Path, *, sample_rate: int = 16000, seconds: float = 0.5, freq: float = 440.0, noise: float = 0.02) -> Path:
    rng = np.random.default_rng(42)
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    signal = 0.4 * np.sin(2 * np.pi * freq * t) + rng.normal(0.0, noise, len(t)).astype(np.float32)
    sf.write(str(path), signal, sample_rate, format='WAV', subtype='FLOAT')
    return path


def _make_mp3(worker_dir: Path, wav_source: Path, target: Path, m05: str) -> None:
    import subprocess
    from ptb_worker import media_convert
    req = worker_dir / 'make_mp3.json'
    req.write_text(json.dumps({
        'operation': 'convert',
        'source': str(wav_source),
        'target': str(target),
        'config': {'mode': 'audio_to_audio', 'output_format': 'mp3', 'sample_rate': 16000, 'channels': 1},
    }), encoding='utf-8')
    res = subprocess.run([m05, '-I', '-B', str(Path(media_convert.__file__)), str(req)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_file_provider_silent_media_conversion_and_virtual_import(tmp_path, monkeypatch):
    m05 = _m05_python()
    monkeypatch.setenv('PTB_M05_PYTHON', m05)

    wav_src = _make_wav_bytes(tmp_path / 'seed.wav')
    folder = tmp_path / 'corpus'
    folder.mkdir()
    mp3_path = folder / 'clip.mp3'
    _make_mp3(tmp_path, wav_src, mp3_path, m05)
    (folder / 'clip.TextGrid').write_text('File type = "ooTextFile"\n', encoding='utf-8')

    provider = FileProvider()
    try:
        grant = provider.choose('input', lambda: folder)
        items = provider.list(grant['id'])
        mp3_item = next(item for item in items if item['name'] == 'clip.mp3')
        assert mp3_item['kind'] == 'audio'
        assert provider.audio_filename(mp3_item['id']) == 'clip.wav'

        converted_bytes, sha = provider.read(mp3_item['id'])
        assert converted_bytes[:4] == b'RIFF' and converted_bytes[8:12] == b'WAVE'
        assert len(sha) == 64

        with provider.audio_stream(mp3_item['id']) as stream:
            assert stream.read(4) == b'RIFF'

        ann = AnnotationFiles(provider)
        target_info = ann.target({'id': mp3_item['id'], 'role': 'textgrid', 'suffix': '_test'})
        assert target_info['name'] == 'clip_test.TextGrid'

        imported = provider.register_imported_file('dropped.mp3', mp3_path)
        assert imported['name'] == 'dropped.wav'
        merged = provider.list_with_imported(grant['id'])
        assert any(row['name'] == 'dropped.wav' for row in merged)
        with pytest.raises(FileAccessError):
            ann.target({'id': imported['id'], 'role': 'textgrid', 'suffix': '_bad'})
    finally:
        provider.close()


def test_media_bridge_probe_and_video_conversion_with_denoise(tmp_path, monkeypatch):
    m05 = _m05_python()
    monkeypatch.setenv('PTB_M05_PYTHON', m05)

    wav_src = _make_wav_bytes(tmp_path / 'noisy.wav', seconds=0.6, noise=0.05)
    out_dir = tmp_path / 'out'
    out_dir.mkdir()

    provider = FileProvider()
    bridge = MediaBridge(provider)
    try:
        out_grant = provider.choose('output', lambda: out_dir)
        raw = wav_src.read_bytes()
        up = bridge.invoke({'op': 'media_upload_begin', 'name': 'noisy.wav', 'size': len(raw)})
        bridge.invoke({'op': 'media_upload_block', 'id': up['id'], 'offset': 0, 'base64': base64.b64encode(raw).decode('ascii')})
        bridge.invoke({'op': 'media_upload_finish', 'id': up['id']})

        probe = bridge.invoke({'op': 'media_probe', 'id': up['id']})
        assert probe['has_audio'] is True
        assert probe['has_video'] is False
        assert probe['audio_streams'][0]['sample_rate'] == 16000

        converted = bridge.invoke({
            'op': 'media_convert',
            'id': up['id'],
            'directory': out_grant['id'],
            'config': {
                'mode': 'audio_to_video',
                'output_format': 'mp4',
                'visual_mode': 'waveform',
                'width': 320,
                'height': 180,
                'fps': 15,
                'denoise': True,
                'denoise_method': 'spectral',
                'denoise_strength': 1.0,
            },
        })
        out_file = out_dir / converted['name']
        assert out_file.is_file()
        assert out_file.suffix == '.mp4'
        assert hashlib.sha256(out_file.read_bytes()).hexdigest() == converted['sha256']
    finally:
        bridge.close()
        provider.close()


def test_denoise_wav_and_recording_auto_noise(tmp_path, monkeypatch):
    m05 = _m05_python()
    monkeypatch.setenv('PTB_M05_PYTHON', m05)

    wav_src = _make_wav_bytes(tmp_path / 'input.wav', seconds=0.6, noise=0.04)
    wav_out = tmp_path / 'clean.wav'
    denoise_wav_file(wav_src, wav_out, method='spectral', strength=1.0)
    assert wav_out.is_file()

    cfg = RecordingConfig(
        inputs=['00000000-0000-4000-8000-000000000001'],
        hashes={'00000000-0000-4000-8000-000000000001': 'a' * 64},
        action='denoise',
        method='spectral',
        auto_noise=True,
        roles=['microphone'],
        channels=[0],
    )
    assert cfg.auto_noise is True
    denoised_bytes, meta = recording_compute([wav_src.read_bytes()], cfg.model_dump())
    assert denoised_bytes[:4] == b'RIFF'
    assert meta['algorithm'] == 'ptb-spectral-subtraction/1'
    assert meta['processed_channels'] == [0]
