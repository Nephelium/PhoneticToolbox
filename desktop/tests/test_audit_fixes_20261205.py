"""Regression tests for Stage 2 audit fixes (DT-1 through DT-7)."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from ptb_desktop import host, media_bridge, papers_bridge, presentation, window_chrome
from ptb_desktop.file_provider import FileAccessError
from ptb_desktop.m05_bridge import M05Bridge
from ptb_desktop.neural_bridge import NeuralBridge
from ptb_desktop.recording.capture import Capture
from ptb_desktop.recording.service import RecordingService
from ptb_desktop.task_bridge import TaskBridge


def test_dt1_media_bridge_whitelist_cover_reuse_and_size_check(tmp_path, monkeypatch):
    bridge = media_bridge.MediaBridge(provider=SimpleNamespace(directory=lambda _: SimpleNamespace(purpose='output', path=tmp_path)))
    up_media = bridge.invoke({'op': 'media_upload_begin', 'name': 'clip.wav', 'size': 3})
    bridge.invoke({'op': 'media_upload_block', 'id': up_media['id'], 'offset': 0, 'base64': 'AAAA'})
    bridge.invoke({'op': 'media_upload_finish', 'id': up_media['id']})

    # Size check triggers before read_bytes on oversized converted WAV
    def fake_to_wav(payload, track_process=None):
        Path(payload['target']).write_bytes(b'0')
        return {}

    monkeypatch.setattr(media_bridge, 'run_media_worker', fake_to_wav)
    orig_stat = Path.stat

    class OversizedStat:
        st_size = 64_000_001

    target_name = 'converted.wav'

    def fake_stat(self, *args, **kwargs):
        if self.name == target_name:
            return OversizedStat()
        return orig_stat(self, *args, **kwargs)

    def fail_read_bytes(self):
        raise AssertionError('read_bytes should not be called past 64MB stat limit')

    monkeypatch.setattr(Path, 'stat', fake_stat)
    monkeypatch.setattr(Path, 'read_bytes', fail_read_bytes)
    with pytest.raises(FileAccessError, match='64 MB'):
        bridge.invoke({'op': 'media_to_wav', 'id': up_media['id']})
    monkeypatch.undo()

    # cover_id stays staged across multiple media_convert invocations and strips injected keys
    seen_configs = []

    def fake_convert(payload, track_process=None):
        seen_configs.append(dict(payload.get('config') or {}))
        Path(payload['target']).write_bytes(b'OUT')
        return {}

    monkeypatch.setattr(media_bridge, 'run_media_worker', fake_convert)
    cover = bridge.invoke({'op': 'media_upload_begin', 'name': 'cover.png', 'size': 3})
    bridge.invoke({'op': 'media_upload_block', 'id': cover['id'], 'offset': 0, 'base64': 'UE5H'})
    bridge.invoke({'op': 'media_upload_finish', 'id': cover['id']})

    for idx in range(2):
        up = bridge.invoke({'op': 'media_upload_begin', 'name': f'song{idx}.wav', 'size': 3})
        bridge.invoke({'op': 'media_upload_block', 'id': up['id'], 'offset': 0, 'base64': 'AAAA'})
        bridge.invoke({'op': 'media_upload_finish', 'id': up['id']})
        res = bridge.invoke({
            'op': 'media_convert',
            'id': up['id'],
            'cover_id': cover['id'],
            'directory': 'out',
            'config': {
                'output_format': 'mp4',
                'visual_mode': 'image',
                'cover_image': 'C:/secret/host.png',
                'audio_override_wav': 'C:/secret/evil.wav',
            },
        })
        assert res['bytes'] == 3
    assert len(seen_configs) == 2
    assert 'audio_override_wav' not in seen_configs[0]
    assert seen_configs[0]['cover_image'] != 'C:/secret/host.png'
    assert cover['id'] in bridge.uploads
    bridge.close()


def test_dt2_host_write_clipboard_without_window_and_task_bridge_close(monkeypatch):
    class DummyClipboard:
        def __init__(self):
            self._text = ''

        def setText(self, val):
            self._text = val

        def text(self):
            return self._text

    monkeypatch.setattr(host.QApplication, 'clipboard', staticmethod(lambda: DummyClipboard()))
    res = json.loads(host.Bridge.writeClipboard(SimpleNamespace(), 'hello'))
    assert res == {'ok': True}

    closed = []

    class DummyCloseable:
        def __init__(self, name):
            self.name = name

        def close(self):
            closed.append(self.name)

    tb = TaskBridge.__new__(TaskBridge)
    tb.media = DummyCloseable('media')
    tb.m05 = DummyCloseable('m05')
    tb._manual_packs_lock = threading.Lock()
    tb._manual_packs = None
    tb._closing = False
    tb.close()
    assert closed == ['media', 'm05']


def test_dt3_m05_bridge_cleans_metadata_id_on_abort(tmp_path):
    dummy_dir = SimpleNamespace(path=tmp_path, purpose='output')
    bridge = SimpleNamespace(provider=SimpleNamespace(directory=lambda _: dummy_dir), service=None)
    m05 = M05Bridge(bridge)
    res = m05._invoke({'op': 'm05_save_begin', 'directory': 'd', 'name': 'rec.mp4', 'size': 4, 'recording': True, 'metadata_size': 4})
    assert res['metadata_id'] in m05.writes
    m05._invoke({'op': 'm05_save_abort', 'id': res['id']})
    assert res['id'] not in m05.writes
    assert res['metadata_id'] not in m05.writes
    m05.close()


def test_dt4_neural_bridge_uses_stream_path_for_non_wav(tmp_path, monkeypatch):
    converted_wav = tmp_path / 'converted.wav'
    converted_wav.write_bytes(b'RIFFconverted')
    raw_mp3 = tmp_path / 'song.mp3'
    raw_mp3.write_bytes(b'ID3original')
    expected_sha = hashlib.sha256(converted_wav.read_bytes()).hexdigest()

    monkeypatch.setenv('PTB_EGG_PYTHON', str(converted_wav))
    monkeypatch.setattr('ptb_worker.neural_runtime.root', lambda: tmp_path)
    monkeypatch.setattr('ptb_worker.neural_runtime.assets', lambda: tmp_path / 'a' / 'b')
    monkeypatch.setattr('ptb_worker.neural_runtime.manifest', lambda: {'components': [{'id': 'dpdfnet', 'sha256': 'x'}]})

    captured_req = {}

    class FakeProc:
        returncode = 0

        def poll(self):
            return 0

        def communicate(self, timeout=None):
            req_path = Path(self.argv[-1])
            req = json.loads(req_path.read_text('utf8'))
            captured_req.update(req)
            Path(req['output']).write_bytes(b'OUT')
            Path(req['receipt']).write_text('{"output_sha256": "abc"}', encoding='utf8')
            return b'', b''

    def fake_popen(argv, **kwargs):
        p = FakeProc()
        p.argv = argv
        return p

    monkeypatch.setattr('subprocess.Popen', fake_popen)

    entry = SimpleNamespace(name='song.mp3', directory='d1')

    class FakeStream:
        def __init__(self, p):
            self._f = p.open('rb')
            self.name = str(p)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self._f.close()

        def read(self, n=-1):
            return self._f.read(n)

    cache_dir = tmp_path / 'processed' / hashlib.sha256((expected_sha + '0' + 'x').encode()).hexdigest()
    target_name = 'song_DPDFNet.wav'

    class FakeProvider:
        entries = {'k1': entry}
        directories = {'d1': SimpleNamespace(path=tmp_path, purpose='input', identity=('id',))}

        def validate(self, key):
            pass

        def directory(self, did):
            return self.directories[did]

        def audio_stream(self, key):
            return converted_wav.open('rb')

        def list(self, grant):
            return [{'id': 'out1', 'name': target_name}]

    nb = NeuralBridge(FakeProvider())
    res = nb.denoise({'id': 'k1', 'channel': 0})
    assert captured_req['input'] == str(converted_wav)
    assert captured_req['sha256'] == expected_sha
    assert res['file']['id'] == 'out1'


def test_dt5_capture_stop_joins_thread_on_close_error_and_poll_job_clears_on_error(tmp_path):
    cfg = {'device_index': 0, 'sample_rate': 16000, 'channels': 1, 'roles': ['microphone'], 'gain_db': 0.0}
    cap = Capture(tmp_path, cfg)
    cap.start(open_stream=False)

    class FailingStream:
        def stop(self):
            pass

        def close(self):
            raise RuntimeError('unplugged')

    cap.stream = FailingStream()
    with pytest.raises(RuntimeError, match='仍未释放'):
        cap.stop()
    assert cap.done.is_set()
    assert not cap.thread.is_alive()
    assert cap.stream is not None

    svc = RecordingService.__new__(RecordingService)

    class DeadOwner:
        def is_alive(self):
            return False

    res_file = tmp_path / 'res.json'
    res_file.write_text('{"state":"complete","frames":999}', encoding='utf8')
    svc.job = {
        'kind': 'denoise',
        'owner': DeadOwner(),
        'result': res_file,
        'cancel': tmp_path / 'cancel',
        'take_id': 't1',
        'source_version': 'v1',
        'started': 0.0,
        'cancelled': False,
    }
    svc.take = lambda _: {'id': 't1', 'head': 0, 'versions': [{'id': 'v1', 'spans': []}]}
    with pytest.raises(ValueError, match='帧数不一致'):
        svc.poll_job()
    assert svc.job is None


def test_dt6_window_chrome_skips_windll_for_non_hittest_and_timed_out_stops_loop(monkeypatch):
    called = []
    monkeypatch.setattr(window_chrome.ctypes, 'WinDLL', lambda *a, **kw: called.append(a))
    import ctypes
    from ctypes.wintypes import MSG
    msg = MSG()
    msg.message = 0x000F  # WM_PAINT
    addr = ctypes.addressof(msg)
    assert window_chrome.integrated_frame_event(addr, SimpleNamespace(isMaximized=lambda: False, isFullScreen=lambda: False)) is None
    assert called == []

    cover_calls = []
    blocker = presentation.FirstMaximizePresentation.__new__(presentation.FirstMaximizePresentation)
    blocker.active = True
    blocker.waiting = True
    blocker.generation = 1
    blocker.cover = SimpleNamespace(clear=lambda: cover_calls.append('clear'), setText=lambda t: cover_calls.append(t))
    blocker.view = SimpleNamespace(update=lambda: cover_calls.append('view'))
    blocker.quick = SimpleNamespace(update=lambda: cover_calls.append('quick'))
    blocker.timed_out()
    assert blocker.active is False
    assert blocker.waiting is False
    assert blocker.generation == 2


def test_dt7_papers_bridge_clamps_qtimer_interval():
    started = []

    class DummyTimer:
        def stop(self):
            pass

        def start(self, ms):
            started.append(ms)

    bridge = papers_bridge.PapersBridge.__new__(papers_bridge.PapersBridge)
    bridge.maintenance_started = True
    bridge.closed = False
    bridge.auto_cancel = None
    bridge.timer = DummyTimer()
    bridge.service = SimpleNamespace(preferences=lambda: {'autoReceive': True, 'checkIntervalHours': 10000})
    bridge.update_schedule()
    assert started == [2_000_000_000]
