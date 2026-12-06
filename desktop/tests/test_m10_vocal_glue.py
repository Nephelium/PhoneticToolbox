"""Targeted tests for R8 SentenceJob lifecycle, R14 M10 glue, and Ruff re-exports."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest




def test_r14_profile_corrupt_files_raise_value_error_and_preserve_bytes(tmp_path):

    closed_streams = []
    waited = []
    terminated = []
    entry_closed = []

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def close(self):
            closed_streams.append(self.name)

    class FakeProc:
        def __init__(self):
            self.stdin = FakeStream('stdin')
            self.stdout = FakeStream('stdout')
            self._alive = True

        def poll(self):
            return None if self._alive else 1

        def terminate(self):
            terminated.append('terminate')
            self._alive = False

        def kill(self):
            terminated.append('kill')
            self._alive = False

        def wait(self, timeout=None):
            waited.append(timeout)
            return 1

    class FakeEntry:
        def __init__(self, directory):
            self.path = Path(directory)
            self.owned = True

        def close(self):
            self.owned = False
            entry_closed.append(True)

    monkeypatch.setattr(egg_runtime, 'command', lambda req, pipe: ['fake-python', req, pipe])
    monkeypatch.setattr(sentence_job, 'DirectoryEntry', FakeEntry)
    monkeypatch.setattr(sentence_job.subprocess, 'Popen', lambda *a, **k: FakeProc())
    monkeypatch.setattr(sentence_job, 'OwnedJob', lambda proc: (_ for _ in ()).throw(OSError('job_assign_failed')))

    job = sentence_job.SentenceJob(tmp_path)
    with pytest.raises(OSError, match='job_assign_failed'):
        job.start({'samples': 'AAAA', 'sectionCount': 65})

    assert 'terminate' in terminated
    assert waited
    assert set(closed_streams) == {'stdin', 'stdout'}
    assert entry_closed == [True]


def test_r8_sentence_job_close_handles_permission_error_and_cleans_entry(monkeypatch, tmp_path):
    from ptb_desktop.vocal_tract import sentence_job
    from ptb_worker import egg_runtime

    entry_dir = tmp_path / '中文声道目录'
    entry_dir.mkdir()
    monkeypatch.setattr(
        egg_runtime,
        'command',
        lambda req, pipe: [sys.executable, '-c', 'import sys, time; sys.stdin.readline(); time.sleep(30)', pipe],
    )

    job = sentence_job.SentenceJob(entry_dir, timeout=15.0)
    started = job.start({'samples': 'AAAA', 'sectionCount': 65})
    token = started['id']
    run = job._run
    assert run is not None
    entry = run.entry
    real_job = run.job
    try:
        if os.name == 'nt' and getattr(real_job, 'handle', None):
            from ptb_worker.native import windows as win

            query = win.api(
                'QueryInformationJobObject',
                [win.w.HANDLE, win.c.c_int, win.c.c_void_p, win.w.DWORD, win.c.c_void_p],
            )
            limits = win.ExtendedLimit()
            assert query(real_job.handle, 9, win.c.byref(limits), win.c.sizeof(limits), None)
            assert limits.basic.flags & 0x200
            assert limits.job_memory == sentence_job.DEFAULT_MEMORY_BYTES

        original_kill = run.proc.kill
        original_terminate = run.proc.terminate

        def flaky_terminate():
            original_terminate()
            raise PermissionError('already terminating via job')

        def flaky_kill():
            original_kill()
            raise PermissionError('already terminating via job')

        monkeypatch.setattr(run.proc, 'terminate', flaky_terminate)
        monkeypatch.setattr(run.proc, 'kill', flaky_kill)

        assert job.poll(token) == {'percent': 0}
    finally:
        job.close(token)

    assert job.token is None
    assert job.process is None
    assert job.job is None
    assert job.entry is None
    assert run.proc.poll() is not None
    assert run.proc.stdin.closed and run.proc.stdout.closed
    if os.name == 'nt':
        assert getattr(real_job, 'handle', None) is None
        assert not entry.owned
        assert not entry.path.exists()
        assert not entry.path.parent.exists()


def test_r8_sentence_job_timeout_and_stale_token_safety(monkeypatch, tmp_path):
    from ptb_desktop.vocal_tract import sentence_job
    from ptb_worker import egg_runtime

    monkeypatch.setattr(
        egg_runtime,
        'command',
        lambda req, pipe: [sys.executable, '-c', 'import sys, time; sys.stdin.readline(); time.sleep(30)', pipe],
    )
    job = sentence_job.SentenceJob(tmp_path, timeout=0.25)
    token1 = job.start({'samples': 'AAAA', 'sectionCount': 65})['id']

    deadline = time.monotonic() + 5.0
    packet = {}
    while time.monotonic() < deadline:
        packet = job.poll(token1)
        if 'error' in packet:
            break
        time.sleep(0.05)

    assert packet == {'error': 'Sentence fitting timed out'}
    assert job.token is None

    token2 = job.start({'samples': 'AAAA', 'sectionCount': 65})['id']
    try:
        # Stale cancel for token1 must not disturb active token2.
        job.close(token1)
        assert job.token == token2
        assert job.poll(token2) == {'percent': 0}
    finally:
        job.close(token2)


def test_r8_sentence_job_cancel_after_terminal_poll_cleans_unreaped_run(monkeypatch, tmp_path):
    from ptb_desktop.vocal_tract import sentence_job

    cleaned = []
    job = sentence_job.SentenceJob(tmp_path)
    run = sentence_job._JobRun('tok-1', None, None, None)
    job._run = run
    job.token = 'tok-1'
    job.status = {'result': {'ok': True}}
    monkeypatch.setattr(job, '_cleanup_run', lambda r, **kw: cleaned.append((r.token, kw)))

    assert job.poll('tok-1') == {'result': {'ok': True}}
    assert job.token is None
    # fit-cancel arriving with tok-1 while run is still registered still cleans it up.
    job.close('tok-1')
    assert len(cleaned) == 1 and cleaned[0][0] == 'tok-1'


def test_r14_client_close_cancels_active_recording_decode_and_cleans_scratch(monkeypatch, tmp_path):
    from ptb_desktop.vocal_tract import client as client_mod
    from ptb_desktop.vocal_tract import recording_decode

    started = threading.Event()
    closed_procs = []
    created_scratches = []

    class BlockingProcess:
        def __init__(self, scratch):
            self.scratch = scratch
            self.alive = True

        def poll(self):
            return None if self.alive else 1

        def close(self):
            self.alive = False
            closed_procs.append(self.scratch)

    def fake_start(scratch, request):
        created_scratches.append(scratch)
        started.set()
        return recording_decode._GuardedProcess(BlockingProcess(scratch))

    monkeypatch.setattr(recording_decode, '_start_decode_process', fake_start)

    client = client_mod.VocalTractClient(tmp_path, tmp_path / 'profile', playback_allowed=False)
    payload = {'data': base64.b64encode(b'RIFF0000WAVE').decode('ascii')}
    errors = []

    def run_decode():
        try:
            client.invoke('inversion/decode-audio', payload)
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=run_decode, daemon=True)
    worker.start()
    assert started.wait(timeout=3.0)
    assert created_scratches and created_scratches[0].is_dir()

    client.close()
    worker.join(timeout=3.0)

    assert not worker.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], ValueError)
    assert 'cancelled' in str(errors[0]).lower()
    assert closed_procs == created_scratches
    assert not created_scratches[0].exists()


def test_r14_recording_decode_posix_timeout_and_cleanup(monkeypatch, tmp_path):
    from ptb_desktop.vocal_tract import recording_decode

    monkeypatch.setattr(recording_decode.sys, 'platform', 'linux')
    created_scratches = []
    real_mkdtemp = tempfile.mkdtemp

    def track_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created_scratches.append(Path(path))
        return path

    monkeypatch.setattr(recording_decode.tempfile, 'mkdtemp', track_mkdtemp)

    class FakePosixProc:
        def __init__(self, argv, cwd):
            executable = getattr(sys, '_base_executable', sys.executable)
            self.proc = subprocess.Popen(
                [executable, '-c', 'import time; time.sleep(30)'],
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            self.closed = False

        def poll(self):
            return self.proc.poll()

        def close(self):
            self.closed = True
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=3)

    spawned = []

    def make_posix(argv, cwd):
        instance = FakePosixProc(argv, cwd)
        spawned.append(instance)
        return instance

    monkeypatch.setattr(recording_decode, '_PosixOwnedProcess', make_posix)

    payload = {'data': base64.b64encode(b'RIFF0000WAVE').decode('ascii')}
    with pytest.raises(ValueError, match='timed out'):
        recording_decode.decode_recording(payload, timeout=0.15)

    assert len(spawned) == 1 and spawned[0].closed and spawned[0].proc.poll() is not None
    assert len(created_scratches) == 1 and not created_scratches[0].exists()


def test_r14_client_sentence_inversion_checks_egg_runtime_exists(monkeypatch, tmp_path):
    from ptb_desktop.vocal_tract import client as client_mod

    monkeypatch.setattr(client_mod.sys, 'platform', 'win32')
    monkeypatch.delenv('PTB_EGG_PYTHON', raising=False)
    assert client_mod._sentence_inversion_available() is False

    missing = tmp_path / 'missing/python.exe'
    monkeypatch.setenv('PTB_EGG_PYTHON', str(missing))
    assert client_mod._sentence_inversion_available() is False

    # Existing python.exe without required conda-meta lock must still report False.
    fake_env = tmp_path / 'egg-env'
    fake_env.mkdir()
    fake_py = fake_env / 'python.exe'
    fake_py.write_bytes(b'MZ')
    monkeypatch.setenv('PTB_EGG_PYTHON', str(fake_py))
    assert client_mod._sentence_inversion_available() is False

    # With required conda-meta lock present, win32 reports True, non-win32 reports False.
    meta = fake_env / 'conda-meta'
    meta.mkdir()
    (meta / 'scipy-1.16.3-py311hf127856_1.json').write_text('{}', encoding='utf-8')
    assert client_mod._sentence_inversion_available() is True

    monkeypatch.setattr(client_mod.sys, 'platform', 'linux')
    assert client_mod._sentence_inversion_available() is False


def test_r14_profile_corrupt_files_raise_value_error_and_preserve_bytes(tmp_path):
    from ptb_desktop.vocal_tract.profile import ProfileStore

    store = ProfileStore(tmp_path)
    engine = SimpleNamespace(resource_dir=tmp_path, presets={'a': [0.0]}, starter_poses={})

    for bad_bytes in (b'{not valid json', b'\xff\xfe\x00', b'[]', b'null', b'{"version":1,"sets":["bad"]}'):
        lib_file = tmp_path / 'preset-libraries.json'
        lib_file.write_bytes(bad_bytes)
        with pytest.raises(ValueError):
            store.male_source_sets(engine, 'JD2', {})
        assert lib_file.read_bytes() == bad_bytes

    (tmp_path / 'preset-libraries.json').unlink()

    kf_file = tmp_path / 'keyframes.json'
    kf_file.write_bytes(b'{corrupt')
    with pytest.raises(ValueError):
        store.load_sequence(engine)
    assert kf_file.read_bytes() == b'{corrupt'

    presets_file = tmp_path / 'presets.json'
    presets_file.write_bytes(b'[]')
    with pytest.raises(ValueError):
        store.male_source_sets(engine, 'JD2', {})
    assert presets_file.read_bytes() == b'[]'

    presets_file.write_text(json.dumps({'version': 2, 'presets': []}), encoding='utf-8')
    fav_file = tmp_path / 'favorites.json'
    fav_file.write_bytes(b'{broken')
    with pytest.raises(ValueError):
        store.male_source_sets(engine, 'JD2', {})
    assert fav_file.read_bytes() == b'{broken'


def test_r14_factory_validates_body_and_enforces_overall_timeout(monkeypatch):
    from ptb_desktop.vocal_tract import factory

    for bad_body in (None, [], 'JD2', 123):
        with pytest.raises(ValueError, match='无效的默认构型包'):
            factory.download_factory_pack(bad_body)

    class SlowResponse:
        def __init__(self):
            self.calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            self.calls += 1
            time.sleep(0.06)
            return b'{' if self.calls == 1 else b' '

    class FakeOpener:
        def open(self, url, timeout=None):
            return SlowResponse()

    monkeypatch.setattr(factory.urllib.request, 'build_opener', lambda *a: FakeOpener())
    with pytest.raises(ValueError, match='超时'):
        factory.download_factory_pack({'speaker': 'JD2', 'kind': 'ipa'}, timeout=0.12)


@pytest.mark.parametrize('padding', [0, 65000])
def test_factory_download_accepts_complete_content_length(monkeypatch, padding):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from ptb_desktop.vocal_tract import factory

    pack = {'format': 'phonetic-toolbox-vocal-presets', 'speaker': 'JD2'}
    body = json.dumps(pack).encode() + b' ' * padding

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        monkeypatch.setattr(factory, 'ROOT_URL', f'http://127.0.0.1:{server.server_port}/')
        monkeypatch.setattr(factory, 'CHUNK_BYTES', 1024)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            assert factory.download_factory_pack({'speaker': 'JD2', 'kind': 'ipa'}) == pack
        finally:
            server.shutdown()
            worker.join()


def test_ruff_compat_reexports_preserved():
    from ptb_desktop.vocal_tract import mp4, video

    assert mp4.__all__ == ['encode']
    assert callable(mp4.encode)
    assert video.__all__ == ['VideoSession', 'webm', 'uint', 'element', 'number', 'string']
    for name in video.__all__:
        assert hasattr(video, name)
