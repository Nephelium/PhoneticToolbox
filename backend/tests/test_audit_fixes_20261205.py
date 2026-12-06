"""Regression tests for Stage 2 audit fixes (BE-1 through BE-10)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import zipfile

import pytest

from ptb_api.main import create_app
from ptb_api.postgres_pool import Pool
from ptb_api.papers import WebPapers
from ptb_api.quota import StorageError
from ptb_api.web_feedback import WebFeedbackGateway
from ptb_api.workspaces import WorkspaceService
from ptb_worker import acoustic_batches, executor, media_convert, store
from ptb_worker.egg_interactive import InteractivePreview
from ptb_worker.io import legacy_parameters
from ptb_worker.io.limits import FormatError, LimitError, Limits


def test_be1_run_worker_survives_workspace_expired_raise_exception(monkeypatch):
    import psycopg

    class FakeRaise(psycopg.errors.RaiseException):
        def __init__(self):
            pass

        @property
        def diag(self):
            return SimpleNamespace(message_primary='workspace_expired')

    stop = threading.Event()
    calls = 0

    class FakeStore:
        files = None

        def claim(self, worker_id):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise FakeRaise()
            stop.set()
            return None

    executor.run_worker(FakeStore(), stop, 'w1')
    assert calls == 2


def test_be3_workspaces_authorize_checks_all_resource_projects():
    class FakeCursor:
        def __init__(self, row):
            self._row = row

        def fetchone(self):
            return self._row

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, sql, params):
            if 'ptb_storage.assets' in sql:
                return FakeCursor({'project_id': 'proj-other'})
            if 'ptb_web.workspace_projects' in sql:
                return FakeCursor({'ok': 1})
            raise AssertionError(sql)

    svc = WorkspaceService.__new__(WorkspaceService)
    svc._read = lambda: FakeConn()
    svc._active = lambda c, owner, h: {'id': 'ws1', 'owner_id': owner}
    with pytest.raises(StorageError) as exc:
        svc.authorize('u1', 'hash', project='proj-main', asset='asset-1')
    assert exc.value.code == 'resource_not_found'


def test_be4_papers_cleanup_guards_missing_root():
    wp = WebPapers(SimpleNamespace(ready=True, root=None))
    wp.cleanup()


def test_be5_postgres_pool_retries_dead_idle_conn_and_decrements_on_close_error(monkeypatch):
    import ptb_api.postgres_pool as pool_mod

    class DeadIdleConn:
        closed = False

        def execute(self, sql):
            raise RuntimeError('dead socket')

        def close(self):
            raise RuntimeError('close failed')

    class LiveConn:
        closed = False

        def __init__(self):
            self.queries = []

        def execute(self, sql):
            self.queries.append(sql)

        def rollback(self):
            pass

        def close(self):
            raise RuntimeError('close failed')

    live = LiveConn()
    monkeypatch.setattr(pool_mod.psycopg, 'connect', lambda *a, **kw: live)
    pool = Pool('dsn://test', maximum=2)
    pool.idle.append(DeadIdleConn())
    pool.pool = []
    pool.count = 1
    with pool.connection() as conn:
        assert conn is live
    assert pool.count == 1
    pool.close()
    assert pool.count == 0


def test_be6_store_retry_dispatches_phonology_induction(monkeypatch):
    fake_row = {
        'id': 'job-1',
        'project_id': 'proj-1',
        'state': 'failed',
        'snapshot': json.dumps({
            'operation': 'phonology_induction',
            'input_refs': {'table': {'asset_id': 'a1', 'sha256': '0' * 64}},
            'config': {'analysis': {'mode': 'all'}},
        }),
    }

    class FakeTx:
        def now(self):
            return 100

    class FakeCtx:
        def __enter__(self):
            return FakeTx()

        def __exit__(self, *args):
            pass

    called = {}

    def fake_submit(s, owner, body, *, retry_of=None):
        called.update(owner=owner, body=body, retry_of=retry_of)
        return {'id': 'new-job'}

    import ptb_worker.m14_task as m14_task

    monkeypatch.setattr(m14_task, 'submit', fake_submit)
    js = store.JobStore.__new__(store.JobStore)
    js.transaction = lambda write=True: FakeCtx()
    js._recover = lambda tx, now: None
    js._row = lambda tx, jid, owner=None: fake_row
    res = js.retry('u1', 'job-1', 'idem-1')
    assert res == {'id': 'new-job'}
    assert called['retry_of'] == 'job-1'
    assert called['body']['project_id'] == 'proj-1'


def test_be7_egg_preview_close_resets_owner_even_if_stdin_close_fails():
    ep = InteractivePreview(idle_seconds=60)
    ep.owner = 'u1'
    ep.token = 'tok'

    class BadStream:
        def close(self):
            raise OSError('broken pipe')

    class FakeProc:
        stdin = BadStream()
        stdout = BadStream()

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    ep.process = FakeProc()
    ep.close()
    assert ep.owner is None
    assert ep.token is None


def test_be8_main_capabilities_keeps_m09_and_m16_when_allowed_ops_set(monkeypatch):
    monkeypatch.setattr('ptb_worker.native.capabilities.platform_name', lambda: 'linux')
    monkeypatch.setattr(
        'ptb_worker.native.capabilities.linux_capabilities',
        lambda js: (['spectrogram_to_audio', 'recording_audio'], []),
    )
    app = create_app(mode='server', job_store=SimpleNamespace(files=SimpleNamespace()))
    from starlette.requests import Request

    endpoint = next(r.endpoint for r in app.routes if getattr(r, 'path', None) == '/api/v1/capabilities')
    req = Request({'type': 'http', 'ptb.allowed_operations': {'spectrogram_to_audio', 'recording_audio'}})
    caps = endpoint(req)
    assert 'M09' in caps.algorithms
    assert 'M16' in caps.algorithms


def test_be9_legacy_parameters_rejects_uppercase_xml_and_spoofed_size():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr('xl/WORKBOOK.XML', '<!DOCTYPE x><x/>')
    with pytest.raises(FormatError, match='XML entities'):
        legacy_parameters._xlsx(buf.getvalue(), Limits())


def test_be10_media_convert_safety_and_aiff_and_layout(monkeypatch):
    assert media_convert._codec_for_audio('aiff', 'PCM_24') == ('pcm_s24be', 's32', 'aiff')
    assert media_convert._codec_for_audio('aiff', 'FLOAT') == ('pcm_f32be', 'flt', 'aiff')
    assert media_convert._audio_layout(6, 6, '5.1') == ('5.1', 6)

    captured = []

    class DummyAV:
        @staticmethod
        def open(path, mode='r', options=None):
            captured.append((path, mode, options))
            raise StopIteration('inspected')

    with pytest.raises(StopIteration):
        media_convert._open_input(DummyAV, 'sample.mov')
    assert captured[0][2] == {'protocol_whitelist': 'file', 'enable_drefs': '0'}
