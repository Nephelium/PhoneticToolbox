"""Unit tests for NeuralBridge lifecycle, safety, caching, and host lock isolation."""
import hashlib
import json
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from ptb_desktop.file_provider import FileAccessError, FileProvider
from ptb_desktop.host import Bridge
from ptb_desktop.neural_bridge import NeuralBridge
from ptb_worker import neural_runtime


def _make_provider_with_wav(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    wav = audio_dir / "sample.wav"
    wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32)
    provider = FileProvider()
    grant = provider.choose("input", lambda: audio_dir)
    entry = next(f for f in provider.list(grant["id"]) if f["name"] == "sample.wav")
    return provider, entry["id"]


def _setup_runtime(tmp_path, monkeypatch):
    cache_root = tmp_path / "neural-cache"
    monkeypatch.setattr(neural_runtime, "root", lambda: cache_root)
    monkeypatch.setattr(
        neural_runtime,
        "manifest",
        lambda: {
            "components": [
                {"id": "other", "sha256": "0" * 64},
                {"id": "another", "sha256": "1" * 64},
                {"id": "dpdfnet", "sha256": "2" * 64},
            ]
        },
    )
    fake_python = tmp_path / "egg-python.exe"
    fake_python.write_bytes(b"")
    monkeypatch.setenv("PTB_EGG_PYTHON", str(fake_python))
    return cache_root


def test_denoise_passes_devnull_reuses_grants_and_recovers_corrupt_receipt(tmp_path, monkeypatch):
    provider, file_id = _make_provider_with_wav(tmp_path)
    _setup_runtime(tmp_path, monkeypatch)
    bridge = NeuralBridge(provider)
    popen_calls = []

    class FakeProc:
        returncode = 0

        def __init__(self, cmd, **kwargs):
            popen_calls.append((cmd, kwargs))
            req = json.loads((tmp_path / cmd[-1]).read_text("utf8"))
            out_bytes = b"RIFFdenoised-wav-bytes"
            out_path = req["output"]
            receipt_path = req["receipt"]
            with open(out_path, "wb") as handle:
                handle.write(out_bytes)
            sha = hashlib.sha256(out_bytes).hexdigest()
            with open(receipt_path, "w", encoding="utf8") as handle:
                json.dump({"output_sha256": sha, "algorithm": "DPDFNet2-48k-HR"}, handle)

        def poll(self):
            return 0

        def communicate(self, timeout=None):
            return b"", b""

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    first = bridge.denoise({"id": file_id, "channel": 0})
    assert len(popen_calls) == 1
    assert popen_calls[0][1].get("stdin") is subprocess.DEVNULL
    assert first["processing"]["algorithm"] == "DPDFNet2-48k-HR"

    # Repeated denoise calls reuse existing cache grant and never leak past 128 cap.
    initial_grants = len(provider.directories)
    for _ in range(140):
        res = bridge.denoise({"id": file_id, "channel": 0})
        assert res["file"]["id"] == first["file"]["id"]
    assert len(provider.directories) == initial_grants
    assert len(popen_calls) == 1

    # Corrupt processing.json cleanly triggers recomputation instead of crashing.
    cache_dir = next(d.path for d in provider.directories.values() if d.path.name != "audio")
    (cache_dir / "processing.json").write_text("{corrupt-json", encoding="utf8")
    recomputed = bridge.denoise({"id": file_id, "channel": 0})
    assert len(popen_calls) == 2
    assert recomputed["processing"]["algorithm"] == "DPDFNet2-48k-HR"


def test_concurrent_close_terminates_cleanly_and_refuses_new_denoise(tmp_path, monkeypatch):
    provider, file_id = _make_provider_with_wav(tmp_path)
    _setup_runtime(tmp_path, monkeypatch)
    bridge = NeuralBridge(provider)
    started = threading.Event()
    terminated = threading.Event()

    class HangingProc:
        returncode = -15

        def __init__(self, cmd, **kwargs):
            self._exited = False

        def poll(self):
            return self.returncode if self._exited else None

        def terminate(self):
            self._exited = True
            terminated.set()

        def wait(self, timeout=None):
            return self.returncode

        def communicate(self, timeout=None):
            started.set()
            assert terminated.wait(timeout=3)
            return b"", b"terminated"

    monkeypatch.setattr(subprocess, "Popen", HangingProc)
    errors = []

    def worker():
        try:
            bridge.denoise({"id": file_id, "channel": 0})
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    assert started.wait(timeout=3)
    bridge.close()
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert terminated.is_set()
    assert len(errors) == 1 and isinstance(errors[0], FileAccessError)

    # New denoise calls after close must be refused cleanly.
    with pytest.raises(FileAccessError, match="关闭"):
        bridge.denoise({"id": file_id, "channel": 0})


def test_timeout_escalates_terminate_to_kill(tmp_path, monkeypatch):
    provider, file_id = _make_provider_with_wav(tmp_path)
    _setup_runtime(tmp_path, monkeypatch)
    bridge = NeuralBridge(provider)
    events = []

    class StubbornProc:
        returncode = None

        def __init__(self, cmd, **kwargs):
            self.killed = False

        def poll(self):
            return -9 if self.killed else None

        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired("child", timeout)

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout=None):
            events.append(("wait", timeout))
            if not self.killed:
                raise subprocess.TimeoutExpired("child", timeout)
            return -9

        def kill(self):
            self.killed = True
            events.append("kill")

    monkeypatch.setattr(subprocess, "Popen", StubbornProc)
    with pytest.raises(FileAccessError, match="超时"):
        bridge.denoise({"id": file_id, "channel": 0})
    assert events == ["terminate", ("wait", 10), "kill", ("wait", 5)]
    assert bridge.process is None


def test_host_bridge_routes_neural_denoise_to_neural_lock():
    task_lock = threading.Lock()
    task_lock.acquire()
    neural_lock = threading.Lock()
    done = threading.Event()
    emitted = []

    def invoke(decoded):
        assert decoded["op"] == "neural_denoise"
        return {"ok_neural": True}

    owner = SimpleNamespace(
        task_lock=task_lock,
        neural_lock=neural_lock,
        m11_component_lock=threading.Lock(),
        manual_slots=threading.BoundedSemaphore(4),
        tasks=SimpleNamespace(invoke=invoke),
        taskReady=SimpleNamespace(
            emit=lambda rid, raw: (emitted.append((rid, json.loads(raw))), done.set())
        ),
    )
    Bridge.task(owner, "n-1", json.dumps({"op": "neural_denoise", "id": "abc"}))
    assert done.wait(timeout=3)
    assert emitted == [("n-1", {"ok": True, "value": {"ok_neural": True}})]
    assert task_lock.locked()
    # Ensure neural_lock was released after completion.
    assert neural_lock.acquire(blocking=False)
    neural_lock.release()
    task_lock.release()
    assert time.monotonic() >= 0
