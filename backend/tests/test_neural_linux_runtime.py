"""Linux admission must bind the actual imported ORT to the owned release."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile

import pytest

from ptb_worker import neural_runtime
from ptb_worker.native import linux_runtime


@pytest.fixture
def managed_ort(monkeypatch):
    scratch = tempfile.TemporaryDirectory(prefix='ptb-neural-linux-')
    release = Path(scratch.name) / 'release'
    profile_path = release / '.runtime/profile.json'
    package = release / 'd/o/onnxruntime/__init__.py'
    native = release / 'd/o/onnxruntime/capi/onnxruntime_pybind11_state.so'
    for file in (package, native):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(file.name.encode())
    profile = dict(versions={'onnxruntime': '1.24.4'}, hashes={
        str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in (package, native)})
    runtime = SimpleNamespace(__file__=str(package), __version__='1.24.4',
                              get_available_providers=lambda: ['CPUExecutionProvider'])
    monkeypatch.setitem(sys.modules, 'onnxruntime', runtime)
    monkeypatch.setitem(sys.modules, 'onnxruntime.capi.onnxruntime_pybind11_state', SimpleNamespace(__file__=str(native)))
    monkeypatch.setattr(linux_runtime, 'load_profile', lambda: (profile_path, profile))
    monkeypatch.setattr(neural_runtime.platform, 'machine', lambda: 'x86_64')
    monkeypatch.setattr(neural_runtime, 'manifest', lambda: dict(components=[dict(id='onnxruntime', version='1.24.4')]))
    try:
        yield runtime, profile, native
    finally:
        scratch.cleanup()


def test_managed_cpu_runtime_is_accepted(managed_ort):
    runtime, _, _ = managed_ort
    assert neural_runtime._linux_ort() is runtime


@pytest.mark.parametrize('change', ['profile_version', 'imported_version', 'unbound_native', 'changed_native', 'unbound_capi_helper', 'missing_cpu'])
def test_linux_runtime_rejects_unverified_identity(managed_ort, change):
    runtime, profile, native = managed_ort
    if change == 'profile_version':
        profile['versions']['onnxruntime'] = '0.0.0'
    elif change == 'imported_version':
        runtime.__version__ = '0.0.0'
    elif change == 'unbound_native':
        profile['hashes'].pop(str(native.resolve()))
    elif change == 'changed_native':
        native.write_bytes(b'changed')
    elif change == 'unbound_capi_helper':
        native.with_name('helper.py').write_bytes(b'unbound helper')
    else:
        runtime.get_available_providers = lambda: ['CUDAExecutionProvider']
    with pytest.raises(ValueError, match='linux_runtime_mismatch'):
        neural_runtime._linux_ort()


def test_linux_runtime_rejects_other_architectures(managed_ort, monkeypatch):
    monkeypatch.setattr(neural_runtime.platform, 'machine', lambda: 'aarch64')
    with pytest.raises(ValueError, match='linux_runtime_unavailable'):
        neural_runtime._linux_ort()
