"""One selected PyTorch interpreter shared by compatible application models.

MFA stays independent. Registrations point at checked environments without
copying them or installing packages into user environments.
"""
import json
import os
from pathlib import Path
import subprocess
from functools import lru_cache

from .mfa.components import atomic_json, digest, no_links


def registry_path():
    base = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'PhoneticToolbox/v3/components/model-runtime'
    if 'PTB_MODEL_RUNTIME_CONFIG' in os.environ:
        return Path(os.environ['PTB_MODEL_RUNTIME_CONFIG']).absolute()
    if 'PTB_M09_PYTHON_CONFIG' in os.environ:
        return Path(os.environ['PTB_M09_PYTHON_CONFIG']).absolute().with_name('shared-model-runtime.json')
    return (base/'current.json').absolute()


@lru_cache(maxsize=4)
def _probe_legacy(path, bytes, mtime_ns):
    result = subprocess.run([path, '-I', '-B', str(Path(__file__).with_name('m09_runtime_child.py'))],
                            stdin=subprocess.DEVNULL,capture_output=True, timeout=120,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode or len(result.stdout)>16384:
        return None
    receipt = json.loads(result.stdout)
    return receipt if receipt.get('cpu') or receipt.get('cuda') else None


def identity(path):
    path = Path(path).absolute()
    no_links(path)
    if not path.is_file() or path.name.lower() not in ('python.exe', 'python3', 'python'):
        raise ValueError('m09_python_invalid')
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def register(path, receipt, *, source='checked-python'):
    record = dict(schema='ptb-model-runtime/1', **identity(path), python_sha256=digest(path),
                  source=source, cpu=True, cuda=bool(receipt.get('cuda')),
                  gpu_name=receipt.get('gpu_name'), torch_version=receipt.get('torch_version'),
                  python_version=receipt.get('python_version'))
    atomic_json(registry_path(), record)
    return record


def _read(path):
    no_links(path)
    record = json.loads(Path(path).read_text('utf-8'))
    if record.get('schema') != 'ptb-model-runtime/1':
        return None
    if identity(record['path']) != {key: record[key] for key in ('path', 'bytes', 'mtime_ns')}:
        return None
    return record


def selected():
    try:
        return _read(registry_path())
    except (OSError, ValueError, KeyError, TypeError):
        return None


def legacy_candidate():
    """Reuse existing M09/M18 registrations; no implicit package installation."""
    local = Path(os.environ.get('LOCALAPPDATA', str(Path.home())))
    old = Path(os.environ.get('PTB_M09_PYTHON_CONFIG', str(local/'PhoneticToolbox/v3/components/vocoder/gpu-python.json')))
    try:
        saved = json.loads(old.read_text('utf-8'))
        if (saved.get('schema') == 'ptb-m09-python/1' and saved.get('cuda')
                and identity(saved['path']) == {key:saved[key] for key in ('path','bytes','mtime_ns')}):
            return dict(saved, cpu=True, source='legacy-m09')
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if 'PTB_M09_PYTHON_CONFIG' in os.environ:
        return None
    # These bindings have already passed the local full-cascade verification.
    # The model adapter still validates all pinned weights/sources on execution.
    from .paper_cascade import binding_path
    try:
        saved = json.loads(binding_path().read_text('utf-8'))
        python = saved['python']
        if saved.get('schema') == 'ptb-paper-cascade/1' and digest(python['path']) == python['sha256']:
            info=identity(python['path'])
            receipt=_probe_legacy(**info)
            if receipt:
                return dict(**info,python_sha256=python['sha256'],cpu=True,cuda=bool(receipt.get('cuda')),
                            gpu_name=receipt.get('gpu_name'),torch_version=receipt.get('torch_version'),source='paper-cascade')
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
        pass
    return None


def current():
    # An explicitly isolated test/installation registry never adopts another
    # user's research environment as an accidental fallback.
    record = selected()
    if record is None and 'PTB_MODEL_RUNTIME_CONFIG' not in os.environ:
        record = legacy_candidate()
    return record


def interpreter(*, device='auto', fallback=None):
    if device not in ('auto', 'cpu', 'cuda'):
        raise ValueError('invalid_spectrogram_config')
    record = current()
    if record:
        if digest(record['path']) != record['python_sha256']:
            raise ValueError('m09_python_changed')
        if device == 'cuda' and not record.get('cuda'):
            raise ValueError('m09_gpu_unavailable')
        return Path(record['path']), 'cuda' if device != 'cpu' and record.get('cuda') else 'cpu'
    if device == 'cuda':
        raise ValueError('m09_gpu_unavailable')
    if fallback is not None:
        path = Path(fallback)
        identity(path)
        return path, 'cpu'
    raise ValueError('m09_shared_runtime_missing')


def status():
    record = current()
    return dict(runtime_ready=bool(record), runtime_name=Path(record['path']).parent.name if record else None,
                runtime_shared=True, gpu_ready=bool(record and record.get('cuda')),
                gpu_name=record.get('gpu_name') if record else None,
                python_name=Path(record['path']).parent.name if record else None)


def ensure():
    """Default dependency preparation for newly registered PyTorch models."""
    record = current()
    if record:
        python = interpreter()[0]
        if selected() is None:
            register(python, record, source=record.get('source', 'legacy-checked-python'))
        return python
    from .vocoder_components import installed, install
    try:
        component = installed()
    except ValueError:
        install()
        return interpreter()[0]
    python = component / 'env/python.exe'
    if not python.is_file():
        install()
        return interpreter()[0]
    receipt = _probe_legacy(**identity(python))
    if not receipt:
        raise ValueError('m09_shared_runtime_missing')
    register(python, receipt, source='managed-pytorch-cpu')
    return interpreter()[0]
