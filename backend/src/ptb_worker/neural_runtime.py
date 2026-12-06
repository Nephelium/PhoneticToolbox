"""Pinned CPU components shared by audio jobs and the desktop recording service."""
import hashlib
import importlib
import json
import os
import platform
from pathlib import Path
import sys
import threading
import urllib.request
import uuid
import zipfile

from .mfa.components import NoRedirect, no_links

_lock = threading.RLock()
_sessions = {}
_DEFAULT_URLOPEN = urllib.request.urlopen


def _open_url(url, *, timeout=90):
    if urllib.request.urlopen is not _DEFAULT_URLOPEN:
        return urllib.request.urlopen(url, timeout=timeout)
    return urllib.request.build_opener(NoRedirect).open(url, timeout=timeout)


def component_entry(kind):
    return next(c for c in manifest()['components'] if c['id'] == kind)


def has_local_component(kind):
    try:
        item = component_entry(kind)
        base = root() / item['version']
        target = base / item['file']
        if not target.is_file():
            return False
        no_links(base)
        no_links(target)
        return target.stat().st_size == item['bytes'] and digest_file(target) == item['sha256']
    except (OSError, ValueError, KeyError, StopIteration):
        return False


def assets():
    if getattr(sys,'frozen',False):
        return Path(sys._MEIPASS) / 'resources/neural'
    return Path(__file__).resolve().parents[3] / 'resources/neural'


def root():
    return Path(os.environ.get('PTB_NEURAL_ROOT', str(Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'PhoneticToolbox/v3/components/neural')))


def manifest():
    return json.loads((assets() / 'manifest.json').read_text('utf8'))


def digest_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def component(kind, *, local_path=None, allow_download=True):
    item = component_entry(kind)
    base = root() / item['version']
    target = base / item['file']
    local = Path(local_path) if local_path is not None else None
    cached = False
    if target.is_file():
        no_links(base)
        no_links(target)
        cached = target.stat().st_size == item['bytes'] and digest_file(target) == item['sha256']
    local_valid = False
    if not cached and local is not None:
        no_links(local)
        local_valid = local.is_file() and local.stat().st_size == item['bytes'] and digest_file(local) == item['sha256']
    effective_download = allow_download and os.environ.get('PTB_NEURAL_NO_DOWNLOAD') != '1'
    if not cached and not local_valid and not effective_download:
        raise ValueError('neural_component_unavailable')
    base.mkdir(parents=True, exist_ok=True)
    no_links(base)
    no_links(target)
    if not item.get('published', True) and not (cached or local_valid):
        raise ValueError('m09_shared_model_not_published')
    if item.get('runtime', 'shared-pytorch') == 'shared-pytorch':
        from .model_runtime import ensure
        ensure()
    with _lock:
        valid = target.is_file() and target.stat().st_size == item['bytes']
        if valid:
            with target.open('rb') as handle:
                valid = hashlib.file_digest(handle, 'sha256').hexdigest() == item['sha256']
        if not valid:
            if not item.get('published', True) and not local_valid:
                raise ValueError('m09_shared_model_not_published')
            if not local_valid and not effective_download:
                raise ValueError('neural_component_unavailable')
            partial = base / (item['file'] + '.' + uuid.uuid4().hex + '.partial')
            try:
                digest = hashlib.sha256()
                size = 0
                source = local.open('rb') if local_valid else _open_url(item['url'], timeout=90)
                with source as response, partial.open('xb') as output:
                    while block := response.read(1024 * 1024):
                        size += len(block)
                        if size > item['bytes']:
                            raise ValueError('模型组件下载大小超出登记值')
                        digest.update(block)
                        output.write(block)
                if size != item['bytes'] or digest.hexdigest() != item['sha256']:
                    raise ValueError('模型组件 SHA-256 校验失败，请重试')
                os.replace(partial, target)
            finally:
                partial.unlink(missing_ok=True)
    return target


def _linux_ort():
    """Use only a server-owned, hash-bound Linux CPU installation."""
    from .native.linux_runtime import load_profile
    if sys.version_info[:2] != (3, 11) or platform.machine().lower() not in ('x86_64', 'amd64'):
        raise ValueError('linux_runtime_unavailable')
    profile_path, profile = load_profile()
    expected = next(c for c in manifest()['components'] if c['id'] == 'onnxruntime')['version']
    if profile['versions'].get('onnxruntime') != expected:
        raise ValueError('linux_runtime_mismatch')
    runtime = importlib.import_module('onnxruntime')
    native = importlib.import_module('onnxruntime.capi.onnxruntime_pybind11_state')
    release_root = profile_path.parent.parent.resolve()
    package = Path(runtime.__file__).resolve().parent
    native_origin = Path(native.__file__).resolve()
    if native_origin.parent != package / 'capi':
        raise ValueError('linux_runtime_mismatch')
    # Include every CAPI helper/provider, not just the import entry point.
    required = [Path(runtime.__file__), *(package / 'capi').iterdir()]
    for file in required:
        if not file.is_file():
            continue
        origin = file.resolve()
        if not origin.is_relative_to(release_root) or profile['hashes'].get(str(origin)) != digest_file(origin):
            raise ValueError('linux_runtime_mismatch')
    if runtime.__version__ != expected or 'CPUExecutionProvider' not in runtime.get_available_providers():
        raise ValueError('linux_runtime_mismatch')
    return runtime


def ort(*, allow_download=True):
    if sys.platform == 'linux':
        return _linux_ort()
    if sys.platform != 'win32' or sys.version_info[:2] != (3, 11):
        raise ValueError('本地神经模型测试版目前支持 Windows x64 Python 3.11')
    wheel = component('onnxruntime', allow_download=allow_download)
    target = wheel.parent / 'python'
    with _lock:
        # Verify every extracted member against the pinned wheel on each process.
        with zipfile.ZipFile(wheel) as archive:
            for item in archive.infolist():
                destination = target / item.filename
                if not destination.resolve().is_relative_to(target.resolve()):
                    raise ValueError('运行库成员路径无效')
                if item.is_dir():
                    continue
                raw = archive.read(item)
                no_links(destination)
                if not destination.is_file() or destination.read_bytes() != raw:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    partial = destination.with_name(destination.name + '.' + uuid.uuid4().hex + '.partial')
                    try:
                        partial.write_bytes(raw)
                        os.replace(partial, destination)
                    finally:
                        partial.unlink(missing_ok=True)
        if str(target) not in sys.path:
            sys.path.insert(0, str(target))
        import onnxruntime
        return onnxruntime


def session(kind, *, allow_download=True):
    with _lock:
        if kind not in _sessions:
            runtime = ort(allow_download=allow_download)
            if kind == 'swift':
                item = manifest()['swift']
                path = assets() / item['file']
                if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                    raise ValueError('内置 SwiftF0 权重校验失败')
            else:
                path = component('dpdfnet', allow_download=allow_download)
            options = runtime.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            _sessions[kind] = runtime.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        return _sessions[kind]


def swift(audio, low=46.875, high=2093.75, *, check=lambda: None):
    from phonetic_core.acoustic.neural import swift_pitch
    return swift_pitch(audio.scientific_mono(), audio.sample_rate_hz, session('swift'), low, high, check=check)


def enhance(audio, rate, channels, *, check=lambda: None, progress=lambda value: None, allow_download=True):
    import numpy as np
    from phonetic_core.acoustic.neural import dpdfnet
    result = np.asarray(audio).copy()
    model = session('dpdfnet', allow_download=allow_download)
    for i, channel in enumerate(channels):
        result[:, channel] = dpdfnet(result[:, channel], rate, model, check=check,
            progress=lambda fraction: progress((i + fraction) / len(channels)))
    return result
