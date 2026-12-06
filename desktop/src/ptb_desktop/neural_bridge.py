"""Create model-denoised WAV derivatives under an owned cache capability."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat
import subprocess
import tempfile
import threading

from .file_provider import Directory, checked_path, identity, FileAccessError


def no_links(path):
    p = Path(path).absolute()
    for item in (p, *p.parents):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise FileAccessError('链接或重解析点不作为目录授权。')


def _terminate_process(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    except OSError:
        pass


class NeuralBridge:
    def __init__(self, provider):
        self.provider = provider
        self.origins = {}
        self.sources = {}
        self.receipts = {}
        self.process = None
        self._lock = threading.RLock()
        self._closing = False

    def close(self):
        with self._lock:
            self._closing = True
            proc = self.process
        _terminate_process(proc)

    def denoise(self, body):
        with self._lock:
            if self._closing:
                raise FileAccessError('窗口正在关闭，无法进行模型降噪')
        from ptb_worker.neural_runtime import root, manifest
        provider = self.provider
        key = body['id']
        provider.validate(key)
        entry = provider.entries[key]
        source_directory = provider.directory(entry.directory)
        channel = body.get('channel', 0)
        if channel is not None and (type(channel) != int or not 0 <= channel <= 7):
            raise FileAccessError('降噪通道无效')
        # Stable identity prevents applying enhancement twice to the same source.
        with provider.audio_stream(key) as handle:
            sha = hashlib.file_digest(handle, 'sha256').hexdigest()
        item = next((c for c in manifest()['components'] if c.get('id') == 'dpdfnet'), None)
        if item is None:
            raise FileAccessError('降噪模型清单缺少 dpdfnet 配置')
        cache = root() / 'processed' / hashlib.sha256((sha + str(channel) + item['sha256']).encode()).hexdigest()
        cache.mkdir(parents=True, exist_ok=True)
        cache = checked_path(cache)
        target = cache / (Path(entry.name).stem[:100] + '_DPDFNet.wav')
        receipt = cache / 'processing.json'
        no_links(target)
        no_links(receipt)
        valid = False
        if target.is_file() and receipt.is_file():
            try:
                saved = json.loads(receipt.read_text('utf8'))
                if isinstance(saved, dict) and isinstance(saved.get('output_sha256'), str):
                    with target.open('rb') as handle:
                        valid = hashlib.file_digest(handle, 'sha256').hexdigest() == saved['output_sha256']
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                valid = False
        if not valid:
            python = os.environ.get('PTB_EGG_PYTHON')
            if not python or not Path(python).is_file():
                raise FileAccessError('EGG 科学运行环境未准备，无法进行模型降噪')
            from ptb_worker.neural_runtime import assets
            child = assets().parents[1] / 'backend/src/ptb_worker/neural_child.py'
            with tempfile.TemporaryDirectory(prefix='neural-', dir=cache) as temporary:
                work = Path(temporary)
                # Keep a Windows read lock on the authorized original throughout inference.
                with provider.audio_stream(key) as handle:
                    source_input = getattr(handle, 'name', None)
                    input_path = str(source_input) if source_input else str(source_directory.path / entry.name)
                    request = dict(
                        input=input_path,
                        output=str(work / 'output.wav'),
                        receipt=str(work / 'processing.json'),
                        sha256=sha,
                        channel=channel,
                    )
                    (work / 'request.json').write_text(json.dumps(request), encoding='utf8')
                    with self._lock:
                        if self._closing:
                            raise FileAccessError('窗口正在关闭，无法进行模型降噪')
                        proc = subprocess.Popen(
                            [python, '-I', '-B', str(child), str(work / 'request.json')],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                        )
                        self.process = proc
                    try:
                        _, error = proc.communicate(timeout=3600)
                        with self._lock:
                            closing = self._closing
                        if closing:
                            raise FileAccessError('窗口正在关闭，模型降噪已取消')
                        if proc.returncode:
                            raise FileAccessError('模型降噪失败。' + error.decode('utf8', 'replace')[-500:])
                    except subprocess.TimeoutExpired:
                        _terminate_process(proc)
                        raise FileAccessError('模型降噪超时') from None
                    finally:
                        with self._lock:
                            if self.process is proc:
                                self.process = None
                no_links(target)
                no_links(receipt)
                os.replace(work / 'output.wav', target)
                os.replace(work / 'processing.json', receipt)
        no_links(receipt)
        try:
            receipt_data = json.loads(receipt.read_text('utf8'))
        except (OSError, ValueError, json.JSONDecodeError):
            raise FileAccessError('降噪处理清单无效，请重试。') from None
        with self._lock:
            if self._closing:
                raise FileAccessError('窗口正在关闭，模型降噪已取消')
            cache_id = identity(cache.stat())
            grant = next(
                (
                    k
                    for k, d in provider.directories.items()
                    if d.path == cache and d.purpose == 'input' and d.identity == cache_id
                ),
                None,
            )
            if grant is None:
                grant = secrets.token_urlsafe(24)
                provider.directories[grant] = Directory(cache, 'input', cache_id)
            file = next(f for f in provider.list(grant) if f['name'] == target.name)
            self.origins[file['id']] = entry.directory
            self.sources[file['id']] = key
            self.receipts[file['id']] = receipt_data
        return dict(file=file, processing=receipt_data)
