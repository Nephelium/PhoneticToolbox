"""Bounded desktop media conversion, probing, and audio denoising bridge."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4

from .directory_io import pin_directory
from .file_provider import FileAccessError, identity
from .media_formats import media_stem

MAX_MEDIA_BYTES = 512 * 1024 * 1024
DEFAULT_MEDIA_TIMEOUT = 600.0


def _worker_script(relative_to_backend: str) -> Path:
    if getattr(sys, 'frozen', False):
        return Path(sys._MEIPASS) / 'backend/src/ptb_worker' / relative_to_backend
    return Path(__file__).resolve().parents[3] / 'backend/src/ptb_worker' / relative_to_backend


def _media_python() -> str:
    if sys.platform in ('darwin', 'linux'):
        return sys.executable
    runtime = os.environ.get('PTB_M05_PYTHON')
    if not runtime or not Path(runtime).is_file():
        raise FileAccessError('媒体转换运行环境未准备，无法转换音视频。')
    return runtime


_SAFE_CONVERT_KEYS = frozenset({
    'mode', 'output_format', 'sample_rate', 'channels', 'subtype',
    'bitrate_kbps', 'audio_bitrate', 'video_bitrate',
    'width', 'height', 'fps', 'visual', 'visual_mode',
    'bg_color', 'fg_color', 'title_text', 'remove_audio',
    'denoise', 'denoise_method', 'denoise_strength', 'preserve_bounds',
})


def _spawn_owned(argv, cwd, *, memory_limit=2_147_483_648):
    if sys.platform == 'win32':
        from ptb_worker.native.windows import OwnedProcess
        return OwnedProcess(argv, cwd, memory_limit)
    if sys.platform == 'darwin':
        from ptb_worker.native.darwin import OwnedProcess
        return OwnedProcess(argv, cwd, memory_limit)
    return subprocess.Popen(
        argv,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def run_media_worker(payload: dict, *, timeout: float = DEFAULT_MEDIA_TIMEOUT, track_process=None) -> dict:
    python = _media_python()
    entry = _worker_script('media_convert.py')
    with tempfile.TemporaryDirectory(prefix='ptb-media-work-') as tmp:
        work = Path(tmp)
        req = work / 'request.json'
        resp = work / 'response.json'
        req.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        proc = _spawn_owned([python, '-I', '-B', str(entry), str(req)], work)
        if track_process is not None:
            track_process(proc)
        deadline = time.monotonic() + float(timeout)
        try:
            while proc.poll() is None:
                if time.monotonic() >= deadline:
                    raise FileAccessError('媒体处理超时，请缩短文件或降低分辨率后重试。')
                time.sleep(0.05)
            if proc.poll() or not resp.is_file():
                raise FileAccessError('媒体处理未能正常完成。')
            result = json.loads(resp.read_text('utf-8'))
            if not result.get('ok'):
                raise FileAccessError(str(result.get('error') or '媒体处理失败。'))
            return result.get('data') or {}
        finally:
            if track_process is not None:
                track_process(None)
            close_fn = getattr(proc, 'close', None)
            if close_fn is not None:
                try:
                    close_fn()
                except OSError:
                    pass
            elif proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass


def denoise_wav_file(
    source_wav: Path,
    target_wav: Path,
    *,
    method: str = 'spectral',
    strength: float = 1.0,
    track_process=None,
) -> None:
    if method == 'dpdfnet':
        python = os.environ.get('PTB_EGG_PYTHON')
        if not python or not Path(python).is_file():
            raise FileAccessError('EGG 科学运行环境未准备，无法进行 DPDFNet 深度降噪。')
        child = _worker_script('neural_child.py')
        with source_wav.open('rb') as handle:
            sha = hashlib.file_digest(handle, 'sha256').hexdigest()
        with tempfile.TemporaryDirectory(prefix='ptb-denoise-') as tmp:
            work = Path(tmp)
            req = work / 'request.json'
            receipt = work / 'processing.json'
            out_tmp = work / 'output.wav'
            req.write_text(json.dumps({
                'input': str(source_wav),
                'output': str(out_tmp),
                'receipt': str(receipt),
                'sha256': sha,
                'channel': None,
            }), encoding='utf-8')
            proc = _spawn_owned(
                [python, '-I', '-B', str(child), str(req)],
                work,
                memory_limit=1_073_741_824,
            )
            if track_process is not None:
                track_process(proc)
            deadline = time.monotonic() + 1800.0
            try:
                while proc.poll() is None:
                    if time.monotonic() >= deadline:
                        raise FileAccessError('模型降噪超时。')
                    time.sleep(0.05)
                if proc.poll() or not out_tmp.is_file():
                    raise FileAccessError('模型降噪失败。')
            finally:
                if track_process is not None:
                    track_process(None)
                close_fn = getattr(proc, 'close', None)
                if close_fn is not None:
                    try:
                        close_fn()
                    except OSError:
                        pass
                elif proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
            shutil.copyfile(out_tmp, target_wav)
        return

    import soundfile as sf
    from phonetic_core.recording import auto_denoise

    x, rate = sf.read(str(source_wav), dtype='float32', always_2d=True)
    if not len(x) or x.shape[1] > 8:
        raise FileAccessError('仅支持 1–8 声道非空音频降噪。')
    y, _ = auto_denoise(x, channels=list(range(x.shape[1])), strength=float(strength))
    sf.write(str(target_wav), y, rate, format='WAV', subtype='FLOAT')


def _safe_filename(stem: str, ext: str) -> str:
    cleaned = ''.join('_' if ord(c) < 32 or c in '/\\:*?"<>|' else c for c in stem).strip(' .')
    if not cleaned:
        cleaned = 'converted'
    return cleaned[:160] + ext


class MediaBridge:
    def __init__(self, provider):
        self.provider = provider
        self.uploads = {}
        self.processes = set()
        self._lock = threading.RLock()
        self._closing = False

    def _track(self, proc):
        with self._lock:
            if proc is not None:
                self.processes.add(proc)
            else:
                self.processes = {p for p in self.processes if getattr(p, 'poll', lambda: 0)() is None}

    def close(self):
        with self._lock:
            self._closing = True
            procs = list(self.processes)
            uploads = list(self.uploads.values())
            self.uploads.clear()
        for proc in procs:
            close_fn = getattr(proc, 'close', None)
            if close_fn is not None:
                try:
                    close_fn()
                except OSError:
                    pass
            elif getattr(proc, 'poll', lambda: 0)() is None:
                proc.terminate()
        for item in uploads:
            item['scratch'].cleanup()

    def _safe_ext(self, name: str) -> str:
        ext = Path(name).suffix.lower()
        if not ext or len(ext) > 12 or not ext[1:].isalnum():
            return '.bin'
        return ext

    def _begin_upload(self, body):
        size = body.get('size')
        name = str(body.get('name') or 'media.bin')
        if type(size) is not int or not 0 < size <= MAX_MEDIA_BYTES:
            raise FileAccessError('文件大小须在 1 字节至 512 MB 之间。')
        with self._lock:
            if self._closing:
                raise FileAccessError('窗口正在关闭。')
            if len(self.uploads) >= 16:
                raise FileAccessError('暂存传输任务过多，请稍后重试。')
            scratch = tempfile.TemporaryDirectory(prefix='ptb-media-up-')
            source = Path(scratch.name) / ('source' + self._safe_ext(name))
            source.open('xb').close()
            key = uuid4().hex
            self.uploads[key] = dict(path=source, name=Path(name).name, size=size, written=0, scratch=scratch, ready=False)
            return {'id': key}

    def _block_upload(self, body):
        key = body.get('id')
        offset = body.get('offset')
        encoded = body.get('base64')
        with self._lock:
            item = self.uploads.get(key)
        if not item or item['ready'] or type(offset) is not int or offset != item['written'] or not isinstance(encoded, str):
            raise FileAccessError('上传分块状态无效。')
        raw = base64.b64decode(encoded, validate=True)
        if not 0 < len(raw) <= 524_288 or offset + len(raw) > item['size']:
            raise FileAccessError('上传分块大小超出范围。')
        with item['path'].open('r+b') as stream:
            stream.seek(offset)
            stream.write(raw)
        item['written'] += len(raw)
        return {'written': item['written']}

    def _finish_upload(self, body):
        key = body.get('id')
        with self._lock:
            item = self.uploads.get(key)
        if not item or item['written'] != item['size']:
            raise FileAccessError('文件上传未完成。')
        item['ready'] = True
        return {'id': key, 'name': item['name'], 'size': item['size']}

    def _abort_upload(self, body):
        key = body.get('id')
        with self._lock:
            item = self.uploads.pop(key, None)
        if item:
            item['scratch'].cleanup()
        return {'aborted': item is not None}

    def _pop_staged(self, key):
        with self._lock:
            item = self.uploads.pop(key, None)
        if not item or not item['ready']:
            if item:
                item['scratch'].cleanup()
            raise FileAccessError('暂存媒体文件已失效，请重新选择。')
        return item

    def _get_staged(self, key):
        with self._lock:
            item = self.uploads.get(key)
        if not item or not item['ready']:
            raise FileAccessError('暂存媒体文件已失效，请重新选择。')
        return item

    def invoke(self, body):
        op = body.get('op')
        if op == 'media_upload_begin':
            return self._begin_upload(body)
        if op == 'media_upload_block':
            return self._block_upload(body)
        if op == 'media_upload_finish':
            return self._finish_upload(body)
        if op == 'media_upload_abort':
            return self._abort_upload(body)

        if op == 'media_probe':
            item = self._get_staged(body['id'])
            return run_media_worker({'operation': 'probe', 'source': str(item['path'])}, track_process=self._track)

        if op == 'media_import_register':
            item = self._pop_staged(body['id'])
            try:
                return self.provider.register_imported_file(item['name'], item['path'])
            finally:
                item['scratch'].cleanup()

        if op == 'media_to_wav':
            item = self._pop_staged(body['id'])
            try:
                target = Path(item['scratch'].name) / 'converted.wav'
                info = run_media_worker({
                    'operation': 'to_wav',
                    'source': str(item['path']),
                    'target': str(target),
                    'preserve_bounds': bool(body.get('preserve_bounds', True)),
                }, track_process=self._track)
                if target.stat().st_size > 64_000_000:
                    raise FileAccessError('转换后的 WAV 超过 64 MB 内存读取上限，请使用主页格式转换器导出到文件夹。')
                raw = target.read_bytes()
                return {'wav': base64.b64encode(raw).decode('ascii'), 'name': media_stem(item['name']) + '.wav', **info}
            finally:
                item['scratch'].cleanup()

        if op == 'media_convert':
            item = self._pop_staged(body['id'])
            cover_item = self._get_staged(body['cover_id']) if body.get('cover_id') else None
            try:
                directory = self.provider.directory(body['directory'])
                if directory.purpose != 'output':
                    raise FileAccessError('请选择输出目录。')
                raw_config = body.get('config') or {}
                if not isinstance(raw_config, dict):
                    raise FileAccessError('转换配置无效。')
                config = {k: v for k, v in raw_config.items() if k in _SAFE_CONVERT_KEYS}
                fmt = str(config.get('output_format', 'wav')).lower()
                if len(fmt) > 10 or not fmt.isalnum():
                    raise FileAccessError('不支持的输出格式。')
                if cover_item:
                    config['cover_image'] = str(cover_item['path'])
                work_dir = Path(item['scratch'].name)
                if config.get('denoise'):
                    extracted = work_dir / 'denoise_in.wav'
                    denoised = work_dir / 'denoise_out.wav'
                    run_media_worker({
                        'operation': 'to_wav',
                        'source': str(item['path']),
                        'target': str(extracted),
                        'subtype': 'FLOAT',
                        'preserve_bounds': False,
                    }, track_process=self._track)
                    denoise_wav_file(
                        extracted, denoised,
                        method=str(config.get('denoise_method', 'spectral')),
                        strength=float(config.get('denoise_strength', 1.0)),
                        track_process=self._track,
                    )
                    config['audio_override_wav'] = str(denoised)
                out_tmp = work_dir / ('result.' + fmt)
                run_media_worker({
                    'operation': 'convert',
                    'source': str(item['path']),
                    'target': str(out_tmp),
                    'config': config,
                }, track_process=self._track)
                stem = media_stem(item['name'])
                with pin_directory(directory.path) as output:
                    self.provider.directory(body['directory'])
                    target_path = None
                    for idx in range(1, 10000):
                        suffix = '' if idx == 1 else f' ({idx})'
                        candidate = directory.path / _safe_filename(stem + suffix, '.' + fmt)
                        if not output.exists(candidate):
                            target_path = candidate
                            break
                    if target_path is None:
                        raise FileAccessError('输出目录同名文件过多，请更换目录。')
                    temp_out = directory.path / ('.ptb-' + uuid4().hex + '.part')
                    original = None
                    try:
                        with output.open(temp_out, 'xb') as handle, out_tmp.open('rb') as src:
                            original = identity(os.fstat(handle.fileno()))
                            shutil.copyfileobj(src, handle, 1024 * 1024)
                            handle.flush()
                            os.fsync(handle.fileno())
                        output.publish(temp_out, target_path)
                    finally:
                        if original:
                            output.unlink(temp_out, original)
                    with out_tmp.open('rb') as digest_src:
                        out_sha = hashlib.file_digest(digest_src, 'sha256').hexdigest()
                    return {
                        'name': target_path.name,
                        'bytes': out_tmp.stat().st_size,
                        'sha256': out_sha,
                    }
            finally:
                item['scratch'].cleanup()

        raise FileAccessError('不支持的媒体转换操作。')
