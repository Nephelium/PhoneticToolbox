"""Pinned, optional local research inference for the paper reader.

The host never imports Torch or training code. A binding owns model snapshots
and identifies the research inference sources, like the local paper locator.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BACKEND = 'amplitude_aoki_mel'


class CascadeError(ValueError):
    """Carries both human-readable message for desktop reader and public error code."""

    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


def binding_path():
    if 'PTB_PAPER_CASCADE_CONFIG' not in os.environ:
        from .cascade_components import root
        shared = root() / 'current.json'
        if shared.is_file():
            return shared
    return Path(os.environ.get('PTB_PAPER_CASCADE_CONFIG',
        str(ROOT / 'output/components/paper-cascade-local/current.json'))).absolute()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def binding(*, require_python=None):
    try:
        return checked_binding(require_python=require_python)
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        raise CascadeError('本机级联模型文件不完整，请检查模型绑定。', 'm09_vocoder_invalid') from None


def checked_binding(*, require_python=None):
    path = binding_path()
    if not path.is_file():
        raise CascadeError('本机尚未配置幅度修复与 Mel 级联模型，请先完成本机模型绑定。', 'm09_vocoder_missing')
    value = json.loads(path.read_text('utf-8'))
    if value.get('schema') != 'ptb-paper-cascade/1':
        raise CascadeError('本机级联模型配置版本无效。', 'm09_vocoder_invalid')
    from .model_runtime import current
    check_python = (current() is None) if require_python is None else bool(require_python)
    for key in ('amplitude', 'nafnet', 'python') if check_python else ('amplitude', 'nafnet'):
        item = value[key]
        if not Path(item['path']).is_absolute() or sha(item['path']) != item['sha256']:
            raise CascadeError('本机级联模型或解释器已变化，请重新绑定。', 'm09_vocoder_invalid')
    scripts = Path(value['research_root']) / 'scripts'
    for name, digest in value['sources'].items():
        if Path(name).name != name or not name.endswith('.py') or sha(scripts / name) != digest:
            raise CascadeError('本机幅度修复推理源码已变化，请重新绑定后使用。', 'm09_vocoder_invalid')
    return value


def reconstruct(gray, calibration, prediction, *, device='auto', seed=0):
    import numpy as np
    duration = calibration['time_end'] - calibration['time_start']
    if not .05 <= duration <= 30 or calibration['freq_end'] > 8000:
        raise CascadeError('幅度修复级联支持 0.05–30 秒、最高 8000 Hz 的图。', 'invalid_spectrogram_config')
    from .vocoder_components import installed, validate_assets
    component = installed()
    assets = validate_assets(component)
    managed = component / 'env/python.exe'
    has_managed = managed.is_file()
    value = binding(require_python=False) if has_managed else binding()
    from .model_runtime import interpreter
    fallback_python = str(managed) if has_managed else (value.get('python') or {}).get('path')
    python, selected_device = interpreter(device=device, fallback=fallback_python)
    applied = dict(
        calibration,
        win_length_ms=prediction['win_length_ms'],
        dynamic_range_db=prediction['dynamic_range_db'],
        window_known=prediction.get('window_known', False),
        dynamic_known=prediction.get('dynamic_known', False),
        seed=seed,
    )
    applied['inference_device'] = selected_device
    stream = io.BytesIO()
    np.savez(stream, gray=np.asarray(gray, dtype=np.uint8), config=json.dumps(applied))
    try:
        completed = subprocess.run(
            [
                str(python),
                '-I',
                '-B',
                '-X',
                'utf8',
                str(Path(__file__).with_name('paper_cascade_child.py')),
                str(binding_path()),
                str(component),
            ],
            input=stream.getvalue(),
            capture_output=True,
            timeout=240,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
        )
    except subprocess.TimeoutExpired:
        raise CascadeError('幅度修复级联计算超时，请缩短语谱图片段。', 'deadline_exceeded') from None
    if completed.returncode:
        stderr_text = completed.stderr.decode('utf-8', errors='replace')
        lines = stderr_text.splitlines()
        if any(text in stderr_text.lower() for text in ('bad allocation', 'out of memory', 'memoryerror')):
            raise ValueError('analysis_resource_limit')
        raise CascadeError(
            '幅度修复级联推理失败：' + (lines[-1][:300] if lines else str(completed.returncode)),
            'm09_vocoder_failed',
        )
    if not 0 < len(completed.stdout) <= 16_000_000:
        raise CascadeError('级联合成输出超出预算。', 'm09_vocoder_output_invalid')
    with np.load(io.BytesIO(completed.stdout), allow_pickle=False) as data:
        audio = data['audio'].copy()
        sr = int(data['sr'])
        metadata = json.loads(str(data['metadata']))
    if sr != 16000 or audio.shape != (round(duration * sr),) or not np.isfinite(audio).all():
        raise CascadeError('级联合成音频长度或数值无效。', 'm09_vocoder_output_invalid')
    metadata['component_id'] = assets['id']
    return dict(audio=audio, sr=sr, metadata=metadata)
