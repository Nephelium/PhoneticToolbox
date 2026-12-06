"""Isolated CPU enhancement entry with fixed source binding."""
from pathlib import Path
import sys

if __name__ == '__main__':
    import os
    prefix = Path(sys.prefix)
    path_entries = [str(prefix), str(prefix / 'Library/bin'), str(prefix / 'Scripts')]
    system_root = os.environ.get('SystemRoot')
    if system_root:
        path_entries.extend([str(Path(system_root) / 'System32'), system_root])
    os.environ['PATH'] = os.pathsep.join(path_entries)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ptb_worker.source_runtime import use_matching_core_source, prepare_native_import_paths
    prepare_native_import_paths()
    use_matching_core_source(__file__)
    import hashlib
    import json
    from scipy.io import wavfile
    import numpy as np
    from ptb_worker.neural_runtime import component_entry, enhance
    request = json.loads(Path(sys.argv[1]).read_text('utf8'))
    path = Path(request['input'])
    with path.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != request['sha256']:
            raise ValueError('输入音频摘要变化')
    if path.stat().st_size > 2_000_000_000:
        raise ValueError('输入超过2 GB预算')
    rate, samples = wavfile.read(path)
    from phonetic_core.models.audio import AudioInput
    x = AudioInput(samples, int(rate)).normalized_channels()
    if x.ndim == 1:
        x = x[:, None]
    if not 0 < len(x) <= rate * 1800 or x.shape[1] > 8:
        raise ValueError('模型批处理支持最多30分钟、8声道的音频')
    channel = 0 if x.shape[1] == 1 else request['channel']
    channels = list(range(x.shape[1])) if channel is None else [channel]
    if any(type(c) is not int or not 0 <= c < x.shape[1] for c in channels):
        raise ValueError('音频声道不存在')
    y = enhance(x, rate, channels)
    untouched = [i for i in range(x.shape[1]) if i not in channels]
    if y.shape != x.shape or not np.array_equal(y[:, untouched], x[:, untouched]):
        raise ValueError('输出时间或声道验证失败')
    dtype = np.float64 if samples.dtype in (np.dtype('float64'), np.dtype('int32')) else np.float32
    wavfile.write(request['output'], rate, y.astype(dtype))
    with open(request['output'], 'rb') as handle:
        sha = hashlib.file_digest(handle, 'sha256').hexdigest()
    Path(request['receipt']).write_text(
        json.dumps(
            dict(
                algorithm='DPDFNet2-48k-HR',
                input_sha256=request['sha256'],
                output_sha256=sha,
                model=component_entry('dpdfnet'),
                frames=len(x),
                sample_rate_hz=rate,
                processed_channels=channels,
                resampling='scipy-resample-poly',
                delay_compensation_samples_48k=1920,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf8',
    )
