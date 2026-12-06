"""Export weights only from a trusted local checkpoint to built-in NumPy data.

Run with the existing CPU research environment. Torch is only used at export;
the application reads arrays with allow_pickle=False. No training data/config
or optimizer state is included.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    raw = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    arrays = {key: value.numpy() for key, value in checkpoint['model'].items()}
    if any(v.dtype != np.float32 or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('Expected finite float32 inference weights')
    target = Path(__file__).resolve().parents[1] / 'packages/phonetic_core/src/phonetic_core/spec2wav/data'
    target.mkdir(parents=True, exist_ok=True)
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    data = stream.getvalue()
    if checkpoint.get('config', {}).get('input_channels') == 3:
        config=checkpoint['config']
        if config['input_size'] != [384,256] or config['script_entrypoint'] != 'train_parameter_mid.py':
            raise ValueError('Expected the selected 384x256 RGB ConvNeXt checkpoint')
        provenance=dict(schema='ptb-spec2wav-parameters/2',model='parameters-convnext-rgb-20261113',
            architecture=config['architecture'],checkpoint_sha256=hashlib.sha256(raw).hexdigest(),step=checkpoint['step'],
            parameters=sum(v.size for v in arrays.values()),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
            dtype='float32',input=[1,3,256,384],outputs=['window_ms','dynamic_range_db'],
            preprocessing='Pillow RGB bilinear 384x256; /255; (x-.5)/.25; log2(seconds),log2(fmax/5000),fmin/1000,is_log',
            model_source_sha256=checkpoint['signature']['sources']['parameter_convnext.py'],
            origin='Project-trained ConvNeXt V2 Atto; only inference tensors, no data or optimizer.',
            distribution='Local integration only; new weight public redistribution not authorized.')
        (target/(provenance['model']+'.npz')).write_bytes(data)
        (target/(provenance['model']+'.json')).write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n','utf-8')
        print(json.dumps(provenance,ensure_ascii=False))
        return
    raise ValueError('Only RGB ConvNeXt checkpoints are supported.')


if __name__ == '__main__':
    main()
