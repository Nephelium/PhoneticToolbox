"""Float32 NumPy inference for RGB ConvNeXt V2 Atto window/dynamic-range regressor.

Image decoding/resizing and model resource I/O belong to the worker adapter.
The RGB model follows the project's trained ConvNeXt V2 Atto architecture.
Architecture attribution: Copyright (c) Meta Platforms, Inc. and affiliates.
See third_party/licenses/ConvNeXt-V2-LICENSE.txt; no pretrained weights used.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import erf


def regress_rgb(rgb, metadata, weights):
    """FP32 ConvNeXt V2 Atto physical regression, matching the trained eval net.

    HWC intermediates keep pointwise convolutions on the existing NumPy BLAS.
    Training-only dropout and stochastic depth are disabled, as in eval().
    """
    rgb = np.asarray(rgb)
    metadata = np.asarray(metadata, dtype=np.float32)
    if rgb.shape != (256, 384, 3) or rgb.dtype != np.uint8 or metadata.shape != (4,) or not np.isfinite(metadata).all():
        raise ValueError('invalid_spectrogram_config')

    def norm(x, name, eps=1e-6):
        centered = x-x.mean(axis=-1, keepdims=True)
        x = centered/np.sqrt((centered*centered).mean(axis=-1, keepdims=True)+np.float32(eps))
        return x*weights[name+'.weight']+weights[name+'.bias']

    def linear(x, name):
        return x @ weights[name+'.weight'].T+weights[name+'.bias']

    def gelu(x):
        return np.float32(.5)*x*(np.float32(1)+erf(x/np.float32(np.sqrt(2))))

    def conv(x, name, stride):
        w, b = weights[name+'.weight'], weights[name+'.bias']
        patches = sliding_window_view(x, w.shape[-2:], axis=(0, 1))[::stride, ::stride]
        h, width = patches.shape[:2]
        return (patches.reshape(h*width, -1) @ w.reshape(w.shape[0], -1).T+b).reshape(h, width, -1)

    x = (rgb.astype(np.float32)/np.float32(255)-np.float32(.5))/np.float32(.25)
    features = []
    for stage, depth in enumerate((2, 2, 6, 2)):
        prefix = f'downsamples.{stage}'
        if stage == 0:
            x = norm(conv(x, prefix+'.0', 4), prefix+'.1.norm')
        else:
            x = conv(norm(x, prefix+'.0.norm'), prefix+'.1', 2)
        for block in range(depth):
            name = f'stages.{stage}.{block}'
            patches = sliding_window_view(np.pad(x, ((3, 3), (3, 3), (0, 0))), (7, 7), axis=(0, 1))
            y = np.einsum('hwckl,ckl->hwc', patches, weights[name+'.depthwise.weight'][:, 0], optimize=False)
            y += weights[name+'.depthwise.bias']
            y = gelu(linear(norm(y, name+'.norm'), name+'.expand'))
            strength = np.sqrt((y*y).sum(axis=(0, 1), keepdims=True))
            relative = strength/(strength.mean(axis=-1, keepdims=True)+np.float32(1e-6))
            y = y+weights[name+'.grn.gamma'].reshape(-1)*(y*relative)+weights[name+'.grn.beta'].reshape(-1)
            x = x+linear(y, name+'.contract')
        h, width, channels = x.shape
        pooled = x.reshape(2, h//2, 4, width//4, channels).mean(axis=(1, 3))
        features.append(pooled.transpose(2, 0, 1).reshape(-1))
    x = norm(np.concatenate(features), 'feature_norm', eps=1e-5)
    z = linear(gelu(linear(np.concatenate((x, metadata)), 'head.0')), 'head.3')
    return np.exp2(z)*np.array([10, 60], dtype=np.float32)
