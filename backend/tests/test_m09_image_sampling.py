"""Oversized image inputs reduce in RAM while retaining calibration and geometry."""
import base64
import io
import json

import cv2
import numpy as np
import pytest
import soundfile as sf

from phonetic_core.spec2wav.editing import rectify, rectify_rgb
from phonetic_core.spec2wav.image_sampling import halve_image
from phonetic_core.spec2wav.adaptive import reconstruct_calibrated
from ptb_worker.spec2wav_child import preview, prepare
from ptb_worker.segmentation import unpack_bundle
from ptb_api.spec2wav_models import Spec2WavConfig


def test_large_image_averages_blocks_and_preserves_small_images_and_input():
    gray = np.tile(np.array([[0, 100], [200, 252]], np.uint8), (601, 501))
    before = gray.copy()
    reduced, info = rectify(gray, return_sampling=True)
    assert reduced.shape == (601, 501)
    np.testing.assert_array_equal(reduced, np.full((601, 501), 138, np.uint8))
    np.testing.assert_array_equal(gray, before)
    assert info['halving_steps'] == 1
    small = np.arange(400, dtype=np.uint8).reshape(20, 20)
    np.testing.assert_array_equal(rectify(small), small)
    assert not np.shares_memory(rectify(small), small)


def test_odd_edges_and_two_pixel_axis_keep_the_last_row_and_column():
    gray = np.array([[0, 4, 8], [4, 8, 12], [20, 24, 28]], np.uint8)
    np.testing.assert_array_equal(halve_image(gray), [[4, 10], [22, 28]])
    thin = np.tile(np.arange(2, dtype=np.uint8)[:, None], (1, 600001))
    reduced = rectify(thin)
    assert reduced.shape == (2, 300001)
    np.testing.assert_array_equal(reduced[:, -1], [0, 1])


def test_large_perspective_and_rgb_use_one_geometry_without_false_corner_error():
    gray = np.full((1401, 1801), 100, np.uint8)
    corners = [dict(x=0, y=0), dict(x=1, y=0), dict(x=1, y=1), dict(x=0, y=1)]
    reduced, info = rectify(gray, corners, return_sampling=True)
    assert reduced.shape == (700, 900)
    assert info['rectified_shape'] == [1400, 1800]
    rgb = np.stack([gray, gray+20, gray+40], axis=-1)
    color, color_info = rectify_rgb(rgb, corners, return_sampling=True)
    assert color_info == info
    for channel, value in enumerate([100, 120, 140]):
        np.testing.assert_array_equal(color[:, :, channel], np.full(reduced.shape, value, np.uint8))
    with pytest.raises(ValueError, match='invalid_image_corners'):
        rectify(gray, [corners[0], corners[2], corners[1], corners[3]])


@pytest.mark.parametrize('draw', [False, True])
def test_real_preview_and_wav_accept_large_images_and_record_reduction(draw):
    gray = np.full((1200, 1800), 255, np.uint8)
    gray[580:620] = 0
    raw = cv2.imencode('.png', gray)[1].tobytes()
    config = dict(reconstruction_profile='calibrated', time_end=.1, freq_start=0,
                  freq_end=4000, target_sr=8000, n_iter=2, win_length_ms=10)
    if draw:
        config.update(mode='image_draw', strokes=[dict(size=3, size_unit='px', opacity=1,
                      color=0, points=[dict(x=.5, y=.5)])])
    view = preview(raw, config)
    assert (view['height'], view['width']) == (600, 900)
    shown = cv2.imdecode(np.frombuffer(base64.b64decode(view['image_base64']), np.uint8), 0)
    assert shown.shape == (600, 900)
    bundle = unpack_bundle(prepare(raw, config), 64_000_000)
    for index in [0, 1]:
        image = cv2.imdecode(np.frombuffer(bundle.payloads[index], np.uint8), 0)
        assert image.shape == shown.shape
    audio, sr = sf.read(io.BytesIO(bundle.payloads[2]))
    assert sr == 8000 and len(audio) == 800 and np.isfinite(audio).all()
    meta = json.loads(bundle.payloads[3])
    assert meta['config'] == Spec2WavConfig(**config).model_dump()
    assert meta['image_shape'] == [600, 900]
    assert meta['image_sampling']['source_shape'] == [1200, 1800]
    assert meta['image_sampling']['halving_steps'] == 1


def test_direct_calibrated_and_legacy_inputs_reduce_without_changing_small_results():
    from phonetic_core.spec2wav import reconstruct
    small = np.full((600, 900), 255, np.uint8)
    small[290:310] = 0
    large = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
    for method in [reconstruct_calibrated, reconstruct]:
        kwargs = dict(time_end=.1, freq_end=4000, target_sr=8000, n_iter=1)
        expected = method(small, **kwargs)
        actual = method(large, **kwargs)
        np.testing.assert_array_equal(actual['audio'], expected['audio'])
        assert actual['metadata']['image_sampling']['working_shape'] == [600, 900]


def test_extreme_original_image_still_has_a_decode_boundary():
    with pytest.raises(ValueError, match='invalid_spectrogram_image'):
        rectify(np.zeros((5001, 5000), np.uint8))


def test_legacy_nonzero_band_keeps_both_image_and_expanded_grid_sampling_receipts():
    gray=np.full((1200,1800),220,np.uint8)
    raw=cv2.imencode('.png',gray)[1].tobytes()
    bundle=unpack_bundle(prepare(raw,dict(time_end=.1,freq_start=3000,freq_end=4000,n_iter=1)),64_000_000)
    metadata=json.loads(bundle.payloads[3])
    assert metadata['image_sampling']['working_shape']==[600,900]
    assert metadata['reconstruction_grid_sampling']['working_shape']==[300,450]


def test_complete_cascade_color_conversion_matches_paper_reader():
    from PIL import Image
    from ptb_worker.spec2wav_child import source
    rgb=np.random.default_rng(23).integers(0,256,(32,64,3),dtype=np.uint8)
    raw=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))[1].tobytes()
    gray,_,_=source(raw,Spec2WavConfig(algorithm='amplitude_pipeline'))
    np.testing.assert_array_equal(gray,np.asarray(Image.fromarray(rgb).convert('L')))
