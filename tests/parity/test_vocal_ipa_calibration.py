"""M10 JD2 IPA starting postures in the two R21 views."""
import json
from pathlib import Path

import numpy as np
import pytest

from phonetic_core.vocal_tract.engine import Engine, dp
from phonetic_core.vocal_tract.session import Runtime
from ptb_worker.vocal_web import BrowserAudio, MemoryProfile


ROOT = Path(__file__).resolve().parents[2]


def has_bilateral_passage(engine, pose):
    centers, areas, gaps = engine.constriction_sections(pose, pose['params'])
    # Examine oral sections only. The center must be closed while both halves
    # of the same cross-section still contain measurable air.
    sections = np.flatnonzero((centers[:, 2] > 11) & (centers[:, 2] < 16)
                              & (gaps < 1e-5) & (areas > .02))
    for index in sections:
        upper, lower = np.empty(96), np.empty(96)
        assert engine.geom.p3_profile(int(index), dp(upper), dp(lower)) == len(upper)
        valid = (np.abs(upper) < 100) & (np.abs(lower) < 100)
        opening = np.where(valid, upper - lower, 0)
        if opening[:47].max() > .01 and opening[49:].max() > .01:
            return True
    return False


@pytest.mark.parametrize('speaker', ['JD2', 'JD2-2D'])
@pytest.mark.parametrize('count', [65, 129, 257])
def test_vowel_space_and_lateral_passages(speaker, count):
    engine = Engine(speaker, resource_dir=ROOT / 'resources/vocal_tract/native')
    runtime = Runtime(engine, MemoryProfile(), BrowserAudio(engine))
    try:
        factory = ROOT / 'frontend/public/vocal-tract/factory' / speaker / 'ipa.json'
        catalog = {p['name']: p for p in json.loads(factory.read_bytes())['presets']}
        engine.set_section_count(count)
        vowels = 'iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒ'
        peaks = {}
        for start in range(0, len(vowels), 8):
            batch = vowels[start:start + 8]
            result = runtime.invoke('formants/reference', {
                'speaker': speaker, 'section_count': count, 'keep_vowel': False,
                'poses': [catalog[s] for s in batch]})
            assert result['nasalPorts'] == [0] * len(batch)
            peaks.update(zip(batch, result['resonances'], strict=True))
        for series in ('ieɛa', 'yøœɶ', 'ɨɘəɜɐ', 'ʉɵɞ', 'ɯɤʌɑ', 'uoɔɒ'):
            assert all(peaks[a][0] < peaks[b][0] for a, b in zip(series, series[1:])), series
        for series in ('iɨɯ', 'yʉu', 'eɘɤ', 'øɵo', 'ɛɜʌ', 'œɞɔ', 'aɑɒ'):
            assert all(peaks[a][1] > peaks[b][1] for a, b in zip(series, series[1:])), series
        for symbol in ('l̪', 'l', 'l̠', 'ɭ', 'ʎ'):
            pose = catalog[symbol]
            engine.set_manual_root(pose['manual_root'])
            assert has_bilateral_passage(engine, pose), symbol
            tube = engine.prepare_tube(pose['params'], pose['lip_width'], pose['larynx_height'],
                                       pose['tongue_shape'], pose['lip_shape'])
            # An open lateral section alone does not exclude a complete seal
            # elsewhere in the acoustic tube, especially at 129 sections.
            assert min(tube['areas']) > .1, symbol
            glottis = engine.glottis(pose['f0'], source=pose['source'])
            engine.reset_tube(tube, glottis)
            audio = engine.block_tube(tube, glottis, round(.6 * engine.sr))
            tail = audio[-round(.25 * engine.sr):]
            assert np.isfinite(audio).all() and np.sqrt(np.mean(tail ** 2)) > 1e-4, symbol
    finally:
        runtime.close()
