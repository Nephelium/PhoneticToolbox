"""M10-VTL-SOURCE-20261120: source presets are the glottal shapes of the speaker file.

Expected values are parsed here from the speaker XML, independently of the
reader under test, and converted with the units the XML states (cm, cm^2).
"""
from pathlib import Path
import inspect
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from phonetic_core.vocal_tract import source_models
from phonetic_core.vocal_tract.engine import Engine
from phonetic_core.vocal_tract.preset_adaptation import transfer_source
from phonetic_core.vocal_tract.source import interpolate_source, validate_source
from phonetic_core.vocal_tract.trajectory import sample_frame, validate_frames

ROOT = Path(__file__).resolve().parents[3]
RESOURCES = ROOT / 'resources/vocal_tract/native'
# Shape names as listed in each speaker file.
SHAPES = {
    'JD2': ['stop', 'modal', 'h', 'voiced-fricative', 'voiced-plosive', 'voiceless-fricative',
            'voiceless-plosive', 'pressed', 'breathy'],
    'W02': ['stop', 'modal', 'h', 'voiced-fricative', 'voiced-plosive', 'voiceless-fricative',
            'voiceless-plosive'],
    'M01': ['stop', 'modal', 'h', 'voiced-fricative', 'voiced-plosive', 'voiceless-fricative',
            'voiceless-plosive', 'pressed'],
}
# Complete documents written by earlier versions for the three removed presets.
OLD_VOICED = {'mode': 'voiced', 'pressure_pa': 800., 'opening_mm': .2, 'posterior_gap_mm2': 3.,
              'vibration': 1., 'audition_gain_db': 0.}
OLD_WHISPER = {'mode': 'whisper', 'pressure_pa': 800., 'opening_mm': .05, 'posterior_gap_mm2': 4.,
               'vibration': 0., 'audition_gain_db': 24.}


def xml_shapes(speaker):
    """Return ``{shape: {abbr: value}}`` and the units, straight from the XML."""
    model = ET.parse(RESOURCES / f'{speaker}.speaker').getroot().find(".//glottis_model[@selected='1']")
    controls = {row.get('index'): row for row in model.findall('control_params/param')}
    units = {row.get('abbr'): row.get('unit') for row in controls.values()}
    shapes = {shape.get('name'): {controls[row.get('index')].get('abbr'): float(row.get('value'))
                                  for row in shape.findall('control_param')}
              for shape in model.findall('shapes/shape')}
    return shapes, units


# The native library holds one speaker at a time, so engines are opened one after another.
@pytest.fixture(params=['JD2', 'W02', 'M01'])
def engine(request):
    e = Engine(request.param, resource_dir=RESOURCES)
    yield e
    e.close()


def presets_of(speaker):
    e = Engine(speaker, resource_dir=RESOURCES)
    try:
        return {name: dict(values) for name, values in e.source_presets.items()}
    finally:
        e.close()


def test_presets_are_the_speaker_shapes_in_user_units(engine):
    shapes, units = xml_shapes(engine.speaker)
    assert list(shapes) == SHAPES[engine.speaker] == list(engine.source_presets)
    assert units['x_bottom'] == units['x_top'] == 'cm' and units['chink_area'] == 'cm^2'
    assert units['pressure'] == 'dPa' and units['lag'] == 'rad'
    for name, native in shapes.items():
        preset = engine.source_presets[name]
        assert preset['mode'] == name
        assert preset['opening_mm'] == pytest.approx(10 * native['x_bottom'], abs=1e-12)
        assert preset['opening_top_mm'] == pytest.approx(10 * native['x_top'], abs=1e-12)
        assert preset['posterior_gap_mm2'] == pytest.approx(100 * native['chink_area'], abs=1e-12)
        assert preset['vibration'] == native['rel_amp']
        assert preset['phase_lag_rad'] == native['lag']
        assert preset['pulse_shape'] == native['pulse_shape']
        # Lung pressure is a separate tier in VocalTractLab; every preset is driven at 800 Pa.
        assert preset['pressure_pa'] == 800. and preset['audition_gain_db'] == 0.
        assert 'flutter' not in preset and 'f0' not in preset


def test_native_glottis_vector_matches_the_speaker_shape(engine):
    shapes, _ = xml_shapes(engine.speaker)
    index = engine.gnames.index
    engine.configure_perturbation(None)
    for name, native in shapes.items():
        vector = np.asarray(engine.glottis(150., source={'mode': name}), dtype=float)
        # Pitch only applies while the folds vibrate.
        if native['rel_amp'] > 0:
            assert vector[index('f0')] == 150.
        assert vector[index('pressure')] == 8000.
        for control in ('x_bottom', 'x_top', 'chink_area', 'lag', 'rel_amp', 'pulse_shape'):
            assert vector[index(control)] == pytest.approx(native[control], abs=1e-12), (name, control)


def test_default_voice_is_the_speaker_modal_shape(engine):
    shapes, _ = xml_shapes(engine.speaker)
    modal = shapes['modal']
    index = engine.gnames.index
    engine.configure_perturbation(None)
    for vector in (engine.glottis(150.), engine.glottis(150., source={}), engine.glottis(150., source={'mode': 'voiced'})):
        vector = np.asarray(vector, dtype=float)
        for control in ('x_bottom', 'x_top', 'chink_area', 'lag', 'rel_amp', 'pulse_shape'):
            assert vector[index(control)] == pytest.approx(modal[control], abs=1e-12)
    frame = validate_frames(engine, [{'params': engine.presets['a'], 'source': {}}])[0]
    assert frame['source'] == engine.source_presets['modal']
    assert engine.metadata()['default_source_mode'] == 'modal'


def test_modal_differs_between_speakers_and_is_not_the_removed_preset():
    jd2, _ = xml_shapes('JD2')
    w02, _ = xml_shapes('W02')
    assert jd2['modal']['x_bottom'] != w02['modal']['x_bottom']
    for speaker, shapes in (('JD2', jd2), ('W02', w02)):
        modal = presets_of(speaker)['modal']
        assert modal['opening_mm'] == pytest.approx(10 * shapes['modal']['x_bottom'], abs=1e-12)
        assert (modal['opening_mm'], modal['posterior_gap_mm2'], modal['pulse_shape']) != (.2, 3., 0.)


def test_no_preset_numbers_or_voiced_preset_remain_in_the_source_module():
    text = inspect.getsource(source_models)
    assert not hasattr(source_models, 'SOURCE_PRESETS')
    assert "'opening_mm':.2" not in text.replace(' ', '') and "'posterior_gap_mm2':3" not in text.replace(' ', '')
    assert source_models.LEGACY_MODES == {'voiced': 'modal', 'voiceless': 'voiceless-fricative', 'whisper': 'h'}
    assert not set(source_models.LEGACY_MODES) & set(SHAPES['JD2'])


@pytest.mark.parametrize(('old', 'shape'), [('voiced', 'modal'), ('voiceless', 'voiceless-fricative'), ('whisper', 'h')])
def test_bare_old_mode_names_load_as_the_mapped_shape(engine, old, shape):
    resolved = validate_source({'mode': old}, engine.source_presets)
    assert resolved == engine.source_presets[shape]
    assert resolved['mode'] == shape
    assert engine.metadata()['legacy_source_modes'][old] == shape
    # A partly specified old document keeps what it states and takes the rest from the shape.
    partial = validate_source({'mode': old, 'pressure_pa': 930.}, engine.source_presets)
    assert partial == {**engine.source_presets[shape], 'pressure_pa': 930.}
    # The whole path through frame validation and rendering inputs accepts it too.
    frame = validate_frames(engine, [{'params': engine.presets['a'], 'source': {'mode': old}}])[0]
    assert frame['source'] == engine.source_presets[shape]
    assert np.isfinite(np.asarray(engine.glottis(150., source={'mode': old}), dtype=float)).all()


def test_stored_old_default_voiced_values_follow_the_speaker_modal_shape(engine):
    """Decision 2026-11-20 (Q-3): the old default voiced values migrate silently to modal."""
    shapes, _ = xml_shapes(engine.speaker)
    modal = shapes['modal']
    index = engine.gnames.index
    engine.configure_perturbation(None)
    # Pressure and audition gain belong to the sound and are kept; integers as JSON may store them.
    for stored in ({**OLD_VOICED, 'pressure_pa': 930., 'audition_gain_db': 6.},
                   {**OLD_VOICED, 'pressure_pa': 800, 'vibration': 1, 'audition_gain_db': 0}):
        original = dict(stored)
        resolved = validate_source(stored, engine.source_presets)
        assert stored == original
        assert resolved['mode'] == 'modal'
        assert resolved['pressure_pa'] == original['pressure_pa']
        assert resolved['audition_gain_db'] == original['audition_gain_db']
        assert resolved['opening_mm'] == pytest.approx(10 * modal['x_bottom'], abs=1e-12)
        assert resolved['posterior_gap_mm2'] == pytest.approx(100 * modal['chink_area'], abs=1e-12)
        frame = validate_frames(engine, [{'params': engine.presets['a'], 'source': stored}])[0]
        assert frame['source'] == resolved
        vector = np.asarray(engine.glottis(150., source=stored), dtype=float)
        assert vector[index('pressure')] == pytest.approx(10 * original['pressure_pa'], abs=1e-9)
        for control in ('x_bottom', 'x_top', 'chink_area', 'lag', 'rel_amp', 'pulse_shape'):
            assert vector[index(control)] == pytest.approx(modal[control], abs=1e-12), control
    # Without the speaker shapes nothing can be migrated, so the numbers stay as written.
    assert validate_source(OLD_VOICED) == OLD_VOICED
    assert engine.metadata()['legacy_voiced_values'] == {'opening_mm': .2, 'posterior_gap_mm2': 3., 'vibration': 1.}
    # A separately stored upper edge means the values were edited.
    edged = {**OLD_VOICED, 'opening_top_mm': .4}
    assert validate_source(edged, engine.source_presets) == edged


# Edited voiced values, other old labels and an extra control are not the old default.
EDITED_VOICED = {**OLD_VOICED, 'opening_mm': .25}


@pytest.mark.parametrize('stored', [EDITED_VOICED, {**OLD_VOICED, 'posterior_gap_mm2': 3.000001},
                                    OLD_WHISPER,
                                    {**OLD_VOICED, 'mode': 'voiceless', 'opening_mm': 1.2, 'vibration': 0.}])
def test_complete_old_documents_keep_their_numbers_and_label(engine, stored):
    original = dict(stored)
    assert validate_source(stored) == original
    assert validate_source(stored, engine.source_presets) == original
    assert stored == original
    frame = validate_frames(engine, [{'params': engine.presets['a'], 'source': stored}])[0]
    assert frame['source'] == original
    vector = np.asarray(engine.glottis(150., source=stored), dtype=float)
    index = engine.gnames.index
    # Without an upper edge both edges follow the stored opening.
    assert vector[index('x_bottom')] == pytest.approx(original['opening_mm'] / 10, abs=1e-12)
    assert vector[index('x_top')] == pytest.approx(original['opening_mm'] / 10, abs=1e-12)
    assert vector[index('chink_area')] == pytest.approx(original['posterior_gap_mm2'] / 100, abs=1e-12)
    assert vector[index('rel_amp')] == original['vibration']


def test_authored_opening_moves_both_edges_unless_an_upper_edge_is_given(engine):
    presets = engine.source_presets
    one = validate_source({'mode': 'modal', 'opening_mm': .7}, presets)
    assert one['opening_mm'] == .7 and 'opening_top_mm' not in one
    two = validate_source({'mode': 'modal', 'opening_mm': .7, 'opening_top_mm': .9}, presets)
    assert (two['opening_mm'], two['opening_top_mm']) == (.7, .9)
    custom = validate_source({'mode': 'custom', 'vibration': .5}, presets)
    assert custom == {**presets['modal'], 'mode': 'custom', 'vibration': .5}


def test_invalid_sources_are_refused_with_a_reason(engine):
    presets = engine.source_presets
    with pytest.raises(ValueError, match='未知声源模式'):
        validate_source({'mode': 'falsetto'}, presets)
    with pytest.raises(ValueError, match='未知声源模式'):
        validate_source({'mode': 3}, presets)
    with pytest.raises(ValueError, match='需要当前说话人的声门形状'):
        validate_source({'mode': 'modal'})
    with pytest.raises(ValueError, match='需要当前说话人的声门形状'):
        validate_source(None)
    with pytest.raises(ValueError, match='无效的声源控制'):
        validate_source([], presets)
    with pytest.raises(ValueError, match='无效的声源参数：pressure_pa'):
        validate_source({'mode': 'modal', 'pressure_pa': 1601.}, presets)
    with pytest.raises(ValueError, match='无效的声源参数：vibration'):
        validate_source({'mode': 'modal', 'vibration': float('nan')}, presets)
    # A complete old document may not claim periodic vibration under a voiceless label.
    with pytest.raises(ValueError, match='不能包含周期振动'):
        validate_source({**OLD_WHISPER, 'vibration': .3}, presets)


def test_shapes_missing_from_a_speaker_are_refused_not_substituted():
    w02 = presets_of('W02')
    assert 'breathy' not in w02 and 'pressed' not in w02
    with pytest.raises(ValueError, match='未知声源模式'):
        validate_source({'mode': 'breathy'}, w02)


def test_interpolation_between_shapes_stays_between_them(engine):
    presets = engine.source_presets
    a, b = presets['modal'], presets['voiceless-plosive']
    assert interpolate_source({'mode': 'modal'}, {'mode': 'voiceless-plosive'}, 0, presets) == a
    assert interpolate_source({'mode': 'modal'}, {'mode': 'voiceless-plosive'}, 1, presets) == b
    middle = interpolate_source({'mode': 'modal'}, {'mode': 'voiceless-plosive'}, .25, presets)
    assert middle['mode'] == 'transition'
    for key in ('opening_mm', 'opening_top_mm', 'posterior_gap_mm2', 'vibration', 'phase_lag_rad', 'pulse_shape'):
        assert middle[key] == pytest.approx(a[key] + (b[key] - a[key]) * .25, abs=1e-12)
    # The interpolated document is complete, so it validates again without presets.
    assert validate_source(middle) == middle
    frames = validate_frames(engine, [
        {'params': engine.presets['a'], 'duration': .1, 'source': {'mode': 'modal'}},
        {'params': engine.presets['a'], 'duration': .1, 'source': {'mode': 'voiceless-plosive'}}])
    # Frame sampling eases the motion; the source stays between the two shapes.
    sampled = sample_frame(frames, .025, presets)['source']
    assert sampled['mode'] == 'transition'
    for key in ('opening_mm', 'opening_top_mm', 'posterior_gap_mm2', 'vibration'):
        # Two shapes may share a value (M01 has the same chink area in both).
        assert min(a[key], b[key]) <= sampled[key] <= max(a[key], b[key])
    assert a['opening_mm'] < sampled['opening_mm'] < b['opening_mm']


def test_transfer_source_adopts_the_female_shape_of_the_same_name():
    male, female = presets_of('JD2'), presets_of('W02')
    assert transfer_source(None, male, female) is None
    moved = transfer_source({'mode': 'modal', 'pressure_pa': 640., 'audition_gain_db': 6.}, male, female)
    assert moved == {'mode': 'modal', 'pressure_pa': 640., 'audition_gain_db': 6.}
    assert validate_source(moved, female) == {**female['modal'], 'pressure_pa': 640., 'audition_gain_db': 6.}
    # The old name resolves first, so an unedited old voiced row follows the same rule.
    assert transfer_source({'mode': 'voiced'}, male, female) == {'mode': 'modal', 'pressure_pa': 800., 'audition_gain_db': 0.}
    # Authored numbers and shapes that W02 does not have are carried over unchanged.
    authored = validate_source({'mode': 'modal', 'opening_mm': .7}, male)
    assert transfer_source({'mode': 'modal', 'opening_mm': .7}, male, female) == authored
    assert transfer_source({'mode': 'breathy'}, male, female) == male['breathy']
    # Stored old default voiced values are modal since the 2026-11-20 decision; edited ones stay.
    assert transfer_source(OLD_VOICED, male, female) == {'mode': 'modal', 'pressure_pa': 800., 'audition_gain_db': 0.}
    assert transfer_source(EDITED_VOICED, male, female) == EDITED_VOICED
