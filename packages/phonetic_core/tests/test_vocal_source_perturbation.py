"""M10-VTL-SOURCE-20261120 part B: the F0 perturbation control drives VTL flutter.

Expected values come from the speaker XML (modal shape ``flutter``) and from
the upstream GeometricGlottis2025 rules: flutter is a glottis control written
per sample, the Schoentgen jitter strength is a separate native setting that
is now held at 0, and ``jitter`` from older callers is accepted but unused.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from phonetic_core.vocal_tract.animation import prepare_animation
from phonetic_core.vocal_tract.document import make_document, sequence_document
from phonetic_core.vocal_tract.engine import Engine
from phonetic_core.vocal_tract.perturbation import (
    LEGACY_PERTURBATION_METHODS, PERTURBATION_METHOD, perturbation_value, validate_perturbation)

ROOT = Path(__file__).resolve().parents[3]
RESOURCES = ROOT / 'resources/vocal_tract/native'


def xml_modal_flutter(speaker):
    model = ET.parse(RESOURCES / f'{speaker}.speaker').getroot().find(".//glottis_model[@selected='1']")
    index = next(row.get('index') for row in model.findall('control_params/param') if row.get('abbr') == 'flutter')
    modal = next(shape for shape in model.findall('shapes/shape') if shape.get('name') == 'modal')
    return float(next(row.get('value') for row in modal.findall('control_param') if row.get('index') == index))


@pytest.fixture(params=['JD2', 'W02'])
def engine(request):
    e = Engine(request.param, resource_dir=RESOURCES)
    yield e
    e.close()


def frame(e, duration=.3):
    return dict(params=list(e.presets['a']), lip_width=1., f0=120., duration=duration, name='a', frame_id='a')


def test_default_flutter_is_the_speaker_modal_shape(engine):
    expected = xml_modal_flutter(engine.speaker)
    assert engine.default_flutter == expected
    assert engine.metadata()['default_flutter'] == expected
    flutter = engine.gnames.index('flutter')
    engine.configure_perturbation(None)
    assert engine.glottis(150.)[flutter] == expected
    assert perturbation_value(engine, None, 'flutter') == expected
    assert perturbation_value(engine, {'shimmer': 3}, 'flutter') == expected


def test_flutter_setting_is_written_into_the_glottis_vector(engine):
    flutter = engine.gnames.index('flutter')
    for value in (0., 60., 100.):
        engine.configure_perturbation({'flutter': value, 'shimmer': 0., 'seed': 4})
        assert engine.glottis(150.)[flutter] == value
        assert perturbation_value(engine, engine.perturbation, 'flutter') == value
    engine.configure_perturbation(None)
    assert engine.glottis(150.)[flutter] == engine.default_flutter


def test_native_jitter_strength_is_always_zero(engine, monkeypatch):
    assert hasattr(engine.lib, 'vtlSetSourcePerturbation')
    calls = []
    native = engine.lib.vtlSetSourcePerturbation
    monkeypatch.setattr(engine.lib, 'vtlSetSourcePerturbation', lambda *a: calls.append(a) or native(*a))
    for value in (None, {'jitter': 80., 'shimmer': 30., 'seed': 9}, {'flutter': 50., 'jitter': 100.}):
        engine.configure_perturbation(value)
    engine.restart_perturbation()
    assert [call[1] for call in calls] == [0.] * 4
    assert [call[2] for call in calls] == [0., 30., 0., 0.]
    # jitter stays readable for older documents and callers.
    assert engine.perturbation == {'flutter': 50., 'jitter': 100., 'shimmer': 0., 'seed': 1}


def test_legacy_jitter_value_does_not_change_the_audio(engine):
    frames = [frame(engine)]
    engine.configure_perturbation({'flutter': 0., 'jitter': 0., 'shimmer': 0., 'seed': 23})
    dry = prepare_animation(engine, frames, pictures_enabled=False)['audio']
    engine.configure_perturbation({'flutter': 0., 'jitter': 80., 'shimmer': 0., 'seed': 23})
    np.testing.assert_array_equal(prepare_animation(engine, frames, pictures_enabled=False)['audio'], dry)
    engine.configure_perturbation({'flutter': 100., 'jitter': 0., 'shimmer': 0., 'seed': 23})
    assert np.max(np.abs(prepare_animation(engine, frames, pictures_enabled=False)['audio'] - dry)) > 1e-6


def test_old_documents_keep_their_jitter_and_take_the_new_method(engine):
    old = {'jitter': 10., 'shimmer': 5., 'seed': 3}
    doc = make_document(engine, [frame(engine)], [], [], old)
    assert doc['perturbation_method'] == PERTURBATION_METHOD == 'm10/source-2'
    for method in LEGACY_PERTURBATION_METHODS:
        read = sequence_document(engine, {**doc, 'perturbation_method': method})
        assert read['perturbation'] == old and read['perturbation_method'] == PERTURBATION_METHOD
    with pytest.raises(ValueError, match='抖动方法'):
        sequence_document(engine, {**doc, 'perturbation_method': 'm10/source-0'})


def test_validation_keeps_flutter_optional():
    assert validate_perturbation({}) == {'jitter': 0., 'shimmer': 0., 'seed': 1}
    assert validate_perturbation({'flutter': 25}) == {'flutter': 25., 'jitter': 0., 'shimmer': 0., 'seed': 1}
    for bad in ({'flutter': 100.5}, {'flutter': float('nan')}, {'flutter': '25'}):
        with pytest.raises(ValueError):
            validate_perturbation(bad)
