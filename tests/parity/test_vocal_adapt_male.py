import json
from pathlib import Path

import pytest

from phonetic_core.vocal_tract.engine import Engine
from phonetic_core.vocal_tract.session import Runtime
from ptb_worker.vocal_web import BrowserAudio, MemoryProfile
from ptb_desktop.vocal_tract.profile import ProfileStore

RESOURCES = Path(__file__).resolve().parents[2]/'resources/vocal_tract/native'


@pytest.mark.parametrize('disk', [False, True])
@pytest.mark.parametrize('suffix', ['', '-2D'])
def test_adapt_same_dimension_independent_copy(tmp_path, disk, suffix):
    engine = Engine(resource_dir=RESOURCES)
    profile = ProfileStore(tmp_path) if disk else MemoryProfile()
    runtime = Runtime(engine, profile, BrowserAudio(engine))
    try:
        if suffix:
            runtime.invoke('speaker/select', {'speaker':'JD2'+suffix})
        source = runtime.invoke('library/edit', {'action':'create','name':'edited'})['active']
        row = {'name':'edited a','id':'own-a','params':engine.presets['a'][:],'f0':160,'duration':.45,'lip_width':1.2}
        index = engine.names.index('LP')
        row['params'][index] += .03
        runtime.invoke('presets/save', {'presets':[row]})
        runtime.invoke('favorites/save', {'ids':['own-a']})
        original = runtime.invoke('library/load')
        runtime.invoke('speaker/select', {'speaker':'W02'+suffix})
        listed = runtime.invoke('library/male-sets')
        assert listed['speaker']=='JD2'+suffix and source in [s['id'] for s in listed['sets']]
        runtime.invoke('library/edit', {'action':'adapt-male','id':source})
        saved, = runtime.invoke('presets/load')
        assert saved['name']=='edited a' and saved['id']!='own-a' and saved['lip_width']==1.2 and saved['f0']==160
        assert saved['params'][index]==pytest.approx(engine.presets['a'][index]+.03)
        assert runtime.invoke('favorites/load')==[saved['id']]
        runtime.invoke('speaker/select', {'speaker':'W02' if suffix else 'W02-2D'})
        assert source not in [s['id'] for s in runtime.invoke('library/male-sets')['sets']]
        with pytest.raises(ValueError):runtime.invoke('library/edit', {'action':'adapt-male','id':source})
        runtime.invoke('speaker/select', {'speaker':'JD2'+suffix})
        assert runtime.invoke('library/load')==original
    finally:
        runtime.close()


def test_default_copy_and_pinyin_are_editable_w02_sets(tmp_path):
    engine = Engine(resource_dir=RESOURCES)
    runtime = Runtime(engine, ProfileStore(tmp_path), BrowserAudio(engine))
    try:
        runtime.invoke('speaker/select', {'speaker':'W02'})
        runtime.invoke('library/edit', {'action':'adapt-male','id':'default'})
        default = runtime.invoke('presets/load')
        by_name = {p['name']:p for p in default}
        assert len(default)>100
        for symbol in ['ə','ɪ']:
            assert by_name[symbol]['params']==pytest.approx(engine.validated(engine.w02_transfer.native(symbol)))
        # Copying the default bank materializes its current editable /a/;
        # the original MRI anchor remains available for saved-pose adaptation.
        assert by_name['a']['params']==engine.starter_poses['a']['params']
        assert engine.presets['a']==engine.w02_transfer.native('a')
        runtime.invoke('library/edit', {'action':'adapt-male','id':'jlw-pinyin-refit'})
        saved = runtime.invoke('presets/load')
        original = json.loads((RESOURCES/'mandarin-pinyin.json').read_text('utf8'))['presets']
        assert len(saved)==len(original)==100
        assert [p['name'] for p in saved]==[p['name'] for p in original]
        assert saved[0]['source']==original[0]['source'] and saved[0]['stop_timing']==original[0]['stop_timing']
    finally:
        runtime.close()


def test_legacy_orphan_favorite_and_authored_starting_posture(tmp_path):
    engine = Engine(resource_dir=RESOURCES)
    runtime = Runtime(engine, ProfileStore(tmp_path), BrowserAudio(engine))
    try:
        source = engine.starter_poses['@jd2:ɪ']
        index = engine.names.index('LP')
        values = source['params'][:]
        values[index] += .025
        row = {**source,'id':'edited','preset':'@jd2:ɪ','params':values}
        (tmp_path/'presets.json').write_text(json.dumps({'version':2,'presets':[row]}),encoding='utf8')
        (tmp_path/'favorites.json').write_text(json.dumps({'version':1,'ids':['missing','edited']}),encoding='utf8')
        runtime.invoke('speaker/select', {'speaker':'W02'})
        runtime.invoke('library/edit', {'action':'adapt-male','id':'default'})
        adapted = next(p for p in runtime.invoke('presets/load') if p['name']=='ɪ')
        assert runtime.invoke('favorites/load')==[adapted['id']]
        assert adapted['params'][index]==pytest.approx(engine.w02_transfer.native('ɪ')[index]+.025)
    finally:
        runtime.close()
