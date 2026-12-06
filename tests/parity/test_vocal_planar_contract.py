"""M10 planar model boundaries, real native session switching and rollback."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from phonetic_core.vocal_tract.document import make_document, sequence_document
from phonetic_core.vocal_tract.engine import Engine
from phonetic_core.vocal_tract.preset_pack import make_pack, validate_pack
from phonetic_core.vocal_tract.session import Runtime
from ptb_desktop.vocal_tract.profile import ProfileStore
from ptb_worker.browser_vocal import BrowserVocalRuntime
from ptb_worker.vocal_web import BrowserAudio, MemoryProfile

RESOURCES=Path(__file__).resolve().parents[2]/'resources/vocal_tract/native'


def pose(engine, f0=120.):
    return dict(id='own-a',name='a',params=list(engine.presets['a']),f0=f0,duration=.1,lip_width=1.)


@pytest.fixture
def runtime():
    engine=Engine(resource_dir=RESOURCES)
    value=Runtime(engine,MemoryProfile(),BrowserAudio(engine))
    yield value
    value.close()


def test_planar_incisors_match_native_cuts_across_jaw_edits(runtime):
    root=RESOURCES.parents[2]
    angles_and_advances=[[0.,0.],[-3.9498,0.],[-7.,-.5],[-1.5,-.2]]
    code="""import {upperIncisor,lowerIncisor} from './frontend/public/vocal-tract/jd2-jaw.mjs';
    console.log(JSON.stringify(JSON.parse(process.argv[1]).map(([ja,jx])=>[upperIncisor,lowerIncisor(ja,jx)])));"""
    cuts=json.loads(subprocess.check_output(['node','--input-type=module','-e',code,json.dumps(angles_and_advances)],cwd=root))
    for (angle,advance),(upper,lower) in zip(angles_and_advances,cuts):
        p=runtime.engine.preset('a')
        p[2:4]=[advance,angle]
        contours=runtime.engine.snapshot(p)['contours']
        # Native contour serialisation rounds to five places and repeats its start.
        np.testing.assert_allclose(upper,contours['upper_teeth'][:-1],atol=.000006,rtol=0)
        np.testing.assert_allclose(lower,contours['lower_teeth'][:-1],atol=.000006,rtol=0)


@pytest.mark.parametrize('disk',[False,True])
def test_four_models_keep_libraries_and_sequences_independent(runtime,tmp_path,disk):
    r=runtime
    if disk:r.profile=ProfileStore(tmp_path)
    original_hash=hashlib.sha256(r.engine.speaker_path.read_bytes()).hexdigest()
    expected={}
    for speaker,f0 in [('JD2',123.),('JD2-2D',189.),('W02',211.),('W02-2D',234.)]:
        r.select_speaker(speaker)
        assert r.invoke('presets/load')==[]
        assert r.invoke('keyframes/load')['frames']==[]
        if speaker.startswith('W02'):
            assert r.engine.speaker_path.name=='W02.speaker' and r.engine.default_f0==200.
        frame=pose(r.engine,f0)
        r.invoke('presets/save',{'presets':[frame]});r.invoke('keyframes',{'frames':[frame]})
        expected[speaker]=(r.invoke('library/load'),r.invoke('keyframes/load'))
        if speaker=='JD2-2D':
            assert r.engine.geometry_method=='m10/r21'
            assert hashlib.sha256(r.engine.speaker_path.read_bytes()).hexdigest()==original_hash
    for speaker in ['JD2-2D','JD2','W02','W02-2D']:
        r.select_speaker(speaker)
        assert (r.invoke('library/load'),r.invoke('keyframes/load'))==expected[speaker]
    if disk:
        assert (tmp_path/'speakers/JD2-2D/preset-libraries.json').is_file()
        assert (tmp_path/'speakers/W02/preset-libraries.json').is_file()
        assert (tmp_path/'speakers/W02-2D/preset-libraries.json').is_file()


def test_planar_file_version_and_cross_model_rejection_precede_validation(runtime,monkeypatch):
    r=runtime
    old=make_document(r.engine,[pose(r.engine)],[])
    pack3=make_pack(r.engine,{'presets':[pose(r.engine)]})
    r.select_speaker('JD2-2D')
    doc=make_document(r.engine,[pose(r.engine)],[])
    pack=make_pack(r.engine,{'presets':[pose(r.engine)]})
    assert doc['version']==8 and pack['version']==3
    assert doc['speaker']==pack['speaker']=='JD2-2D'
    assert doc['geometry_method']==pack['geometry_method']=='m10/r21'
    assert pack['speaker_sha256']==pack3['speaker_sha256']
    assert sequence_document(r.engine,json.loads(json.dumps(doc)))==doc
    assert validate_pack(r.engine,json.loads(json.dumps(pack)))==pack
    legacy={**doc,'version':9,'geometry_method':'m10/planar1','model':'VTL-2.4-JD2-2D-M10-PLANAR1'}
    assert sequence_document(r.engine,legacy)['frames']==doc['frames']
    assert 'R21' in sequence_document(r.engine,legacy)['geometry_notice']
    old_pack=validate_pack(r.engine,{**pack,'version':9,'geometry_method':'m10/planar1'})
    assert old_pack['presets']==pack['presets'] and old_pack['target_geometry_method']=='m10/r21'
    def unexpected_recompute(*args,**kwargs):raise AssertionError('cross-model parameters were evaluated')
    with monkeypatch.context() as guard:
        guard.setattr(r.engine,'validated',unexpected_recompute)
        for incoming in [old,{**doc,'version':9},{**doc,'geometry_method':'m10/planar1'}]:
            with pytest.raises(ValueError):sequence_document(r.engine,incoming)
        for incoming in [pack3,{**pack,'version':9},{**pack,'geometry_method':'m10/planar1'}]:
            with pytest.raises(ValueError):validate_pack(r.engine,incoming)
    r.select_speaker('JD2')
    for incoming,validate in [(doc,sequence_document),(pack,validate_pack)]:
        with pytest.raises(ValueError):validate(r.engine,incoming)


def test_female_planar_native_geometry_audio_and_file_identity(runtime):
    runtime.select_speaker('W02')
    engine=runtime.engine
    spatial=make_document(engine,[pose(engine)],[])
    spatial_pack=make_pack(engine,{'presets':[pose(engine)]})
    areas=engine.prepare_tube(engine.preset('a'))['areas'].copy()
    runtime.select_speaker('W02-2D')
    engine=runtime.engine
    tube=engine.prepare_tube(engine.preset('a'))
    np.testing.assert_array_equal(tube['areas'],areas)
    g=engine.glottis(engine.default_f0)
    engine.reset_tube(tube,g)
    wave=engine.block_tube(tube,g,round(engine.sr*.12))
    assert np.isfinite(wave).all() and np.max(np.abs(wave))>0
    doc=make_document(engine,[pose(engine)],[])
    pack=make_pack(engine,{'presets':[pose(engine)]})
    assert doc['speaker']==pack['speaker']=='W02-2D'
    assert sequence_document(engine,doc)==doc and validate_pack(engine,pack)==pack
    with pytest.raises(ValueError):sequence_document(engine,spatial)
    with pytest.raises(ValueError):validate_pack(engine,spatial_pack)
    runtime.select_speaker('W02')
    with pytest.raises(ValueError):sequence_document(runtime.engine,doc)
    with pytest.raises(ValueError):validate_pack(runtime.engine,pack)


def test_switch_invalidates_geometry_audio_and_monitor_caches(runtime):
    r=runtime
    r.animation={'old':True};r.animation_keys={'old'};r.monitor_cache=('old',{})
    r.manual_root=True;r.perturbation={'jitter':10,'shimmer':10,'seed':3}
    r.live.output_history.append(np.ones(300,dtype=np.float32));generation=r.live.output_history.generation
    result=r.select_speaker('JD2-2D')
    assert result['geometry_method']=='m10/r21'
    assert r.animation is None and not r.animation_keys and r.monitor_cache is None
    assert r.manual_root is False and r.perturbation is None and r.live.tube is None
    assert r.live.output_history.count==0 and r.live.output_history.generation>generation
    assert [x['id'] for x in r.invoke('meta')['speaker_options']]==['JD2','JD2-2D','W02','W02-2D']


def test_failed_target_profile_restores_the_original_engine_and_pose(runtime,monkeypatch):
    r=runtime
    r.invoke('pose',dict(params=r.engine.presets['i'],manual_root=True,revision=1))
    r.invoke('source/perturbation',{'perturbation':{'jitter':10,'shimmer':5,'seed':9}})
    before=copy.deepcopy(r.live.params);count=r.engine.section_count
    original=r.profile.load_library
    def reject_target(engine):
        if engine.speaker=='JD2-2D':raise ValueError('damaged target library')
        return original(engine)
    monkeypatch.setattr(r.profile,'load_library',reject_target)
    with pytest.raises(ValueError,match='damaged target'):
        r.select_speaker('JD2-2D')
    assert r.engine.speaker==r.profile.speaker=='JD2'
    assert r.engine.geometry_method=='m10/r21' and r.engine.section_count==count
    assert r.engine.manual_root is True and r.perturbation['seed']==9
    np.testing.assert_array_equal(r.live.params,before)
    assert np.isfinite(r.live.tube['areas']).all()


@pytest.mark.parametrize('speaker',['JD2-2D','W02-2D'])
def test_browser_checkpoint_identifies_planar_geometry_and_restores_model_records(speaker):
    host=BrowserVocalRuntime(RESOURCES)
    try:
        host.invoke('presets/save',{'presets':[pose(host.runtime.engine,123.)]})
        host.invoke('speaker/select',{'speaker':speaker})
        host.invoke('presets/save',{'presets':[pose(host.runtime.engine,189.)]})
        checkpoint=json.loads(json.dumps(host.checkpoint()))
        assert checkpoint['geometry_method']=='m10/r21'
    finally:host.runtime.close()
    restored=BrowserVocalRuntime(RESOURCES,checkpoint)
    try:
        assert restored.runtime.engine.speaker==speaker
        assert restored.invoke('presets/load',{})[0]['f0']==189.
        restored.invoke('speaker/select',{'speaker':'JD2'})
        assert restored.invoke('presets/load',{})[0]['f0']==123.
        if speaker=='JD2-2D':restored.restore({**checkpoint,'geometry_method':'m10/planar1'})
        else:
            with pytest.raises(ValueError):restored.restore({**checkpoint,'geometry_method':'m10/planar1'})
        assert restored.runtime.engine.geometry_method=='m10/r21'
        with pytest.raises(ValueError):restored.restore({**checkpoint,'geometry_method':'unknown'})
    finally:restored.runtime.close()


@pytest.mark.parametrize('speaker',['JD2','JD2-2D'])
def test_all_218_actual_frontend_builtins_export_and_roundtrip_without_pose_changes(speaker):
    """Exercise the real JS catalogue, including authored defaults and vowels."""
    engine=Engine(speaker,resource_dir=RESOURCES)
    try:
        root=RESOURCES.parents[2]
        script="""
import {readFileSync} from 'node:fs';
import {applyBuiltinDefaults,builtinCatalog} from './frontend/public/vocal-tract/presets.js';
const meta=JSON.parse(readFileSync(0,'utf8'));
const defaults=JSON.parse(readFileSync('./frontend/public/vocal-tract/default-presets.json','utf8'));
applyBuiltinDefaults(meta,defaults);
process.stdout.write(JSON.stringify(builtinCatalog(meta)));
"""
        completed=subprocess.run(['node','--input-type=module','-e',script],
            input=json.dumps({**engine.metadata(),'default_f0':engine.default_f0}),text=True,encoding='utf-8',
            cwd=root,capture_output=True,check=True,timeout=30)
        catalog=json.loads(completed.stdout)
        assert len(catalog)==len({p['name'] for p in catalog})==218
        originals={p['name']:p for p in catalog}
        assert {'t','l','n','a','i','u','e','o','ɛ','y','ø','ʡ','ǂ'}<=originals.keys()
        defaults=json.loads((root/'frontend/public/vocal-tract/default-presets.json').read_text('utf8'))
        corrections=defaults.get('male_ipa',{})
        for symbol in defaults['presets'].keys() | corrections.keys():
            expected={**defaults['presets'].get(symbol,{}),**corrections.get(symbol,{})}
            for key,value in expected.items():
                if key=='source' and set(value)=={'mode'}:
                    # A source that only names a glottal shape is completed from the speaker file.
                    assert originals[symbol][key]==engine.source_presets[value['mode']]
                elif key!='f0':assert originals[symbol][key]==value
        for name,symbol in [('a','a'),('i','i'),('u','u'),('E','ɛ'),('2','ø')]:
            assert originals[symbol]['preset']==name
            assert engine.presets[name]==engine.preset(name).tolist()
            assert originals[symbol]['params']!=engine.presets[name]
        pack=make_pack(engine,{'title':'218 起始构形','presets':catalog})
        bundled=json.loads((root/'frontend/public/vocal-tract/factory'/speaker/'ipa.json').read_bytes())
        assert pack['presets']==bundled['presets']
        assert len(pack['presets'])==218
        assert validate_pack(engine,json.loads(json.dumps(pack)))==pack
        for actual in pack['presets']:
            assert actual['params']==originals[actual['name']]['params']
        document=make_document(engine,catalog,[])
        assert len(document['frames'])==218
        assert sequence_document(engine,json.loads(json.dumps(document)))==document
        assert document['version']==12
        assert pack['version']==3
    finally:engine.close()
