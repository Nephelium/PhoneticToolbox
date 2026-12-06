"""Native tongue-context regressions for target geometry and authored sequence storage."""
import copy
from pathlib import Path

import numpy as np
import pytest

from phonetic_core.vocal_tract.animation import prepare_animation
from phonetic_core.vocal_tract.coarticulation import apply_context, constriction_guard, symbol_class
from phonetic_core.vocal_tract.document import make_document, sequence_document
from phonetic_core.vocal_tract.engine import Engine
from phonetic_core.vocal_tract.sequence_controls import apply_global_controls
from phonetic_core.vocal_tract.suprasegmentals import apply_features
from phonetic_core.vocal_tract.trajectory import validate_frames


@pytest.fixture(params=['JD2','JD2-2D','W02','W02-2D'])
def engine(request):
    value=Engine(request.param,resource_dir=Path(__file__).resolve().parents[3]/'resources/vocal_tract/native')
    value.configure_perturbation({'jitter':0.,'shimmer':0.,'seed':23})
    try:yield value
    finally:value.close()


def gesture(engine,symbol):
    catalog={pose['name']:pose for pose in engine.starter_poses.values()}
    entry=catalog.get(symbol,{})
    params=entry.get('params',engine.presets.get(symbol))
    return validate_frames(engine,[{**entry,'name':symbol,'params':list(params),'duration':.12,
                                    'lip_width':entry.get('lip_width',1),'f0':engine.default_f0}],
                           for_storage=True)[0]


@pytest.mark.parametrize('symbol', ['j','w','ɥ','ɹ','l','l̪','ɰ','ʎ','ʟ','j̊','ʋ','β̞','ð̞','ɣ̞','ʁ̞','ʕ̞','ɻ̊','@jd2:l̪'])
def test_approximants_are_context_sources(symbol):
    assert symbol_class({'name':symbol})=='approximant'


def test_plain_fricative_and_free_labels_are_not_approximants():
    assert symbol_class({'name':'β'})=='labial'
    assert symbol_class({'name':'freely renamed','preset':'@jd2:ɹ̪'})=='approximant'
    assert symbol_class({'name':'stop'}) is None


def test_reference_choice_closure_and_round_trip(engine):
    a,p,j,l,i=[gesture(engine,s) for s in ('a','p','j','l','i')]
    p['context_weights']=[0,100]
    frames=[a,p,j,l,i]
    original=copy.deepcopy(frames)
    engine.set_manual_root(True)
    changed=apply_context(engine,frames,100)
    assert engine.manual_root and frames==original
    assert [changed[k] for k in (0,2,3,4)]==[original[k] for k in (0,2,3,4)]
    # Nearest following approximant wins over both a later lateral and a vowel.
    assert changed[1]==apply_context(engine,[p,j],100)[0]
    assert changed[1]!=p
    assert apply_context(engine,[a,p,l,i],100)[1]==apply_context(engine,[p,l],100)[0]
    assert apply_context(engine,[p,l],100)[0]!=changed[1]
    assert apply_context(engine,[p,{**a,'silent':True},j],100)[0]==p
    assert apply_context(engine,frames,0)==frames
    assert apply_context(engine,[a,{**p,'context_weights':[0,0]},i],100)[1]['params']==p['params']
    assert apply_context(engine,[a,{**p,'context_weights':[100,0]},j],100)[1]==apply_context(engine,[a,{**p,'context_weights':[100,0]}],100)[1]
    # Check actual cross sections and the independent acoustic tube at the stop.
    engine.set_manual_root(p.get('manual_root',False))
    data=[]
    for frame in (p,changed[1]):
        centers,areas,_=engine.constriction_sections(frame,frame['params'])
        tube=engine.prepare_tube(frame['params'],frame['lip_width'],frame.get('larynx_height',0),frame.get('tongue_shape'),frame.get('lip_shape'))
        data.append((centers,areas,tube['areas']))
    (center,area,tube),(other,new,next_tube)=data
    site=np.argmin(area[len(area)//4:])+len(area)//4
    assert site==np.argmin(new[len(area)//4:])+len(area)//4
    assert np.linalg.norm(center[site,:2]-other[site,:2])<=.05
    np.testing.assert_array_equal(new<=.01,area<=.01)
    np.testing.assert_array_equal(next_tube[16:]<=.01,tube[16:]<=.01)
    unchanged=[engine.names.index(k) for k in ('JA','LP','LD','VO','TS1','TS2','TS3')]
    np.testing.assert_array_equal(np.asarray(p['params'])[unchanged],np.asarray(changed[1]['params'])[unchanged])
    controls={'coarticulation':{'mode':'fixed','value':100}}
    doc=make_document(engine,frames,[],global_controls=controls)
    restored=sequence_document(engine,doc)
    assert doc['version']==10 and restored['frames']==frames and restored['global_controls']==controls
    legacy=make_document(engine,[a,i],[])
    assert legacy['version']!=10 and not sequence_document(engine,legacy)['global_controls'].get('coarticulation')
    with pytest.raises(ValueError,match='0–100'):
        validate_frames(engine,[{**p,'context_weights':[0,101]}])


def test_opposite_offsets_cancel_before_native_constraints(engine):
    p=gesture(engine,'p')
    anchor=np.array(p['params'])
    delta=np.zeros_like(anchor)
    delta[engine.names.index('TCY')]=.125
    a={**p,'name':'a','params':(anchor+delta).tolist()}
    j={**p,'name':'j','params':(anchor-delta).tolist()}
    assert apply_context(engine,[a,{**p,'context_weights':[100,100]},j],100)[1]['params']==p['params']


@pytest.mark.parametrize(('symbol','frozen'), [('t',('TTX','TTY','TBX','TBY')),('k',('TCX','TCY','TBX','TBY'))])
def test_primary_tongue_controls_remain_fixed(engine,symbol,frozen):
    frames=[gesture(engine,s) for s in ('a',symbol,'i')]
    original=frames[1]
    result=apply_context(engine,frames,100)[1]
    indices=[engine.names.index(key) for key in frozen]
    np.testing.assert_array_equal(np.array(result['params'])[indices],np.array(original['params'])[indices])
    assert result['params']!=original['params']
    def geometry(frame):
        return engine.constriction_sections(frame,frame['params'])
    assert constriction_guard(geometry(original))(geometry(result))


def test_guard_checks_active_regional_and_global_tract_controls(engine):
    frames=[gesture(engine,s) for s in ('a','p','i')]
    consonant=frames[1]
    controls={'LD':{'mode':'offset','value':.1}}
    features=[({'parameter':'JA','mode':'offset','value':1},[(.14,.18)]),
              ({'parameter':'LP','mode':'offset','value':.25},[(.18,.20)])]
    unconstrained=apply_context(engine,frames,100)[1]
    adjusted=apply_context(engine,frames,100,controls=controls,features=features)[1]
    def distance(pose):
        return np.max(np.abs(np.array(pose['params'])-consonant['params']))
    assert 0<distance(adjusted)<distance(unconstrained)
    for seconds in (.12,.14,.18,.20):
        def geometry(pose):
            target=apply_features(engine,apply_global_controls(engine,pose,controls),features,seconds,.36)
            return engine.constriction_sections(target,target['params'])
        assert constriction_guard(geometry(consonant))(geometry(adjusted))


def test_native_render_uses_adjusted_target_without_changing_the_pose(engine):
    frames=[gesture(engine,s) for s in ('a','p','i')]
    original=copy.deepcopy(frames)
    dry=prepare_animation(engine,frames,pictures_enabled=False)
    zero=prepare_animation(engine,frames,pictures_enabled=False,global_controls={'coarticulation':{'mode':'fixed','value':0}})
    wet=prepare_animation(engine,frames,pictures_enabled=False,global_controls={'coarticulation':{'mode':'fixed','value':100}})
    np.testing.assert_array_equal(zero['audio'],dry['audio'])
    assert np.max(np.abs(wet['audio']-dry['audio']))>1e-7
    assert frames==original and wet['frames']==frames

def test_vowels_and_approximants_have_independent_neighbor_controls(engine):
    p,a,k,j=[gesture(engine,s) for s in ('p','a','k','j')]
    target={**a,'context_weights':[0,100]}
    dry=[p,target,k]
    result=apply_context(engine,dry,0,vowel_strength=100)
    assert result[0]==p and result[2]==k
    assert result[1]['params']!=a['params']
    change=np.asarray(result[1]['params'])-a['params']
    assert np.max(np.abs(change))<=.16+1e-10
    names=('TCX','TCY','TBX','TBY','TTX','TTY')
    assert not any(v for name,v in zip(engine.names,change) if name not in names)
    # Signs cancel against the original target. Sources are never recursively adjusted.
    delta=np.zeros_like(change);delta[engine.names.index('TCY')]=.25
    balanced=[{**p,'params':(a['params']+delta).tolist()},{**a,'context_weights':[100,100]},
              {**k,'params':(a['params']-delta).tolist()}]
    assert apply_context(engine,balanced,100,vowel_strength=100)[1]==balanced[1]
    assert apply_context(engine,[p,{**a,'context_weights':[0,0]},k],100,vowel_strength=100)[1]['params']==a['params']
    assert apply_context(engine,[p,target,{**p,'silent':True},k],0,vowel_strength=100)[1]==target
    assert apply_context(engine,[p,target,{'aspiration':True,'duration':.1},k],0,vowel_strength=100)[1]==target
    # An approximant is controlled by the vowel slider and retains its constriction.
    approx=apply_context(engine,[p,{**j,'context_weights':[0,100]},a],0,vowel_strength=100)[1]
    assert approx['params']!=j['params']
    def profile(pose):return engine.constriction_sections(pose,pose['params'])
    assert constriction_guard(profile(j))(profile(approx))


def test_vowel_context_audio_and_versioned_roundtrip(engine):
    frames=[gesture(engine,s) for s in ('t','a','k')]
    frames[1]['context_weights']=[0,100]
    consonants={'coarticulation':{'mode':'fixed','value':35}}
    off={'vowel_coarticulation':{'mode':'fixed','value':0}}
    on={'vowel_coarticulation':{'mode':'fixed','value':100}}
    doc=make_document(engine,frames,[],global_controls={**consonants,**on})
    assert doc['version']==11
    assert sequence_document(engine,doc)['global_controls']=={**consonants,**on}
    with pytest.raises(ValueError,match='11'):sequence_document(engine,{**doc,'version':10})
    dry=prepare_animation(engine,frames,pictures_enabled=False,global_controls=consonants)
    explicit_zero=prepare_animation(engine,frames,pictures_enabled=False,global_controls={**consonants,**off})
    wet=prepare_animation(engine,frames,pictures_enabled=False,global_controls={**consonants,**on})
    assert wet['frames']==frames
    np.testing.assert_array_equal(dry['audio'],explicit_zero['audio'])
    assert np.max(np.abs(wet['audio']-dry['audio']))>1e-7
    vowel_only=prepare_animation(engine,frames,pictures_enabled=False,global_controls=on)
    assert vowel_only['frames']==frames
