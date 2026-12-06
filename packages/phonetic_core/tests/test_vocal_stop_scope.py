"""Eligibility, authored duration and legacy import for oral release gestures."""
from pathlib import Path

import pytest

from phonetic_core.vocal_tract.document import make_document, sequence_document
from phonetic_core.vocal_tract.engine import Engine
from phonetic_core.vocal_tract.stop_timing import default_stop_timing, stop_kind
from phonetic_core.vocal_tract.trajectory import validate_frames


@pytest.mark.parametrize(('name','expected'),[
    ('p','plain'),('d','voiced'),('t͡ɕʰ','aspirated'),('d͡ʒ','voiced'),('拼音·j·1·tɕ','plain'),
    ('a',None),('iː',None),('j̊',None),('l',None),('ʁ̞',None),('s',None),('n',None),
    ('t̚',None),('kʼ',None),('tʰ̚',None),('ʔ',None),('ǀ',None),('ɓ',None)
])
def test_eligible_oral_releases(name,expected):
    assert stop_kind({'name':name,'preset':'@jd2:t'})==expected


def test_default_vot_and_old_nonstop_timing_roundtrip():
    e=Engine('JD2',resource_dir=Path(__file__).resolve().parents[3]/'resources/vocal_tract/native')
    try:
        def pose(name,duration,timing=None):
            return {'name':name,'params':list(e.presets['a']),'duration':duration,
                    **({'stop_timing':timing} if timing else {})}
        old_timing=dict(closure=.06,release=.008,aspiration=.732,vot=.74)
        frames=[pose('p',.8,old_timing),pose('a',.8,old_timing),
                pose('l',.011,dict(closure=.01,release=.001,aspiration=0,vot=.001))]
        restored=sequence_document(e,make_document(e,frames,[]))['frames']
        assert [f['duration'] for f in restored]==[f['duration'] for f in frames]
        assert restored[0]['stop_timing']==old_timing
        assert all('stop_timing' not in f for f in restored[1:])
        assert validate_frames(e,restored)==restored
        assert default_stop_timing(.8)==dict(closure=.78,release=.008,aspiration=.012,vot=.02)
    finally:e.close()
