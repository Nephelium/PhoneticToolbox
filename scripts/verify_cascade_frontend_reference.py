"""Compare deployment-only helpers with pinned independent training sources."""
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from verification_artifacts import verification_run,write_json


def main():
    import numpy as np
    binding=json.loads((ROOT/'output/components/paper-cascade-local/current.json').read_text('utf-8'))
    research=Path(binding['research_root'])/'scripts'
    sys.path.insert(0,str(research))
    from nspp_amplitude_frontend import interpolate,FREQ,RATE,Plot
    from aoki_phase_reconstruction import pulse_source
    sys.path.insert(0,str(ROOT/'backend/src/ptb_worker'))
    import paper_cascade_child as deployed
    namespace=dict(np=np,interpolate=interpolate,FREQ=FREQ,RATE=RATE,pulse_source=pulse_source)
    for name,functions in [('aoki_mel_cascade.py',{'normalize','image_excitation'}),('train_m09_corpus_pilot.py',{'coverage'})]:
        raw=(research/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==binding['sources'][name]
        tree=ast.parse(raw)
        selected=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in functions]
        assert {node.name for node in selected}==functions
        exec(compile(ast.Module(body=selected,type_ignores=[]),name,'exec'),namespace)
    with verification_run('shared-model-runtime','frontend-reference','Pinned original helper definitions only; exact array comparison; deterministic RAM-only images/waves') as (out,scratch):
        cases=0;rng=np.random.default_rng(20261116)
        for axis,lower,upper in [('linear',0,8000),('linear',1000,5000),('log',50,7000)]:
            plot=Plot(.12,lower,upper,axis)
            for dynamic in [30,60,100]:
                gray=rng.integers(0,256,(48,96),dtype=np.uint8)
                expected,count=namespace['image_excitation'](gray,plot,dynamic)
                actual,peaks=deployed.image_excitation(gray,plot,dynamic)
                np.testing.assert_array_equal(actual,expected);assert peaks==count
                cases+=1
            h=dict(sampling_rate=22050,n_fft=1024,num_mels=80,fmin=0,fmax=8000)
            np.testing.assert_array_equal(deployed.coverage(h,lower,upper),namespace['coverage'](h,lower,upper));cases+=1
        for scale in [.001,.1,2]:
            wave=rng.normal(0,scale,1920)
            cfg=dict(rms=.08,peak=.95)
            actual,gain=deployed.normalize(wave,cfg);expected,expected_gain=namespace['normalize'](wave,cfg)
            np.testing.assert_array_equal(actual,expected);assert gain==expected_gain;cases+=1
        report=dict(success=True,cases=cases,comparison='exact arrays and scalars',training_modules_imported=False)
        write_json(out/'report.json',report)
        print(json.dumps(dict(report=str(out/'report.json'),**report)))


if __name__=='__main__':main()
