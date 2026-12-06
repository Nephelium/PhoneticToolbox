"""Freeze trusted local research checkpoints for the optional paper cascade.

Use the existing research Python. No packages are installed and no training
state is changed. Only model snapshots and an ignored local binding are saved.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from workbench_source import bind_sources
bind_sources(ROOT)
from ptb_worker.mfa.components import atomic_json,digest,no_links


def run(research,amplitude,nafnet,out):
    import numpy as np
    import torch
    torch.set_num_threads(4)
    research=research.resolve();amplitude=amplitude.resolve();nafnet=nafnet.resolve();out=out.absolute()
    no_links(out)
    amp_sha=digest(amplitude);naf_sha=digest(nafnet)
    amp=torch.load(amplitude,map_location='cpu',weights_only=True)
    # The trusted training snapshot also contains NumPy RNG state. Permit only
    # its inert array/dtype constructors, then export model tensors separately.
    from numpy._core.multiarray import _reconstruct,scalar
    allow=[_reconstruct,np.ndarray,np.dtype,type(np.dtype('uint32')),type(np.dtype('float64')),scalar]
    with torch.serialization.safe_globals(allow):
        state=torch.load(nafnet,map_location='cpu',weights_only=True)
    cfg=state['signature']['config']
    if amp['step']!=8000 or cfg['amplitude_sha256']!=amp_sha:
        raise ValueError('Selected amplitude differs from the NAFNet training frontend')
    selected={k:cfg[k] for k in ('width','depths','middle','gl_iterations','gl_momentum','rms','peak')}
    sys.path.insert(0,str(research/'scripts'))
    from infer_paper_amplitude import load_repair
    import aoki_mel_cascade
    from ptb_worker.m09_neural_models import ConditionalNAFNet
    load_repair(amplitude,'cpu')
    model=ConditionalNAFNet(80,width=cfg['width'],depths=tuple(cfg['depths']),middle=cfg['middle'])
    model.load_state_dict(state['model'],strict=True)
    if digest(amplitude)!=amp_sha or digest(nafnet)!=naf_sha:
        raise ValueError('Checkpoint changed while binding')
    identity=hashlib.sha256((amp_sha+naf_sha).encode()).hexdigest()[:16]
    version=out/'versions'/identity
    no_links(version);version.mkdir(parents=True,exist_ok=True)
    amp_copy=version/'amplitude.pt';naf_copy=version/'nafnet.pt'
    if not amp_copy.exists():shutil.copyfile(amplitude,amp_copy)
    if digest(amp_copy)!=amp_sha:raise ValueError('Amplitude snapshot differs')
    if not naf_copy.exists():torch.save(dict(model=state['model'],step=state['step'],config=selected),naf_copy)
    clean=torch.load(naf_copy,map_location='cpu',weights_only=True)
    if clean['step']!=state['step'] or clean['config']!=selected:raise ValueError('NAFNet snapshot differs')
    sources={}
    for module in tuple(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if path:
            path=Path(path).resolve()
            if path.parent==research/'scripts' and path.suffix=='.py':sources[path.name]=digest(path)
    python=Path(sys.executable).resolve()
    binding=dict(schema='ptb-paper-cascade/1',research_root=str(research),sources=sources,
        python=dict(path=str(python),sha256=digest(python),torch=str(torch.__version__)),
        amplitude=dict(path=str(amp_copy),sha256=amp_sha,step=amp['step']),
        nafnet=dict(path=str(naf_copy),sha256=digest(naf_copy),source_sha256=naf_sha,step=state['step']),
        pipeline=['amplitude-repair','aoki-initialization','griffin-lim','native-80-mel','nafnet','bigvgan'])
    atomic_json(out/'current.json',binding)
    print(json.dumps(dict(binding=str(out/'current.json'),amplitude_step=amp['step'],nafnet_step=state['step'],
                         sources=len(sources),gl_iterations=cfg['gl_iterations']),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-root',required=True,type=Path)
    parser.add_argument('--amplitude',required=True,type=Path)
    parser.add_argument('--nafnet',required=True,type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'output/components/paper-cascade-local')
    args=parser.parse_args()
    run(args.research_root,args.amplitude,args.nafnet,args.out)
