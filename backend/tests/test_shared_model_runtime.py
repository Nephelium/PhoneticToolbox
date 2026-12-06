"""Shared interpreter selection, sparse model installation and actionable errors."""
import hashlib
import io
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
import ssl
import zipfile
import os
import subprocess
import sys

import pytest

from ptb_worker import model_runtime, model_archive
from ptb_api.m09_components import component_failure_code
from ptb_api.spec2wav_models import Spec2WavConfig


def test_component_status_does_not_import_scientific_inference_libraries(tmp_path):
    root=Path(__file__).resolve().parents[2]
    code='''
import builtins,json,sys
sys.path.insert(0,sys.argv[1])
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name.partition('.')[0] in ('numpy','torch'):
        raise AssertionError('Status must not load scientific DLLs on the API thread')
    return original(name,*args,**kwargs)
builtins.__import__=checked
from ptb_worker.vocoder_components import status
assert not status()['runtime_ready']
'''
    env=dict(os.environ,PTB_MODEL_RUNTIME_CONFIG=str(tmp_path/'runtime.json'),
        PTB_M09_PYTHON_CONFIG=str(tmp_path/'m09.json'),PTB_VOCODER_ROOT=str(tmp_path/'vocoder'),
        PTB_PAPER_CASCADE_CONFIG=str(tmp_path/'cascade.json'))
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(root/'backend/src')],
        capture_output=True,env=env,timeout=15,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    assert result.returncode==0,result.stderr.decode('utf-8','replace')


@pytest.mark.parametrize('valid',[True,False])
def test_cascade_activation_checks_child_receipt_without_importing_scientific_dlls(tmp_path,monkeypatch,valid):
    import builtins
    from types import SimpleNamespace
    from ptb_worker import cascade_components,vocoder_components
    manifest=dict(schema='ptb-shared-model/1',runtime='shared-pytorch',amplitude_step=8000,nafnet_step=1300,training_torch='fixture')
    files={'models/amplitude.pt':b'amplitude','models/nafnet.pt':b'mel','inference/scripts/model.py':b'# inference definition'}
    manifest['files']=[dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()) for name,raw in files.items()]
    raw_manifest=json.dumps(manifest).encode();archive=tmp_path/'model.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('component-manifest.json',raw_manifest)
        for name,raw in files.items():z.writestr(name,raw)
    item=dict(bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),installed_bytes=10000)
    monkeypatch.setenv('PTB_CASCADE_ROOT',str(tmp_path/'cascade'))
    monkeypatch.setenv('PTB_PAPER_CASCADE_CONFIG',str(tmp_path/'current.json'))
    pointer=tmp_path/'current.json';pointer.write_bytes(b'previous valid binding')
    python=tmp_path/'python.exe';python.write_bytes(b'checked python')
    monkeypatch.setattr(cascade_components,'metadata',lambda:item)
    monkeypatch.setattr(model_runtime,'ensure',lambda:python)
    monkeypatch.setattr(vocoder_components,'install',lambda:None)
    monkeypatch.setattr(vocoder_components,'installed',lambda:tmp_path/'vocoder')
    def check(command,**kwargs):
        assert command[-1]=='--check' and 'input' not in kwargs
        assert kwargs['stdin']==subprocess.DEVNULL
        result=dict(success=valid,samples=960,sample_rate=16000,amplitude_step=8000,nafnet_step=1300)
        return SimpleNamespace(returncode=0,stdout=json.dumps(result).encode(),stderr=b'')
    monkeypatch.setattr(cascade_components.subprocess,'run',check)
    original=builtins.__import__
    def guarded(name,*args,**kwargs):
        if name.partition('.')[0] in ('numpy','torch'):raise AssertionError('API preparation imported scientific DLLs')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded)
    if valid:
        cascade_components.install(archive)
        assert json.loads(pointer.read_text('utf-8'))['amplitude']['step']==8000
    else:
        with pytest.raises(ValueError,match='m09_vocoder_self_test_failed'):cascade_components.install(archive)
        assert pointer.read_bytes()==b'previous valid binding'


def test_one_checked_interpreter_is_shared_by_cpu_and_gpu(tmp_path,monkeypatch):
    monkeypatch.setenv('PTB_MODEL_RUNTIME_CONFIG',str(tmp_path/'runtime.json'))
    python=tmp_path/'python.exe';python.write_bytes(b'checked interpreter')
    model_runtime.register(python,dict(cpu=True,cuda=True,gpu_name='fixture'))
    assert model_runtime.interpreter(device='cpu')==(python,'cpu')
    assert model_runtime.interpreter(device='auto')==(python,'cuda')
    assert model_runtime.ensure()==python
    assert model_runtime.status()['runtime_ready']
    python.write_bytes(b'changed interpreter')
    assert not model_runtime.status()['runtime_ready']


def test_cpu_only_environment_is_valid_and_does_not_claim_cuda(tmp_path,monkeypatch):
    monkeypatch.setenv('PTB_MODEL_RUNTIME_CONFIG',str(tmp_path/'runtime.json'))
    python=tmp_path/'python.exe';python.write_bytes(b'checked CPU')
    model_runtime.register(python,dict(cpu=True,cuda=False))
    assert model_runtime.interpreter()==(python,'cpu')
    with pytest.raises(ValueError,match='m09_gpu_unavailable'):model_runtime.interpreter(device='cuda')


def test_first_model_use_registers_checked_legacy_runtime_without_copying(tmp_path,monkeypatch):
    monkeypatch.setenv('PTB_M09_PYTHON_CONFIG',str(tmp_path/'m09.json'))
    python=tmp_path/'python.exe';python.write_bytes(b'checked legacy interpreter')
    record=dict(**model_runtime.identity(python),python_sha256=hashlib.sha256(python.read_bytes()).hexdigest(),
        cpu=True,cuda=True,source='legacy-m09',torch_version='fixture')
    monkeypatch.setattr(model_runtime,'legacy_candidate',lambda:record)
    assert model_runtime.ensure()==python
    assert model_runtime.selected()['source']=='legacy-m09'
    monkeypatch.setattr(model_runtime,'legacy_candidate',lambda:pytest.fail('selected runtime must be reused'))
    assert model_runtime.ensure()==python


def archive_fixture(tmp_path, *, corrupt=False):
    root=tmp_path/'component';(root/'downloads').mkdir(parents=True)
    records={
        'model/config.json':b'{}',
        'model/bigvgan_generator.pt':b'weight fixture',
        'model/LICENSE':b'preserved license',
        'env/python.exe':b'do not copy another environment',
    }
    manifest=dict(id='fixture',files=[dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()) for name,raw in records.items()])
    raw=json.dumps(manifest).encode()
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('component-manifest.json',raw)
        for name,value in records.items():z.writestr(name,b'bad' if corrupt and name.endswith('.pt') else value)
    archive=stream.getvalue();sha=hashlib.sha256(archive).hexdigest()
    (root/'downloads'/(sha+'.part')).write_bytes(archive)
    release=dict(id='fixture',sha256=sha,download_bytes=len(archive),manifest_sha256=hashlib.sha256(raw).hexdigest())
    return root,release


def test_model_members_reuse_cached_archive_without_copying_environment(tmp_path):
    root,release=archive_fixture(tmp_path)
    calls=[]
    target=model_archive.install_model(release,root,Path('python.exe'),progress=lambda *args:None,
        check=lambda target,python:calls.append((target,python)) or dict(cpu=True,model_checked=True))
    assert len(calls)==1
    assert (target/'model/bigvgan_generator.pt').read_bytes()==b'weight fixture'
    assert (target/'model/LICENSE').read_bytes()==b'preserved license'
    assert not (target/'env').exists()
    saved=json.loads((root/'current.json').read_text('utf-8'))
    assert saved['schema']=='ptb-vocoder-model/2' and Path(saved['path'])==target


def test_failed_model_does_not_replace_current_registration(tmp_path):
    root,release=archive_fixture(tmp_path,corrupt=True)
    before=b'{"id":"previous-good-component"}'
    (root/'current.json').write_bytes(before)
    with pytest.raises(ValueError,match='m11_archive_manifest_mismatch'):
        model_archive.install_model(release,root,Path('python.exe'),progress=lambda *args:None,
                                    check=lambda *args:pytest.fail('corrupt model reached trial'))
    assert (root/'current.json').read_bytes()==before


def test_range_reader_requires_exact_partial_response(monkeypatch):
    reader=model_archive.RangeArchive(dict(url='https://example.test/model.zip',trusted_host='example.test',download_bytes=100))
    class Response(io.BytesIO):
        status=200
        headers={}
    monkeypatch.setattr(reader.opener,'open',lambda *args,**kwargs:Response(b'x'*100))
    with pytest.raises(ValueError,match='m11_download_resume_rejected'):reader.read(10)
    with pytest.raises(ValueError,match='m11_download_source_rejected'):
        model_archive.RangeArchive(dict(url='https://other.test/model.zip',trusted_host='example.test',download_bytes=100))


@pytest.mark.parametrize('error,expected',[
    (HTTPError('https://example.test',404,'missing',None,None),'m09_download_not_found'),
    (HTTPError('https://example.test',403,'forbidden',None,None),'m09_download_forbidden'),
    (URLError(ssl.SSLCertVerificationError('certificate')),'m09_download_tls'),
    (URLError(TimeoutError()),'m09_download_timeout'),
    (URLError('unreachable'),'m09_download_network'),
    (PermissionError('private path'),'m09_component_permission'),
    (ValueError('m11_component_disk_full'),'m11_component_disk_full'),
    (RuntimeError('private path'),'m09_vocoder_download_failed'),
])
def test_download_errors_keep_useful_public_causes_without_paths(error,expected):
    assert component_failure_code(error)==expected


def test_new_complete_method_keeps_historical_neural_defaults_distinct():
    old=Spec2WavConfig(algorithm='neural_pipeline')
    new=Spec2WavConfig(algorithm='amplitude_pipeline')
    assert old.auto_parameters and old.n_iter==32 and old.phase_initialization=='auto'
    assert not new.auto_parameters and new.n_iter==64 and new.phase_initialization=='pulse'
    assert old.snapshot()['algorithm']=='neural_pipeline'
    assert new.snapshot()['algorithm']=='amplitude_pipeline'
    with pytest.raises(ValueError):Spec2WavConfig(algorithm='amplitude_pipeline',n_iter=32)


def test_new_models_prepare_shared_runtime_before_download_and_reuse_cache(tmp_path,monkeypatch):
    from ptb_worker import neural_runtime
    events=[];raw=b'model'
    item=dict(id='new_model',version='v1',file='model.pt',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),url='https://example.invalid/model')
    monkeypatch.setenv('PTB_NEURAL_ROOT',str(tmp_path))
    monkeypatch.setattr(neural_runtime,'manifest',lambda:dict(components=[item]))
    monkeypatch.setattr(model_runtime,'ensure',lambda:events.append('runtime') or Path('python.exe'))
    monkeypatch.setattr(neural_runtime.urllib.request,'urlopen',lambda *args,**kwargs:events.append('download') or io.BytesIO(raw))
    first=neural_runtime.component('new_model');second=neural_runtime.component('new_model')
    assert first==second and events==['runtime','download','runtime']


def test_local_pinned_model_enters_shared_cache_without_network(tmp_path,monkeypatch):
    from ptb_worker import neural_runtime
    raw=b'local model';source=tmp_path/'original.pt';source.write_bytes(raw)
    item=dict(id='fixture',version='v1',file='model.pt',runtime='host-numpy',published=False,
              bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),url='https://example.invalid/model')
    monkeypatch.setenv('PTB_NEURAL_ROOT',str(tmp_path/'cache'))
    monkeypatch.setattr(neural_runtime,'manifest',lambda:dict(components=[item]))
    monkeypatch.setattr(neural_runtime.urllib.request,'urlopen',lambda *args,**kwargs:pytest.fail('local weights must not download'))
    target=neural_runtime.component('fixture',local_path=source)
    assert target!=source and target.read_bytes()==source.read_bytes()==raw
    assert neural_runtime.component('fixture',local_path=tmp_path/'unavailable.pt')==target


def test_unpublished_model_never_triggers_environment_install(tmp_path,monkeypatch):
    from ptb_worker import neural_runtime
    item=dict(id='unreleased',version='v1',file='model.pt',published=False,bytes=1,sha256='0'*64)
    monkeypatch.setenv('PTB_NEURAL_ROOT',str(tmp_path))
    monkeypatch.setattr(neural_runtime,'manifest',lambda:dict(components=[item]))
    monkeypatch.setattr(model_runtime,'ensure',lambda:pytest.fail('unpublished models must not install an environment'))
    with pytest.raises(ValueError,match='m09_shared_model_not_published'):neural_runtime.component('unreleased')


def test_complete_method_forwards_device_seed_and_independent_parameter_origins(monkeypatch):
    import cv2
    import numpy as np
    from ptb_worker import paper_cascade
    from ptb_worker.spec2wav_child import prepare
    from ptb_worker.segmentation import unpack_bundle
    calls=[]
    def infer(gray,calibration,prediction,**options):
        calls.append((calibration,prediction,options))
        return dict(audio=.1*np.sin(2*np.pi*150*np.arange(1600)/16000),sr=16000,
                    metadata=dict(n_fft=1024,n_iter=64,phase_method='amplitude-repair+aoki-griffin-lim+mel+nafnet+bigvgan'))
    monkeypatch.setattr(paper_cascade,'reconstruct',infer)
    raw=cv2.imencode('.png',np.full((16,32),220,np.uint8))[1].tobytes()
    bundle=unpack_bundle(prepare(raw,dict(algorithm='amplitude_pipeline',time_start=.2,time_end=.3,
        freq_end=8000,target_sr=0,seed=123,inference_device='cpu',window_known=False,dynamic_known=True)),64_000_000)
    assert calls[0][2]==dict(device='cpu',seed=123)
    assert not calls[0][1]['window_known'] and calls[0][1]['dynamic_known']
    metadata=json.loads(bundle.payloads[3])
    assert metadata['seed']==123 and metadata['time_origin']==.2 and metadata['samples']==1600


@pytest.mark.parametrize('reason,public',[('analysis_resource_limit','analysis_resource_limit'),('private diagnostic path','execution_failed')])
def test_complete_method_failure_preserves_safe_error_without_secondary_exception(monkeypatch,reason,public):
    import cv2
    import numpy as np
    from ptb_worker import paper_cascade
    from ptb_worker.spec2wav_child import prepare
    from ptb_worker.acoustic_errors import public_error
    from ptb_worker.io.limits import FormatError
    def failed(*args,**kwargs):raise ValueError(reason)
    monkeypatch.setattr(paper_cascade,'reconstruct',failed)
    raw=cv2.imencode('.png',np.full((16,32),220,np.uint8))[1].tobytes()
    with pytest.raises(FormatError) as result:
        prepare(raw,dict(algorithm='amplitude_pipeline',time_end=.1,freq_end=8000))
    assert str(result.value)==public and public_error(result.value)==public


def _install_managed_vocoder_and_stale_cascade(tmp_path, monkeypatch):
    from ptb_worker import vocoder_components
    vocoder_root=tmp_path/'vocoder'
    version_dir=vocoder_root/'versions'/'bigvgan-r1-fixture'
    (version_dir/'model').mkdir(parents=True)
    (version_dir/'env').mkdir(parents=True)
    files={
        'model/config.json':b'{}',
        'model/bigvgan_generator.pt':b'bigvgan-weights',
        'env/python.exe':b'managed-cpu-python',
        'runner.py':b'# runner',
    }
    for rel,data in files.items():(version_dir/rel).write_bytes(data)
    manifest_raw=json.dumps(dict(id='spec2wav-neural-windows-x64-r1',
        files=[dict(path=rel,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()) for rel,data in files.items()])).encode()
    (version_dir/'component-manifest.json').write_bytes(manifest_raw)
    (vocoder_root/'current.json').write_text(json.dumps(dict(id='spec2wav-neural-windows-x64-r1',path=str(version_dir))),'utf-8')
    monkeypatch.setattr(vocoder_components.vocoder_catalog,'RELEASE',
        dict(id='spec2wav-neural-windows-x64-r1',manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),pipeline=True,published=False,download_bytes=100,installed_bytes=200))

    cascade_root=tmp_path/'cascade'
    inf_dir=cascade_root/'versions'/'v1'/'inference'/'scripts'
    mod_dir=cascade_root/'versions'/'v1'/'models'
    inf_dir.mkdir(parents=True);mod_dir.mkdir(parents=True)
    script=inf_dir/'model.py';script.write_text('# script','utf-8')
    amp=mod_dir/'amplitude.pt';amp.write_bytes(b'amp-weights')
    naf=mod_dir/'nafnet.pt';naf.write_bytes(b'naf-weights')
    stale_python=tmp_path/'deleted-gpu-env'/'python.exe'
    cascade_cfg=cascade_root/'current.json'
    cascade_cfg.write_text(json.dumps(dict(
        schema='ptb-paper-cascade/1',
        research_root=str(cascade_root/'versions'/'v1'/'inference'),
        sources={'model.py':hashlib.sha256(b'# script').hexdigest()},
        python=dict(path=str(stale_python),sha256='0'*64,torch='2.10'),
        amplitude=dict(path=str(amp),sha256=hashlib.sha256(b'amp-weights').hexdigest(),step=8000),
        nafnet=dict(path=str(naf),sha256=hashlib.sha256(b'naf-weights').hexdigest(),step=1300),
    )),'utf-8')
    runtime_cfg=tmp_path/'runtime'/'current.json'
    runtime_cfg.parent.mkdir(parents=True)
    runtime_cfg.write_text(json.dumps(dict(
        schema='ptb-model-runtime/1',path=str(stale_python),bytes=123,mtime_ns=1,
        python_sha256='0'*64,source='paper-cascade',cpu=True,cuda=True,gpu_name='Deleted GPU',
    )),'utf-8')
    monkeypatch.setenv('PTB_VOCODER_ROOT',str(vocoder_root))
    monkeypatch.setenv('PTB_CASCADE_ROOT',str(cascade_root))
    monkeypatch.setenv('PTB_PAPER_CASCADE_CONFIG',str(cascade_cfg))
    monkeypatch.setenv('PTB_MODEL_RUNTIME_CONFIG',str(runtime_cfg))
    monkeypatch.setenv('PTB_M09_PYTHON_CONFIG',str(tmp_path/'m09.json'))
    return version_dir/'env'/'python.exe', amp


def test_stale_external_python_keeps_cascade_ready_via_managed_cpu_runtime(tmp_path,monkeypatch):
    from ptb_worker import vocoder_components, cascade_components, paper_cascade, neural_runtime
    import numpy as np
    from types import SimpleNamespace
    managed_python, amp = _install_managed_vocoder_and_stale_cascade(tmp_path,monkeypatch)

    info=vocoder_components.status()
    assert info['ready'] is True
    assert info['runtime_ready'] is True
    assert info['runtime_name']=='PyTorch CPU'
    assert info['gpu_ready'] is False
    assert info['cascade_ready'] is True
    assert info['cascade_models']==dict(amplitude_step=8000,nafnet_step=1300)
    assert info['cascade_download_plan']['total_download_bytes']==0

    # Re-running install repairs the shared runtime without re-downloading the cascade archive.
    events=[]
    monkeypatch.setattr(neural_runtime,'component',lambda *a,**k:pytest.fail('must not redownload existing cascade weights'))
    monkeypatch.setattr(model_runtime,'ensure',lambda:events.append('ensure') or managed_python)
    monkeypatch.setattr(vocoder_components,'install',lambda:events.append('vocoder'))
    cascade_components.install()
    assert events==['ensure','vocoder']

    # Reconstruct falls back to verified managed CPU python on auto/cpu and still rejects cuda.
    with pytest.raises(ValueError,match='m09_gpu_unavailable'):
        paper_cascade.reconstruct(np.zeros((16,32),np.uint8),dict(time_start=0,time_end=.1,freq_start=0,freq_end=8000),
            dict(win_length_ms=10,dynamic_range_db=60),device='cuda')
    invoked=[]
    out_buf=io.BytesIO()
    np.savez(out_buf,audio=np.zeros(1600,dtype=np.float32),sr=16000,metadata=json.dumps(dict(device='cpu')))
    def fake_run(cmd,**kwargs):
        invoked.append(cmd)
        return SimpleNamespace(returncode=0,stdout=out_buf.getvalue(),stderr=b'')
    monkeypatch.setattr(paper_cascade.subprocess,'run',fake_run)
    res=paper_cascade.reconstruct(np.zeros((16,32),np.uint8),dict(time_start=0,time_end=.1,freq_start=0,freq_end=8000),
        dict(win_length_ms=10,dynamic_range_db=60),device='auto')
    assert Path(invoked[0][0])==managed_python and res['sr']==16000

    # Tampered model weight must still mark cascade_ready False.
    amp.write_bytes(b'corrupted')
    assert vocoder_components.status()['cascade_ready'] is False


def test_spec2wav_preview_extends_timeout_only_for_uncached_parameter_download(monkeypatch):
    from ptb_worker import spec2wav_preview, neural_runtime, preview_cache
    from types import SimpleNamespace
    seen=[]
    monkeypatch.setattr(spec2wav_preview.sys,'platform','linux')
    def fake_linux(payload,config,timeout):
        seen.append(timeout)
        return {'ok':True}
    monkeypatch.setattr(spec2wav_preview,'_render_linux',fake_linux)
    monkeypatch.setattr(preview_cache.cache,'get',lambda key:None)
    monkeypatch.setattr(preview_cache.cache,'put',lambda key,val:None)

    monkeypatch.setattr(neural_runtime,'has_local_component',lambda kind:False)
    spec2wav_preview.render(b'png',{'mode':'image','auto_parameters':True})
    spec2wav_preview.render(b'png',{'mode':'image','auto_parameters':False})
    monkeypatch.setattr(neural_runtime,'has_local_component',lambda kind:True)
    spec2wav_preview.render(b'png',{'mode':'image','auto_parameters':True})
    assert seen==[120,40,40]
