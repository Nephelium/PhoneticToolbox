"""Owned online sparse-model download and real M09/M18 shared-cascade check."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from workbench_source import configure
configure(ROOT)
from verification_artifacts import verification_run, write_json


def main():
    import cv2
    import numpy as np
    import soundfile as sf
    from ptb_worker import model_runtime, m09_runtime, vocoder_components, model_archive, paper_reconstruction
    from ptb_worker.spec2wav_child import prepare
    from ptb_worker.segmentation import unpack_bundle
    binding=json.loads((ROOT/'output/components/paper-cascade-local/current.json').read_text('utf-8'))
    cpu_mode='--cpu' in sys.argv
    reuse='--reuse' in sys.argv
    portable='--portable' in sys.argv
    existing_component=vocoder_components.installed() if cpu_mode or reuse else None
    selected_python=existing_component/'env/python.exe' if cpu_mode else Path(binding['python']['path'])
    original_model_root=vocoder_components.root()
    with verification_run('shared-model-runtime','cpu' if cpu_mode else 'gpu' if reuse else 'online',
        'Pinned BigVGAN model members via HTTPS Range; existing checked local Python; RAM-only synthetic M09/M18 complete cascade; isolated model root and registry') as (out,scratch):
        report=dict(success=False,checks=[],network=dict(requests=0,bytes=0))
        previous={key:os.environ.get(key) for key in ('PTB_VOCODER_ROOT','PTB_MODEL_RUNTIME_CONFIG','PTB_M09_PYTHON_CONFIG','PTB_CASCADE_ROOT','PTB_PAPER_CASCADE_CONFIG')}
        original=model_archive.RangeArchive
        try:
            os.environ.update(PTB_VOCODER_ROOT=str(original_model_root if cpu_mode or reuse else scratch/'models'),PTB_MODEL_RUNTIME_CONFIG=str(scratch/'runtime.json'),PTB_M09_PYTHON_CONFIG=str(scratch/'m09.json'))
            receipt=m09_runtime.check_and_register(selected_python)
            assert receipt['cpu'] and model_runtime.interpreter()[0]==selected_python
            if not (cpu_mode or reuse):
                before=vocoder_components.status()
                assert not before['ready'] and not before['download_plan']['runtime_required']
                class TracedArchive(original):
                    def __init__(self,release):
                        super().__init__(release)
                        open_request=self.opener.open
                        def traced(*args,**kwargs):
                            response=open_request(*args,**kwargs)
                            report['network']['requests']+=1
                            report['network']['bytes']+=int(response.headers['Content-Length'])
                            return response
                        self.opener.open=traced
                model_archive.RangeArchive=TracedArchive
                installed=vocoder_components.install()
                assert installed['ready'] and installed['runtime_ready']
                path=vocoder_components.installed()
                assert not (path/'env').exists()
                assert report['network']['bytes']<80_000_000,report['network']
                current=(scratch/'models/current.json').read_bytes()
                network=dict(report['network'])
                assert vocoder_components.install()['ready']
                assert (scratch/'models/current.json').read_bytes()==current and report['network']==network
                report['checks'].append('Actual pinned model-only download and self-test; no environment copy; second install offline reuse')
            else:
                report['checks'].append('Existing checked PyTorch environment reused without downloading or modifying the component')
            if portable:
                os.environ['PTB_CASCADE_ROOT']=str(scratch/'cascade')
                os.environ['PTB_PAPER_CASCADE_CONFIG']=str(scratch/'cascade/current.json')
                from ptb_worker.cascade_components import install as install_cascade
                archive=ROOT/'output/build-shared-cascade-20261116-r1/PhoneticToolbox-Spectrogram-Cascade-amplitude8000-nafnet1300-r1.zip'
                install_cascade(archive)
                from ptb_worker.paper_cascade import binding as read_binding
                portable_binding=read_binding()
                assert Path(portable_binding['research_root']).is_relative_to(scratch)
                assert len(portable_binding['sources'])==8
                report['checks'].append('Portable 22.98 MB model-only package installs and runs with no research config/corpus/training imports or new environment')
            gray=np.full((128,320),245,np.uint8)
            for row in (25,49,76,101):gray[max(0,row-2):row+3,::2]=20
            raw=cv2.imencode('.png',gray)[1].tobytes()
            config=dict(algorithm='amplitude_pipeline',reconstruction_profile='calibrated',time_end=.12,
                freq_start=0,freq_end=8000,win_length_ms=10,min_db=-60,max_db=0,n_iter=64,
                phase_initialization='pulse',target_sr=0,inference_device='auto')
            for predicted in (False,True):
                config.update(auto_parameters=predicted,window_known=not predicted,dynamic_known=not predicted)
                bundle=unpack_bundle(prepare(raw,config),64_000_000)
                audio,sr=sf.read(io.BytesIO(bundle.payloads[2]));meta=json.loads(bundle.payloads[3])
                _,paper=paper_reconstruction.reconstruct(gray,
                    dict(time_start=0,time_end=.12,freq_start=0,freq_end=8000,frequency_axis='linear'),
                    'amplitude_aoki_mel',window=None if predicted else 10,db_range=None if predicted else 60)
                assert sr==paper['sr']==16000 and len(audio)==len(paper['audio'])==1920
                assert np.isfinite(audio).all() and np.std(audio)>1e-6
                expected=io.BytesIO();sf.write(expected,paper['audio'],16000,format='WAV',subtype='PCM_16')
                expected_pcm,_=sf.read(io.BytesIO(expected.getvalue()))
                difference=float(np.max(np.abs(audio-expected_pcm)))
                assert difference<=1/32768+1e-12,difference
                assert meta['amplitude_step']==paper['metadata']['amplitude_step']==8000
                assert meta['nafnet_step']==paper['metadata']['nafnet_step']==1300
                assert meta['device']==paper['metadata']['device']
                report.setdefault('cascade',[]).append(dict(samples=len(audio),sample_rate=sr,device=meta['device'],
                    amplitude_step=meta['amplitude_step'],nafnet_step=meta['nafnet_step'],
                    max_pcm_difference=difference,torch_version=meta['torch_version'],
                    runtime_python_sha256=hashlib.sha256(selected_python.read_bytes()).hexdigest(),parameters='predicted' if predicted else 'manual'))
                report['checks'].append('Real M09/M18 latest complete cascade, same checkpoints/interpreter/device, equal duration and PCM within one quantization step')
            report['locator']=dict(verified=False)
            locator_config=Path(os.environ['LOCALAPPDATA'])/'PhoneticToolbox/paper-locator/5783.json'
            if locator_config.is_file():
                locator=json.loads(locator_config.read_text('utf-8'))
                if Path(locator['weights']).is_file():
                    from PIL import Image
                    from ptb_desktop.paper_locator import detect_page
                    pdf=scratch/'synthetic.pdf';Image.fromarray(gray).convert('RGB').save(pdf,'PDF')
                    rows=detect_page(pdf,1)
                    report['locator']=dict(verified=True,page=1,candidates=len(rows),same_python=model_runtime.interpreter()[0]==Path(locator['python']))
                else:report['locator']['remaining']='Pinned locator weights are on an unavailable path; no replacement weights were used.'
            report['success']=True
        finally:
            model_archive.RangeArchive=original
            for key,value in previous.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value
            write_json(out/'report.json',report)
        print(json.dumps(dict(report=str(out/'report.json'),**report),ensure_ascii=False))


if __name__=='__main__':main()
