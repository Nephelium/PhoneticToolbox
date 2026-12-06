"""Freeze an environment-free, portable inference model component, locally."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
SOURCES=('infer_paper_amplitude.py','amplitude_architectures.py','amplitude_restoration.py',
         'paper_amplitude_multiscale.py','amplitude_color.py','research_models.py',
         'nspp_amplitude_frontend.py','aoki_phase_reconstruction.py')


def sha(raw):return hashlib.sha256(raw).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binding',type=Path,default=ROOT/'output/components/paper-cascade-local/current.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    value=json.loads(args.binding.read_text('utf-8'))
    args.output.mkdir(parents=True,exist_ok=False)
    lifecycle=dict(schema='ptb-build-artifacts/1',owner_pid=os.getpid(),state='active',started_at=datetime.now(timezone.utc).isoformat(),purpose='shared cascade models and inference definitions; no Python environment')
    def receipt():
        (args.output/'artifact-lifecycle.json').write_text(json.dumps(lifecycle,indent=2)+'\n','utf-8')
    receipt()
    try:
        content={};origins={}
        for name in SOURCES:
            raw=(Path(value['research_root'])/'scripts'/name).read_bytes()
            if sha(raw)!=value['sources'][name]:raise ValueError('Bound inference source changed')
            origins[name]=sha(raw)
            if name=='infer_paper_amplitude.py':
                text=raw.decode('utf-8')
                assert text.count('from research_paths import DATA_ROOT')==1
                # CLI-only research paths do not belong to model deployment.
                raw=text.replace('from research_paths import DATA_ROOT\n','').encode('utf-8')
            content['inference/scripts/'+name]=raw
        for name in ('amplitude','nafnet'):
            raw=Path(value[name]['path']).read_bytes()
            if sha(raw)!=value[name]['sha256']:raise ValueError('Bound model changed')
            content['models/'+name+'.pt']=raw
        manifest=dict(schema='ptb-shared-model/1',id='spectrogram-cascade-amplitude8000-nafnet1300-r1',
            runtime='shared-pytorch',amplitude_step=8000,nafnet_step=1300,gl_iterations=64,
            training_torch=value['python']['torch'],source_origins=origins,
            files=[dict(path=name,bytes=len(raw),sha256=sha(raw)) for name,raw in sorted(content.items())])
        raw_manifest=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
        filename='PhoneticToolbox-Spectrogram-Cascade-amplitude8000-nafnet1300-r1.zip'
        archive=args.output/filename
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            z.writestr('component-manifest.json',raw_manifest)
            for name,raw in sorted(content.items()):z.writestr(name,raw)
        with archive.open('rb') as handle:archive_sha=hashlib.file_digest(handle,'sha256').hexdigest()
        record=dict(id='spectrogram_cascade',version='amplitude8000-nafnet1300-r1',file=filename,
            bytes=archive.stat().st_size,sha256=archive_sha,
            manifest_sha256=sha(raw_manifest),installed_bytes=sum(len(raw) for raw in content.values())+len(raw_manifest),
            runtime='shared-pytorch',published=False,
            url='https://www.phonetictoolbox.com/releases/components/spectrogram-cascade/amplitude8000-nafnet1300-r1/'+filename)
        catalog=ROOT/'resources/neural/manifest.json';data=json.loads(catalog.read_text('utf-8'))
        data['components']=[c for c in data['components'] if c['id']!='spectrogram_cascade']+[record]
        catalog.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n','utf-8')
        (args.output/'release.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n','utf-8')
        lifecycle.update(state='completed',finished_at=datetime.now(timezone.utc).isoformat(),archive_sha256=record['sha256']);receipt()
        print(json.dumps(dict(archive=str(archive),**record),ensure_ascii=False))
    except BaseException:
        lifecycle.update(state='failed',finished_at=datetime.now(timezone.utc).isoformat());receipt()
        raise


if __name__=='__main__':main()
