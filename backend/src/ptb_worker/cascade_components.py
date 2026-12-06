"""Install the same portable model-only cascade for M09 and M18."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from threading import Lock
from uuid import uuid4
import zipfile

from .mfa.components import atomic_json, digest, no_links, safe_name

_lock = Lock()


def root():
    default = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'PhoneticToolbox/v3/components/models/spectrogram-cascade'
    return Path(os.environ.get('PTB_CASCADE_ROOT', str(default))).absolute()


def metadata():
    from .neural_runtime import manifest
    return next((c for c in manifest()['components'] if c['id'] == 'spectrogram_cascade'), None)


def install(local_archive=None):
    from .paper_cascade import binding
    from .model_runtime import ensure
    from .vocoder_components import installed, install as install_vocoder, set_progress
    if not _lock.acquire(False):
        raise ValueError('m09_vocoder_busy')
    try:
        item = metadata()
        if local_archive is None:
            try:
                binding(require_python=False)
                models_present = True
            except ValueError as exc:
                models_present = False
                if not item or not item.get('published'):
                    raise ValueError('m09_shared_model_not_published') from exc
            if models_present:
                ensure()
                install_vocoder()
                set_progress('complete')
                return
        if not item:
            raise ValueError('m09_shared_model_not_published')
        if local_archive is None:
            if not item.get('published'):
                raise ValueError('m09_shared_model_not_published')
            set_progress('downloading')
            from .neural_runtime import component
            archive = component('spectrogram_cascade')
        else:
            archive = Path(local_archive)
        no_links(archive)
        if archive.stat().st_size != item['bytes'] or digest(archive) != item['sha256']:
            raise ValueError('m09_vocoder_invalid')
        python = ensure()
        install_vocoder()
        vocoder = installed()
        set_progress('extracting')
        with zipfile.ZipFile(archive) as z:
            info = z.getinfo('component-manifest.json')
            if info.file_size > 1_000_000:
                raise ValueError('m11_component_budget')
            raw = z.read(info)
            if hashlib.sha256(raw).hexdigest() != item['manifest_sha256']:
                raise ValueError('m09_vocoder_invalid')
            manifest = json.loads(raw)
            if manifest.get('schema') != 'ptb-shared-model/1' or manifest.get('runtime') != 'shared-pytorch':
                raise ValueError('m09_vocoder_invalid')
            base = root()
            no_links(base)
            base.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(base).free < item['installed_bytes'] + 64_000_000:
                raise ValueError('m11_component_disk_full')
            target = base / 'versions' / uuid4().hex[:16]
            no_links(target)
            target.mkdir(parents=True)
            records = manifest['files']
            if len(records) > 64 or sum(r['bytes'] for r in records) > 64_000_000:
                raise ValueError('m11_component_budget')
            for row in records:
                name = str(safe_name(row['path']))
                if not name.startswith(('models/', 'inference/scripts/')):
                    raise ValueError('m11_unsafe_path')
                member = z.getinfo(name)
                if member.file_size != row['bytes']:
                    raise ValueError('m11_archive_manifest_mismatch')
                data = z.read(member)
                if hashlib.sha256(data).hexdigest() != row['sha256']:
                    raise ValueError('m11_file_hash_mismatch')
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
        value = dict(
            schema='ptb-paper-cascade/1',
            research_root=str(target / 'inference'),
            sources={Path(r['path']).name: r['sha256'] for r in records if r['path'].startswith('inference/scripts/')},
            python=dict(path=str(python), sha256=digest(python), torch=manifest['training_torch']),
            amplitude=dict(path=str(target / 'models/amplitude.pt'), sha256=next(r['sha256'] for r in records if r['path'] == 'models/amplitude.pt'), step=manifest['amplitude_step']),
            nafnet=dict(path=str(target / 'models/nafnet.pt'), sha256=next(r['sha256'] for r in records if r['path'] == 'models/nafnet.pt'), step=manifest['nafnet_step']),
        )
        candidate = target / 'binding.json'
        atomic_json(candidate, value)
        set_progress('checking')
        # Preparation is called on an API thread. Scientific DLLs load only in the
        # selected inference child, including generation/validation of trial audio.
        trial = subprocess.run(
            [str(python), '-I', '-B', str(Path(__file__).with_name('paper_cascade_child.py')), str(candidate), str(vocoder), '--check'],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=240,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        if trial.returncode:
            (target / 'self-test-error.txt').write_bytes(trial.stderr[-8192:])
            raise ValueError('m09_vocoder_self_test_failed')
        if len(trial.stdout) > 4096:
            raise ValueError('m11_component_budget')
        try:
            result = json.loads(trial.stdout)
        except ValueError:
            raise ValueError('m09_vocoder_self_test_failed') from None
        if result != dict(success=True, samples=960, sample_rate=16000, amplitude_step=manifest['amplitude_step'], nafnet_step=manifest['nafnet_step']):
            raise ValueError('m09_vocoder_self_test_failed')
        destination = Path(os.environ['PTB_PAPER_CASCADE_CONFIG']) if 'PTB_PAPER_CASCADE_CONFIG' in os.environ else base / 'current.json'
        atomic_json(destination, value)
        set_progress('complete')
    except Exception:
        set_progress('failed')
        raise
    finally:
        _lock.release()
