"""Build an opaque, byte-preserving archive for the two scientific processes."""
import hashlib
import json
from pathlib import Path
import tarfile
import sys
from lossless_xz import PROFILE, tar_writer, repack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from release_content_policy import assert_dependency_policy


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(stage, destination, cache=None):
    stage, destination = Path(stage), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    files = {}
    sources = {}
    for runtime in ('egg', 'm05'):
        for path in sorted((stage / runtime).rglob('*')):
            if path.is_symlink() or getattr(path.lstat(), 'st_file_attributes', 0) & 0x400:
                raise ValueError('Runtime stage contains a link')
            if not path.is_file():
                continue
            relative = 'runtimes/' + path.relative_to(stage).as_posix()
            files[relative] = dict(size=path.stat().st_size, sha256=digest(path))
            sources[relative] = path
    if not files or len(files) > 20000 or sum(row['size'] for row in files.values()) > 2 * 1024**3:
        raise ValueError('Scientific runtime payload exceeds its reviewed budget')
    assert_dependency_policy(files)
    selection_path = stage / 'selection-manifest.json'
    if selection_path.is_file():
        selection = json.loads(selection_path.read_text('utf8'))
        compared = {}
        for runtime in selection['runtimes']:
            for row in runtime['selected'] + runtime.get('supplemental_notices', []):
                compared['runtimes/' + runtime['runtime'] + '/' + row['path']] = dict(size=row['size'], sha256=row['sha256'])
        if files != compared:
            raise ValueError('Runtime stage changed after its scientific/media comparison')
    else:
        raise ValueError('Runtime stage requires an exact compared selection manifest')
    manifest = destination / 'runtime-files.json'
    manifest.write_text(json.dumps(dict(schema='ptb-runtime-files/1', files=files), indent=2) + '\n', 'utf8')
    archive = destination / 'runtime-payload.tar.xz'
    if cache is not None:
        import shutil
        cache = Path(cache)
        descriptor = json.loads((cache.parent / 'desktop-bundle.json').read_text('utf8'))['runtimeArchive']
        previous = json.loads((cache / 'runtime-files.json').read_text('utf8'))
        if previous != dict(schema='ptb-runtime-files/1', files=files) or digest(cache / archive.name) != descriptor['sha256']:
            raise ValueError('Cached runtime archive differs from the selected stage')
        shutil.copyfile(cache / archive.name, archive)
        return repack(archive, descriptor)
    # Identical files from the isolated environments are neighbours in the solid
    # stream. Preserve both paths and every original byte; do not merge versions.
    with tar_writer(archive) as output:
        for relative in sorted(files, key=lambda p: (files[p]['sha256'], p)):
            info = output.gettarinfo(str(sources[relative]), arcname=relative)
            info.uid = info.gid = 0
            info.uname = info.gname = ''
            info.mtime = 0
            with sources[relative].open('rb') as stream:
                output.addfile(info, stream)
    return dict(schema='ptb-runtime-archive/1', archive=archive.name,
                compression=PROFILE,
                size=archive.stat().st_size, sha256=digest(archive),
                manifest=manifest.name, manifestSha256=digest(manifest),
                expandedBytes=sum(row['size'] for row in files.values()), files=len(files))
