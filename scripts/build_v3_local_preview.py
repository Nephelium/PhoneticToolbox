"""Build a local EXE and retire older owned build folders after success."""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from build_artifacts import build_workspace

ROOT = Path(__file__).resolve().parents[1]


def pack_icon_sheets(source, target, audit):
    from PIL import Image

    icons = source / 'app-icons'
    catalog_path = icons / 'catalog.json'
    if not catalog_path.is_file():
        return
    catalog = json.loads(catalog_path.read_text('utf8'))
    rectangles = {}
    for entry in catalog['icons']:
        rectangles.setdefault(entry['sheet'], []).append(entry['rect'])
    paths = {}
    records = []
    sheets = target / 'app-icons/sheets'
    sheets.mkdir(parents=True)
    padding = 3  # Preserve neighboring samples for Qt and canvas interpolation.
    for name, rects in sorted(rectangles.items()):
        path = Path(name)
        if path.name != name or path.suffix.lower() != '.png':
            raise ValueError('Unexpected application icon sheet: ' + name)
        original = (icons / 'sheets' / name).read_bytes()
        with Image.open(BytesIO(original)) as image:
            mode = 'RGBA' if 'A' in image.getbands() or 'transparency' in image.info else 'RGB'
            pixels = image.convert(mode)
            used = Image.new(mode, image.size)
            for x, y, width, height in rects:
                if not (0 <= x < x + width <= image.width and 0 <= y < y + height <= image.height):
                    raise ValueError('Icon crop is outside its source sheet: ' + name)
                box = (max(0, x - padding), max(0, y - padding),
                       min(image.width, x + width + padding), min(image.height, y + height + padding))
                used.paste(pixels.crop(box), box[:2])
            encoded = BytesIO()
            used.save(encoded, 'WEBP', lossless=True, method=6, exact=True, **{
                key: image.info[key] for key in ('icc_profile', 'exif', 'xmp') if key in image.info
            })
            packed = encoded.getvalue()
            with Image.open(BytesIO(packed)) as restored:
                if restored.size != used.size or restored.convert(mode).tobytes() != used.tobytes():
                    raise ValueError('Icon sheet changed during lossless encoding: ' + name)
        packed_name = path.with_suffix('.webp').name
        if len(packed) >= len(original):
            packed_name, packed = name, original
        (sheets / packed_name).write_bytes(packed)
        paths[name] = packed_name
        records.append(dict(source=name, sourceBytes=len(original), sourceSha256=hashlib.sha256(original).hexdigest(),
                            rectangles=rects, packed=packed_name, bytes=len(packed), sha256=hashlib.sha256(packed).hexdigest()))
    for entry in catalog['icons']:
        entry['sheet'] = paths[entry['sheet']]
    (sheets.parent / 'catalog.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + '\n', 'utf8')
    omitted = sorted(p.name for p in (icons / 'sheets').iterdir() if p.is_file() and p.name not in paths)
    audit.write_text(json.dumps(dict(paddingPixels=padding, sheets=records, unreferenced=omitted), indent=2) + '\n', 'utf8')


def copy_runtime_frontend(source, target, audit, optimize_media=False, media_cache=None):
    """Freeze current chapters and only the media they actually use."""
    from release_content_policy import external_frontend_data

    def ignore(folder, names):
        path = Path(folder)
        if path == source:
            skip = [name for name in names if name == 'manual' or external_frontend_data(name)]
            if optimize_media and 'ipa-reference-media' in names and (source / 'ipa-reference-media/index.json').is_file():
                skip.append('ipa-reference-media')
            return skip
        if optimize_media and path == source / 'app-icons' and 'catalog.json' in names:
            return ['sheets']
        return []

    shutil.copytree(source, target, ignore=ignore)
    if optimize_media:
        pack_icon_sheets(source, target, audit.with_name('icon-package-selection.json'))
        if (source / 'ipa-reference-media/index.json').is_file():
            sys.path.insert(0, str(ROOT / 'scripts/manual'))
            from pack_media import pack_ipa_reference_media
            ipa_cache = Path(media_cache).parent / 'ipa-media' if media_cache is not None else None
            pack_ipa_reference_media(source / 'ipa-reference-media', target / 'ipa-reference-media',
                                     audit.with_name('ipa-media-package-selection.json'), cache_root=ipa_cache)
    manual = source / 'manual'
    project = json.loads((manual / 'project.json').read_text('utf8'))
    downloads = manual / 'language-packs.json'
    if not downloads.resolve().is_relative_to(manual.resolve()):
        raise ValueError('Manual download manifest path escape')
    download_bytes = downloads.read_bytes()
    download_manifest = json.loads(download_bytes)
    if not isinstance(download_manifest, dict) or download_manifest.get('schemaVersion') != 'ptb-manual-downloads/1' or not isinstance(download_manifest.get('packs'), list):
        raise ValueError('Invalid generated manual download manifest')
    used = set()
    def visit(value):
        if isinstance(value, dict):
            if isinstance(value.get('assetId'), str):
                used.add(value['assetId'])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    selected = target / 'manual'
    selected.mkdir()
    for chapter in project['chapters']:
        relative = chapter['path']
        path = manual / relative
        if not path.resolve().is_relative_to(manual.resolve()):
            raise ValueError('Manual chapter path escape')
        visit(json.loads(path.read_text('utf8'))['body'])
        destination = selected / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    assets = [row for row in project['assets'] if row['id'] in used]
    if {row['id'] for row in assets} != used:
        raise ValueError('Referenced manual asset is missing')
    packaging = []
    if optimize_media:
        sys.path.insert(0, str(ROOT / 'scripts/manual'))
        from pack_media import package_asset
    compacted = {}
    for row in assets:
        path = manual / row['path']
        if not path.resolve().is_relative_to(manual.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Manual asset identity mismatch')
        if optimize_media:
            key = (row['sha256'], row['kind'], path.suffix.lower(), row.get('mime'),
                   row.get('sampleRate'), row.get('channels'))
            if key in compacted:
                fields, prior = compacted[key]
                row.update(fields)
                item = {**prior, 'id': row['id'], 'deduplicated': True}
            else:
                _, item = package_asset(row, path, selected, cache_root=media_cache)
                fields = {name: row[name] for name in ('originalSha256', 'path', 'sha256', 'mime', 'sampleRate', 'channels') if name in row}
                compacted[key] = (fields, item)
            packaging.append(item)
        else:
            destination = selected / row['path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
    original_count = len(project['assets'])
    project['assets'] = assets
    (selected / 'language-packs.json').write_bytes(download_bytes)
    (selected / 'project.json').write_text(json.dumps(project, ensure_ascii=False, indent=2) + '\n', 'utf8')
    audit.write_text(json.dumps(dict(policy='Editable source media preserved; package includes referenced media only and optional compact derivatives',
                                   registered=original_count, included=len(assets),
                                   sourceBytes=sum(item['sourceBytes'] for item in packaging) if optimize_media else sum((manual / row['path']).stat().st_size for row in assets),
                                   includedBytes=sum((selected / relative).stat().st_size for relative in {row['path'] for row in assets}),
                                   uniqueMediaFiles=len({row['path'] for row in assets}),
                                   deduplicatedAssets=len(assets)-len({row['path'] for row in assets}),
                                   optimized=optimize_media, media=packaging), indent=2) + '\n', 'utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='PhoneticToolbox-v3-LocalPreview-20260927')
    parser.add_argument('--lean-qt', action='store_true',
                        help='Widgets/WebEngine build without unused QML plugins, debug resources or extra WebEngine locales')
    parser.add_argument('--defer-cleanup', action='store_true', help='Keep the comparison build until final-byte startup/acceptance checks finish')
    parser.add_argument('--runtime-stage',type=Path,
                        help='Build a distributable onedir package with inventoried independent runtimes')
    parser.add_argument('--compact-onefile', action='store_true',
                        help='True one-file release with opaque compressed EGG/M05 runtimes and no bundled MFA')
    parser.add_argument('--persistent-cache', action='store_true',
                        help='Retain verified runtime files across launches and reuse unchanged components across versions')
    parser.add_argument('--runtime-archive-cache', type=Path,
                        help='Reuse an owned previously checksummed archive of the identical runtime stage')
    parser.add_argument('--runtime-bundle-cache', type=Path,
                        help='Reuse a completed compact build snapshot without expanding its scientific runtimes')
    parser.add_argument('--host-archive-cache', type=Path,
                        help='Reuse an owned host archive when all analyzed native inputs still match')
    parser.add_argument('--frontend-dist', type=Path,
                        help='Use a freshly generated frontend in an owned output directory')
    parser.add_argument('--manual-media-cache', type=Path,
                        help='Reuse compact manual derivatives only after source/encoder/content identity checks')
    options = parser.parse_args()
    # Every compact distribution uses the shared persistent launcher, even if
    # a caller omits the historical opt-in flag. Future releases inherit the
    # same integrity checks, startup card and workbench-ready handshake.
    if options.compact_onefile:options.persistent_cache=True
    if options.persistent_cache and not options.compact_onefile:
        parser.error('Persistent startup cache requires --compact-onefile')
    if options.runtime_stage and options.runtime_bundle_cache:
        parser.error('Choose a runtime stage or a completed compact snapshot')
    if options.runtime_bundle_cache and not options.compact_onefile:
        parser.error('A compact snapshot requires --compact-onefile')
    if options.compact_onefile and (not (options.runtime_stage or options.runtime_bundle_cache) or not options.lean_qt):
        parser.error('The compact release requires an inventoried runtime stage and lean Qt')
    name = options.name
    if not name.replace('-', '').replace('_', '').isalnum():
        raise ValueError('Use a plain artifact name')
    destination = ROOT / 'dist' / name
    work = ROOT / 'output' / ('build-' + name)
    if destination.exists() or work.exists():
        raise ValueError('Choose a new name; existing artifacts are retained')
    frontend_dist = (options.frontend_dist or ROOT / 'frontend/dist').resolve()
    if frontend_dist != (ROOT / 'frontend/dist').resolve() and not frontend_dist.is_relative_to(ROOT / 'output'):
        raise ValueError('Frontend input must be the shared dist or an owned output directory')
    if sys.platform != 'win32' or not (frontend_dist / 'index.html').is_file():
        raise ValueError('Windows and a built frontend are required')
    # A Python schema check alone does not prove that the actual reader accepts
    # exported editor attributes. Fail before spending time on native archives.
    subprocess.run([sys.executable, '-B', str(ROOT/'scripts/sync_versions.py'), '--check'], cwd=ROOT, check=True)
    subprocess.run(['node',str(ROOT/'frontend/scripts/verify-manual-runtime.mjs'),
                    str(frontend_dist/'manual')],cwd=ROOT,check=True)
    work.mkdir(parents=True)
    with build_workspace(work, 'build'):
        snapshot = work / 'snapshot'
        snapshot.mkdir()
        runtime_stage=options.runtime_stage.resolve() if options.runtime_stage else None
        bundle_cache=options.runtime_bundle_cache.resolve() if options.runtime_bundle_cache else None
        distributable=bool(runtime_stage or bundle_cache)
        if bundle_cache:
            if not bundle_cache.is_relative_to(ROOT / 'output'):
                raise ValueError('Compact snapshot must be an owned build output')
            cached_manifest=json.loads((bundle_cache / 'desktop-bundle.json').read_text('utf8'))
            if (not cached_manifest.get('portable') or cached_manifest.get('schema') != 'desktop-bundle/1' or
                    set(cached_manifest['runtimes']) != {'PTB_EGG_PYTHON', 'PTB_M05_PYTHON'} or cached_manifest.get('mfa')):
                raise ValueError('Expected a completed compact snapshot without MFA')
            cached_archive=bundle_cache / 'runtime-archive'
            from release_content_policy import assert_dependency_policy
            assert_dependency_policy(json.loads((cached_archive / 'runtime-files.json').read_text('utf8'))['files'])
            descriptor=cached_manifest['runtimeArchive']
            for filename, expected in (('runtime-payload.tar.xz', descriptor['sha256']),
                                       ('runtime-files.json', descriptor['manifestSha256'])):
                with (cached_archive / filename).open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                        raise ValueError('Cached scientific archive identity differs')
            shutil.copytree(cached_archive, snapshot / 'runtime-archive')
            sys.path.insert(0, str(ROOT / 'release'))
            from lossless_xz import repack
            descriptor = repack(snapshot / 'runtime-archive/runtime-payload.tar.xz', descriptor,
                                cache_root=ROOT / 'output/cache/lossless-xz')
        if options.host_archive_cache:
            host_cache=options.host_archive_cache.resolve()
            if not options.compact_onefile or not host_cache.is_relative_to(ROOT / 'output'):
                raise ValueError('Host cache must be an owned compact build output')
            shutil.copytree(host_cache, work / 'host-archive')
        if runtime_stage is not None:
            if not runtime_stage.is_relative_to(ROOT/'output/release-staging') or not (runtime_stage/'stage-report.json').is_file():
                raise ValueError('Expected an inventoried owned runtime stage')
            stage_report=json.loads((runtime_stage/'stage-report.json').read_text('utf8'))
            if not stage_report.get('success') or any(
                    stage_report['runtimes'][key].get('import_returncode') != 0 or
                    not stage_report['runtimes'][key].get('functional_comparison_passed') for key in ('egg','m05')):
                raise ValueError('Runtime stage did not pass exact scientific/media comparisons')
        # Analysis and real-file workers must consume exactly the same code.
        from source_snapshot import freeze, import_paths, validate
        freeze(ROOT, snapshot)
        from source_snapshot import identity
        single_inputs = ('release/version.json', 'third_party/source-registry.json',
                         'resources/research/reaper.exe',
                         'tests/fixtures/m14/public.xlsx', 'tests/fixtures/m03/EGG-SYN-PCM16.npz')
        for relative in single_inputs:
            source, target = ROOT / relative, snapshot / relative
            expected = identity(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if identity(source) != expected or identity(target) != expected:
                raise RuntimeError('Build input changed while snapshotting: ' + relative)
        runtimes = {
            'PTB_EGG_PYTHON': str(ROOT / '.venv/m03-compatible/python.exe'),
            'PTB_M05_PYTHON': str(ROOT / '.venv/m05/Scripts/python.exe'),
        }
        mfa_root = ROOT / 'output/m11c-028b881d'
        if (mfa_root / 'registry.json').is_file():
            runtimes['PTB_M11_COMPONENT_ROOT'] = str(mfa_root)
        config = dict(kind='distributable-preview' if distributable else 'local-only-preview', source_commit=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), runtimes=runtimes,
            portable=distributable, modules='M01-M19; per-module validation remains separate',
            bundle_profile='widgets-webengine-zh-en/1' if options.lean_qt else 'full/1')
        if distributable:
            bindings=(cached_manifest['runtimes'] if bundle_cache else
                      {key:dict(path='runtimes/'+folder+'/python.exe',sha256=stage_report['runtimes'][folder]['sha256'])
                       for key,folder in (('PTB_EGG_PYTHON','egg'),('PTB_M05_PYTHON','m05'))})
            manifest=dict(schema='desktop-bundle/1',portable=True,platform='win32',architecture='x86_64',
                          version=json.loads((snapshot/'release/version.json').read_text('utf8'))['frontend_version'],
                          runtimes=bindings)
            if options.compact_onefile:
                sys.path.insert(0, str(ROOT / 'release'))
                from compact_payload import prepare
                cache = options.runtime_archive_cache.resolve() if options.runtime_archive_cache else None
                if cache and not cache.is_relative_to(ROOT / 'output'):
                    raise ValueError('Runtime archive cache must be an owned build output')
                manifest['runtimeArchive'] = (descriptor if bundle_cache else
                                              prepare(runtime_stage, snapshot / 'runtime-archive', cache))
                config['bundle_profile'] = 'compact-onefile-no-mfa/1'
                config['mfa'] = dict(bundled=False, environment='user-configured external environment', models='not_bundled')
            else:
                manifest['mfa'] = dict(registry='runtimes/mfa/registry-bundled.json',
                                      sha256=hashlib.sha256((runtime_stage/'mfa/registry-bundled.json').read_bytes()).hexdigest())
            (snapshot/'desktop-bundle.json').write_text(json.dumps(manifest,indent=2),'utf8')
            config['runtimes']=bindings
        else:(snapshot / 'local-preview.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        frozen_name='PhoneticToolbox' if distributable else name
        onedir = bool(runtime_stage) and not options.compact_onefile
        frozen_dist = work / 'frozen' if options.persistent_cache else destination
        args = [sys.executable, '-m', 'PyInstaller', '--noconfirm', '--onedir' if onedir or options.persistent_cache else '--onefile', '--windowed',
                '--name', frozen_name, '--distpath', str(frozen_dist), '--workpath', str(work / 'pyinstaller'),
                '--specpath', str(work)]
        if options.lean_qt:
            # Snapshot the policy too, so the resulting artifact remains auditable.
            hooks = snapshot / 'bundle-hooks'
            shutil.copytree(ROOT / 'scripts/bundle_hooks', hooks)
            args += ['--additional-hooks-dir', str(hooks)]
        for source_path in import_paths(snapshot):
            args += ['--paths', source_path]
        # Another module can rebuild frontend/dist while PyInstaller is analyzing.
        # Freeze data before analysis, just as we freeze the scientific source above.
        from release_content_policy import exclusion
        data = []
        excluded_data = []
        for relative in ('frontend/dist', 'resources/vocal_tract', 'resources/m05', 'resources/neural',
                         'contracts', 'backend/migrations', 'docs/manual', 'third_party/licenses'):
            source, target = ROOT / relative, snapshot / relative
            if relative == 'frontend/dist':
                source = frontend_dist
            reason = exclusion(relative)
            if reason:
                excluded_data.extend(dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size, reason=reason)
                                     for p in sorted(source.rglob('*')) if p.is_file())
                continue
            if options.compact_onefile and relative == 'frontend/dist':
                copy_runtime_frontend(source, target, work / 'manual-package-selection.json', optimize_media=True,
                                      media_cache=options.manual_media_cache)
                data.append((target, relative))
                continue
            shutil.copytree(source, target)
            expected = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in source.rglob('*') if p.is_file()}
            copied = {p.relative_to(target).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in target.rglob('*') if p.is_file()}
            if expected != copied:
                raise RuntimeError('Build input changed while snapshotting: ' + relative)
            if relative == 'contracts':
                for path in sorted(target.rglob('*')):
                    if not path.is_file():
                        continue
                    packaged_path = path.relative_to(snapshot).as_posix()
                    reason = exclusion(packaged_path)
                    if reason:
                        excluded_data.append(dict(path=packaged_path, bytes=path.stat().st_size, reason=reason))
                    else:
                        data.append((path, str(Path(packaged_path).parent)))
            else:
                data.append((target, relative))
        (work / 'runtime-data-exclusions.json').write_text(json.dumps(excluded_data, indent=2) + '\n', 'utf8')
        data += [(snapshot / r, r) for r in ('backend/src', 'desktop/src', 'packages/phonetic_core/src')]
        if options.compact_onefile:
            data += [(snapshot / 'runtime-archive' / filename, '.') for filename in ('runtime-payload.tar.xz', 'runtime-files.json')]
            # Reuse only runtime bytes, never an older verification entry point.
            from prepare_lean_runtimes import PROBE
            (snapshot / 'runtime-probe.py').write_text(PROBE, encoding='utf-8')
            data.append((snapshot / 'runtime-probe.py', 'preview-fixtures'))
        # Match the default selected artwork in the frozen frontend catalog.
        import importlib.util
        icon_spec = importlib.util.spec_from_file_location('ptb_build_icon', snapshot / 'desktop/src/ptb_desktop/app_icon.py')
        icon_module = importlib.util.module_from_spec(icon_spec)
        icon_spec.loader.exec_module(icon_module)
        icon_source = snapshot / 'frontend/dist'
        icon_target = snapshot / 'PhoneticToolbox-v3.ico'
        icon_module.write_windows_icon(icon_source, icon_target)
        args += ['--icon', str(icon_target)]
        from windows_version_resource import write_version_resource
        args += ['--version-file', str(write_version_resource(snapshot))]
        data += [(snapshot / ('desktop-bundle.json' if distributable else 'local-preview.json'), '.'),
                 (snapshot / 'source-snapshot.json', '.'),
                 (snapshot/'release/version.json','release'),
                 (snapshot / 'third_party/source-registry.json', 'third_party'),
                 (snapshot / 'resources/research/reaper.exe', 'resources/research'),
                 (snapshot / 'tests/fixtures/m14/public.xlsx', 'preview-fixtures'),
                 (snapshot / 'tests/fixtures/m03/EGG-SYN-PCM16.npz', 'preview-fixtures')]
        # Scientific runtimes are copied AFTER PyInstaller. Even --add-data makes
        # PyInstaller inspect PE dependencies and can substitute MFA's older Qt DLLs
        # into the host. These independent process payloads must stay opaque here.
        # The M17 help embeds these texts; retain standalone license files as well.
        for filename in ('OFL-PTBIPAPlus.txt', 'OFL-Noto.txt'):
            target = snapshot / 'ipa-plus-licenses' / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / 'frontend/src/assets/ipa-plus' / filename, target)
            data.append((target, 'third_party/licenses/ipa-plus'))
        for source, target in data:
            args += ['--add-data', str(source) + ';' + target]
        for package in ('ptb_worker', 'ptb_api', 'ptb_desktop', 'phonetic_core', 'uvicorn'):
            args += ['--collect-submodules', package]
        # Installed wheels can lag behind the checkout. Fixed child names and
        # namespace packages must be analyzed from this exact source snapshot.
        for relative in ('backend/src', 'desktop/src', 'packages/phonetic_core/src'):
            source_root = snapshot / relative
            for source in sorted(source_root.rglob('*.py')):
                parts = list(source.relative_to(source_root).with_suffix('').parts)
                if any(part.endswith('.egg-info') for part in parts):
                    continue
                # Executed as runner.py by the separately downloaded CPU
                # component. Analyzing it here would pull Torch into the app.
                if parts == ['ptb_worker', 'vocoder_child']:
                    continue
                if parts[-1] == '__init__':
                    parts.pop()
                if parts:
                    args += ['--hidden-import', '.'.join(parts)]
        args += ['--collect-submodules', 'docx']
        for package in ('phonetic-core', 'ptb-api', 'ptb-desktop', 'numpy', 'scipy',
                        'praat-parselmouth', 'pandas', 'soundfile', 'python-docx', 'openpyxl', 'xlrd'):
            args += ['--copy-metadata', package]
        from m11_bundle import arguments
        args += arguments(snapshot)
        args += ['--collect-all', '_sounddevice_data', '--collect-data', 'docx',
                 '--hidden-import', '_cffi_backend', '--hidden-import', 'xlrd', '--exclude-module', 'matplotlib',
                 '--exclude-module', 'ptb_worker.vocoder_child', '--exclude-module', 'torch', '--exclude-module', 'torchaudio',
                 '--exclude-module', 'IPython', str(snapshot / 'scripts/v3_local_preview_entry.py')]
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join(import_paths(snapshot))
        env['PYTHONNOUSERSITE'] = '1'
        env.pop('PYTHONHOME', None)
        if options.lean_qt:
            env['PTB_BUNDLE_AUDIT_DIR'] = str(work)
        windows = Path(env.get('SystemRoot', 'C:/Windows'))
        env['PATH'] = os.pathsep.join(map(str, (Path(sys.executable).parent, Path(sys.base_prefix),
                                              windows / 'System32', windows)))
        validate(snapshot)
        with (work / 'build.log').open('wb') as log:
            if options.compact_onefile:
                hook = 'persistent_cache_runtime.py' if options.persistent_cache else 'compact_host_runtime.py'
                args[-1:-1] = ['--runtime-hook', str(snapshot / 'bundle-hooks' / hook)]
                spec_args = args[4:]
                filtered = []
                i = 0
                while i < len(spec_args):
                    item = spec_args[i]
                    if item == '--noconfirm':
                        i += 1; continue
                    if item in ('--distpath', '--workpath'):
                        i += 2; continue
                    filtered.append(item); i += 1
                subprocess.run([sys.executable, '-m', 'PyInstaller.utils.cliutils.makespec', *filtered],
                               cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                spec = work / (frozen_name + '.spec')
                contents = spec.read_text('utf8')
                insertion = ('import sys\nsys.path.insert(0, ' + repr(str(ROOT / 'release')) +
                             ')\nfrom compact_host import pack\npack(a, ' + repr(str(work / 'host-archive')) +
                             ', runtime_archive=' + repr(str(snapshot / 'runtime-archive')) +
                             ', application_native=' + repr(options.persistent_cache) + ')\n')
                if contents.count('pyz = PYZ(a.pure)') != 1:
                    raise RuntimeError('Unexpected PyInstaller spec structure')
                spec.write_text(contents.replace('pyz = PYZ(a.pure)', insertion + 'pyz = PYZ(a.pure)'), 'utf8')
                args = [sys.executable, '-m', 'PyInstaller', '--noconfirm', '--distpath', str(frozen_dist),
                        '--workpath', str(work / 'pyinstaller'), str(spec)]
            subprocess.run(args, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        validate(snapshot)
        package=destination/frozen_name if onedir else destination
        exe = package / (frozen_name + '.exe')
        if options.persistent_cache:
            package.mkdir(parents=True,exist_ok=False)
            from cached_launcher import build as build_cached_launcher
            build_cached_launcher(frozen_dist/frozen_name,exe,work,snapshot,work/'host-archive',env=env)
            config['startup_cache']='content-addressed/1'
        if onedir:
            import importlib.util
            qt_package=Path(next(iter(importlib.util.find_spec('PyQt6').submodule_search_locations)))
            qt_bin=qt_package/'Qt6/bin'
            qt_hashes={}
            for binary in (package/'_internal').glob('Qt6*.dll'):
                original=qt_bin/binary.name
                actual=hashlib.sha256(binary.read_bytes()).hexdigest()
                if not original.is_file() or actual!=hashlib.sha256(original.read_bytes()).hexdigest():
                    raise RuntimeError('Host Qt library did not come from the reviewed host environment: '+binary.name)
                qt_hashes[binary.name]=actual
            (work/'host-qt-identity.json').write_text(json.dumps(qt_hashes,indent=2)+'\n','utf8')
            for folder in ('egg','m05','mfa'):
                shutil.copytree(runtime_stage/folder,package/'_internal/runtimes'/folder)
            (work/'runtime-payload-policy.json').write_text(json.dumps(dict(
                policy='Independent runtimes copied after host dependency analysis',
                runtimes=['egg','m05','mfa'],hostQt=qt_hashes),indent=2)+'\n','utf8')
            (package/'application.json').write_text(json.dumps(dict(schema='ptb-desktop-release/1',
                version=manifest['version'],entry='PhoneticToolbox.exe'),indent=2)+'\n','utf8')
        if options.compact_onefile:
            if exe.stat().st_size > 500_000_000:
                raise RuntimeError('Compact EXE exceeds the authorized 500 MB size limit: ' + str(exe.stat().st_size))
            # Public download name; installer/update layouts keep their stable entry.
            published_exe = package / 'PhoneticToolbox-windows-x64.exe'
            exe.rename(published_exe)
            exe = published_exe
            (package / 'application.json').write_text(json.dumps(dict(schema='ptb-desktop-release/1',
                version=manifest['version'], entry='PhoneticToolbox.exe', layout='onefile/1',
                executable=dict(size=exe.stat().st_size, sha256=hashlib.sha256(exe.read_bytes()).hexdigest())), indent=2) + '\n', 'utf8')
        metadata = config | dict(source_snapshot_sha256=hashlib.sha256((snapshot/'source-snapshot.json').read_bytes()).hexdigest(),
                                  exe=exe.name, bytes=exe.stat().st_size,
                                  sha256=hashlib.sha256(exe.read_bytes()).hexdigest())
        (destination / 'build-info.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print(json.dumps(metadata), flush=True)
        if not options.defer_cleanup:
            subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                            str(ROOT / 'release/cleanup_old_builds.ps1'), '-KeepBuild', str(destination)],
                           cwd=ROOT, check=True)

if __name__ == '__main__':
    main()
