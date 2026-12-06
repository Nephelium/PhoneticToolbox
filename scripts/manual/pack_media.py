"""Make compact, browser-readable manual media in a generated package only.

The editable project and its source WAV/PNG files are never changed.
"""
from __future__ import annotations

from io import BytesIO
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid


@lru_cache(maxsize=4)
def encoder_identity(kind: str) -> dict:
    if kind == 'image':
        import PIL
        from PIL import features
        return {'pillow': PIL.__version__, 'webp': features.version('webp')}
    if kind == 'audio':
        ffmpeg = shutil.which('ffmpeg')
        if not ffmpeg:
            raise RuntimeError('Compact manual media requires the existing FFmpeg executable')
        with Path(ffmpeg).open('rb') as stream:
            return {'ffmpegSha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
    return {}


def cache_key(asset: dict, source: Path, original_hash: str) -> str:
    # Changing this encoder implementation or its native codec invalidates reuse.
    recipe = {'source': original_hash, 'kind': asset['kind'], 'extension': source.suffix.lower(),
              'mime': asset.get('mime'), 'sampleRate': asset.get('sampleRate'),
              'channels': asset.get('channels'), 'encoder': encoder_identity(asset['kind']),
              'implementation': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def checked_cache_root(root: Path) -> Path:
    owned = Path(__file__).resolve().parents[2] / 'output'
    root = Path(root).absolute()
    if not root.resolve().is_relative_to(owned.resolve()):
        raise ValueError('Media cache must be inside project output')
    for path in (root, *root.parents):
        if is_link(path):
            raise ValueError('Media cache path is linked')
    root.mkdir(parents=True, exist_ok=True)
    return root


def is_link(path: Path) -> bool:
    return path.is_symlink() or (path.exists() and bool(getattr(path.lstat(), 'st_file_attributes', 0) & 0x400))


def package_asset(asset: dict, source: Path, output_root: Path, cache_root: Path | None = None) -> tuple[dict, dict]:
    original = source.read_bytes()
    original_hash = hashlib.sha256(original).hexdigest()
    if asset.get('sha256') != original_hash:
        raise ValueError('Manual source media hash changed: ' + str(asset.get('id')))
    kind = asset['kind']
    packed = original
    extension = source.suffix.lower()
    mime = asset.get('mime')
    cached = None
    if cache_root is not None:
        cache_root = checked_cache_root(cache_root)
        key = cache_key(asset, source, original_hash)
        record, blob = cache_root / (key + '.json'), cache_root / (key + '.bin')
        if any(is_link(p) for p in (record, blob)):
            raise ValueError('Media cache entry is linked')
        if record.exists():
            cached = json.loads(record.read_text('utf8'))
            packed = blob.read_bytes()
            if (cached['key'] != key or cached['sourceSha256'] != original_hash or
                    len(packed) != cached['size'] or hashlib.sha256(packed).hexdigest() != cached['sha256']):
                raise ValueError('Manual media cache identity mismatch')
            extension, mime = cached['extension'], cached['mime']
            if cached.get('audioMetadata'):
                asset.update(cached['audioMetadata'])
    if cached is None and kind == 'image' and extension in ('.png', '.jpg', '.jpeg'):
        from PIL import Image
        with Image.open(BytesIO(original)) as image:
            image.load()
            if image.mode not in ('RGB', 'RGBA'):
                has_alpha = 'A' in image.getbands() or 'transparency' in image.info
                image = image.convert('RGBA' if has_alpha else 'RGB')
            stream = BytesIO()
            if len(original) <= 32_768:
                image.save(stream, 'WEBP', lossless=True, method=6)
            else:
                image.save(stream, 'WEBP', quality=85, method=6)
            candidate = stream.getvalue()
        if len(candidate) < len(original):
            packed, extension, mime = candidate, '.webp', 'image/webp'
    elif cached is None and kind == 'audio' and extension == '.wav':
        ffmpeg = shutil.which('ffmpeg')
        if not ffmpeg:
            raise RuntimeError('Compact manual media requires the existing FFmpeg executable')
        sample_rate = int(asset.get('sampleRate') or 44100)
        sample_rate = sample_rate if 8000 <= sample_rate <= 48000 else 44100
        channels = min(2, max(1, int(asset.get('channels') or 1)))
        command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(source),
                   '-map', '0:a:0', '-vn', '-map_metadata', '-1', '-c:a', 'libmp3lame',
                   '-q:a', '2', '-ar', str(sample_rate), '-ac', str(channels), '-f', 'mp3', 'pipe:1']
        process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if process.returncode or not process.stdout:
            raise RuntimeError('Cannot encode manual example ' + str(asset.get('id')) + ': '
                               + process.stderr.decode('utf-8', 'replace')[-500:])
        if len(process.stdout) < len(original):
            packed, extension, mime = process.stdout, '.mp3', 'audio/mpeg'
            asset['sampleRate'], asset['channels'] = sample_rate, channels
    packed_hash = hashlib.sha256(packed).hexdigest()
    if cache_root is not None and cached is None:
        metadata = {'key': key, 'sourceSha256': original_hash, 'size': len(packed),
                    'sha256': packed_hash, 'extension': extension, 'mime': mime,
                    'audioMetadata': {k: asset[k] for k in ('sampleRate', 'channels') if k in asset} if kind == 'audio' else {}}
        # Blob first, manifest last; an interrupted first write is not a cache hit.
        for target, content in ((blob, packed), (record, (json.dumps(metadata) + '\n').encode())):
            temporary = target.with_name(target.name + '.' + uuid.uuid4().hex + '.tmp')
            temporary.write_bytes(content)
            os.replace(temporary, target)
    relative = 'assets/packed/' + hashlib.sha256((str(asset['id']) + original_hash).encode()).hexdigest()[:24] + extension
    destination = output_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() != packed_hash:
        raise ValueError('Compact media identity collision')
    if not destination.exists():
        destination.write_bytes(packed)
    asset['originalSha256'] = original_hash
    asset['path'], asset['sha256'] = relative, packed_hash
    if mime:
        asset['mime'] = mime
    return asset, {'id': asset['id'], 'sourceBytes': len(original), 'packageBytes': len(packed),
                   'sourceSha256': original_hash, 'packageSha256': packed_hash, 'mime': mime,
                   'cacheHit': cached is not None}


def _pack_ipa_blob(kind: str, source: Path, sample_rate: int, channels: int, cache_root: Path | None) -> tuple[str, bytes, bool]:
    original = source.read_bytes()
    original_hash = hashlib.sha256(original).hexdigest()
    if not source.name.startswith(original_hash + '.'):
        raise ValueError('IPA reference asset hash mismatch: ' + source.name)
    key = None
    record = blob = None
    if cache_root is not None:
        recipe = {'scope': 'm17-ipa/1', 'source': original_hash, 'kind': kind, 'extension': source.suffix.lower(),
                  'sampleRate': sample_rate, 'channels': channels, 'encoder': encoder_identity(kind),
                  'implementation': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        record, blob = cache_root / (key + '.json'), cache_root / (key + '.bin')
        if any(is_link(p) for p in (record, blob)):
            raise ValueError('IPA media cache entry is linked')
        if record.exists():
            cached = json.loads(record.read_text('utf8'))
            packed = blob.read_bytes()
            if (cached['key'] != key or cached['sourceSha256'] != original_hash or
                    len(packed) != cached['size'] or hashlib.sha256(packed).hexdigest() != cached['sha256']):
                raise ValueError('IPA media cache identity mismatch')
            return cached['sha256'] + cached['extension'], packed, True
    packed, extension = original, source.suffix.lower()
    if kind == 'audio' and extension == '.wav':
        ffmpeg = shutil.which('ffmpeg')
        if not ffmpeg:
            raise RuntimeError('Compact M17 reference media requires the existing FFmpeg executable')
        rate = sample_rate if 8000 <= sample_rate <= 48000 else 44100
        ch = min(2, max(1, channels))
        command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(source),
                   '-map', '0:a:0', '-vn', '-map_metadata', '-1', '-c:a', 'libmp3lame',
                   '-q:a', '2', '-ar', str(rate), '-ac', str(ch), '-f', 'mp3', 'pipe:1']
        process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if process.returncode or not process.stdout:
            raise RuntimeError('Cannot encode IPA reference audio ' + source.name + ': '
                               + process.stderr.decode('utf-8', 'replace')[-500:])
        if len(process.stdout) < len(original):
            packed, extension = process.stdout, '.mp3'
    elif kind == 'image' and extension == '.png':
        from PIL import Image
        with Image.open(BytesIO(original)) as image:
            image.load()
            mode = 'RGBA' if 'A' in image.getbands() or 'transparency' in image.info else 'RGB'
            converted = image.convert(mode)
            stream = BytesIO()
            converted.save(stream, 'WEBP', lossless=True, method=6, exact=True)
            candidate = stream.getvalue()
            with Image.open(BytesIO(candidate)) as restored:
                if restored.size != converted.size or restored.convert(mode).tobytes() != converted.tobytes():
                    raise ValueError('IPA spectrogram changed during lossless WebP encoding: ' + source.name)
        if len(candidate) < len(original):
            packed, extension = candidate, '.webp'
    packed_hash = hashlib.sha256(packed).hexdigest()
    if cache_root is not None and key is not None and record is not None and blob is not None:
        metadata = {'key': key, 'sourceSha256': original_hash, 'size': len(packed),
                    'sha256': packed_hash, 'extension': extension}
        for target_path, content in ((blob, packed), (record, (json.dumps(metadata) + '\n').encode())):
            temporary = target_path.with_name(target_path.name + '.' + uuid.uuid4().hex + '.tmp')
            temporary.write_bytes(content)
            os.replace(temporary, target_path)
    return packed_hash + extension, packed, False


def pack_ipa_reference_media(source: Path, target: Path, audit: Path, cache_root: Path | None = None) -> dict:
    """Compress M17 offline reference audio (MP3 q=2) and spectrograms (lossless WebP) in snapshot only."""
    from concurrent.futures import ThreadPoolExecutor

    source = Path(source).resolve()
    target = Path(target)
    if cache_root is not None:
        cache_root = checked_cache_root(Path(cache_root))
    index_path = source / 'index.json'
    index = json.loads(index_path.read_text('utf8'))
    if index.get('schema') not in (2, 3) or not isinstance(index.get('records'), list):
        raise ValueError('Invalid IPA reference index')
    target.mkdir(parents=True, exist_ok=True)
    out_files: dict[str, int] = {}

    def write_hashed(name: str, data: bytes) -> None:
        dest = target / name
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError('IPA packaged asset collision: ' + name)
        if not dest.exists():
            dest.write_bytes(data)
        out_files[name] = len(data)

    renderer = index.get('renderer')
    source_bytes = index_path.stat().st_size
    if renderer:
        renderer_path = source / renderer
        raw_renderer = renderer_path.read_bytes()
        if not renderer.startswith(hashlib.sha256(raw_renderer).hexdigest() + '.'):
            raise ValueError('IPA renderer hash mismatch')
        write_hashed(renderer, raw_renderer)
        source_bytes += len(raw_renderer)

    audio_jobs: dict[str, tuple[int, int]] = {}
    visual_sources: dict[str, dict] = {}
    image_jobs: set[str] = set()
    for row in index['records']:
        audio_jobs.setdefault(row['audio'], (int(row.get('sampleRate') or 44100), int(row.get('channels') or 1)))
        vname = row['visual']
        if vname not in visual_sources:
            vraw = (source / vname).read_bytes()
            if not vname.startswith(hashlib.sha256(vraw).hexdigest() + '.'):
                raise ValueError('IPA visual hash mismatch: ' + vname)
            source_bytes += len(vraw)
            vdata = json.loads(vraw)
            visual_sources[vname] = vdata
            image_jobs.add(vdata['spectrogram'])

    for name in audio_jobs:
        source_bytes += (source / name).stat().st_size
    for name in image_jobs:
        source_bytes += (source / name).stat().st_size

    workers = min(8, max(1, os.cpu_count() or 4))
    audio_map: dict[str, str] = {}
    image_map: dict[str, str] = {}
    cache_hits = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        audio_futs = {name: pool.submit(_pack_ipa_blob, 'audio', source / name, sr, ch, cache_root)
                      for name, (sr, ch) in sorted(audio_jobs.items())}
        image_futs = {name: pool.submit(_pack_ipa_blob, 'image', source / name, 0, 0, cache_root)
                      for name in sorted(image_jobs)}
        for name, fut in audio_futs.items():
            packed_name, packed_bytes, hit = fut.result()
            write_hashed(packed_name, packed_bytes)
            audio_map[name] = packed_name
            cache_hits += int(hit)
        for name, fut in image_futs.items():
            packed_name, packed_bytes, hit = fut.result()
            write_hashed(packed_name, packed_bytes)
            image_map[name] = packed_name
            cache_hits += int(hit)

    visual_map: dict[str, str] = {}
    for vname, vdata in sorted(visual_sources.items()):
        updated = dict(vdata, spectrogram=image_map[vdata['spectrogram']])
        encoded = json.dumps(updated, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf8')
        new_name = hashlib.sha256(encoded).hexdigest() + '.json'
        write_hashed(new_name, encoded)
        visual_map[vname] = new_name

    new_records = [dict(row, audio=audio_map[row['audio']], visual=visual_map[row['visual']]) for row in index['records']]
    new_index = dict(index, records=new_records, files=out_files)
    index_bytes = json.dumps(new_index, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf8')
    (target / 'index.json').write_bytes(index_bytes)
    package_bytes = sum(out_files.values()) + len(index_bytes)
    report = {
        'policy': 'Source IPA WAV/PNG snapshot preserved; package snapshot encodes MP3 (-q:a 2) audio and lossless WebP spectrograms',
        'records': len(new_records),
        'audioFiles': len(audio_map),
        'spectrogramFiles': len(image_map),
        'sourceBytes': source_bytes,
        'packageBytes': package_bytes,
        'savedBytes': source_bytes - package_bytes,
        'cacheHits': cache_hits,
    }
    audit.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', 'utf8')
    return report
