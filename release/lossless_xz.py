"""Byte-preserving XZ encoding for Windows x86 native payloads."""
import hashlib
import json
import lzma
import os
from pathlib import Path
import shutil
import uuid
import tarfile
from contextlib import contextmanager

PROFILE = 'xz-x86-lzma2-9e/1'


def filters():
    return [{'id': lzma.FILTER_X86}, {'id': lzma.FILTER_LZMA2, 'preset': 9 | lzma.PRESET_EXTREME}]


@contextmanager
def tar_writer(path):
    # Python 3.11 tarfile.xzopen accepts preset, but not LZMA filters.
    with lzma.open(path, 'wb', filters=filters()) as encoded:
        with tarfile.open(fileobj=encoded, mode='w') as archive:
            yield archive


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def decoded_identity(path):
    value = hashlib.sha256()
    size = 0
    with lzma.open(path, 'rb') as stream:
        while block := stream.read(1024 * 1024):
            value.update(block)
            size += len(block)
    return size, value.hexdigest()


def repack(path, descriptor, *, cache_root=None):
    """Only replace a checked build-local copy after exact decoded comparison."""
    path = Path(path)
    if path.is_symlink() or path.stat().st_size != descriptor['size'] or digest(path) != descriptor['sha256']:
        raise ValueError('XZ source identity changed')
    if descriptor.get('compression') == PROFILE:
        return descriptor
    original = decoded_identity(path)
    cache = Path(cache_root) / (descriptor['sha256'] + '-x86-9e.tar.xz') if cache_root else None
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    try:
        if cache is not None and cache.is_file() and not cache.is_symlink():
            # A cache receipt never substitutes for comparing decoded bytes.
            if decoded_identity(cache) != original:
                raise ValueError('XZ cached decoded bytes differ')
            shutil.copyfile(cache, temporary)
        else:
            with lzma.open(path, 'rb') as source, lzma.open(temporary, 'wb', filters=filters()) as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
        if decoded_identity(temporary) != original:
            raise ValueError('XZ encoding changed decoded bytes')
        result = dict(descriptor, size=temporary.stat().st_size, sha256=digest(temporary),
                      compression=PROFILE, decodedTarBytes=original[0], decodedTarSha256=original[1])
        os.replace(temporary, path)
        if cache is not None and not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, cache)
        path.with_name(path.name + '.repack.json').write_text(json.dumps({
            'profile': PROFILE, 'original': descriptor, 'result': result,
            'decodedBytesIdentical': True}, indent=2) + '\n', 'utf8')
        return result
    finally:
        temporary.unlink(missing_ok=True)
