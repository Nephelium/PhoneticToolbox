"""Re-encoding cannot silently substitute a cache with different tar bytes."""
import hashlib
import importlib.util
import lzma
import tarfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('lossless_xz_test', Path(__file__).resolve().parents[1] / 'release/lossless_xz.py')
codec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(codec)


def test_tar_writer_is_compatible_with_supported_python(tmp_path):
    source = tmp_path / 'input.bin'
    source.write_bytes(bytes(range(256)) * 64)
    archive = tmp_path / 'payload.tar.xz'
    with codec.tar_writer(archive) as stream:
        stream.add(source, arcname='fixed/input.bin')
    with tarfile.open(archive, 'r:xz') as stream:
        assert stream.getnames() == ['fixed/input.bin']
        assert stream.extractfile('fixed/input.bin').read() == source.read_bytes()


def test_repack_preserves_exact_decoded_stream(tmp_path):
    raw = bytes(range(256)) * 128 + b'unchanged-native-and-data'
    archive = tmp_path / 'payload.xz'
    archive.write_bytes(lzma.compress(raw))
    descriptor = dict(size=archive.stat().st_size, sha256=codec.digest(archive))
    result = codec.repack(archive, descriptor, cache_root=tmp_path / 'cache')
    assert lzma.decompress(archive.read_bytes()) == raw
    assert result['compression'] == codec.PROFILE
    assert result['decodedTarSha256'] == hashlib.sha256(raw).hexdigest()


def test_wrong_cached_stream_is_rejected_without_replacing_source(tmp_path):
    archive = tmp_path / 'payload.xz'
    original = lzma.compress(b'expected tar bytes')
    archive.write_bytes(original)
    descriptor = dict(size=len(original), sha256=codec.digest(archive))
    cache = tmp_path / 'cache'
    cache.mkdir()
    (cache / (descriptor['sha256'] + '-x86-9e.tar.xz')).write_bytes(lzma.compress(b'wrong tar bytes'))
    with pytest.raises(ValueError, match='cached decoded bytes differ'):
        codec.repack(archive, descriptor, cache_root=cache)
    assert archive.read_bytes() == original
    assert not list(tmp_path.glob('*.partial'))
