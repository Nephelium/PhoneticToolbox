"""The actual freeze must retain download metadata while excluding foreign ZIPs."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from build_v3_local_preview import copy_runtime_frontend


def reader(tmp_path):
    source = tmp_path / 'frontend'
    manual = source / 'manual'
    (manual / 'chapters').mkdir(parents=True)
    (manual / 'assets').mkdir()
    (source / 'index.html').write_text('owned fixture', encoding='utf-8')
    image = b'owned source media'
    (manual / 'assets/source.png').write_bytes(image)
    (manual / 'chapters/introduction.json').write_text(json.dumps({'body': {'type': 'doc', 'content': [
        {'type': 'image', 'attrs': {'assetId': 'source'}}]}}), encoding='utf-8')
    (manual / 'project.json').write_text(json.dumps({'chapters': [{'path': 'chapters/introduction.json'}],
        'assets': [{'id': 'source', 'path': 'assets/source.png', 'sha256': hashlib.sha256(image).hexdigest()}]}), encoding='utf-8')
    manifest = {'schemaVersion': 'ptb-manual-downloads/1', 'published': False, 'packs': []}
    (manual / 'language-packs.json').write_text(json.dumps(manifest), encoding='utf-8')
    # Unexpected old files in the generated manual must never be frozen by a copy-all.
    (manual / 'unreferenced-en.zip').write_bytes(b'foreign fixture')
    return source


def test_real_frontend_freeze_keeps_manual_download_manifest_exactly(tmp_path):
    source = reader(tmp_path)
    target = tmp_path / 'frozen'
    copy_runtime_frontend(source, target, tmp_path / 'audit.json')
    assert (target / 'manual/language-packs.json').read_bytes() == (source / 'manual/language-packs.json').read_bytes()
    assert (target / 'manual/assets/source.png').read_bytes() == b'owned source media'
    assert not list(target.rglob('*.zip'))


def test_stale_reader_without_download_metadata_is_not_a_complete_freeze(tmp_path):
    source = reader(tmp_path)
    (source / 'manual/language-packs.json').unlink()
    with pytest.raises(FileNotFoundError):
        copy_runtime_frontend(source, tmp_path / 'frozen', tmp_path / 'audit.json')


def test_identical_chinese_media_is_encoded_and_stored_once_without_merging_asset_ids(tmp_path, monkeypatch):
    from PIL import Image
    import sys
    sys.path.insert(0, str(ROOT / 'scripts/manual'))
    import pack_media
    source = reader(tmp_path)
    image = source / 'manual/assets/source.png'
    Image.new('RGB', (128, 128), '#234567').save(image)
    project_file = source / 'manual/project.json'
    project = json.loads(project_file.read_text('utf-8'))
    first = project['assets'][0]
    first.update(kind='image', sha256=hashlib.sha256(image.read_bytes()).hexdigest())
    project['assets'].append({**first, 'id': 'source-copy', 'caption': 'Independent caption'})
    project_file.write_text(json.dumps(project), encoding='utf-8')
    chapter = source / 'manual/chapters/introduction.json'
    content = json.loads(chapter.read_text('utf-8'))
    content['body']['content'].append({'type': 'image', 'attrs': {'assetId': 'source-copy'}})
    chapter.write_text(json.dumps(content), encoding='utf-8')
    calls = []
    original = pack_media.package_asset
    def encode(*args, **kwargs):
        calls.append(args[0]['id'])
        return original(*args, **kwargs)
    monkeypatch.setattr(pack_media, 'package_asset', encode)
    target = tmp_path / 'frozen'
    copy_runtime_frontend(source, target, tmp_path / 'audit.json', optimize_media=True)
    packed = json.loads((target / 'manual/project.json').read_text('utf-8'))['assets']
    assert calls == ['source']
    assert [row['id'] for row in packed] == ['source', 'source-copy']
    assert packed[1]['caption'] == 'Independent caption'
    assert packed[0]['path'] == packed[1]['path']
    with Image.open(target / 'manual' / packed[0]['path']) as result:
        assert result.getpixel((64, 64)) == (35, 69, 103)
    audit = json.loads((tmp_path / 'audit.json').read_text('utf-8'))
    assert audit['uniqueMediaFiles'] == 1 and audit['deduplicatedAssets'] == 1
    assert audit['includedBytes'] == (target / 'manual' / packed[0]['path']).stat().st_size


def test_ipa_reference_media_snapshot_packs_audio_mp3_and_lossless_webp(tmp_path):
    import io, math, struct, wave
    from PIL import Image

    source = reader(tmp_path)
    manual_img = source / 'manual/assets/source.png'
    Image.new('RGB', (64, 64), '#234567').save(manual_img)
    proj_file = source / 'manual/project.json'
    proj = json.loads(proj_file.read_text('utf-8'))
    proj['assets'][0].update(kind='image', sha256=hashlib.sha256(manual_img.read_bytes()).hexdigest())
    proj_file.write_text(json.dumps(proj), encoding='utf-8')
    ipa = source / 'ipa-reference-media'
    ipa.mkdir()
    # Build a synthetic 1-second 44.1 kHz mono WAV + LA spectrogram PNG + visual JSON + renderer mjs.
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, 'wb') as wf:
        wf.setparams((1, 2, 44100, 44100, 'NONE', 'not compressed'))
        wf.writeframes(b''.join(struct.pack('<h', round(12000 * math.sin(2 * math.pi * 220 * i / 44100))) for i in range(44100)))
    wav_bytes = wav_buf.getvalue()
    wav_name = hashlib.sha256(wav_bytes).hexdigest() + '.wav'
    (ipa / wav_name).write_bytes(wav_bytes)

    img = Image.new('LA', (120, 64))
    for y in range(64):
        for x in range(120):
            img.putpixel((x, y), (0, (x * 3 + y * 5) % 256))
    png_buf = io.BytesIO()
    img.save(png_buf, format='PNG')
    png_bytes = png_buf.getvalue()
    png_name = hashlib.sha256(png_bytes).hexdigest() + '.png'
    (ipa / png_name).write_bytes(png_bytes)

    visual_obj = {'wave': [[-0.5, 0.5]], 'duration': 1.0, 'spectrogram': png_name, 'maximumHz': 6000, 'phones': []}
    visual_bytes = json.dumps(visual_obj, separators=(',', ':')).encode('utf-8')
    visual_name = hashlib.sha256(visual_bytes).hexdigest() + '.json'
    (ipa / visual_name).write_bytes(visual_bytes)

    renderer_bytes = b'export function interpM27AnimState(){}\n'
    renderer_name = hashlib.sha256(renderer_bytes).hexdigest() + '.mjs'
    (ipa / renderer_name).write_bytes(renderer_bytes)

    index_obj = {
        'schema': 3,
        'renderer': renderer_name,
        'records': [{'id': 'rec-1', 'title': '[a]', 'audio': wav_name, 'visual': visual_name, 'sampleRate': 44100, 'channels': 1}],
        'symbols': {'ipa-a': [0]},
        'files': {wav_name: len(wav_bytes), png_name: len(png_bytes), visual_name: len(visual_bytes), renderer_name: len(renderer_bytes)},
    }
    (ipa / 'index.json').write_text(json.dumps(index_obj), encoding='utf-8')

    target = tmp_path / 'frozen'
    copy_runtime_frontend(source, target, tmp_path / 'audit.json', optimize_media=True)

    packed_ipa = target / 'ipa-reference-media'
    packed_index = json.loads((packed_ipa / 'index.json').read_text('utf-8'))
    rec = packed_index['records'][0]
    assert rec['audio'].endswith('.mp3')
    assert (packed_ipa / rec['audio']).stat().st_size < len(wav_bytes)
    assert hashlib.sha256((packed_ipa / rec['audio']).read_bytes()).hexdigest() == rec['audio'].split('.')[0]
    packed_visual = json.loads((packed_ipa / rec['visual']).read_text('utf-8'))
    assert packed_visual['spectrogram'].endswith(('.webp', '.png'))
    with Image.open(packed_ipa / packed_visual['spectrogram']) as restored:
        assert restored.convert('RGBA').tobytes() == img.convert('RGBA').tobytes()
    assert (packed_ipa / renderer_name).read_bytes() == renderer_bytes
    assert (ipa / wav_name).read_bytes() == wav_bytes
    ipa_audit = json.loads((tmp_path / 'ipa-media-package-selection.json').read_text('utf-8'))
    assert ipa_audit['records'] == 1 and ipa_audit['savedBytes'] > 0
