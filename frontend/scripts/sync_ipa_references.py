"""Build the M17 offline materials using VoxFigura's recording and alignment owner."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

import numpy as np
import soundfile as sf
from PIL import Image


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def normal(symbol):
    return re.sub(r'[\s͜͡]', '', unicodedata.normalize('NFD', symbol)).replace('g', 'ɡ').replace('̊', '̥')


def target(row):
    if row.get('voqs_symbol'):
        return row['voqs_symbol']
    bracket = re.match(r'^\[([^\]]+)\]', row['title'])
    if bracket:
        symbol = bracket[1]
        return symbol[:-1] if '元音' not in row['group'] and len(symbol) > 1 and symbol.endswith('a') else symbol
    return row['phones'][0]['label'] if row['phones'] else row['title'].split(' · ')[0]


def read_bytes(value):
    return value.read_bytes() if isinstance(value, Path) else value


def charts(audio, rate):
    # The first recorded channel, in digital full-scale units, on the playback clock.
    wave = [[round(float(chunk.min()), 6), round(float(chunk.max()), 6)]
            for chunk in np.array_split(audio, min(1000, len(audio)))]
    window_length = max(4, round(.020 * rate))
    window = np.hanning(window_length)
    fft = 1 << (window_length - 1).bit_length()
    count = min(fft // 2 + 1, int(6000 * fft / rate) + 1)
    columns = min(len(audio), 720, max(240, round(len(audio) * 360 / rate)))
    centers = np.minimum(len(audio)-1, np.rint((np.arange(columns)+.5)*len(audio)/columns).astype(int))
    padded = np.pad(audio, (window_length // 2, window_length))
    windows = np.lib.stride_tricks.sliding_window_view(padded, window_length)[centers]
    magnitude = abs(np.fft.rfft(windows * window, fft, axis=1))[:, :count] / window.sum()
    magnitude[:, 1:] *= 2
    if count == fft // 2 + 1:
        magnitude[:, -1] *= .5
    db = np.clip(20 * np.log10(np.maximum(magnitude, 1e-5)), -90, 0)
    intensity = np.rint((db + 90) * (255 / 90)).astype('uint8').T[::-1]
    pixels = np.empty((*intensity.shape, 2), dtype='uint8')
    pixels[:, :, 0] = 0
    pixels[:, :, 1] = intensity
    png = BytesIO()
    Image.fromarray(pixels).save(png, format='PNG')
    return dict(wave=wave, maximumHz=(count-1)*rate/fft, duration=len(audio)/rate), png.getvalue()


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
        name = temp.name
    try:
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def main(root, output, renderer):
    engine = root / 'engine'
    sys.path.insert(0, str(engine))
    from ipa_reference_library import LIBRARY, index as recording_index, recording_path
    from ipa_materials import prepare_materials, material_times

    catalog_path = Path(__file__).resolve().parents[1] / 'src/modules/ipa-plus/data/catalog.json'
    catalog = json.loads(catalog_path.read_bytes())['entries']
    lookup = {}
    for entry in catalog:
        for symbol in {normal(entry['display']), normal(entry['insertText'])}:
            lookup.setdefault((entry['system'] == 'voqs', symbol), []).append(entry['id'])
    fingerprint = sha256(renderer)
    for path in [Path(__file__), catalog_path, engine / 'ipa_reference_library.py', engine / 'ipa_materials.py',
                 *sorted(p for p in LIBRARY.rglob('*') if p.is_file() and p.suffix.lower() in {'.json', '.mp3', '.wav', '.textgrid'})]:
        fingerprint.update(path.name.encode())
        fingerprint.update(sha256(path.read_bytes()).digest())
    index = output / 'index.json'
    old = json.loads(index.read_bytes()) if index.is_file() else {}
    if old:
        if old.get('revision') == fingerprint.hexdigest() and all((output / name).is_file() and (output / name).stat().st_size == size and sha256((output / name).read_bytes()).hexdigest() == name[:64]
                for name, size in old['files'].items()):
            print(f"IPA reference snapshot current ({len(old['records'])} recordings)")
            return
    files = {}
    def asset(data, suffix):
        name = sha256(data).hexdigest() + suffix
        path = output / name
        if not path.exists() or sha256(path.read_bytes()).hexdigest() != name.split('.')[0]:
            atomic(path, data)
        files[name] = len(data)
        return name

    records, by_symbol = [], {}
    for row in recording_index():
        keys = lookup.get((bool(row.get('voqs')), normal(target(row))), [])
        if not keys or not row['exists']:
            continue
        original = recording_path(row)
        audio, _, track, _ = prepare_materials(row, LIBRARY, original, audio_gain='original')
        audio = read_bytes(audio)
        samples, rate = sf.read(BytesIO(audio), dtype='float32', always_2d=True)
        visual, png = charts(samples[:, 0], rate)
        visual['spectrogram'] = asset(png, '.png')
        timing = material_times(row, LIBRARY, original)
        visual['phones'] = timing.get('phones', row.get('phones', []))
        data = json.loads(read_bytes(track)) if track else {}
        animation = data.get('animation')
        if animation and animation.get('frames') and not row.get('excluded'):
            count = 2 * sum(animation['part_sizes'])
            frames = animation['frames']
            if (len(animation['parts']) != len(animation['part_sizes']) or count <= 0
                    or any(len(frame['pts']) != count for frame in frames)
                    or any(a['t'] >= b['t'] for a, b in zip(frames, frames[1:]))):
                raise ValueError('Invalid vocal tract contours: ' + row['id'])
            visual['tract'] = animation
        record = dict(id=row['id'], title=row['title'], audio=asset(audio, '.wav'),
                      visual=asset(encoded(visual), '.json'), sampleRate=rate, channels=samples.shape[1])
        for key in keys:
            by_symbol.setdefault(key, []).append(len(records))
        records.append(record)
    if not by_symbol:
        raise ValueError('No indexed VoxFigura reference matched the IPA catalog')
    atomic(index, encoded(dict(schema=3, renderer=asset(renderer, '.mjs'), revision=fingerprint.hexdigest(),
                               records=records, symbols=by_symbol, files=files)))
    # Only retire files listed in the previous generated snapshot, after committing its successor.
    for name in set(old.get('files', {})) - set(files):
        if re.fullmatch(r'[a-f0-9]{64}\.(json|wav|mp3|png|mjs)', name):
            path = output / name
            if path.is_file() and not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == name[:64]:
                path.unlink()
    print(f"IPA offline snapshot: {len(records)} recordings, {len(by_symbol)} catalog entries, {sum(files.values()):,} bytes")


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.stdin.buffer.read())
