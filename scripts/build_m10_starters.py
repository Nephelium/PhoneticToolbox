"""Build or verify the JD2 articulatory starting poses from the shared IPA chart."""
import argparse
import json
from pathlib import Path

from workbench_source import ROOT, bind_sources


CATALOG = ROOT / 'frontend/src/modules/ipa-plus/data/catalog.json'
OUTPUT = ROOT / 'packages/phonetic_core/src/phonetic_core/vocal_tract/jd2_starters.py'
AUTHOR_DEFAULTS = ROOT / 'frontend/public/vocal-tract/default-presets.json'
VOWEL_IDS = {'ɛ': 'E', 'ø': '2'}


def chart_rows(catalog_path=CATALOG):
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    entries = {entry['id']: entry for entry in catalog['entries']}
    sections = {section['id']: section for section in catalog['charts']['ipa']}
    rows = {}

    def add(identifier, place, manner):
        entry = entries[identifier]
        symbol = entry['insertText']
        rows.setdefault(symbol, dict(symbol=symbol, place=place, manner=manner,
                                     nameZh=entry['nameZh'], nameEn=entry['nameEn']))

    matrix = sections['extended']
    for row in matrix['rows']:
        for place, cell in zip(matrix['columns'], row['cells'], strict=True):
            for identifier in cell['ids']:
                add(identifier, place, row['label'])
    for point in sections['vowels']['points']:
        for identifier in point['ids']:
            add(identifier, '', 'vowel')
    for entry in entries.values():
        if (entry['system'] == 'ipa' and entry['section'] in ('nonpulmonic', 'other')
                and not entry['isExample'] and entry['insertionMode'] == 'literal' and entry['display'] != 'ʼ'):
            add(entry['id'], '', 'extra')
    return list(rows.values())


def build_library(engine, rows=None):
    import m10_starter_front
    import m10_starter_back
    import m10_starter_vowels
    from phonetic_core.vocal_tract.source_models import SOURCE_LIMITS
    from phonetic_core.vocal_tract.trajectory import validate_frames

    if rows is None:
        rows = chart_rows()
    poses = {}
    for builder in (m10_starter_front, m10_starter_back, m10_starter_vowels):
        selected = ([row for row in rows if row['manner'] in ('vowel', 'extra')]
                    if builder is m10_starter_vowels else rows)
        group = builder.build(engine, selected)
        if poses.keys() & group.keys():
            raise ValueError(f'Duplicate assignments: {poses.keys() & group.keys()}')
        poses.update(group)
    symbols = {r['symbol'] for r in rows}
    if symbols != poses.keys():
        raise ValueError(f'Coverage mismatch: {symbols ^ poses.keys()}')

    previous = json.loads(AUTHOR_DEFAULTS.read_text(encoding='utf-8'))['presets']
    records = {}
    for row in rows:
        symbol = row['symbol']
        legacy_id = VOWEL_IDS.get(symbol, symbol)
        # These poses are already authored in the speaker file or the workbench.
        if symbol in previous or (row['manner'] == 'vowel' and legacy_id in engine.presets):
            continue
        pose = poses[symbol]
        validated = validate_frames(engine, [{**pose, 'name': symbol, 'f0': pose.get('f0', engine.default_f0)}],
                                    for_storage=True)[0]
        # Bake the actual constrained pose used by the engine, also allowing
        # strict, unmodified round trips through the portable preset pack.
        records[symbol] = {k: v for k, v in validated.items()
                           if k not in ('name', 'preset', 'duration', 'frame_id', 'f0')}
        # A source that names a glottal shape stays a reference, so that each
        # speaker supplies its own shape. Validation above proved it resolves.
        if any(name not in pose['source'] for name in SOURCE_LIMITS):
            records[symbol]['source'] = dict(pose['source'])
        if 'f0' in pose and pose['f0'] != engine.default_f0:
            records[symbol]['f0'] = validated['f0']
    return records


def render(records):
    # Each line is a complete editable record in diffs. repr preserves double precision.
    lines = ['"""Generated JD2 starting poses. Rebuild with scripts/build_m10_starters.py."""',
             '', 'JD2_STARTERS = {']
    lines.extend(f'    {symbol!r}: {record!r},' for symbol, record in records.items())
    return '\n'.join([*lines, '}', ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--catalog', type=Path, default=CATALOG,
                        help='IPA chart snapshot used to author these starting poses')
    args = parser.parse_args()
    bind_sources()
    from phonetic_core.vocal_tract.engine import Engine
    engine = Engine('JD2', resource_dir=ROOT / 'resources/vocal_tract/native')
    try:
        rows = chart_rows(args.catalog)
        records = build_library(engine, rows)
    finally:
        engine.close()
    result = render(records)
    if args.check:
        if OUTPUT.read_text(encoding='utf-8') != result:
            raise SystemExit('JD2 starting poses need rebuilding')
    else:
        OUTPUT.write_text(result, encoding='utf-8', newline='\n')
    print(f'{len(rows)} chart symbols, {len(records)} calibrated starter records')


if __name__ == '__main__':
    main()
