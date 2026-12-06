"""Freeze the shipped, shareable M10 libraries from the same catalogue used by the UI."""
import argparse
import json
import subprocess
from pathlib import Path

from workbench_source import ROOT, bind_sources

PUBLIC = ROOT / 'frontend/public/vocal-tract'
NATIVE = ROOT / 'resources/vocal_tract/native'
MODELS = ('JD2', 'JD2-2D', 'W02', 'W02-2D')


def ipa_rows(meta):
    # Reuse the front end's aliases, authored overrides and model-specific voiced defaults.
    js = """
      import fs from 'node:fs';
      import {applyBuiltinDefaults,builtinCatalog} from './frontend/public/vocal-tract/presets.js';
      const meta=JSON.parse(fs.readFileSync(0,'utf8'));
      applyBuiltinDefaults(meta,JSON.parse(fs.readFileSync('frontend/public/vocal-tract/default-presets.json','utf8')));
      process.stdout.write(JSON.stringify(builtinCatalog(meta)));
    """
    output = subprocess.run(['node','--input-type=module','-e',js], cwd=ROOT, check=True,
                            input=json.dumps(meta), capture_output=True, encoding='utf8')
    return json.loads(output.stdout)


def packs(speaker):
    from phonetic_core.vocal_tract.engine import Engine
    from phonetic_core.vocal_tract.preset_library import initial_library, active_set
    from phonetic_core.vocal_tract.preset_adaptation import adapted_library
    from phonetic_core.vocal_tract.preset_pack import make_pack
    from phonetic_core.vocal_tract.trajectory import validate_frames
    engine = Engine(speaker, resource_dir=NATIVE)
    try:
        pinyin = json.loads((NATIVE/'mandarin-pinyin.json').read_text('utf8'))
        if speaker.startswith('W02'):
            pinyin = active_set(adapted_library(engine, initial_library([], []), pinyin, '普通话拼音'))
        for kind, title, rows in [('ipa','IPA',ipa_rows({**engine.metadata(), 'default_f0':engine.default_f0})),
                                  ('pinyin','普通话拼音',pinyin['presets'])]:
            poses = [validate_frames(engine,[row],for_storage=True)[0] for row in rows]
            for pose in poses:
                pose.pop('frame_id',None)
            yield kind, make_pack(engine,{'title':title,'presets':poses})
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    bind_sources()
    for speaker in MODELS:
        for kind, pack in packs(speaker):
            path = PUBLIC/'factory'/speaker/(kind+'.json')
            encoded = json.dumps(pack,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
            if args.check:
                if path.read_text('utf8') != encoded:
                    raise SystemExit(f'Stale default pack: {path}')
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(encoded,encoding='utf8',newline='\n')
            print(speaker,kind,len(pack['presets']))


if __name__ == '__main__':
    main()
