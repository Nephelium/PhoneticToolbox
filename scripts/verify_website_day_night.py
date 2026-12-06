"""Verify the local website design in an isolated Chrome profile."""
import os
from pathlib import Path
import subprocess
from verification_artifacts import verification_run

ROOT = Path(__file__).resolve().parents[1]

with verification_run('website-day-night', 'chrome',
                      'Existing local static preview; isolated Chrome; themes, real media, native scrolling, layouts, keyboard and reduced motion') as (out, scratch):
    env = dict(os.environ, PTB_DESIGN_OUT=str(out), PTB_DESIGN_SCRATCH=str(scratch))
    print(out, flush=True)
    result = subprocess.run(['node', str(ROOT / 'tests/e2e/website-day-night.cjs')],
                            cwd=ROOT, env=env, text=True, encoding='utf-8',
                            errors='replace', capture_output=True, check=False)
    (out / 'browser.log').write_text(result.stdout + result.stderr, encoding='utf-8')
    print(result.stdout + result.stderr, flush=True)
    if result.returncode:
        raise RuntimeError('Website design checks failed; see browser.log')
