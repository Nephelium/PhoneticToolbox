"""Unified quality gate runner for PhoneticToolbox v3 (Workbench App & Official Website)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import workbench_source


def resolve_python(root: Path, relative: str) -> str:
    candidate = root / relative
    if candidate.is_file():
        return str(candidate)
    return sys.executable


def build_source_env(root: Path) -> dict[str, str]:
    workbench_source.bind_sources(root)
    env = dict(os.environ)
    source_paths = [str(root / p) for p in (*workbench_source.SOURCE_ROOTS, 'scripts')]
    env['PYTHONPATH'] = os.pathsep.join(source_paths)
    env['PYTHONNOUSERSITE'] = '1'
    env['PYTHONSAFEPATH'] = '1'
    env['PYTHONUTF8'] = '1'
    env.pop('PYTHONHOME', None)
    return env


def run_step(name: str, cmd: list[str], *, cwd: Path, env: dict[str, str]) -> dict:
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    elapsed = round(time.perf_counter() - started, 2)
    tail_lines = [line for line in (proc.stdout + '\n' + proc.stderr).splitlines() if line.strip()][-12:]
    return {
        'name': name,
        'command': cmd,
        'exit_code': proc.returncode,
        'status': 'passed' if proc.returncode == 0 else 'failed',
        'seconds': elapsed,
        'output_tail': tail_lines,
    }


def plan_steps(root: Path, scope: str, mode: str, strict_zero: bool) -> tuple[list[tuple[str, list[str], Path]], list[str]]:
    py = resolve_python(root, '.venv/m14/Scripts/python.exe')
    egg_py = root / '.venv/m03-compatible/python.exe'
    npm = shutil.which('npm') or 'npm'
    node = shutil.which('node') or 'node'
    strict_flag = ['--strict-zero'] if strict_zero else []

    steps: list[tuple[str, list[str], Path]] = []
    not_run: list[str] = [
        'Qt desktop host interactive UI',
        'Frozen Windows/macOS EXE packaging & clean-machine checks',
        'Physical recording/camera/mobile devices',
    ]

    if scope in ('app', 'all'):
        steps.extend([
            ('check_architecture', [py, '-B', '-X', 'utf8', str(root / 'scripts/check_architecture.py'), *strict_flag], root),
            ('validate_docs', [py, '-B', '-X', 'utf8', str(root / 'scripts/validate_docs.py')], root),
            ('generate_contracts_check', [py, '-B', '-X', 'utf8', str(root / 'scripts/generate_contracts.py'), '--check'], root),
            ('frontend_contracts_check', [npm, '--prefix', str(root / 'frontend'), 'run', 'contracts:check'], root),
            ('frontend_ui_data_check', [npm, '--prefix', str(root / 'frontend'), 'run', 'ui-data:check'], root),
            ('frontend_i18n_check', [npm, '--prefix', str(root / 'frontend'), 'run', 'i18n:check'], root),
            ('frontend_typecheck', [npm, '--prefix', str(root / 'frontend'), 'run', 'typecheck'], root),
            ('pytest_architecture_and_contracts', [
                py, '-B', '-m', 'pytest', '-p', 'no:cacheprovider',
                '-c', str(root / 'tests/pytest.ini'),
                str(root / 'tests/architecture'),
                str(root / 'tests/contracts'),
                '-q',
            ], root),
        ])
        if mode == 'full':
            steps.extend([
                ('frontend_test', [npm, '--prefix', str(root / 'frontend'), 'test'], root),
                ('frontend_build', [npm, '--prefix', str(root / 'frontend'), 'run', 'build'], root),
            ])
            sci_inv = root / 'tests/architecture/test_scientific_invariants.py'
            if egg_py.is_file() and sci_inv.is_file():
                steps.append((
                    'pytest_egg_invariants_m03_runtime',
                    [str(egg_py), '-B', '-m', 'pytest', '-p', 'no:cacheprovider', '-c', str(root / 'tests/pytest.ini'), str(sci_inv), '-k', 'egg', '-q'],
                    root,
                ))
        else:
            not_run.extend([
                'frontend unit test suite (`--mode full`)',
                'frontend Vite production build (`--mode full`)',
                'module-level core/backend/desktop regression suites',
            ])

    if scope in ('website', 'all'):
        steps.extend([
            ('check_website_architecture', [py, '-B', '-X', 'utf8', str(root / 'scripts/check_website_architecture.py'), *strict_flag], root),
            ('website_unit_tests', [py, '-B', '-X', 'utf8', '-m', 'unittest', 'discover', '-s', str(root / 'tests'), '-p', 'test_website_*.py', '-v'], root),
        ])
        if mode == 'full':
            for script_name in ('verify_website.cjs', 'verify_website_languages.cjs'):
                script_path = root / 'scripts' / script_name
                if script_path.is_file():
                    steps.append((script_name[:-4], [node, str(script_path)], root))
        else:
            not_run.append('website standalone Chrome Playwright responsive/no-JS checks (`--mode full`)')

    if scope == 'app':
        not_run.append('website architecture & unit checks (`--scope website|all`)')
    elif scope == 'website':
        not_run.append('workbench app architecture/contracts/frontend checks (`--scope app|all`)')

    return steps, not_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=('app', 'website', 'all'), default='all')
    parser.add_argument('--mode', choices=('quick', 'full'), default='quick')
    parser.add_argument('--strict-zero', action='store_true', help='Pass --strict-zero to architecture gates (ignores Wave 2 ratchet baselines)')
    parser.add_argument('--json', action='store_true', help='Print full JSON report only')
    args = parser.parse_args(argv)

    env = build_source_env(ROOT)
    planned, not_run = plan_steps(ROOT, args.scope, args.mode, args.strict_zero)
    results = []
    for name, cmd, cwd in planned:
        results.append(run_step(name, cmd, cwd=cwd, env=env))

    passed = [r['name'] for r in results if r['status'] == 'passed']
    failed = [r['name'] for r in results if r['status'] == 'failed']
    report = {
        'tool': 'run_quality_gate',
        'scope': args.scope,
        'mode': args.mode,
        'strict_zero': args.strict_zero,
        'status': 'failed' if failed else 'passed',
        'passed': passed,
        'failed': failed,
        'not_run': not_run,
        'steps': results,
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f'=== Quality Gate ({args.scope} / {args.mode}) : {report["status"].upper()} ===')
        for r in results:
            mark = 'PASS' if r['status'] == 'passed' else 'FAIL'
            print(f'  [{mark}] {r["name"]:36s} ({r["seconds"]:5.2f}s)')
            if r['status'] == 'failed':
                for line in r['output_tail'][-6:]:
                    print('        ' + line)
        print(f'Passed: {len(passed)}, Failed: {len(failed)}')
        print('Not run in this invocation:')
        for item in not_run:
            print('  - ' + item)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
