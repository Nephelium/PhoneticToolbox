"""Static architecture, SSOT, UI, file-budget, lint, and hygiene gates."""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from manual.resources import check_generated_manual, safe_path

LEGACY = re.compile(r'phonetic_toolbox|PhoneticToolbox_v2|dialect[_-]?(?:web|api)', re.I)
# Reviewed array-only OpenCV operations used by M09. No module namespace,
# wildcard, dynamic import, file codecs, camera/video or window API in core.
CORE_CV2_SYMBOLS = frozenset({'LINE_8', 'circle', 'getPerspectiveTransform', 'line', 'warpPerspective'})
DENIED = {
    'core': {
        'PyQt6', 'PySide6', 'fastapi', 'starlette', 'pydantic', 'ptb_api', 'ptb_desktop',
        'requests', 'httpx', 'http', 'urllib', 'socket', 'sqlite3', 'sqlalchemy', 'psycopg',
        'subprocess', 'sounddevice', 'cv2',
    },
    'backend': {'PyQt6', 'PySide6', 'ptb_desktop'},
    'desktop': {'ptb_api', 'fastapi', 'starlette', 'sqlalchemy', 'psycopg'},
}

SOFT_LINE_LIMIT = 500
HARD_LINE_LIMIT = 800
SOFT_BYTE_LIMIT = 28000
HARD_BYTE_LIMIT = 45000
CSS_COMPRESSED_MIN_BYTES = 4000
CSS_COMPRESSED_AVG_LINE = 180
DOC_STATUS_MAX_BYTES = 25000
DOC_STATUS_MAX_LINES = 300
DOC_STATUS_MAX_PRE_HEADING_LINES = 30

HARDCODED_VERSION_RE = re.compile(r'\bPhonetic\s*Toolbox\s+3\.\d+(?:\.\d+)?\b', re.I)
SILENT_FILLNA_RE = re.compile(r'\.fillna\(\s*0(?:\.0)?\s*\)')
UNSAFE_DOM_RE = re.compile(r'(?:\.innerHTML\s*=|\.outerHTML\s*=|\.insertAdjacentHTML\s*\(|\bdocument\.write\s*\()')
FORBIDDEN_DOC_NAMES = frozenset({'CLAUDE.md', 'GEMINI.md'})
SKIP_WALK_DIRS = frozenset({'.git', '.venv', 'node_modules', 'third_party', 'output', 'dist', 'phonetic_toolbox', '__pycache__'})


def check_python(code: str, layer: str) -> list[str]:
    errors = []
    if LEGACY.search(code):
        errors.append('legacy reference')
    if re.search(r'[A-Z]:[\\/]', code):
        errors.append('fixed machine path')
    tree = ast.parse(code)
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [item.name for item in node.names]
        elif isinstance(node, ast.ImportFrom):
            if layer == 'core' and node.level == 0 and node.module == 'cv2':
                for item in node.names:
                    if item.name not in CORE_CV2_SYMBOLS:
                        errors.append('forbidden core OpenCV symbol: ' + item.name)
                continue
            names = [node.module or ''] + [item.name for item in node.names]
        elif isinstance(node, ast.Call):
            func = node.func
            if (isinstance(func, ast.Name) and func.id == '__import__') or (
                isinstance(func, ast.Attribute) and func.attr == 'import_module'
            ):
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    names = [node.args[0].value]
                else:
                    errors.append('dynamic import requires explicit architecture review')
        for name in names:
            if name.lstrip('.').split('.')[0] in DENIED[layer]:
                errors.append('forbidden import: ' + name)
    return errors


def check_frontend(code: str) -> list[str]:
    errors = []
    if LEGACY.search(code) or re.search(r'[A-Z]:[\\/]', code):
        errors.append('legacy or machine path')
    imports = re.findall(r'''(?:from\s*|import\s*\(?\s*|require\s*\(\s*)["']([^"']+)["']''', code)
    for name in imports:
        parts = name.replace('\\', '/').split('/')
        if (
            name.startswith('node:')
            or name.split('/')[0] in {'fs', 'child_process', 'electron', 'os', 'net'}
            or any(p in {'backend', 'desktop', 'packages', 'phonetic_core'} for p in parts)
        ):
            errors.append('forbidden frontend dependency: ' + name)
    return errors


def check_recording_snapshot(root, declaration, source_ids):
    relative = declaration['path']
    files = set()
    try:
        if declaration.get('source_id') not in source_ids:
            raise ValueError('unknown recording source')
        pin = json.loads(safe_path(root, declaration['lock']).read_bytes())
        if pin['schema'] not in (2, 3) or not re.fullmatch('[0-9a-f]{64}', pin['sha256']):
            raise ValueError('invalid snapshot pin')
        directory = safe_path(root, relative)
        if not directory.exists():
            return [], files  # Optional local media; the checked-in pin still identifies it.
        index = safe_path(root, relative + '/index.json').read_bytes()
        if hashlib.sha256(index).hexdigest() != pin['sha256']:
            raise ValueError('unregistered snapshot index')
        data = json.loads(index)
        if data['schema'] != pin['schema'] or data['revision'] != pin['revision']:
            raise ValueError('snapshot revision mismatch')
        renderer = data.get('renderer') if data['schema'] == 3 else None
        if data['schema'] == 3 and (not isinstance(renderer, str) or not re.fullmatch(r'[0-9a-f]{64}\.mjs', renderer) or renderer not in data['files']):
            raise ValueError('missing pinned tract renderer')
        files.add(relative + '/index.json')
        for name, size in data['files'].items():
            if name != renderer and not re.fullmatch(r'[0-9a-f]{64}\.(wav|png|json)', name):
                raise ValueError('unexpected recording asset: ' + name)
            path = safe_path(root, relative + '/' + name)
            if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != name[:64]:
                raise ValueError('recording asset differs from snapshot: ' + name)
            files.add(relative + '/' + name)
        return [], files
    except (KeyError, OSError, TypeError, ValueError) as exc:
        return ['invalid recording snapshot: ' + str(exc)], files


def check_assets(root: Path, manifest: dict, source_ids: set[str]) -> list[str]:
    errors, registered = [], set()
    for item in manifest['resources']:
        relative = item['path']
        try:
            path = safe_path(root, relative)
        except (ValueError, OSError) as exc:
            errors.append('invalid resource path: ' + str(relative) + ': ' + str(exc))
            continue
        if relative in registered:
            errors.append('duplicate resource: ' + relative)
        registered.add(relative)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            errors.append('resource hash mismatch: ' + relative)
        if item.get('origin') == 'project':
            if item.get('source_id') or not item.get('description'):
                errors.append('invalid project resource provenance: ' + relative)
        elif item.get('source_id') not in source_ids:
            errors.append('unknown resource source: ' + relative)
    generated_paths = set()
    for declaration in manifest.get('generated_resources', []):
        relative = declaration.get('path', '')
        if relative in generated_paths:
            errors.append('duplicate generated resource declaration: ' + relative)
        generated_paths.add(relative)
        if declaration.get('kind') == 'manual-reader' and relative == 'frontend/public/manual':
            problems, files = check_generated_manual(root, declaration)
        elif declaration.get('kind') == 'ipa-reference-recordings' and relative == 'frontend/public/ipa-reference-media':
            problems, files = check_recording_snapshot(root, declaration, source_ids)
        else:
            errors.append('unknown generated resource declaration: ' + relative)
            continue
        errors.extend(problems)
        registered.update(files)
    asset_folders = [
        'frontend/public',
        'frontend/src/assets',
        'desktop/src/ptb_desktop/assets',
        'packages/phonetic_core/src/phonetic_core/assets',
    ]
    for folder in asset_folders:
        try:
            start = safe_path(root, folder)
            pending = [start] if start.is_dir() else []
            while pending:
                for file in pending.pop().iterdir():
                    relative = file.relative_to(root).as_posix()
                    try:
                        safe_path(root, relative)
                    except (ValueError, OSError) as exc:
                        errors.append('invalid resource path: ' + relative + ': ' + str(exc))
                        continue
                    if file.is_dir():
                        pending.append(file)
                    elif file.is_file() and relative not in registered:
                        errors.append('unregistered resource: ' + relative)
        except (ValueError, OSError) as exc:
            errors.append('resource scan failed: ' + folder + ': ' + str(exc))
    return errors


def is_generated_source(text: str) -> bool:
    head = '\n'.join(text.splitlines()[:3]).lower()
    return any(marker in head for marker in ('generated by', 'generated from', 'do not edit'))


def check_hardcoded_versions(code: str) -> list[tuple[int, str]]:
    hits = []
    for idx, line in enumerate(code.splitlines(), 1):
        for match in HARDCODED_VERSION_RE.finditer(line):
            hits.append((idx, match.group(0)))
    return hits


def count_python_semicolons(code: str) -> int:
    count = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.OP and tok.string == ';':
                count += 1
    except tokenize.TokenError:
        pass
    return count


def check_silent_fillna(code: str) -> list[int]:
    return [idx for idx, line in enumerate(code.splitlines(), 1) if SILENT_FILLNA_RE.search(line)]


def _extract_css_segments(text: str, suffix: str) -> list[tuple[int, str]]:
    if suffix == '.css':
        return [(1, text)]
    segments = []
    for match in re.finditer(r'<style\b[^>]*>([\s\S]*?)</style>', text, re.I):
        start_line = text.count('\n', 0, match.start(1)) + 1
        segments.append((start_line, match.group(1)))
    return segments


def find_outline_violations(text: str, rel_path: str, exemptions: list[dict]) -> list[tuple[int, str, str]]:
    violations = []
    for base_line, css in _extract_css_segments(text, Path(rel_path).suffix.lower()):
        cleaned = re.sub(r'/\*[\s\S]*?\*/', lambda m: '\n' * m.group(0).count('\n'), css)
        for match in re.finditer(r'([^{};]*)\{([^{}]*)\}', cleaned):
            selector = ' '.join(match.group(1).split())
            body = match.group(2)
            for prop in re.finditer(r'(?<![\w-])outline(?:-width|-style)?\s*:\s*([^;]+)', body, re.I):
                val = prop.group(1).strip()
                if re.fullmatch(r'(?:none|0)(?:\s*!important)?', val, re.I):
                    continue
                exempt = any(
                    item.get('path') == rel_path and item.get('selector_contains', '') in selector
                    for item in exemptions
                )
                if not exempt:
                    offset = match.start(2) + prop.start()
                    line_no = base_line + cleaned.count('\n', 0, offset)
                    violations.append((line_no, selector[:80], val))
    return violations


def find_unsafe_html(text: str, rel_path: str, exemptions: list[dict]) -> list[tuple[int, str]]:
    issues = []
    for idx, line in enumerate(text.splitlines(), 1):
        for match in re.finditer(r'\bv-html\s*=\s*["\']([^"\']+)["\']', line):
            expr = match.group(1).strip()
            allowed = False
            for item in exemptions:
                if item.get('path') != rel_path:
                    continue
                if 'expression' in item and item['expression'] == expr:
                    allowed = True
                    break
                if 'expression_prefix' in item and expr.startswith(item['expression_prefix']):
                    allowed = True
                    break
            if not allowed:
                issues.append((idx, f'unapproved v-html="{expr}"'))
        if UNSAFE_DOM_RE.search(line):
            issues.append((idx, 'forbidden raw DOM HTML injection'))
    return issues


def check_module_ssot(root: Path) -> tuple[list[dict], dict]:
    hard = []
    metrics = {
        'appshell_hardcoded_arrays': 0,
        'appshell_workspace_excluded': False,
        'preferences_missing_modules': [],
    }
    mod_path = root / 'contracts/modules.json'
    if not mod_path.is_file():
        hard.append({'rule_id': 'ARCH-SSOT-MODULES', 'path': 'contracts/modules.json', 'line': 0, 'message': 'missing contracts/modules.json'})
        return hard, metrics
    data = json.loads(mod_path.read_text('utf-8'))
    modules = data.get('modules', [])
    expected_ids = [m['id'] for m in modules]
    if len(expected_ids) != len(set(expected_ids)) or not expected_ids:
        hard.append({'rule_id': 'ARCH-SSOT-MODULES', 'path': 'contracts/modules.json', 'line': 0, 'message': 'duplicate or empty module IDs'})
    expected_set = set(expected_ids)
    expected_pref_set = {m['id'] for m in modules if m.get('serverPreferences')}

    reg_path = root / 'frontend/src/app/registry.ts'
    if reg_path.is_file():
        reg_ids = set(re.findall(r"\{id:'(M\d{2})'", reg_path.read_text('utf-8')))
        if reg_ids != expected_set:
            hard.append({
                'rule_id': 'ARCH-SSOT-MODULES',
                'path': 'frontend/src/app/registry.ts',
                'line': 0,
                'message': f'registry.ts IDs differ from contracts/modules.json: extra={sorted(reg_ids - expected_set)} missing={sorted(expected_set - reg_ids)}',
            })

    shell_path = root / 'frontend/src/app/AppShell.vue'
    if shell_path.is_file():
        shell_text = shell_path.read_text('utf-8')
        arrays = [
            m.group(0)
            for m in re.finditer(r"\[(?:\s*'M\d{2}'\s*,?){5,}\]", shell_text)
        ]
        metrics['appshell_hardcoded_arrays'] = len(arrays)
        metrics['appshell_workspace_excluded'] = bool(
            re.search(r"<WorkspaceView\b[^>]*!\s*\[(?:\s*'M\d{2}'\s*,?){10,}\]\.includes", shell_text)
        )

    pref_path = root / 'backend/src/ptb_api/preferences.py'
    if pref_path.is_file():
        pref_text = pref_path.read_text('utf-8')
        lit_match = re.search(r"ModuleId\s*=\s*Literal\[([^\]]+)\]", pref_text)
        lit_ids = set(re.findall(r"'(M\d{2})'", lit_match.group(1))) if lit_match else set()
        missing = sorted(expected_pref_set - lit_ids)
        metrics['preferences_missing_modules'] = missing

    launcher = root / 'scripts/Start-Research-Workbench.ps1'
    if launcher.is_file():
        vs_match = re.search(r"\[ValidateSet\(([^\)]+)\)\]", launcher.read_text('utf-8'))
        ps_ids = set(re.findall(r"'(M\d{2})'", vs_match.group(1))) if vs_match else set()
        if ps_ids != expected_set:
            hard.append({
                'rule_id': 'ARCH-SSOT-MODULES',
                'path': 'scripts/Start-Research-Workbench.ps1',
                'line': 3,
                'message': f'launcher ValidateSet differs from contracts/modules.json: extra={sorted(ps_ids - expected_set)} missing={sorted(expected_set - ps_ids)}',
            })
    return hard, metrics


def check_version_ssot(root: Path, run_sync: bool = True) -> tuple[list[dict], dict[str, int]]:
    hard = []
    if run_sync and (root / 'scripts/sync_versions.py').is_file():
        proc = subprocess.run(
            [sys.executable, '-B', '-X', 'utf8', str(root / 'scripts/sync_versions.py'), '--check'],
            cwd=root,
            capture_output=True,
            text=True,
            encoding='utf-8',
        )
        if proc.returncode != 0:
            hard.append({
                'rule_id': 'ARCH-SSOT-VERSION',
                'path': 'release/version.json',
                'line': 0,
                'message': 'sync_versions.py --check failed: ' + (proc.stdout.strip() or proc.stderr.strip()),
            })
    per_file: dict[str, int] = {}
    fe_src = root / 'frontend/src'
    if fe_src.is_dir():
        for path in sorted(fe_src.rglob('*')):
            if not path.is_file() or path.suffix not in {'.vue', '.ts'}:
                continue
            rel = path.relative_to(root).as_posix()
            parts = set(rel.split('/'))
            if parts & {'generated', 'vendor', 'i18n', 'tests'}:
                continue
            hits = check_hardcoded_versions(path.read_text('utf-8'))
            if hits:
                per_file[rel] = len(hits)
    return hard, per_file


def check_scripts_sprawl(root: Path) -> list[dict]:
    allow_path = root / 'contracts/scripts-root-allowlist.json'
    if not allow_path.is_file():
        return [{'rule_id': 'ARCH-SCRIPTS-SPRAWL', 'path': 'contracts/scripts-root-allowlist.json', 'line': 0, 'message': 'missing scripts allowlist'}]
    cfg = json.loads(allow_path.read_text('utf-8'))
    allowed_files = set(cfg.get('allowed_root_files', []))
    allowed_dirs = set(cfg.get('allowed_subdirs', []))
    findings = []
    sdir = root / 'scripts'
    if sdir.is_dir():
        for entry in sorted(sdir.iterdir()):
            if entry.is_file() and entry.name not in allowed_files:
                findings.append({
                    'rule_id': 'ARCH-SCRIPTS-SPRAWL',
                    'path': f'scripts/{entry.name}',
                    'line': 0,
                    'message': 'unapproved file added to frozen scripts/ root (use approved subdir or external scratch)',
                })
            elif entry.is_dir() and entry.name != '__pycache__' and entry.name not in allowed_dirs:
                findings.append({
                    'rule_id': 'ARCH-SCRIPTS-SPRAWL',
                    'path': f'scripts/{entry.name}',
                    'line': 0,
                    'message': 'unapproved subdirectory under scripts/',
                })
    return findings


def check_ui_outline_and_xss(root: Path) -> tuple[list[dict], dict[str, int]]:
    allow_path = root / 'contracts/ui-lint-allowlist.json'
    cfg = json.loads(allow_path.read_text('utf-8')) if allow_path.is_file() else {}
    outline_exemptions = cfg.get('outline_exemptions', [])
    vhtml_exemptions = cfg.get('v_html_exemptions', [])
    hard = []
    outline_counts: dict[str, int] = {}
    fe_src = root / 'frontend/src'
    if fe_src.is_dir():
        for path in sorted(fe_src.rglob('*')):
            if not path.is_file() or path.suffix not in {'.vue', '.css', '.ts', '.js'}:
                continue
            rel = path.relative_to(root).as_posix()
            parts = set(rel.split('/'))
            if parts & {'vendor', 'generated'}:
                continue
            text = path.read_text('utf-8')
            if path.suffix in {'.vue', '.css'}:
                hits = find_outline_violations(text, rel, outline_exemptions)
                if hits:
                    outline_counts[rel] = len(hits)
            if path.suffix in {'.vue', '.ts', '.js'} and 'tests' not in parts:
                for line_no, detail in find_unsafe_html(text, rel, vhtml_exemptions):
                    hard.append({'rule_id': 'ARCH-UI-OUTLINE', 'path': rel, 'line': line_no, 'message': detail})
    return hard, outline_counts


def check_file_budgets(root: Path) -> tuple[dict, list[dict]]:
    allow_path = root / 'contracts/file-budget-allowlist.json'
    exempt = set()
    if allow_path.is_file():
        exempt = {item['path'] for item in json.loads(allow_path.read_text('utf-8')).get('exempt_files', [])}
    oversized: dict[str, dict[str, int]] = {}
    semicolons: dict[str, int] = {}
    compressed_css: dict[str, int] = {}
    warnings: list[dict] = []
    for base in ('packages/phonetic_core/src', 'backend/src', 'desktop/src', 'frontend/src'):
        folder = root / base
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob('*')):
            if not path.is_file() or path.suffix not in {'.py', '.ts', '.vue', '.js', '.css'}:
                continue
            rel = path.relative_to(root).as_posix()
            if set(rel.split('/')) & {'generated', 'vendor', '__pycache__', 'node_modules'}:
                continue
            if rel in exempt:
                continue
            raw = path.read_bytes()
            text = raw.decode('utf-8')
            if is_generated_source(text):
                continue
            lines = len(text.splitlines())
            size = len(raw)
            if lines > HARD_LINE_LIMIT or size > HARD_BYTE_LIMIT:
                oversized[rel] = {'lines': lines, 'bytes': size}
            elif lines > SOFT_LINE_LIMIT or size > SOFT_BYTE_LIMIT:
                warnings.append({
                    'rule_id': 'ARCH-FILE-BUDGET',
                    'path': rel,
                    'line': 0,
                    'message': f'soft budget exceeded ({lines}L / {size}B)',
                })
            if path.suffix == '.py':
                cnt = count_python_semicolons(text)
                if cnt > 0:
                    semicolons[rel] = cnt
            if path.suffix in {'.css', '.vue'}:
                for _, seg in _extract_css_segments(text, path.suffix):
                    seg_bytes = len(seg.encode('utf-8'))
                    seg_lines = max(1, len(seg.splitlines()))
                    avg = round(seg_bytes / seg_lines)
                    if seg_bytes > CSS_COMPRESSED_MIN_BYTES and avg > CSS_COMPRESSED_AVG_LINE:
                        compressed_css[rel] = max(compressed_css.get(rel, 0), avg)
    return {'oversized': oversized, 'semicolons': semicolons, 'compressed_css': compressed_css}, warnings


def check_python_lint(root: Path) -> tuple[list[dict], dict[str, dict[str, int]]]:
    ruff_bin = shutil.which('ruff')
    if not ruff_bin:
        return [{'rule_id': 'ARCH-PY-LINT', 'path': 'ruff.toml', 'line': 0, 'message': 'ruff executable not found on PATH'}], {}
    targets = [str(root / p) for p in ('packages/phonetic_core/src', 'backend/src', 'desktop/src') if (root / p).is_dir()]
    cmd = [
        ruff_bin, 'check', '--no-cache',
        '--config', str(root / 'ruff.toml'),
        '--select', 'E9,F401,F811,F821,F841',
        '--output-format', 'json',
        *targets,
    ]
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, encoding='utf-8')
    if proc.returncode not in (0, 1):
        return [{'rule_id': 'ARCH-PY-LINT', 'path': 'ruff.toml', 'line': 0, 'message': f'ruff execution error: {proc.stderr.strip()}'}], {}
    rows = json.loads(proc.stdout or '[]')
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        rel = Path(row['filename']).resolve().relative_to(root.resolve()).as_posix()
        code = row.get('code') or 'E9'
        file_map = counts.setdefault(rel, {})
        file_map[code] = file_map.get(code, 0) + 1
    return [], counts


def check_doc_bloat(root: Path) -> list[dict]:
    findings = []
    status = root / 'docs/project-status.md'
    if status.is_file():
        raw = status.read_bytes()
        lines = raw.decode('utf-8').splitlines()
        first_h2 = next((i for i, line in enumerate(lines) if line.startswith('## ')), len(lines))
        if len(raw) > DOC_STATUS_MAX_BYTES:
            findings.append({'rule_id': 'ARCH-DOC-BLOAT', 'path': 'docs/project-status.md', 'line': 0, 'message': f'size {len(raw)}B exceeds {DOC_STATUS_MAX_BYTES}B cap'})
        if len(lines) > DOC_STATUS_MAX_LINES:
            findings.append({'rule_id': 'ARCH-DOC-BLOAT', 'path': 'docs/project-status.md', 'line': 0, 'message': f'line count {len(lines)} exceeds {DOC_STATUS_MAX_LINES} cap'})
        if first_h2 > DOC_STATUS_MAX_PRE_HEADING_LINES:
            findings.append({'rule_id': 'ARCH-DOC-BLOAT', 'path': 'docs/project-status.md', 'line': first_h2, 'message': f'{first_h2} lines before first ## heading exceeds {DOC_STATUS_MAX_PRE_HEADING_LINES} cap'})
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_WALK_DIRS]
        for fname in filenames:
            if fname in FORBIDDEN_DOC_NAMES:
                rel = (Path(dirpath) / fname).relative_to(root).as_posix()
                findings.append({'rule_id': 'ARCH-DOC-BLOAT', 'path': rel, 'line': 0, 'message': 'duplicate agent rules file forbidden; maintain AGENTS.md only'})
    return findings


def check_scientific_guards(root: Path) -> list[dict]:
    findings = []
    for base in ('packages/phonetic_core/src', 'backend/src/ptb_worker'):
        folder = root / base
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob('*.py')):
            rel = path.relative_to(root).as_posix()
            for line_no in check_silent_fillna(path.read_text('utf-8')):
                findings.append({'rule_id': 'ARCH-SCIENTIFIC-GUARDS', 'path': rel, 'line': line_no, 'message': 'silent .fillna(0) on scientific data forbidden; preserve explicit null/validity'})
    return findings


def evaluate_all(root: Path, *, strict_zero: bool = False, run_sync: bool = True) -> dict:
    baseline_path = root / 'contracts/quality-baselines/app-baselines.json'
    baselines = {} if strict_zero or not baseline_path.is_file() else json.loads(baseline_path.read_text('utf-8'))
    findings: list[dict] = []
    warnings: list[dict] = []
    debt: dict = {}

    # Core legacy checks (0 tolerance)
    for folder, layer in (('packages/phonetic_core/src', 'core'), ('backend/src', 'backend'), ('desktop/src', 'desktop')):
        for path in sorted((root / folder).rglob('*.py')):
            rel = path.relative_to(root).as_posix()
            for problem in check_python(path.read_text('utf-8'), layer):
                findings.append({'rule_id': 'ARCH-LAYER-PY', 'path': rel, 'line': 0, 'message': problem})
    for path in sorted((root / 'frontend/src').rglob('*')):
        if path.suffix in {'.ts', '.vue', '.js', '.css'} and path.is_file():
            rel = path.relative_to(root).as_posix()
            for problem in check_frontend(path.read_text('utf-8')):
                findings.append({'rule_id': 'ARCH-LAYER-FE', 'path': rel, 'line': 0, 'message': problem})
    manifest = json.loads((root / 'contracts/resource-manifest.json').read_text('utf-8'))
    registry = json.loads((root / 'third_party/source-registry.json').read_text('utf-8'))
    for problem in check_assets(root, manifest, {s['id'] for s in registry['sources']}):
        findings.append({'rule_id': 'ARCH-ASSETS', 'path': 'contracts/resource-manifest.json', 'line': 0, 'message': problem})

    # ARCH-SSOT-MODULES
    mod_hard, mod_metrics = check_module_ssot(root)
    findings.extend(mod_hard)
    b_mod = baselines.get('ARCH-SSOT-MODULES', {})
    debt['ARCH-SSOT-MODULES'] = mod_metrics
    if mod_metrics['appshell_hardcoded_arrays'] > b_mod.get('appshell_hardcoded_arrays', 0):
        findings.append({'rule_id': 'ARCH-SSOT-MODULES', 'path': 'frontend/src/app/AppShell.vue', 'line': 0, 'message': f'hardcoded module arrays {mod_metrics["appshell_hardcoded_arrays"]} exceeds ratchet {b_mod.get("appshell_hardcoded_arrays", 0)}'})
    if mod_metrics['appshell_workspace_excluded'] and not b_mod.get('appshell_workspace_excluded', False):
        findings.append({'rule_id': 'ARCH-SSOT-MODULES', 'path': 'frontend/src/app/AppShell.vue', 'line': 0, 'message': 'WorkspaceView masked by full module exclusion array'})
    allowed_missing = set(b_mod.get('preferences_missing_modules', []))
    extra_missing = sorted(set(mod_metrics['preferences_missing_modules']) - allowed_missing)
    if extra_missing:
        findings.append({'rule_id': 'ARCH-SSOT-MODULES', 'path': 'backend/src/ptb_api/preferences.py', 'line': 13, 'message': f'preferences.py missing modules: {extra_missing}'})

    # ARCH-SSOT-VERSION
    ver_hard, ver_counts = check_version_ssot(root, run_sync=run_sync)
    findings.extend(ver_hard)
    debt['ARCH-SSOT-VERSION'] = {'hardcoded_version_counts': ver_counts}
    b_ver = baselines.get('ARCH-SSOT-VERSION', {}).get('hardcoded_version_counts', {})
    for rel, cnt in ver_counts.items():
        if cnt > b_ver.get(rel, 0):
            findings.append({'rule_id': 'ARCH-SSOT-VERSION', 'path': rel, 'line': 0, 'message': f'hardcoded version count {cnt} exceeds ratchet {b_ver.get(rel, 0)}'})

    # ARCH-SCRIPTS-SPRAWL (0 tolerance)
    findings.extend(check_scripts_sprawl(root))

    # ARCH-UI-OUTLINE
    ui_hard, outline_counts = check_ui_outline_and_xss(root)
    findings.extend(ui_hard)
    debt['ARCH-UI-OUTLINE'] = {'outline_counts': outline_counts}
    b_out = baselines.get('ARCH-UI-OUTLINE', {}).get('outline_counts', {})
    for rel, cnt in outline_counts.items():
        if cnt > b_out.get(rel, 0):
            findings.append({'rule_id': 'ARCH-UI-OUTLINE', 'path': rel, 'line': 0, 'message': f'forbidden CSS outline count {cnt} exceeds ratchet {b_out.get(rel, 0)}'})

    # ARCH-FILE-BUDGET
    fb_metrics, fb_warnings = check_file_budgets(root)
    warnings.extend(fb_warnings)
    debt['ARCH-FILE-BUDGET'] = fb_metrics
    b_fb = baselines.get('ARCH-FILE-BUDGET', {})
    for rel, info in fb_metrics['oversized'].items():
        ceil = b_fb.get('oversized', {}).get(rel)
        if ceil is None or info['lines'] > ceil['lines'] or info['bytes'] > ceil['bytes']:
            findings.append({'rule_id': 'ARCH-FILE-BUDGET', 'path': rel, 'line': 0, 'message': f'oversized file ({info["lines"]}L/{info["bytes"]}B) exceeds cap/ratchet ({ceil})'})
    for rel, cnt in fb_metrics['semicolons'].items():
        ceil = b_fb.get('semicolons', {}).get(rel, 0)
        if cnt > ceil:
            findings.append({'rule_id': 'ARCH-FILE-BUDGET', 'path': rel, 'line': 0, 'message': f'Python semicolon count {cnt} exceeds ratchet {ceil}'})
    for rel, avg in fb_metrics['compressed_css'].items():
        ceil = b_fb.get('compressed_css', {}).get(rel, 0)
        if avg > ceil:
            findings.append({'rule_id': 'ARCH-FILE-BUDGET', 'path': rel, 'line': 0, 'message': f'compressed CSS avg {avg}B/line exceeds ratchet {ceil}B/line'})

    # ARCH-PY-LINT
    lint_hard, ruff_counts = check_python_lint(root)
    findings.extend(lint_hard)
    debt['ARCH-PY-LINT'] = {'ruff_counts': ruff_counts}
    b_ruff = baselines.get('ARCH-PY-LINT', {}).get('ruff_counts', {})
    for rel, code_map in ruff_counts.items():
        b_map = b_ruff.get(rel, {})
        for code, cnt in code_map.items():
            if cnt > b_map.get(code, 0):
                findings.append({'rule_id': 'ARCH-PY-LINT', 'path': rel, 'line': 0, 'message': f'ruff {code} count {cnt} exceeds ratchet {b_map.get(code, 0)}'})

    # ARCH-DOC-BLOAT & ARCH-SCIENTIFIC-GUARDS (0 tolerance)
    findings.extend(check_doc_bloat(root))
    findings.extend(check_scientific_guards(root))

    errors = [f'{f["path"]}: [{f["rule_id"]}] {f["message"]}' for f in findings]
    summary = {
        'error_count': len(findings),
        'warning_count': len(warnings),
        'strict_zero': strict_zero,
        'ratchet_pending_files': {
            'appshell_hardcoded_arrays': mod_metrics['appshell_hardcoded_arrays'],
            'preferences_missing_modules': len(mod_metrics['preferences_missing_modules']),
            'hardcoded_version_files': len(ver_counts),
            'outline_files': len(outline_counts),
            'oversized_files': len(fb_metrics['oversized']),
            'python_semicolon_files': len(fb_metrics['semicolons']),
            'compressed_css_files': len(fb_metrics['compressed_css']),
            'ruff_files': len(ruff_counts),
        },
    }
    return {
        'tool': 'check_architecture',
        'status': 'failed' if findings else 'passed',
        'errors': errors,
        'findings': findings,
        'warnings': warnings,
        'summary': summary,
        'measured_debt': debt,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict-zero', action='store_true', help='Ignore Wave 2 ratchet baselines and report all remaining debt')
    parser.add_argument('--report-baselines', action='store_true', help='Include full measured debt breakdown for Wave 2 cleanup')
    args = parser.parse_args(argv)
    report = evaluate_all(ROOT, strict_zero=args.strict_zero)
    output = {k: v for k, v in report.items() if k != 'measured_debt'}
    if args.report_baselines:
        output['measured_debt'] = report['measured_debt']
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 1 if report['findings'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
