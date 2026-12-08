"""Static architecture, baseline, i18n, XSS, progressive enhancement, and budget gates for temporary-site/."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'temporary-site'
sys.path.insert(0, str(Path(__file__).resolve().parent))

XSS_PATTERNS = [
    ('innerHTML', re.compile(r'\.innerHTML\s*=')),
    ('outerHTML', re.compile(r'\.outerHTML\s*=')),
    ('insertAdjacentHTML', re.compile(r'\.insertAdjacentHTML\s*\(')),
    ('document.write', re.compile(r'\bdocument\.write\s*\(')),
    ('eval', re.compile(r'(?<![\w.])eval\s*\(')),
    ('new Function', re.compile(r'\bnew\s+Function\s*\(')),
    ('javascript-url', re.compile(r'["\']javascript:', re.I)),
]

OUTDATED_MONOLINGUAL_PATTERNS = {
    'en': [re.compile(r'application and video tutorials are currently in Chinese', re.I)],
    'ja': [re.compile(r'アプリ本体と動画チュートリアルは現在、中国語で提供しています')],
}

LEGACY_DEAD_EXPANSION_SYMBOLS = (
    'CHAPTER_DIVIDERS',
    'CHAPTER_STYLES',
    'def upcoming(',
    'def feature_ribbon(',
    'def release_html(',
    'def showcase(',
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_website_xss(code: str) -> list[tuple[int, str]]:
    hits = []
    for idx, line in enumerate(code.splitlines(), 1):
        for label, pattern in XSS_PATTERNS:
            if pattern.search(line):
                hits.append((idx, label))
    return hits


def find_w1_js_concat_issues(code: str, lang: str) -> list[tuple[int, str]]:
    hits = []
    for idx, line in enumerate(code.splitlines(), 1):
        if re.search(r'["\'][^"\']*\s{2,}[^"\']*["\']', line):
            hits.append((idx, 'double-space-literal'))
        if lang == 'en':
            for match in re.finditer(r'["\']([A-Za-z][A-Za-z0-9 ,.:;!?/-]*[A-Za-z])["\']\s*\+\s*([A-Za-z_$])', line):
                if match.group(1).lower() != 'data':
                    hits.append((idx, f'glued-right:{match.group(1)}'))
            for match in re.finditer(r'([A-Za-z0-9_$\)])\s*\+\s*["\']([A-Za-z][A-Za-z0-9 ,.:;!?/-]*)["\']', line):
                frag = match.group(2)
                if not re.match(r'^(px|ms|s|deg|%|rem|em|data)$', frag):
                    hits.append((idx, f'glued-left:{frag[:24]}'))
    return hits


def extract_css_classes(css_text: str) -> set[str]:
    cleaned = re.sub(r'/\*[\s\S]*?\*/', '', css_text)
    sel_chunks: list[str] = []
    buf: list[str] = []
    in_at_rule: list[bool] = []
    for ch in cleaned:
        if ch == '{':
            header = ''.join(buf).strip()
            buf = []
            if header.startswith('@'):
                in_at_rule.append(True)
            else:
                in_at_rule.append(False)
                sel_chunks.append(header)
        elif ch == '}':
            buf = []
            if in_at_rule:
                in_at_rule.pop()
        elif not in_at_rule or in_at_rule[-1]:
            buf.append(ch)
    classes: set[str] = set()
    for selector in sel_chunks:
        for match in re.finditer(r'\.([A-Za-z_-][A-Za-z0-9_-]*)', selector):
            classes.add(match.group(1))
    return classes


def check_audio_baselines(site: Path) -> list[dict]:
    findings = []
    try:
        import website_audio_baseline
        website_audio_baseline.verify(site)
    except Exception as exc:
        findings.append({'rule_id': 'WEB-AUDIO-BASELINE', 'path': 'temporary-site/assets/spectrogram-examples/basic-gl-baseline.json', 'line': 0, 'message': f'basic GL baseline failed: {exc}'})
    try:
        import build_website_gl_comparison
        build_website_gl_comparison.verify(site)
    except Exception as exc:
        findings.append({'rule_id': 'WEB-AUDIO-BASELINE', 'path': 'temporary-site/assets/spectrogram-examples/three-way-baseline.json', 'line': 0, 'message': f'multi-way GL baseline failed: {exc}'})
    return findings


def check_i18n_and_w1(root: Path, site: Path) -> tuple[list[dict], dict]:
    hard = []
    debt = {'outdated_monolingual_claims': {}, 'w1_js_concat_counts': {}}
    try:
        import build_website_i18n
        with redirect_stdout(io.StringIO()):
            build_website_i18n.build(check=True)
    except BaseException as exc:
        hard.append({'rule_id': 'WEB-I18N-DRIFT', 'path': 'temporary-site/locales', 'line': 0, 'message': f'build_website_i18n --check failed: {exc}'})

    for lang, patterns in OUTDATED_MONOLINGUAL_PATTERNS.items():
        loc_path = site / f'locales/{lang}.json'
        if not loc_path.is_file():
            continue
        txt = loc_path.read_text('utf-8')
        hits = sum(len(pat.findall(txt)) for pat in patterns)
        if hits:
            debt['outdated_monolingual_claims'][f'temporary-site/locales/{lang}.json'] = hits

    for lang in ('en', 'ja'):
        for js_name in ('site.js', 'site-stats.js'):
            js_path = site / f'{lang}/{js_name}'
            if not js_path.is_file():
                continue
            hits = find_w1_js_concat_issues(js_path.read_text('utf-8'), lang)
            if hits:
                debt['w1_js_concat_counts'][f'temporary-site/{lang}/{js_name}'] = len(hits)
    return hard, debt


def check_ssot_refs(root: Path, site: Path) -> tuple[list[dict], dict]:
    hard = []
    debt = {
        'regex_scrapes_registry_ts': False,
        'missing_reference_source_ids': 0,
        'dead_expansion_symbols': [],
    }
    exp_path = root / 'scripts/build_website_expansion.py'
    if exp_path.is_file():
        exp_text = exp_path.read_text('utf-8')
        if 'registry.ts' in exp_text and re.search(r"re\.findall\([^)]*id:'", exp_text):
            debt['regex_scrapes_registry_ts'] = True
        debt['dead_expansion_symbols'] = [sym for sym in LEGACY_DEAD_EXPANSION_SYMBOLS if sym in exp_text]

    home_path = site / 'content/home.zh-CN.html'
    src_path = root / 'frontend/src/generated/sources.json'
    if home_path.is_file() and src_path.is_file():
        home_ids = set(re.findall(r'data-source-id="([^"]+)"', home_path.read_text('utf-8')))
        expected_ids = {row['id'] for row in json.loads(src_path.read_text('utf-8'))}
        missing = sorted(expected_ids - home_ids)
        extra = sorted(home_ids - expected_ids)
        if extra:
            hard.append({'rule_id': 'WEB-SSOT-REFS', 'path': 'temporary-site/content/home.zh-CN.html', 'line': 0, 'message': f'unknown source IDs in website HTML: {extra[:10]}'})
        debt['missing_reference_source_ids'] = len(missing)

    mod_path = root / 'contracts/modules.json'
    if home_path.is_file() and mod_path.is_file():
        home_text = home_path.read_text('utf-8')
        slugs = set(re.findall(r'data-tutorial="([^"]+)"', home_text)) - {'intro'}
        expected_slugs = {m['tutorialSlug'] for m in json.loads(mod_path.read_text('utf-8')).get('modules', []) if m.get('tutorialSlug')}
        if slugs != expected_slugs:
            hard.append({
                'rule_id': 'WEB-SSOT-REFS',
                'path': 'temporary-site/content/home.zh-CN.html',
                'line': 0,
                'message': f'tutorial slugs mismatch contracts/modules.json: extra={sorted(slugs - expected_slugs)} missing={sorted(expected_slugs - slugs)}',
            })
    return hard, debt


def check_sync_allowlist(root: Path, site: Path) -> dict:
    import sync_website_from_public
    index_path = site / 'index.html'
    unmapped = []
    if index_path.is_file():
        html = index_path.read_text('utf-8')
        refs = re.findall(r'<(?:link|script)\b[^>]+(?:href|src)="([^"?#]+)', html, re.I)
        for ref in sorted(set(refs)):
            if ref.startswith(('http://', 'https://', '/', 'data:')):
                continue
            if not ref.endswith(('.css', '.js')):
                continue
            url = f'https://www.phonetictoolbox.com/site-releases/r0000000000000000/{ref}'
            if sync_website_from_public.local_name(url) is None:
                unmapped.append(ref)
    return {'unmapped_public_assets': unmapped}


def check_xss(site: Path) -> list[dict]:
    findings = []
    candidates = sorted(site.glob('*.js'))
    for lang in ('en', 'ja'):
        if (site / lang).is_dir():
            candidates.extend(sorted((site / lang).glob('*.js')))
    for path in candidates:
        rel = path.relative_to(ROOT).as_posix()
        for line_no, label in find_website_xss(path.read_text('utf-8')):
            findings.append({'rule_id': 'WEB-XSS-DOM', 'path': rel, 'line': line_no, 'message': f'forbidden DOM/XSS sink: {label}'})
    return findings


def check_progressive_nojs(site: Path) -> dict:
    debt = {
        'hidden_macos_summary_css': False,
        'static_hidden_release_panels': 0,
        'non_button_tutorial_play_mark': False,
    }
    site_css = site / 'site.css'
    if site_css.is_file():
        css = site_css.read_text('utf-8')
        if re.search(r'\.macos-help\s+summary\s*\{[^}]*display\s*:\s*none', css, re.I):
            debt['hidden_macos_summary_css'] = True
    home_html = site / 'content/home.zh-CN.html'
    if home_html.is_file():
        html = home_html.read_text('utf-8')
        debt['static_hidden_release_panels'] = len(
            re.findall(r'<[a-z]+\b[^>]*role="tabpanel"[^>]*\bhidden\b', html, re.I)
        )
        debt['non_button_tutorial_play_mark'] = bool(
            re.search(r'<span\b[^>]*class="tutorial-play-mark"[^>]*aria-hidden="true"', html, re.I)
        )
    return debt


def check_asset_budgets_and_publish(root: Path, site: Path) -> tuple[list[dict], dict]:
    hard = []
    budget_cfg = json.loads((root / 'contracts/website-asset-budget.json').read_text('utf-8'))
    targets = budget_cfg['targets']
    debt = {
        'svg_embedded_base64_bytes': {},
        'large_cold_assets_bytes': {},
        'cold_non_video_total_bytes': 0,
        'css_bytes': {},
        'css_avg_line_bytes': {},
        'js_bytes': {},
        'publish_missing_suffixes': [],
        'publish_missing_css_scans': [],
    }
    if (site / 'assets').is_dir():
        for svg in sorted((site / 'assets').rglob('*.svg')):
            txt = svg.read_text('utf-8', errors='replace')
            b64 = sum(len(m.group(0)) for m in re.finditer(r'data:image/[^;"\']+?;base64,[A-Za-z0-9+/=]+', txt))
            if b64 > targets['max_svg_embedded_base64_bytes']:
                debt['svg_embedded_base64_bytes'][svg.relative_to(site).as_posix()] = b64

    total_cold = 0
    for rel in budget_cfg.get('cold_load_assets', []):
        p = site / rel
        if not p.is_file():
            continue
        sz = p.stat().st_size
        total_cold += sz
        limit = targets['max_font_bytes'] if rel.endswith(('.ttf', '.otf', '.woff2')) else targets['max_hero_image_bytes']
        if sz > limit:
            debt['large_cold_assets_bytes'][rel] = sz
    debt['cold_non_video_total_bytes'] = total_cold

    index_path = site / 'index.html'
    if index_path.is_file() and targets.get('require_video_preload_none'):
        html = index_path.read_text('utf-8')
        for match in re.finditer(r'<video\b[^>]*>', html, re.I):
            if not re.search(r'\bpreload\s*=\s*["\']none["\']', match.group(0), re.I):
                hard.append({'rule_id': 'WEB-ASSET-BUDGET', 'path': 'temporary-site/index.html', 'line': 0, 'message': f'video tag missing preload="none": {match.group(0)[:80]}'})

    for name in ('site.css', 'site-languages.css', 'ime-downloads.css', 'site-stats.css'):
        p = site / name
        if not p.is_file():
            continue
        raw = p.read_bytes()
        text = raw.decode('utf-8')
        for ref in sorted(set(re.findall(r"url\(['\"]?(assets/[^)'\"?#]+)", text))):
            if not (site / ref).is_file():
                hard.append({'rule_id': 'WEB-ASSET-BUDGET', 'path': f'temporary-site/{name}', 'line': 0, 'message': f'missing CSS asset target: {ref}'})
        lines = max(1, len(text.splitlines()))
        avg = round(len(raw) / lines)
        if len(raw) > targets['max_css_bytes']:
            debt['css_bytes'][name] = len(raw)
        if len(raw) > 4000 and avg > targets['max_css_avg_line_bytes']:
            debt['css_avg_line_bytes'][name] = avg

    for name in ('site.js', 'site-languages.js', 'ime-downloads.js', 'site-stats.js'):
        p = site / name
        if not p.is_file():
            continue
        sz = p.stat().st_size
        if sz > targets['max_js_bytes']:
            debt['js_bytes'][name] = sz

    pub_path = root / 'deployment/temporary-site/publish.py'
    if pub_path.is_file():
        pub_text = pub_path.read_text('utf-8')
        suf_match = re.search(r'path\.suffix\s+in\s+\{([^}]+)\}', pub_text)
        existing_suffixes = set(re.findall(r"'(\.[a-z0-9]+)'", suf_match.group(1))) if suf_match else set()
        debt['publish_missing_suffixes'] = sorted(set(targets['required_publish_suffixes']) - existing_suffixes)
        scanned_css = set(re.findall(r"files\['([^']+\.css)'\]", pub_text))
        # Also allow loop over all css keys if refactored in Wave 2
        if re.search(r"for\s+\w+\s+in\s+.*css", pub_text):
            scanned_css.update(targets['required_publish_css_scans'])
        debt['publish_missing_css_scans'] = sorted(set(targets['required_publish_css_scans']) - scanned_css)
    return hard, debt


def check_dead_css_and_preview(site: Path) -> dict:
    debt = {
        'dead_css_classes': {},
        'write_only_language_storage': False,
        'stale_design_preview': False,
    }
    html_parts = [
        (site / rel).read_text('utf-8')
        for rel in ('index.html', 'en/index.html', 'ja/index.html')
        if (site / rel).is_file()
    ]
    js_parts = [
        (site / rel).read_text('utf-8')
        for rel in ('site.js', 'site-languages.js', 'ime-downloads.js', 'site-stats.js')
        if (site / rel).is_file()
    ]
    used_classes: set[str] = set()
    for doc in html_parts:
        for match in re.finditer(r'\bclass="([^"]+)"', doc):
            used_classes.update(match.group(1).split())
    js_tokens = set(re.findall(r'[A-Za-z][A-Za-z0-9_-]+', '\n'.join(js_parts)))
    for css_name in ('site.css', 'site-languages.css', 'ime-downloads.css', 'site-stats.css'):
        p = site / css_name
        if not p.is_file():
            continue
        unused = sorted(c for c in extract_css_classes(p.read_text('utf-8')) if c not in used_classes and c not in js_tokens)
        if unused:
            debt['dead_css_classes'][css_name] = unused

    lang_js = site / 'site-languages.js'
    if lang_js.is_file() and 'ptb-website-language' in lang_js.read_text('utf-8'):
        debt['write_only_language_storage'] = True

    parity_path = site / 'design-preview/content-parity.json'
    if parity_path.is_file():
        parity = json.loads(parity_path.read_text('utf-8'))
        recorded = parity.get('source_sha256')
        current_hashes = {
            sha256_bytes((site / rel).read_bytes())
            for rel in ('index.html', 'content/home.zh-CN.html')
            if (site / rel).is_file()
        }
        if recorded not in current_hashes:
            debt['stale_design_preview'] = True
    return debt


def evaluate_all(root: Path = ROOT, site: Path = SITE, *, strict_zero: bool = False) -> dict:
    baseline_path = root / 'contracts/quality-baselines/website-baselines.json'
    baselines = {} if strict_zero or not baseline_path.is_file() else json.loads(baseline_path.read_text('utf-8'))
    budget_cfg = json.loads((root / 'contracts/website-asset-budget.json').read_text('utf-8'))
    targets = budget_cfg['targets']
    budget_ratchet = {} if strict_zero else budget_cfg.get('ratchet_ceilings', {})

    findings: list[dict] = []
    debt: dict = {}

    # 1. Audio baselines (0 tolerance)
    findings.extend(check_audio_baselines(site))

    # 2. i18n drift + A4 + W1
    i18n_hard, i18n_debt = check_i18n_and_w1(root, site)
    findings.extend(i18n_hard)
    debt['WEB-I18N-DRIFT'] = i18n_debt
    b_i18n = baselines.get('WEB-I18N-DRIFT', {})
    for rel, cnt in i18n_debt['outdated_monolingual_claims'].items():
        if cnt > b_i18n.get('outdated_monolingual_claims', {}).get(rel, 0):
            findings.append({'rule_id': 'WEB-I18N-DRIFT', 'path': rel, 'line': 0, 'message': f'outdated Chinese-only app claim ({cnt}) exceeds ratchet'})
    for rel, cnt in i18n_debt['w1_js_concat_counts'].items():
        if cnt > b_i18n.get('w1_js_concat_counts', {}).get(rel, 0):
            findings.append({'rule_id': 'WEB-I18N-DRIFT', 'path': rel, 'line': 0, 'message': f'W1 JS double-space/glued concat count ({cnt}) exceeds ratchet'})

    # 3. SSOT refs + B1 + C3/C4
    ref_hard, ref_debt = check_ssot_refs(root, site)
    findings.extend(ref_hard)
    debt['WEB-SSOT-REFS'] = ref_debt
    b_ref = baselines.get('WEB-SSOT-REFS', {})
    if ref_debt['regex_scrapes_registry_ts'] and not b_ref.get('regex_scrapes_registry_ts', False):
        findings.append({'rule_id': 'WEB-SSOT-REFS', 'path': 'scripts/build_website_expansion.py', 'line': 112, 'message': 'forbidden regex scraping of registry.ts; consume contracts/modules.json'})
    if ref_debt['missing_reference_source_ids'] > b_ref.get('missing_reference_source_ids', 0):
        findings.append({'rule_id': 'WEB-SSOT-REFS', 'path': 'temporary-site/content/home.zh-CN.html', 'line': 0, 'message': f'{ref_debt["missing_reference_source_ids"]} missing source IDs vs sources.json exceeds ratchet'})
    extra_dead_syms = sorted(set(ref_debt['dead_expansion_symbols']) - set(b_ref.get('dead_expansion_symbols', [])))
    if extra_dead_syms:
        findings.append({'rule_id': 'WEB-SSOT-REFS', 'path': 'scripts/build_website_expansion.py', 'line': 0, 'message': f'legacy dead expansion symbols present: {extra_dead_syms}'})

    # 4. Sync allowlist (B2)
    sync_debt = check_sync_allowlist(root, site)
    debt['WEB-SYNC-ALLOWLIST'] = sync_debt
    b_sync = set(baselines.get('WEB-SYNC-ALLOWLIST', {}).get('unmapped_public_assets', []))
    extra_unmapped = sorted(set(sync_debt['unmapped_public_assets']) - b_sync)
    if extra_unmapped:
        findings.append({'rule_id': 'WEB-SYNC-ALLOWLIST', 'path': 'scripts/sync_website_from_public.py', 'line': 49, 'message': f'unmapped public website assets: {extra_unmapped}'})

    # 5. XSS (0 tolerance)
    findings.extend(check_xss(site))

    # 6. Progressive no-JS (A3, A5, A8)
    nojs_debt = check_progressive_nojs(site)
    debt['WEB-PROGRESSIVE-NOJS'] = nojs_debt
    b_nojs = baselines.get('WEB-PROGRESSIVE-NOJS', {})
    if nojs_debt['hidden_macos_summary_css'] and not b_nojs.get('hidden_macos_summary_css', False):
        findings.append({'rule_id': 'WEB-PROGRESSIVE-NOJS', 'path': 'temporary-site/site.css', 'line': 0, 'message': '.macos-help summary display:none breaks no-JS macOS instructions (A3)'})
    if nojs_debt['static_hidden_release_panels'] > b_nojs.get('static_hidden_release_panels', 0):
        findings.append({'rule_id': 'WEB-PROGRESSIVE-NOJS', 'path': 'temporary-site/content/home.zh-CN.html', 'line': 0, 'message': f'{nojs_debt["static_hidden_release_panels"]} static hidden release panels exceed ratchet (A5)'})
    if nojs_debt['non_button_tutorial_play_mark'] and not b_nojs.get('non_button_tutorial_play_mark', False):
        findings.append({'rule_id': 'WEB-PROGRESSIVE-NOJS', 'path': 'temporary-site/content/home.zh-CN.html', 'line': 0, 'message': 'decorative non-button .tutorial-play-mark with aria-hidden (A8)'})

    # 7. Asset budgets + publish.py (P1)
    asset_hard, asset_debt = check_asset_budgets_and_publish(root, site)
    findings.extend(asset_hard)
    debt['WEB-ASSET-BUDGET'] = asset_debt
    b_pub = baselines.get('WEB-ASSET-BUDGET', {})
    for rel, b64 in asset_debt['svg_embedded_base64_bytes'].items():
        if b64 > budget_ratchet.get('svg_embedded_base64_bytes', {}).get(rel, targets['max_svg_embedded_base64_bytes']):
            findings.append({'rule_id': 'WEB-ASSET-BUDGET', 'path': f'temporary-site/{rel}', 'line': 0, 'message': f'SVG embedded base64 {b64}B exceeds budget/ratchet'})
    for rel, sz in asset_debt['large_cold_assets_bytes'].items():
        limit = targets['max_font_bytes'] if rel.endswith(('.ttf', '.otf', '.woff2')) else targets['max_hero_image_bytes']
        ceil = budget_ratchet.get('large_cold_assets_bytes', {}).get(rel, limit)
        if sz > ceil:
            findings.append({'rule_id': 'WEB-ASSET-BUDGET', 'path': f'temporary-site/{rel}', 'line': 0, 'message': f'cold asset {sz}B exceeds budget/ratchet {ceil}B'})
    cold_ceil = budget_ratchet.get('cold_non_video_total_bytes', targets['max_cold_non_video_total_bytes'])
    if asset_debt['cold_non_video_total_bytes'] > cold_ceil:
        findings.append({'rule_id': 'WEB-ASSET-BUDGET', 'path': 'temporary-site/assets', 'line': 0, 'message': f'cold non-video total {asset_debt["cold_non_video_total_bytes"]}B exceeds budget/ratchet {cold_ceil}B'})
    for name, sz in asset_debt['css_bytes'].items():
        if sz > budget_ratchet.get('css_bytes', {}).get(name, targets['max_css_bytes']):
            findings.append({'rule_id': 'WEB-ASSET-BUDGET', 'path': f'temporary-site/{name}', 'line': 0, 'message': f'CSS size {sz}B exceeds budget/ratchet'})
    for name, avg in asset_debt['css_avg_line_bytes'].items():
        if avg > budget_ratchet.get('css_avg_line_bytes', {}).get(name, targets['max_css_avg_line_bytes']):
            findings.append({'rule_id': 'WEB-ASSET-BUDGET', 'path': f'temporary-site/{name}', 'line': 0, 'message': f'CSS avg {avg}B/line exceeds budget/ratchet'})
    for name, sz in asset_debt['js_bytes'].items():
        if sz > budget_ratchet.get('js_bytes', {}).get(name, targets['max_js_bytes']):
            findings.append({'rule_id': 'WEB-ASSET-BUDGET', 'path': f'temporary-site/{name}', 'line': 0, 'message': f'JS size {sz}B exceeds budget/ratchet'})
    extra_suf = sorted(set(asset_debt['publish_missing_suffixes']) - set(b_pub.get('publish_missing_suffixes', [])))
    if extra_suf:
        findings.append({'rule_id': 'WEB-ASSET-BUDGET', 'path': 'deployment/temporary-site/publish.py', 'line': 57, 'message': f'publish.py missing suffix allowlist entries: {extra_suf}'})
    extra_scan = sorted(set(asset_debt['publish_missing_css_scans']) - set(b_pub.get('publish_missing_css_scans', [])))
    if extra_scan:
        findings.append({'rule_id': 'WEB-ASSET-BUDGET', 'path': 'deployment/temporary-site/publish.py', 'line': 41, 'message': f'publish.py missing CSS url() scans: {extra_scan}'})

    # 8. Dead CSS + C2 + preview drift (B3)
    dead_debt = check_dead_css_and_preview(site)
    debt['WEB-DEAD-CSS-PREVIEW'] = dead_debt
    b_dead = baselines.get('WEB-DEAD-CSS-PREVIEW', {})
    for css_name, classes in dead_debt['dead_css_classes'].items():
        allowed = set(b_dead.get('dead_css_classes', {}).get(css_name, []))
        extra_cls = sorted(set(classes) - allowed)
        if extra_cls:
            findings.append({'rule_id': 'WEB-DEAD-CSS-PREVIEW', 'path': f'temporary-site/{css_name}', 'line': 0, 'message': f'new unused CSS classes: {extra_cls}'})
    if dead_debt['write_only_language_storage'] and not b_dead.get('write_only_language_storage', False):
        findings.append({'rule_id': 'WEB-DEAD-CSS-PREVIEW', 'path': 'temporary-site/site-languages.js', 'line': 65, 'message': 'write-only ptb-website-language localStorage write (C2)'})
    if dead_debt['stale_design_preview'] and not b_dead.get('stale_design_preview', False):
        findings.append({'rule_id': 'WEB-DEAD-CSS-PREVIEW', 'path': 'temporary-site/design-preview/content-parity.json', 'line': 0, 'message': 'design-preview content-parity.json SHA-256 drifted behind current homepage (B3)'})

    errors = [f'{f["path"]}: [{f["rule_id"]}] {f["message"]}' for f in findings]
    return {
        'tool': 'check_website_architecture',
        'status': 'failed' if findings else 'passed',
        'errors': errors,
        'findings': findings,
        'summary': {
            'error_count': len(findings),
            'strict_zero': strict_zero,
            'pending_wave2_items': {
                'A3_hidden_macos_summary': nojs_debt['hidden_macos_summary_css'],
                'A4_outdated_monolingual_files': len(i18n_debt['outdated_monolingual_claims']),
                'A5_static_hidden_release_panels': nojs_debt['static_hidden_release_panels'],
                'A8_non_button_play_mark': nojs_debt['non_button_tutorial_play_mark'],
                'W1_js_concat_files': i18n_debt['w1_js_concat_counts'],
                'B1_regex_scrapes_registry': ref_debt['regex_scrapes_registry_ts'],
                'B1_missing_reference_ids': ref_debt['missing_reference_source_ids'],
                'B2_unmapped_sync_assets': sync_debt['unmapped_public_assets'],
                'B3_stale_design_preview': dead_debt['stale_design_preview'],
                'C1_dead_css_counts': {k: len(v) for k, v in dead_debt['dead_css_classes'].items()},
                'C2_write_only_lang_storage': dead_debt['write_only_language_storage'],
                'C3_C4_dead_expansion_symbols': len(ref_debt['dead_expansion_symbols']),
                'P1_publish_missing_suffixes': asset_debt['publish_missing_suffixes'],
                'P1_publish_missing_css_scans': asset_debt['publish_missing_css_scans'],
            },
        },
        'measured_debt': debt,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict-zero', action='store_true', help='Ignore Wave 2 ratchet baselines and report all website debt')
    parser.add_argument('--report-baselines', action='store_true', help='Include full Wave 2 baseline debt breakdown')
    args = parser.parse_args(argv)
    report = evaluate_all(ROOT, SITE, strict_zero=args.strict_zero)
    output = {k: v for k, v in report.items() if k != 'measured_debt'}
    if args.report_baselines:
        output['measured_debt'] = report['measured_debt']
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 1 if report['findings'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
