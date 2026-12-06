"""Unit tests for Wave 1 mechanical governance gates (app, website, and docs)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


arch = _load('check_architecture_under_test', 'scripts/check_architecture.py')
web = _load('check_website_architecture_under_test', 'scripts/check_website_architecture.py')
vdocs = _load('validate_docs_under_test', 'scripts/validate_docs.py')


def test_hardcoded_version_detection():
    hits = arch.check_hardcoded_versions('<p>PHONETIC TOOLBOX 3.0</p>\n<h3>PhoneticToolbox 3.1.5</h3>')
    assert len(hits) == 2
    assert not arch.check_hardcoded_versions('<p>PHONETIC TOOLBOX</p>\n<span>{{ version.app_version }}</span>')


def test_outline_violation_and_allowlist():
    exemptions = [
        {
            'path': 'frontend/src/modules/spectrogram-to-audio/SpectralCanvas.vue',
            'selector_contains': '.brush-cursor',
        }
    ]
    bad_vue = '<template><span/></template><style scoped>.prediction-control:focus-visible{outline:2px solid var(--accent)}</style>'
    assert len(arch.find_outline_violations(bad_vue, 'frontend/src/modules/spectrogram-to-audio/Spec2WavPage.vue', exemptions)) == 1
    good_vue = '<template><button/></template><style scoped>button:focus-visible{outline:none;text-decoration:underline}</style>'
    assert not arch.find_outline_violations(good_vue, 'frontend/src/modules/spectrogram-to-audio/Spec2WavPage.vue', exemptions)
    exempt_vue = '<style scoped>.brush-cursor{outline:1px solid #000}</style>'
    assert not arch.find_outline_violations(exempt_vue, 'frontend/src/modules/spectrogram-to-audio/SpectralCanvas.vue', exemptions)


def test_unsafe_html_vhtml_and_innerhtml():
    exemptions = [{'path': 'frontend/src/modules/perception/PerceptionPage.vue', 'expression_prefix': 'safeMarkup('}]
    assert not arch.find_unsafe_html('<div v-html="safeMarkup(text)"/>', 'frontend/src/modules/perception/PerceptionPage.vue', exemptions)
    assert arch.find_unsafe_html('<div v-html="untrustedHtml"/>', 'frontend/src/modules/perception/PerceptionPage.vue', exemptions)
    assert arch.find_unsafe_html('el.innerHTML = userInput;', 'frontend/src/components/Demo.vue', exemptions)


def test_scripts_root_sprawl_blocked(tmp_path: Path):
    (tmp_path / 'contracts').mkdir()
    (tmp_path / 'scripts/manual').mkdir(parents=True)
    (tmp_path / 'scripts/check_architecture.py').write_text('# ok\n', encoding='utf-8')
    allow = {'allowed_subdirs': ['manual'], 'allowed_root_files': ['check_architecture.py']}
    (tmp_path / 'contracts/scripts-root-allowlist.json').write_text(json.dumps(allow), encoding='utf-8')
    assert not arch.check_scripts_sprawl(tmp_path)

    (tmp_path / 'scripts/verify_ad_hoc_dump.py').write_text('# bad\n', encoding='utf-8')
    (tmp_path / 'scripts/unapproved_dir').mkdir()
    findings = arch.check_scripts_sprawl(tmp_path)
    paths = {f['path'] for f in findings}
    assert 'scripts/verify_ad_hoc_dump.py' in paths
    assert 'scripts/unapproved_dir' in paths


def test_python_semicolon_and_silent_fillna():
    assert arch.count_python_semicolons('x = 1; y = 2\n') == 1
    assert arch.count_python_semicolons('text = "keep;semicolon;in;string"\n') == 0
    assert arch.check_silent_fillna('series = df["f0"].fillna(0)\n') == [1]
    assert arch.check_silent_fillna('series = df["f0"].fillna(0.0)\n') == [1]
    assert not arch.check_silent_fillna('series = df["f0"].where(valid, None)\n')


def test_doc_bloat_and_duplicate_rules(tmp_path: Path):
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'docs/project-status.md').write_text('# Status\n\n## Current\nok\n', encoding='utf-8')
    assert not arch.check_doc_bloat(tmp_path)

    (tmp_path / 'CLAUDE.md').write_text('duplicate\n', encoding='utf-8')
    (tmp_path / 'docs/project-status.md').write_text('x' * 26000, encoding='utf-8')
    findings = arch.check_doc_bloat(tmp_path)
    paths = {f['path'] for f in findings}
    assert 'CLAUDE.md' in paths
    assert 'docs/project-status.md' in paths


def test_module_ssot_drift_detection(tmp_path: Path):
    (tmp_path / 'contracts').mkdir()
    (tmp_path / 'frontend/src/app').mkdir(parents=True)
    (tmp_path / 'backend/src/ptb_api').mkdir(parents=True)
    (tmp_path / 'scripts').mkdir()
    modules = {
        'modules': [
            {'id': f'M{i:02d}', 'serverPreferences': True}
            for i in range(1, 7)
        ]
    }
    (tmp_path / 'contracts/modules.json').write_text(json.dumps(modules), encoding='utf-8')
    (tmp_path / 'frontend/src/app/registry.ts').write_text(
        "".join(f"{{id:'M{i:02d}',title:'t'}}" for i in range(1, 6)),
        encoding='utf-8',
    )
    (tmp_path / 'frontend/src/app/AppShell.vue').write_text(
        "<script>const x = ['M01','M02','M03','M04','M05'];</script>",
        encoding='utf-8',
    )
    (tmp_path / 'backend/src/ptb_api/preferences.py').write_text(
        "ModuleId = Literal['APP','M01','M02','M03','M04','M05']\n",
        encoding='utf-8',
    )
    (tmp_path / 'scripts/Start-Research-Workbench.ps1').write_text(
        "[ValidateSet('home','M01','M02','M03','M04','M05','M06')]\n",
        encoding='utf-8',
    )
    hard, metrics = arch.check_module_ssot(tmp_path)
    assert any('registry.ts' in f['path'] for f in hard)
    assert metrics['appshell_hardcoded_arrays'] == 1
    assert metrics['preferences_missing_modules'] == ['M06']


def test_website_xss_and_w1_concat_detection():
    assert web.find_website_xss('node.innerHTML = payload;')
    assert web.find_website_xss('document.write("hi");')
    assert web.find_website_xss('eval(cmd);')
    assert not web.find_website_xss('node.textContent = payload;')

    en_bad = 'el.textContent = "Showing  " + n;\na.setAttribute("aria-label", "Watch on Bilibili"+v.title);'
    w1_hits = web.find_w1_js_concat_issues(en_bad, 'en')
    assert len(w1_hits) >= 2
    en_good = 'img.src = "data:" + file.mime + ";base64," + file.data;\nel.textContent = "Showing " + n + " sources";'
    assert not web.find_w1_js_concat_issues(en_good, 'en')


def test_website_dead_css_extractor():
    css = '/* .ignored-comment {} */ .used-a, .dead-b { color: red; } @media (max-width: 800px) { .dead-c:hover { display: none; } }'
    classes = web.extract_css_classes(css)
    assert classes == {'used-a', 'dead-b', 'dead-c'}


def test_validate_docs_ephemeral_output_helper():
    assert vdocs.is_ephemeral_output_link('docs/testing/sample.md', (ROOT / 'output/validation/old/a.png').resolve())
    assert vdocs.is_ephemeral_output_link('docs/references/audit.md', (ROOT / 'dist/old/a.exe').resolve())
    assert not vdocs.is_ephemeral_output_link('docs/testing/sample.md', (ROOT / 'docs/missing.md').resolve())
    assert not vdocs.is_ephemeral_output_link('docs/development/guide.md', (ROOT / 'output/validation/a.png').resolve())
