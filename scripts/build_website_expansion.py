"""Assemble the static, accessible listening lab and source-backed support sections."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import struct
from pathlib import Path

from build_website_gl_comparison import verify as verify_three_way
from website_audio_baseline import verify as verify_basic_gl

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'temporary-site'


def esc(s):
    return html.escape(str(s), quote=True)


def load_module_titles():
    """Read authoritative module IDs and Chinese titles from contracts/modules.json (SSOT)."""
    data = json.loads((ROOT / 'contracts/modules.json').read_text('utf-8'))
    modules = {row['id']: row['zhTitle'] for row in data['modules']}
    assert modules, 'contracts/modules.json must contain modules'
    return modules


def load_tutorials_spec():
    """Read and validate the single-source tutorial catalog against contracts/modules.json."""
    spec = json.loads((SITE / 'content/tutorials.json').read_text('utf-8'))
    contract = json.loads((ROOT / 'contracts/modules.json').read_text('utf-8'))['modules']
    expected = {row['id']: row['tutorialSlug'] for row in contract}
    actual = {row['moduleId']: row['slug'] for row in spec['channels']}
    assert actual == expected, f'tutorials.json mismatch with contracts/modules.json: {actual} != {expected}'
    return spec


def learning_showcases(text):
    """Refresh only the two learning showcases, preserving all other sections."""
    divider = re.search(r'<div class="tool-divider\b[\s\S]*?</div>', text).group()
    for section_id in ('paper-reading', 'language-map'):
        text = re.sub(
            r'<div class="tool-divider\b(?:(?!</div>)[\s\S])*?</div>\s*(?=<section class="showcase\b[^>]*id="' + section_id + '")',
            '',
            text,
        )
        text = re.sub(r'<section class="showcase\b[^>]*id="' + section_id + r'"[\s\S]*?</section>', '', text)
    sections = []
    specs = [
        (
            'paper-reading',
            'LITERATURE',
            '慢慢读，<br><em>随手记下来。</em>',
            '切换原文、中文译文与论文解读，标记重要段落，留下自己的批注。',
            '语音学论文精读',
            'Lobster',
            '深色',
            False,
            [
                ('paper-notice-lobster-dark', '请看这里~'),
                ('paper-annotated-lobster-dark', '全屏阅读、荧光标注与批注'),
            ],
        ),
        (
            'language-map',
            'GEOLINGUISTICS',
            '把语言，<br><em>放回地图上。</em>',
            '浏览方言分布与语言现象，对照不同地图，比较各个调查点的记录。',
            '语言地图',
            'Notion',
            '浅色',
            True,
            [
                ('map-sites-notion-light', '苏州、广州、西安、哈尔滨与南京调查点对照'),
                ('map-feature-notion-light', '语言现象分布'),
                ('map-compare-notion-light', '双图对照'),
                ('map-similarity-notion-light', '方言相似性'),
            ],
        ),
    ]
    for sid, eyebrow, title, copy, module, palette, mode, reverse, pictures in specs:
        cards = []
        for index, (file, label) in enumerate(pictures):
            raw = (SITE / 'assets/screens' / (file + '.png')).read_bytes()
            width, height = struct.unpack('>II', raw[16:24])
            caption = f'{module} · {label} · {palette} {mode}'
            full_src = f'assets/screens/{file}.png'
            thumb_path = SITE / 'assets/screens/thumbs' / (file + '.webp')
            img_src = f'assets/screens/thumbs/{file}.webp' if thumb_path.is_file() else full_src
            cards.append(
                f'<a class="screen-link stack-card" style="--card:{index};--z:{index+1}" '
                f'href="{full_src}" data-screen data-caption="{esc(caption)}" '
                f'aria-label="查看{esc(label)}完整截图">'
                f'<img src="{img_src}" width="{width}" height="{height}" loading="lazy" '
                f'alt="{esc(caption)}，完整应用视图"></a>'
            )
        attribution = (
            '<p class="example-note">'
            '<a href="https://arxiv.org/abs/2408.05641" target="_blank" rel="noopener noreferrer">示例论文 · Fan 等（2024）</a>'
            ' · <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a>'
            '<br>中文译文与阅读批注为演示内容。</p>'
            if sid == 'paper-reading'
            else ''
        )
        cls_rev = ' reverse-showcase' if reverse else ''
        backdrop = 'coral' if reverse else 'violet'
        dot = 'rose' if reverse else 'mauve'
        sections.append(
            f'<section class="showcase split-showcase{cls_rev}" id="{sid}" aria-labelledby="{sid}-heading">'
            f'<div class="showcase-copy reveal"><span class="eyebrow">{eyebrow}</span>'
            f'<h2 id="{sid}-heading">{title}</h2><p>{copy}</p>'
            f'<span class="section-label">{module}</span>{attribution}</div>'
            f'<figure class="screen-stage screen-stack stack-{len(pictures)} reveal" id="{sid}-stack" '
            f'style="--turn:{-7 if reverse else 7}deg">'
            f'<span class="stage-backdrop {backdrop}-backdrop"></span>'
            f'<div class="stack-deck">{"".join(cards)}</div>'
            f'<figcaption><span class="palette-dot {dot}"></span>{palette} <span>{mode}</span></figcaption>'
            f'</figure></section>'
        )
    text, count = re.subn(
        r'(<section class="showcase\b[^>]*id="phonology"[\s\S]*?</section>)',
        lambda match: match[0] + ''.join(divider + section for section in sections),
        text,
        count=1,
    )
    assert count == 1
    raw = (SITE / 'assets/screens/home-everforest-light.png').read_bytes()
    width, height = struct.unpack('>II', raw[16:24])
    text = re.sub(
        r'(<img src="(?:/site-releases/r[0-9a-f]{16}/)?assets/screens/(?:thumbs/)?home-everforest-light\.(?:png|webp)" width=")\d+(" height=")\d+',
        lambda m: m[1] + str(width) + m[2] + str(height),
        text,
    )
    return text


def update_learning_only(index_file=None):
    path = index_file or SITE / 'content/home.zh-CN.html'
    before = path.read_text('utf-8')
    after = learning_showcases(before)
    assert learning_showcases(after) == after, 'Learning showcase generation must be idempotent'
    path.write_text(after, 'utf-8')
    if index_file is None:
        main()


def tutorials():
    """Render the tutorial TV and grouped channel catalog from temporary-site/content/tutorials.json."""
    spec = load_tutorials_spec()
    intro = spec['intro']
    channels = spec['channels']
    ready = [ch for ch in channels if ch.get('bvid')]
    planned = [ch for ch in channels if not ch.get('bvid')]
    total_count = 1 + len(channels)
    ready_count = 1 + len(ready)

    ready_buttons = ''.join(
        f'<button type="button" class="tutorial-channel tutorial-available" id="tutorial-{esc(ch["slug"])}" '
        f'data-tutorial="{esc(ch["slug"])}" data-bvid="{esc(ch["bvid"])}" data-title="{esc(ch["title"])}" '
        f'aria-controls="tutorial-screen tutorial-episodes" aria-pressed="false">{esc(ch["label"])}</button>'
        for ch in ready
    )
    planned_buttons = ''.join(
        f'<button type="button" class="tutorial-channel tutorial-planned" id="tutorial-{esc(ch["slug"])}" '
        f'data-tutorial="{esc(ch["slug"])}" aria-controls="tutorial-screen tutorial-episodes" '
        f'aria-pressed="false" disabled>{esc(ch["label"])}</button>'
        for ch in planned
    )

    spec_channel = next(ch for ch in channels if ch.get('episodes'))
    episode_buttons = ''.join(
        f'<button type="button" data-tutorial-episode="{esc(ep["slug"])}" data-bvid="{esc(ep["bvid"])}" '
        f'data-title="{esc(ep["title"])}" aria-controls="tutorial-screen" aria-pressed="false">{esc(ep["label"])}</button>'
        for ep in spec_channel['episodes']
    )

    noscript_items = [
        f'<a href="https://www.bilibili.com/video/{esc(intro["bvid"])}/" target="_blank" rel="noopener noreferrer">{esc(intro["noscriptLabel"])} ↗</a>'
    ]
    for ch in ready:
        noscript_items.append(
            f'<a href="https://www.bilibili.com/video/{esc(ch["bvid"])}/" target="_blank" rel="noopener noreferrer">{esc(ch["noscriptLabel"])} ↗</a>'
        )
    for ep in spec_channel['episodes']:
        if ep.get('noscriptLabel'):
            noscript_items.append(
                f'<a href="https://www.bilibili.com/video/{esc(ep["bvid"])}/" target="_blank" rel="noopener noreferrer">{esc(ep["noscriptLabel"])} ↗</a>'
            )

    return (
        '<section class="content-section tutorial-section" id="tutorials" aria-labelledby="tutorials-heading">\n'
        '      <div class="tutorial-heading reveal">'
        '<div><span class="eyebrow">A LITTLE WATCH &amp; LEARN</span><h2 id="tutorials-heading">使用教程</h2></div>'
        f'<span class="tutorial-progress">已上线 {ready_count} / {total_count} 个视频 <span aria-hidden="true">✦</span></span>'
        '</div>\n'
        '      <div class="tutorial-layout">\n'
        '        <div class="tutorial-viewer reveal">\n'
        '          <div class="tutorial-tv"><div class="tutorial-antenna" aria-hidden="true"></div>\n'
        '            <div class="tutorial-screen" id="tutorial-screen" aria-label="使用教程视频">\n'
        f'              <button type="button" class="tutorial-idle tutorial-idle-trigger" data-tutorial="{esc(intro["slug"])}" '
        f'data-bvid="{esc(intro["bvid"])}" data-title="{esc(intro["title"])}" '
        'aria-controls="tutorial-screen tutorial-episodes" aria-label="播放工具箱介绍视频">'
        '<span class="tutorial-play-icon" aria-hidden="true">▶</span>'
        '<strong>先来认识一下工具箱</strong>'
        '<p>点击这里或选择右侧任意频道，立即开始观看。</p>'
        '<span class="tutorial-idle-spark" aria-hidden="true">✧</span></button>\n'
        '            </div>\n'
        '            <div class="tutorial-tv-chin" aria-hidden="true"><span><i></i> PHONETIC TOOLBOX</span>'
        '<span class="tutorial-speaker"></span><span class="tutorial-dial"></span></div>\n'
        '          </div>\n'
        '          <div class="tutorial-actions">'
        '<button type="button" id="tutorial-fullscreen" hidden>全屏观看 ↗</button>'
        f'<a href="https://www.bilibili.com/video/{esc(intro["bvid"])}/" target="_blank" rel="noopener noreferrer">去 B 站播放 ↗</a>'
        '</div>\n'
        '          <p id="tutorial-status" class="tutorial-status" role="status" aria-live="polite"></p>\n'
        '          <div class="tutorial-episodes" id="tutorial-episodes" hidden role="group" aria-label="语谱图转音频分集">\n'
        f'            <span>{esc(spec_channel["label"])}</span><div>{episode_buttons}</div>\n'
        '          </div>\n'
        f'          <noscript><p>前往 B 站观看：{" · ".join(noscript_items)}</p></noscript>\n'
        '        </div>\n'
        '        <div class="tutorial-channels reveal" role="group" aria-label="教程节目">\n'
        f'          <p class="tutorial-group-label">可观看 · {ready_count} 个频道</p>\n'
        '          <div class="tutorial-channel-grid">'
        f'<button type="button" class="tutorial-channel tutorial-intro" id="tutorial-{esc(intro["slug"])}" '
        f'data-tutorial="{esc(intro["slug"])}" data-bvid="{esc(intro["bvid"])}" data-title="{esc(intro["title"])}" '
        'aria-controls="tutorial-screen tutorial-episodes" aria-pressed="false">介绍 <span aria-hidden="true">▶</span></button>'
        f'{ready_buttons}</div>\n'
        f'          <p class="tutorial-group-label tutorial-group-planned">录制中 · {len(planned)} 个频道</p>\n'
        f'          <div class="tutorial-channel-grid tutorial-planned-grid">{planned_buttons}</div>\n'
        '        </div>\n'
        '      </div>\n'
        '    </section>'
    )


def reference_catalog():
    """Render both reference catalogues from public sources.json and contracts/modules.json."""
    sources = json.loads((ROOT / 'frontend/src/generated/sources.json').read_text('utf-8'))
    modules = load_module_titles()
    assert all(
        module in modules
        for row in sources
        for module in row['modules']
        if re.fullmatch(r'M\d{2}', module)
    ), 'References include an unregistered module'
    groups = [('academic', '学术引用'), ('software', '软件与代码库引用')]
    result = ''
    options = ''.join(f'<option value="{esc(key)}">{esc(name)}</option>' for key, name in modules.items())
    for group, title in groups:
        rows = [s for s in sources if s['acknowledgement_group'] == group]
        result += (
            f'<details class="reference-catalog" data-reference-group="{group}">'
            f'<summary>{title} · {len(rows)} 条<span>展开查看</span></summary>'
            '<div class="reference-catalog-body">'
        )
        result += (
            f'<div class="reference-filters" hidden>'
            f'<label>搜索来源<input type="search" class="reference-query" id="reference-query-{group}" placeholder="搜索论文、项目、作者或模块"></label>'
            f'<label>查看范围<select class="reference-module" id="reference-module-{group}"><option value="">全部模块与公共组件</option>{options}</select></label>'
            '</div>'
        )
        result += (
            f'<p class="reference-count" role="status" aria-live="polite">共 {len(rows)} 条来源</p>'
            f'<div class="reference-results" tabindex="0" role="region" aria-label="{title}列表">'
        )
        for row in rows:
            names = '、'.join(name for key, name in modules.items() if key in row['modules']) or '公共组件'
            citation = row.get('citation') or ' · '.join(filter(None, [row['authors'], row['title']]))
            result += (
                f'<article class="reference-source" data-source-id="{esc(row["id"])}" '
                f'data-modules="{esc(" ".join(row["modules"]))}">'
                f'<h4>{esc(row["title"])}</h4><small>用于：{esc(names)}</small>'
                f'<p class="reference-citation">{esc(citation)}</p>'
            )
            if row.get('reference_note'):
                result += f'<p>{esc(row["reference_note"])}</p>'
            for key, prefix in [('version', '版本：'), ('license', '')]:
                if row.get(key):
                    result += f'<small>{prefix}{esc(row[key])}</small>'
            if row.get('attribution'):
                date = f'（{row["permission_date"]} 作者邮件许可）' if row.get('permission_date') else ''
                result += f'<p>{esc(row["attribution"] + date)}</p>'
            if row.get('adaptation_note'):
                result += '<details class="reference-adaptation"><summary>改写说明</summary><p>' + esc(row['adaptation_note']) + '</p>'
                if row.get('adaptation_caution'):
                    result += '<p>' + esc(row['adaptation_caution']) + '</p>'
                result += '</details>'
            result += '<div class="reference-source-links">'
            for label, url in row['urls'].items():
                assert url.startswith('https://'), f'Unexpected source URL: {row["id"]}'
                result += f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer">{esc(label)} ↗</a>'
            result += '<button type="button" class="reference-copy" hidden>复制引用</button></div></article>'
        result += '</div></div></details>'
    return result


def main():
    verify_basic_gl()
    verify_three_way()
    from build_website_i18n import build
    build()


def _reference_catalog_spans(data):
    """Locate the two outer catalogues, retaining any nested details."""
    starts = [
        match
        for match in re.finditer(rb'<details\b[^>]*\sclass=([\"\'])([^\"\']*)\1[^>]*>', data, re.I)
        if b'reference-catalog' in match[2].split()
    ]
    if len(starts) != 2:
        raise ValueError('Expected exactly two reference catalogues')
    spans = []
    for start in starts:
        depth = 1
        for match in re.finditer(rb'</?details\b[^>]*>', data[start.end():], re.I):
            depth += -1 if match[0].startswith(b'</') else 1
            if depth == 0:
                spans.append((start.start(), start.end() + match.end()))
                break
        else:
            raise ValueError('Unclosed reference catalogue')
    if spans[0][1] > spans[1][0]:
        raise ValueError('Reference catalogues must not contain one another')
    return spans


def _replace_reference_catalogs(data, catalog):
    """Replace catalogue bytes only, preserving gaps, suffixes and line endings."""
    original = _reference_catalog_spans(data)
    replacement = _reference_catalog_spans(catalog)
    chunks = []
    cursor = 0
    for (start, end), (new_start, new_end) in zip(original, replacement):
        chunks.extend((data[cursor:start], catalog[new_start:new_end]))
        cursor = end
    chunks.append(data[cursor:])
    return b''.join(chunks)


def update_references_only(index_file=None):
    """Refresh the common bibliography without regenerating other homepage sections."""
    verify_basic_gl()
    verify_three_way()
    path = Path(index_file) if index_file is not None else SITE / 'content/home.zh-CN.html'
    data = path.read_bytes()
    updated = _replace_reference_catalogs(data, reference_catalog().encode('utf-8'))
    if updated != data:
        path.write_bytes(updated)
    if index_file is None:
        main()


def update_tutorials_only():
    """Refresh tutorial links from content/tutorials.json without changing other homepage work."""
    verify_basic_gl()
    path = SITE / 'content/home.zh-CN.html'
    text = path.read_text('utf-8')
    start = text.index('<section class="content-section tutorial-section"')
    end = text.index('</section>', start) + len('</section>')
    text = text[:start] + tutorials() + text[end:]
    text = re.sub(
        r'site\.js(?:\?v=[a-f0-9]+)?(?=")',
        'site.js?v=' + hashlib.sha256((SITE / 'site.js').read_bytes()).hexdigest()[:12],
        text,
    )
    path.write_text(text, 'utf-8')
    main()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--references-only', action='store_true', help='Refresh only the shared reference catalogues')
    group.add_argument('--tutorials-only', action='store_true', help='Refresh only tutorial links and the script content hash')
    group.add_argument('--learning-only', action='store_true', help='Refresh only paper reading, language map and current home screenshot dimensions')
    parser.add_argument('--index-file', type=Path, help='Owned candidate index.html for --references-only or --learning-only')
    args = parser.parse_args()
    if args.index_file is not None and not (args.references_only or args.learning_only):
        parser.error('--index-file requires --references-only or --learning-only')
    if args.learning_only:
        update_learning_only(args.index_file)
    elif args.references_only:
        update_references_only(args.index_file)
    elif args.tutorials_only:
        update_tutorials_only()
    else:
        main()
