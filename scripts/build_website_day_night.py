"""Archived local visual redesign prototype (B3).

Historical preview assets were archived to `docs/archive/website-day-night-preview/`.
This script is retained for reference only and is not part of active website builds.
"""
import colorsys
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import random

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'temporary-site'
DESIGN = SITE / 'design-preview'
VOID = {'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}


def style_assets():
    """Original vector UI marks, kept separate from the approved raster artwork."""
    shapes = {
        'brush-oval': ('0 0 400 120', 'M10 61C6 29 46 10 99 8L177 4 258 7C325 5 389 24 393 52C404 79 363 103 303 110L211 116 123 113C62 116 8 97 10 61Z', 400, 120),
        'brush-sheet': ('0 0 600 400', 'M8 15 93 10 181 13 276 6 394 9 499 5 589 13 594 75 588 161 596 239 590 320 594 387 502 393 394 389 290 396 192 390 94 394 7 385 12 309 5 234 11 149 5 77Z', 600, 400),
        'brush-line': ('0 0 500 30', 'M4 17 45 9 105 11 165 6 228 12 295 8 370 12 434 7 493 11 497 19 437 24 367 21 297 25 230 22 165 27 107 22 43 26 5 24Z', 500, 30),
    }
    for index, (name, (view, shape, width, height)) in enumerate(shapes.items()):
        rng = random.Random(52 + index)
        scratches = []
        for _ in range(95):
            x, y = rng.uniform(0, width), rng.uniform(0, height)
            # Sparse dry-brush marks leave the center of controls legible.
            length = rng.uniform(1, 9)
            scratches.append(f'<path d="M{x:.1f} {y:.1f}l{length:.1f} -.8" opacity="{rng.uniform(.12,.55):.2f}"/>')
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}" preserveAspectRatio="none"><defs><filter id="edge" x="-5%" y="-10%" width="110%" height="120%"><feTurbulence type="fractalNoise" baseFrequency=".09 .25" numOctaves="3" seed="8"/><feDisplacementMap in="SourceGraphic" scale="4" xChannelSelector="R" yChannelSelector="G"/></filter><mask id="ink"><path d="{shape}" fill="white" filter="url(#edge)"/><g fill="none" stroke="black" stroke-width="1.1">'+''.join(scratches)+'</g></mask></defs><rect width="100%" height="100%" fill="white" mask="url(#ink)"/></svg>'
        (DESIGN / 'assets' / f'{name}.svg').write_text(svg, encoding='utf-8')
    icons = [
        'M7 29l1-14m8 23-1-28m10 34 1-38m8 31-1-23m9 15 1-11',
        'M3 25l6 1 5-15 6 28 6-33 6 36 6-22 7 5',
        'M6 11 39 9 42 37 8 39ZM17 12l1 26m11-27-1 25M10 24h27',
        'M8 28C3 7 37 1 40 24m-30-2-4 1 1 17 7-1-2-17m26-2 5 1-1 17-7-1 1-16',
        'M24 13Q13 5 4 9l2 31q10-5 18 1 10-7 20-5l-1-29q-9-2-19 6l1 26M9 17l10 3m-9 5 9 2m12-9 8-3m-8 11 8-3',
        'M12 5 5 7l2 36 8-1m22-37 7 2-1 35-8 1M29 17C17 7 11 39 28 33l4-16-5 17 7 2',
    ]
    for i, path in enumerate(icons):
        (DESIGN / 'assets' / f'ink-icon-{i}.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><path d="{path}" fill="none" stroke="white" stroke-width="2.7" stroke-linecap="round" stroke-linejoin="round"/></svg>',encoding='utf-8')
    (DESIGN / 'assets' / 'paper-grain.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240"><filter id="grain"><feTurbulence type="fractalNoise" baseFrequency=".065 .4" numOctaves="3" stitchTiles="stitch"/><feColorMatrix type="saturate" values="0"/></filter><rect width="100%" height="100%" filter="url(#grain)" opacity=".22"/></svg>',encoding='utf-8')
    # Opaque, irregular paint boundaries keep the original brushwork crisp.
    # These are presentation masks, not edits to the approved raster images.
    edges = {
        'world-frame': 'M-50 -50H55V0C68 110 35 165 53 260S64 410 45 490 69 650 49 750 64 910 48 1000V1050H-50ZM1050 -50H948V0C934 110 965 210 945 305S956 460 944 550 966 710 947 820 961 930 952 1000V1050H1050Z',
        'scene-edge': 'M-50 -50H1050V970L1000 970 967 976 932 971 894 981 855 975 821 984 783 978 748 986 713 981 674 990 635 983 599 990 563 984 525 991 486 985 450 992 413 984 376 991 341 982 303 989 266 981 229 986 192 977 157 984 118 975 82 980 42 973 0 978H-50Z',
    }
    for name, shape in edges.items():
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000" preserveAspectRatio="none"><defs><filter id="dry" x="-5%" y="-5%" width="110%" height="110%"><feTurbulence type="fractalNoise" baseFrequency=".08 .16" numOctaves="2" seed="14"/><feDisplacementMap in="SourceGraphic" scale="5" xChannelSelector="R" yChannelSelector="G"/></filter></defs><path d="{shape}" fill="white" filter="url(#dry)"/></svg>'
        (DESIGN / 'assets' / f'{name}.svg').write_text(svg, encoding='utf-8')


class Content(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.texts, self.controls, self.media = [], [], []

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        excluded = any(self.stack) or 'data-design-extra' in data or tag in {'head','script','style'}
        if not excluded:
            if tag in {'a','button','input','select','textarea','summary'}:
                self.controls.append((tag, tuple(sorted(attrs))))
            if tag in {'audio','video','source','img'}:
                self.media.append((tag, tuple(sorted(attrs))))
        if tag not in VOID:
            self.stack.append(excluded)

    def handle_endtag(self, tag):
        if tag not in VOID and self.stack:
            self.stack.pop()

    def handle_data(self, text):
        if not any(self.stack) and text.strip():
            self.texts.append(re.sub(r'\s+', ' ', text.strip()))


def night_color(value):
    raw = value.lstrip('#')
    if len(raw) in (3, 4):
        raw = ''.join(c * 2 for c in raw)
    alpha = raw[6:]
    r, g, b = (int(raw[i:i+2], 16) / 255 for i in (0, 2, 4))
    hue, light, saturation = colorsys.rgb_to_hls(r, g, b)
    if light >= .76:
        # Light paper and pastel areas become dark, gently tinted surfaces.
        if saturation < .18:
            hue, target, sat = .61, .17, .34
        else:
            target, sat = .18 + (.94 - light) * .15, min(.24, saturation * .35)
            hue = .60 if hue < .22 or hue > .86 else .57 + hue * .14
    elif light <= .32:
        target, sat = .87, .30
    elif light < .57:
        target, sat = .76, min(.32, saturation)
    else:
        target, sat = .64, min(.44, saturation)
    rgb = colorsys.hls_to_rgb(hue, target, sat)
    return '#' + ''.join(f'{round(v*255):02x}' for v in rgb) + alpha


def scene_markup():
    reels = []
    for mode in ('day','night'):
        parts = []
        for name, cx, cy, radius in [('left',1267,603,51),('right',1435,621,55)]:
            size = radius * 2
            parts.append(f'<svg x="{cx-radius}" y="{cy-radius}" width="{size}" height="{size}" style="width:{size}px;height:{size}px" viewBox="0 0 {size} {size}"><defs><clipPath id="dn-clip-{mode}-{name}"><circle cx="{radius}" cy="{radius}" r="{radius}"/></clipPath></defs><g clip-path="url(#dn-clip-{mode}-{name})"><image class="reel-spin reel-{name}" href="design-preview/assets/{mode}.png" x="{-cx+radius}" y="{-cy+radius}" width="1672" height="941" style="transform-origin:{radius}px {radius}px"/></g></svg>')
        reels.append(f'<svg class="reel-overlay reels-{mode}" viewBox="0 0 1672 941">'+''.join(parts)+'</svg>')
    return '<div class="scene" data-design-extra aria-hidden="true"><div class="scene-art"><img class="scene-day" src="design-preview/assets/day.png" width="1672" height="941" alt="" fetchpriority="high"><img class="scene-night" src="design-preview/assets/night.png" width="1672" height="941" alt="">'+''.join(reels)+'</div></div><button class="motion-toggle" data-design-extra type="button" aria-label="暂停动效" aria-pressed="false" hidden>暂停动效</button>'


def build():
    style_assets()
    source = (SITE / 'index.html').read_text('utf-8')
    css = (SITE / 'site.css').read_text('utf-8')
    colors = sorted(set(re.findall(r'(?<![\w-])#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{4}|[0-9a-fA-F]{3})(?![\w-])', css)))
    themed = css
    for color in sorted(colors, key=len, reverse=True):
        themed = re.sub(re.escape(color)+r'(?![\w-])', f'var(--tone-{color[1:].lower()})', themed)
    themed = re.sub(r"url\((['\"]?)assets/", r'url(\1../assets/', themed)
    themed += '\n:root{'+''.join(f'--tone-{c[1:].lower()}:{c};' for c in colors)+'}\n'
    themed += '[data-theme=night]{'+''.join(f'--tone-{c[1:].lower()}:{night_color(c)};' for c in colors)+'}\n'
    (DESIGN / 'base-themed.css').write_text(themed, encoding='utf-8')
    page = source.replace('<html lang="zh-CN">','<html lang="zh-CN" data-theme="day" class="day-night-design">',1)
    page = re.sub(r'<link rel="stylesheet" href="site\.css[^\"]*">', '<script src="design-preview/theme-init.js"></script>\n  <link rel="stylesheet" href="design-preview/base-themed.css">\n  <link rel="stylesheet" href="design-preview/design.css">', page, count=1)
    page = page.replace('</head>','  <script src="design-preview/design.js" defer></script>\n</head>',1)
    controls = '<div class="dn-controls" data-design-extra><button class="theme-toggle" type="button" aria-label="切换到夜间模式" aria-pressed="false"><span class="theme-thumb" aria-hidden="true"></span><span class="sun" aria-hidden="true">☀</span><span class="moon" aria-hidden="true">☾</span></button></div><div class="reading-progress" data-design-extra aria-hidden="true"></div>'
    title_filter = '<svg width="0" height="0" aria-hidden="true" data-design-extra style="position:absolute"><defs><filter id="dn-paper-cutout" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB"><feColorMatrix type="matrix" values="1 0 0 0 0 0 1 0 0 0 0 0 1 0 0 -.2126 -.7152 -.0722 0 1"/><feComponentTransfer><feFuncA type="linear" slope="1.6" intercept="-.14"/></feComponentTransfer><feComposite in2="SourceAlpha" operator="in" result="cutout"/><feFlood class="title-ink" result="ink"/><feComposite in="ink" in2="cutout" operator="in"/></filter></defs></svg>'
    page = page.replace('</header>',controls+'</header>'+title_filter,1)
    hero = '<section class="hero" id="top" aria-labelledby="hero-heading">'
    assert hero in page
    page = page.replace(hero,hero+scene_markup(),1)
    main = '<main id="main">'
    assert main in page and '</body>' in page
    scenery = '<div class="world-backdrop" data-design-extra aria-hidden="true"><div class="world-scroll"><div class="world-painting"></div></div></div>'
    page = page.replace(main, '<div class="painted-world">'+scenery+main, 1)
    page = page.replace('</body>', '</div></body>', 1)
    before, after = Content(), Content()
    before.feed(source); after.feed(page)
    assert before.texts == after.texts, 'Existing text or its order changed'
    assert before.controls == after.controls, 'Existing control attributes or order changed'
    assert before.media == after.media, 'Existing media attributes or order changed'
    (SITE / 'day-night-preview.html').write_text(page,encoding='utf-8')
    receipt = {'schema':'ptb-design-content-parity/1','source_sha256':hashlib.sha256(source.encode()).hexdigest(),'preview_sha256':hashlib.sha256(page.encode()).hexdigest(),'text_nodes':len(before.texts),'controls':len(before.controls),'media_elements':len(before.media),'text_order_identical':True,'controls_identical':True,'media_identical':True,'source_business_script':'site.js (unchanged)','scope':'Local style preview; generated from the current complete homepage'}
    (DESIGN / 'content-parity.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (DESIGN / 'index.html').write_text('<!doctype html>\n<html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=../day-night-preview.html"><title>官网昼夜预览</title><a href="../day-night-preview.html">打开完整内容的昼夜预览</a></html>\n',encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False))


if __name__ == '__main__':
    build()
