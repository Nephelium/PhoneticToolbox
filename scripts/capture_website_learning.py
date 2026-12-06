"""Capture the current home, M18 and M19 in an isolated real Qt workbench."""
import argparse
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.request

from workbench_source import configure
from verification_artifacts import verification_run, write_json

ROOT = Path(__file__).resolve().parents[1]
SCREENS = ROOT / 'temporary-site/assets/screens'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main(args):
    configure(ROOT)
    os.environ['QTWEBENGINE_CHROMIUM_FLAGS'] = '--mute-audio'
    from PyQt6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer, Qt, QPoint
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    from ptb_desktop.host import Workbench, register_scheme
    from ptb_desktop.papers import BASE_URL, PaperService
    from ptb_worker.local_workspace import prepare_workspace

    register_scheme()
    app = QApplication(['Website learning module captures'])
    with verification_run('website', 'learning-capture',
                          'Real current Qt UI; licensed public P2A paper and unchanged frozen map data; isolated profile') as (out, scratch):
        print(out, flush=True)
        old = {p.name: digest(p.read_bytes()) for p in SCREENS.glob('*.png')}
        source = args.papers.resolve()
        catalog = json.loads((source / 'catalog.json').read_text('utf-8'))
        paper = next(p for p in catalog['papers'] if p['id'] == 'arxiv-2408-05641-v1')
        assert paper['license']['id'] == 'CC-BY-4.0'
        with urllib.request.urlopen(BASE_URL + 'catalog.json', timeout=30) as response:
            notice = json.load(response)['notice']
        with urllib.request.urlopen(BASE_URL + notice['pdf']['path'], timeout=30) as response:
            notice_bytes = response.read()
        assert digest(notice_bytes) == notice['pdf']['sha256']
        items = {'catalog.json': json.dumps({'schema': 'ptb-papers/1', 'papers': [paper], 'notice': notice}).encode(),
                 notice['pdf']['path']: notice_bytes}
        for key in ('original', 'translation', 'analysisPdf'):
            asset = paper[key]
            raw = (source / asset['path']).read_bytes()
            assert digest(raw) == asset['sha256']
            items[asset['path']] = raw

        class Response(BytesIO):
            def geturl(self):
                return self.url

        class Opener:
            def open(self, request, timeout):
                response = Response(items[request.full_url.removeprefix(BASE_URL)])
                response.url = request.full_url
                return response

        service = PaperService(scratch / 'papers', opener=Opener())
        service.set_auto_receive(False)
        service.refresh(threading.Event())
        service.download('0001-01-01', threading.Event(), lambda _: None, [paper['id'], notice['id']])
        db, cache = prepare_workspace(scratch / 'state', ROOT / 'backend/migrations')
        window = Workbench(ROOT / 'frontend/dist', test=True, jobs_path=db,
                           local_files_root=cache, vocal_profile=scratch / 'vocal', start_module='home')
        window.papers_bridge.service = service
        window.assets.geolinguistics_root = args.maps.resolve()
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.resize(1707, 960)
        window.show()
        report = {'success': False, 'captures': [], 'paper': {k: paper[k] for k in ('id', 'title', 'authors', 'sourceUrl', 'license')},
                  'mapManifestSha256': digest((args.maps / 'data-manifest.json').read_bytes())}

        def pause(ms=120):
            loop = QEventLoop()
            QTimer.singleShot(ms, loop.quit)
            loop.exec()

        def js(code):
            loop, values = QEventLoop(), []
            wrapped = '(()=>{try{return {ok:true,value:eval(' + json.dumps(code) + ')??null}}catch(e){return {ok:false,error:String(e)}}})()'
            window.page.runJavaScript(wrapped, lambda v: (values.append(v), loop.quit()))
            QTimer.singleShot(10000, loop.quit)
            loop.exec()
            assert values and values[0] and values[0].get('ok'), (values, code)
            return values[0]['value']

        def until(code, seconds=90):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                if js(code):
                    return
                pause()
            raise AssertionError(code + '\n' + str(js('document.body.innerText.slice(-2200)')))

        def click(name, parent='document'):
            print('Click ' + name, flush=True)
            expression = '[...' + parent + '.querySelectorAll("button")].find(e=>e.offsetParent&&(e.textContent.trim()===' + json.dumps(name) + '||e.getAttribute("aria-label")===' + json.dumps(name) + '))'
            until('!!(' + expression + ')&&!(' + expression + ').disabled')
            if name in ('全屏阅读', '退出全屏'):
                position = js('(()=>{const r=(' + expression + ').getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]})()')
                QTest.mouseClick(window.view.focusProxy() or window.view, Qt.MouseButton.LeftButton,
                                 pos=QPoint(round(position[0]), round(position[1])))
            else:
                js(expression + '.click()')
            pause(200)

        def fill(selector, value, event='change'):
            js('(()=>{const e=document.querySelector(' + json.dumps(selector) + ');e.value=' + json.dumps(value) + ';e.dispatchEvent(new Event(' + json.dumps(event) + ',{bubbles:true}))})()')
            pause(300)

        def palette(name, mode):
            click('设置', 'document.querySelector("#tool-sidebar")')
            click('浅色' if mode == 'light' else '深色')
            js('document.querySelector("[aria-label=配色方案]").click()')
            until('!!document.querySelector("[data-palette-option=' + name + ']")')
            js('document.querySelector("[data-palette-option=' + name + ']").click()')
            until('document.documentElement.dataset.palette===' + json.dumps(name) + '&&document.documentElement.dataset.theme===' + json.dumps(mode))

        def capture(filename, module, color, mode, caption):
            until('document.fonts.status==="loaded"&&!document.querySelector(".map-loading")')
            js('document.activeElement?.blur()')
            pause(900)
            image = window.view.grab().toImage()
            target = out / filename
            assert image.save(str(target))
            raw = target.read_bytes()
            (SCREENS / filename).write_bytes(raw)
            report['captures'].append({'file': filename, 'module': module, 'palette': color, 'mode': mode,
                'width': image.width(), 'height': image.height(), 'sha256': digest(raw), 'bytes': len(raw),
                'caption': caption, 'source': 'Current source, isolated real Windows Qt WebEngine, whole unmodified viewport'})
            print('Captured ' + filename, flush=True)

        def finish():
            fresh = {r['file'] for r in report['captures']}
            for name, sha in old.items():
                if name not in fresh:
                    assert digest((SCREENS / name).read_bytes()) == sha, name
            report['unchangedOldScreens'] = len(set(old) - fresh)
            provenance = json.loads((SCREENS / 'provenance.json').read_text('utf-8'))
            provenance['captures'] = [r for r in provenance['captures'] if r['file'] not in fresh] + report['captures']
            provenance['learningShowcases'] = {'paper': report['paper'], 'mapManifestSha256': report['mapManifestSha256']}
            write_json(SCREENS / 'provenance.json', provenance)
            report['success'] = True

        try:
            until('!!document.querySelector(".home-page")')
            if args.similarity_only:
                pause(3500)
                if js('[...document.querySelectorAll("dialog[open] button")].some(e=>e.textContent.trim()==="知道了")'):
                    click('知道了')
                palette('notion', 'light')
                click('语言地图', 'document.querySelector("#tool-sidebar")')
                until('!!document.querySelector(".atlas-workbench")')
                click('收起侧栏')
                click('方言相似性')
                click('中国')
                capture('map-similarity-notion-light.png', 'M19', 'notion', 'light', '方言相似性')
                finish()
                return
            palette('everforest', 'light')
            click('首页', 'document.querySelector("#tool-sidebar")')
            pause(3500)
            if js('[...document.querySelectorAll("dialog[open] button")].some(e=>e.textContent.trim()==="知道了")'):
                click('知道了')
            assert not js('!!document.querySelector("dialog[open]")')
            assert js('document.querySelector(".home-page").innerText.includes("语言地图")')
            capture('home-everforest-light.png', 'home', 'everforest', 'light', '当前十九个工具首页')
            if args.home_only:
                finish()
                return
            palette('lobster', 'dark')
            click('语音学论文精读', 'document.querySelector("#tool-sidebar")')
            until('document.querySelectorAll(".paper-card").length>0')
            until('!!document.querySelector(".paper-intro")')
            js('document.querySelector(".paper-intro").click()')
            until('document.querySelector(".paper-sheet")?.complete&&document.querySelector(".paper-sheet")?.naturalWidth>0&&document.querySelectorAll(".pdf-text-line").length>0')
            fill('[aria-label="阅读缩放"]', '75')
            capture('paper-notice-lobster-dark.png', 'M18', 'lobster', 'dark', '请看这里~')
            js('[...document.querySelectorAll(".paper-card")].find(e=>e.textContent.includes("协同发音")).click()')
            click('中文译文', 'document.querySelector(".pdf-controls")')
            until('document.querySelector(".paper-sheet")?.complete&&document.querySelector(".paper-sheet")?.naturalWidth>0&&document.querySelectorAll(".pdf-text-line").length>0')
            fill('[aria-label="阅读缩放"]', '75')
            click('全屏阅读')
            until('!!document.fullscreenElement')
            fill('[aria-label="阅读缩放"]', '100')
            until('document.querySelectorAll(".pdf-text-line").length>0')
            # Select real rendered PDF text, then use the product's own save actions.
            lines = js('[...document.querySelectorAll(".pdf-page")][0].querySelectorAll(".pdf-text-line").length')
            assert lines > 10
            js('(()=>{const lines=[...document.querySelectorAll(".pdf-page")][0].querySelectorAll(".pdf-text-line");const a=lines[8],b=lines[10];const r=document.createRange();r.setStart(a.firstChild,0);r.setEnd(b.firstChild,b.firstChild.textContent.length);const s=getSelection();s.removeAllRanges();s.addRange(r);document.dispatchEvent(new Event("selectionchange"));})()')
            click('荧光笔')
            until('document.querySelectorAll(".pdf-mark.highlight").length>0')
            click('批注 1')
            click('添加本页笔记')
            fill('[aria-label="批注内容"]', '阅读笔记：留意协同发音的时间范围与发音器官范围，结合方法和图示逐项核对。', 'input')
            click('保存批注')
            until('document.querySelector(".pdf-notes")?.innerText.includes("阅读笔记")')
            capture('paper-annotated-lobster-dark.png', 'M18', 'lobster', 'dark', '全屏阅读、荧光标注与批注')
            click('退出全屏')
            until('!document.fullscreenElement')
            palette('notion', 'light')
            click('语言地图', 'document.querySelector("#tool-sidebar")')
            until('!!document.querySelector(".atlas-workbench")')
            click('收起侧栏')
            click('方言相似性')
            click('中国')
            capture('map-similarity-notion-light.png', 'M19', 'notion', 'light', '方言相似性')
            click('语言现象')
            fill('[aria-label="检索语言特征"]', 'F120_P', 'input')
            until('document.querySelectorAll(".feature-list button").length===1')
            js('document.querySelector(".feature-list button").click()')
            click('中国')
            capture('map-feature-notion-light.png', 'M19', 'notion', 'light', '韵尾分布')
            fill('.map-heading label select', '2')
            fill('[aria-label="对照图 2"]', 'F1_P')
            click('中国')
            capture('map-compare-notion-light.png', 'M19', 'notion', 'light', '两图对照')
            click('方言相似性')
            for site in ('S552', 'S151', 'S763', 'S391', 'S545'):
                fill('[aria-label="检索调查点"]', site, 'input')
                until('document.querySelectorAll(".table-scroll tbody tr").length===1')
                js('document.querySelector(".table-scroll tbody tr input[type=checkbox]").click()')
            fill('[aria-label="检索调查点"]', '', 'input')
            click('比较 2–8 个地点')
            until('document.querySelector(".comparison-scroll")?.innerText.includes("苏州")&&document.querySelector(".comparison-scroll")?.innerText.includes("广州")')
            fill('[aria-label="比较记录关系"]', '')
            assert all(name in js('document.querySelector(".comparison-scroll thead").innerText') for name in ('苏州', '广州', '西安', '哈尔滨', '南京'))
            capture('map-sites-notion-light.png', 'M19', 'notion', 'light', '苏州、广州、西安、哈尔滨与南京调查点对照')
            finish()
        finally:
            if not report['success']:
                window.view.grab().save(str(out / 'failure.png'))
            window.closing = True
            window.close()
            window.page.deleteLater()
            app.processEvents()
            window.papers_bridge.pool.shutdown(wait=True)
            window.papers_bridge.network_pool.shutdown(wait=True)
            if window.service.process:
                window.service.process.wait(timeout=20)
            window.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            pause(400)
            write_json(out / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--papers', type=Path, required=True)
    parser.add_argument('--maps', type=Path, required=True)
    parser.add_argument('--home-only', action='store_true')
    parser.add_argument('--similarity-only', action='store_true')
    main(parser.parse_args())
