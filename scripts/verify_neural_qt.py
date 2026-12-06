"""Owned Windows Qt acceptance, using synthetic recordings and real native bridges."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


def verify(bundle,out):
    from PyQt6.QtCore import QEventLoop,QTimer,Qt
    from PyQt6.QtWidgets import QApplication,QFileDialog
    import numpy as np
    import soundfile as sf
    from ptb_desktop.host import Workbench,register_scheme
    from ptb_worker.local_workspace import prepare_workspace
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    database,cache=prepare_workspace(out/'state',bundle/'backend/migrations')
    report=dict(success=False,checks=[],platform='Windows Qt WebEngine, default GPU',bundle=str(bundle))
    register_scheme();app=QApplication.instance() or QApplication(['PhoneticToolbox-neural-QA'])
    app.setApplicationName('PhoneticToolbox-Neural-QA')
    reaper=bundle/'resources/research/reaper.exe'
    if not reaper.is_file():reaper=bundle/'resources/research/reaper.exe'
    window=Workbench(bundle/'frontend/dist',test=True,jobs_path=database,local_files_root=cache,
                     reaper_binary=reaper,vocal_profile=out/'vocal-profile',start_module='M01')
    window.setWindowTitle('PhoneticToolbox · 神经音频验收')
    window.resize(1440,960);window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating);window.show()
    def js(code):
        loop=QEventLoop();value=[]
        window.page.runJavaScript(code,lambda result:(value.append(result),loop.quit()))
        QTimer.singleShot(5000,loop.quit);loop.exec()
        return value[0] if value else None
    def pause(ms=100):
        loop=QEventLoop();QTimer.singleShot(ms,loop.quit);loop.exec()
    def until(code,seconds=90):
        (out/'progress.txt').write_text(code,encoding='utf8')
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            if js(code):return
            (out/'body.txt').write_text(str(js('document.body.innerText.slice(-12000)')),encoding='utf8')
            pause()
        raise AssertionError(code+'; '+str(js('document.body.innerText.slice(-3500)')))
    def click(text):
        code='[...document.querySelectorAll("button")].find(b=>b.offsetParent&&b.textContent.trim()==='+json.dumps(text,ensure_ascii=False)+')'
        assert js('!!('+code+')'),text
        js(code+'?.click()')
    try:
        with tempfile.TemporaryDirectory(prefix='scratch-',dir=out) as temporary:
            inputs=Path(temporary)
            rate=48000;t=np.arange(rate)/rate
            wave=(sum(np.sin(2*np.pi*150*k*t)/k for k in range(1,18))*.15).astype(np.float32)
            egg=np.sin(2*np.pi*150*t).astype(np.float32)
            sf.write(inputs/'test.wav',np.stack([egg,wave],axis=1),rate,subtype='FLOAT')
            sha=hashlib.sha256((inputs/'test.wav').read_bytes()).hexdigest()
            QFileDialog.getExistingDirectory=lambda *args,**kwargs:str(inputs)
            until('document.documentElement.style.getPropertyValue("--font").length>0')
            until('!!document.querySelector(".m01-file-list")')
            # Exercise the actual toolbar and asynchronous native derivative path.
            buttons=js('[...document.querySelectorAll("button")].filter(b=>b.offsetParent).map(b=>b.textContent.trim())')
            report['m01_buttons']=buttons
            opener=next(b for b in buttons if ('打开' in b or '选择' in b) and ('目录' in b or '文件夹' in b) and '结果' not in b and '关联' not in b)
            click(opener);until('document.querySelectorAll(".m01-file-list input[type=checkbox]").length===1')
            js('document.querySelector(".m01-file-list input[type=checkbox]").click()')
            js('document.querySelector(".m01-joint input[type=checkbox]").click()')
            click('批量降噪（选中音频）')
            until('document.body.innerText.includes("降噪副本")&&document.body.innerText.includes("已完成")',180)
            assert js('document.body.innerText.includes("已完成 1 个降噪副本")'),js('document.body.innerText.slice(-4000)')
            report['checks'].append('M01 selected-file DPDFNet through actual Qt bridge')
            window.view.grab().save(str(out/'m01-denoise.png'))
            # Verify origin preservation and the untouched EGG channel in the derivative.
            receipt=next(iter(window.bridge.tasks.neural.receipts.values()))
            assert receipt['input_sha256']==sha
            assert receipt['processed_channels']==[1]
            report['denoised']=receipt
            derived_id=next(iter(window.bridge.tasks.neural.receipts))
            entry=window.provider.entries[derived_id]
            derived_path=window.provider.directory(entry.directory).path/entry.name
            derived,derived_rate=sf.read(derived_path,always_2d=True)
            np.testing.assert_array_equal(derived[:,0],egg)
            assert derived_rate==rate and len(derived)==len(egg)
            click('分析选中文件')
            deadline=time.monotonic()+180;batch=None
            while time.monotonic()<deadline:
                batches=window.service.get('/api/v1/jobs/batches/list?project_id=00000000-0000-4000-8000-000000000001')['batches']
                if batches:
                    batch=batches[0]
                    if batch['summary']['closed']:break
                pause(200)
            assert batch and batch['summary']['counts']['succeeded']==1,batch
            report['checks'].append('M01 actual parameter batch succeeds on the selected denoised derivative')
            report['denoised_batch']=batch
            import sqlite3
            manifests=[]
            for file in (out/'state/files').glob('*.bin'):
                with file.open('rb') as handle:header=handle.read(16)
                if header!=b'SQLite format 3\x00':continue
                with sqlite3.connect(file.as_uri()+'?mode=ro',uri=True) as connection:
                    row=connection.execute("SELECT value FROM ptb_metadata WHERE key='manifest'").fetchone()
                    if row:manifests.append(json.loads(row[0]))
            assert len(manifests)==1,manifests
            manifest=manifests[0]
            assert manifest['egg_revision']=='egg-praat/2'
            assert 'gF0' not in manifest['egg_definitions']
            assert 'filtered-EGG Praat F0' in manifest['egg_definitions']['derived']
            assert manifest['config']['extended']['preprocessing']['0']['input_sha256']==sha
            report['result_metadata']=manifest
            report['checks'].append('M01 persisted result identifies filtered-EGG Praat and original/denoised provenance')
            click('EGG 信号分析');until('!!document.querySelector(".egg-page")')
            buttons=js('[...document.querySelectorAll("button")].filter(b=>b.offsetParent).map(b=>b.textContent.trim())')
            opener=next(b for b in buttons if b=='打开音频目录')
            click(opener);until('document.querySelectorAll(".egg-source option").length>=2')
            js('(()=>{const e=document.querySelector(".egg-source select");e.value=[...e.options].find(o=>o.textContent==="test.wav").value;e.dispatchEvent(new Event("change",{bubbles:true}));})()')
            until('document.querySelectorAll(".egg-checks input").length===4')
            js('document.querySelectorAll(".egg-checks input")[1].click();document.querySelectorAll(".egg-checks input")[3].click()')
            until('document.querySelector(".spec-pane")?.innerText.includes("SwiftF0")&&document.querySelectorAll(".spec-pane svg circle").length>20')
            report['checks'].append('M03 filtered EGG Praat and audio SwiftF0 plotted with audio Praat disabled')
            window.view.grab().save(str(out/'m03-swift-egg.png'))
            for label in ('声学参数合成','发声类型合成','变速变调'):
                # Navigation labels come from the visible shell, with module IDs for diagnostics.
                available=js('[...document.querySelectorAll("button")].filter(b=>b.offsetParent).map(b=>b.textContent.trim())')
                match=next((b for b in available if label in b),None)
                if match:
                    click(match);until('[...document.querySelectorAll("select option")].some(o=>o.textContent==="SwiftF0")')
                    report['checks'].append(label+' offers SwiftF0')
            click('录音');until('!!document.querySelector(".recording-page")')
            assert js('[...document.querySelectorAll("select option")].some(o=>o.textContent==="DPDFNet")')
            assert js('[...document.querySelectorAll("select option")].some(o=>o.textContent==="传统谱减法")')
            report['checks'].append('M16 model and traditional methods both available')
            window.view.grab().save(str(out/'m16-methods.png'))
            assert hashlib.sha256((inputs/'test.wav').read_bytes()).hexdigest()==sha
        report['success']=True
    except BaseException as error:
        report['error']=repr(error);window.view.grab().save(str(out/'failed.png'))
        raise
    finally:
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print(json.dumps(report,ensure_ascii=False),flush=True)
        window.closing=True;window.close();pause(500)
    return 0


if __name__=='__main__':
    import sys
    root=Path(__file__).resolve().parents[1]
    from workbench_source import configure
    configure(root)
    raise SystemExit(verify(root,root/'output/validation/neural-audio/qt-source'))
