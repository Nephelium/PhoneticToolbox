"""M01-E shared static workbench, native directory capabilities and owned service."""
import base64
import json
import os
import threading
import sys
from pathlib import Path
from dataclasses import asdict
from PyQt6.QtCore import QObject,QBuffer,QIODevice,QUrl,pyqtSlot,pyqtSignal,QStandardPaths,QEvent,QTimer,Qt
from PyQt6.QtGui import QDesktopServices,QColor,QPalette
from PyQt6.QtWidgets import QApplication,QMainWindow,QFileDialog,QMessageBox
from PyQt6.QtWebChannel import QWebChannel
from PyQt6.QtWebEngineCore import QWebEnginePage,QWebEngineProfile,QWebEngineSettings
from PyQt6.QtWebEngineWidgets import QWebEngineView
from phonetic_core.textgrid import parse_textgrid
from .file_provider import FileProvider,FileAccessError
from .local_service import LocalService
from .native_i18n import NativeLocale,native_text,native_error_payload
from .web_assets import Assets as Assets,LocalOnly as LocalOnly,register_scheme as register_scheme,permitted_url as permitted_url


class Bridge(QObject):
    windowStateChanged=pyqtSignal(bool)
    vocalReady=pyqtSignal(str,str)
    previewReady=pyqtSignal(str,str)
    taskReady=pyqtSignal(str,str)
    recordingReady=pyqtSignal(str,str)
    def __init__(self,provider,service,window,*,test_dialog=False):
        super().__init__(window);self.provider,self.service,self.window=provider,service,window
        self.test_dialog=test_dialog
        self.preview_lock=threading.Lock()
        self.task_lock=threading.Lock()
        self.neural_lock=threading.Lock()
        self.m11_component_lock=threading.Lock()
        self.recording_lock=threading.Lock()
        self.manual_slots=threading.BoundedSemaphore(4)
        self._recording_bridge=None
        from .task_bridge import TaskBridge
        self.tasks=TaskBridge(provider,service,cache_context=getattr(window,'cache_context',None),manual_pack_root=getattr(window,'manual_pack_root',None))
        self.vocal_slots=threading.BoundedSemaphore(12)
        from .vocal_tract.files import VocalFiles
        self.vocal_files=VocalFiles()

    def recording_bridge(self):
        # Created on the Qt thread, including its native directory picker.
        if self._recording_bridge is None:
            from .m16_bridge import M16Bridge
            self._recording_bridge=M16Bridge(parent=self.window)
        return self._recording_bridge

    def close_recording(self):
        try:return self._recording_bridge is None or self._recording_bridge.close()
        except Exception:return False

    @pyqtSlot(str)
    def setSurfaceColor(self,color):
        # Only an opaque CSS hex colour, never HTML/CSS or a system preference.
        if len(color)!=7 or color[0]!='#' or any(c not in '0123456789abcdefABCDEF' for c in color[1:]):return
        self.window.set_surface_color(QColor(color))

    @pyqtSlot(str,str)
    def setCaptionColors(self,background,foreground):
        from .window_chrome import valid_colour
        if valid_colour(background) and valid_colour(foreground):
            self.window.set_caption_colors(background,foreground)

    @pyqtSlot(str)
    def windowAction(self,action):
        if not self.window.integrated_chrome:return
        if action=='move':
            handle=self.window.windowHandle()
            if handle is not None:handle.startSystemMove()
        elif action=='minimize':self.window.showMinimized()
        elif action=='maximize':
            if self.window.isMaximized():self.window.showNormal()
            else:self.window.showMaximized()
        elif action=='close':self.window.close()

    @pyqtSlot(str,result=str)
    def writeClipboard(self,text):
        # QWebChannel invokes this on the GUI thread. Keep clipboard permission
        # narrowly scoped to plain-text writes; never return existing contents.
        window=getattr(self,'window',None)
        try:
            if len(text)>2_000_000:raise ValueError(native_text(window,'clipboard.tooLong'))
            clipboard=QApplication.clipboard()
            if clipboard is None:raise RuntimeError('clipboard unavailable')
            clipboard.setText(text)
            if clipboard.text()!=text:raise RuntimeError('clipboard write failed')
            return json.dumps({'ok':True},ensure_ascii=False)
        except ValueError as exc:return json.dumps({'ok':False,'error':str(exc)},ensure_ascii=False)
        except Exception:return json.dumps({'ok':False,'error':native_text(window,'clipboard.unavailable')},ensure_ascii=False)

    @pyqtSlot(str,result=str)
    def pickColor(self, initial):
        from .color_picker import pick_color
        try:
            color = pick_color(self.window, initial)
            return json.dumps({'ok': True, 'color': color}, ensure_ascii=False)
        except Exception:
            return json.dumps({'ok': False, 'error': '屏幕取色暂不可用，请使用色盘或 HEX 代码。'}, ensure_ascii=False)

    @pyqtSlot(str,str)
    def recording(self,request_id,raw):
        if len(request_id)>64:return
        try:
            if len(raw)>3_000_000:raise ValueError('录音请求超过大小限制。')
            body=json.loads(raw)
            if not isinstance(body,dict) or not isinstance(body.get('op'),str):raise ValueError('录音请求格式无效。')
            recording=self.recording_bridge()
        except Exception as exc:
            self.recordingReady.emit(request_id,json.dumps({'ok':False,'error':str(exc)},ensure_ascii=False));return
        if not self.recording_lock.acquire(False):
            self.recordingReady.emit(request_id,json.dumps({'ok':False,'error':'录音操作正在收尾，请稍后重试。'},ensure_ascii=False));return
        def work():
            try:result={'ok':True,'value':recording.dispatch(body)}
            except Exception as exc:result=native_error_payload(exc)
            finally:self.recording_lock.release()
            try:self.recordingReady.emit(request_id,json.dumps(result,ensure_ascii=False,allow_nan=False))
            except RuntimeError:pass
        threading.Thread(target=work,daemon=True).start()

    @pyqtSlot(str,str)
    def vocal(self,request_id,raw):
        if len(request_id)>64:return
        # Audio fallback accepts one bounded 32 MiB import. Other operations retain
        # their existing sequence message budget.
        if len(raw)>44_739_400:
            error=native_text(self.window,'errors.vocalTract.gestureMessageLimit')
            self.vocalReady.emit(request_id,json.dumps({'ok':False,'error':error,
                'display':{'key':'native.errors.vocalTract.gestureMessageLimit','values':{}}}))
            return
        if not self.vocal_slots.acquire(False):
            self.vocalReady.emit(request_id,json.dumps({'ok':False,'error':'声道请求繁忙，请稍候。'}));return
        try:
            body=json.loads(raw);op=body['op'];selected=None
            if len(raw)>8_000_000:
                raise ValueError(native_text(self.window,'errors.vocalTract.gestureMessageLimit'))
            if op in ('document/open','document/save','preset-pack/open','preset-pack/save'):
                if self.test_dialog and hasattr(self,'test_vocal_picker'):
                    selected=self.test_vocal_picker(op)
                elif op in ('document/open','preset-pack/open'):
                    pack=op.startswith('preset-pack/')
                    selected=QFileDialog.getOpenFileName(self.window,native_text(self.window,'vocal.importPack') if pack else native_text(self.window,'vocal.importFrames'),'',native_text(self.window,'vocal.packFilter') if pack else native_text(self.window,'vocal.framesFilter'))[0]
                else:
                    pack=op.startswith('preset-pack/')
                    selected=QFileDialog.getSaveFileName(self.window,native_text(self.window,'vocal.exportPack') if pack else native_text(self.window,'vocal.exportFrames'),'声道构型包.ptb-poses.json' if pack else '声道关键帧.ptb-vocal.json',native_text(self.window,'vocal.packSaveFilter') if pack else native_text(self.window,'vocal.framesSaveFilter'))[0]
        except Exception as exc:
            self.vocal_slots.release();self.vocalReady.emit(request_id,json.dumps({'ok':False,'error':str(exc)}));return
        def work():
            try:
                if op=='factory/download':
                    from .vocal_tract.factory import download_factory_pack
                    value=download_factory_pack(body.get('body',{}))
                elif op in ('document/open','document/save','preset-pack/open','preset-pack/save'):
                    value=self.vocal_files.invoke(op,body.get('body',{}),self.window.vocal,selected)
                else:
                    if op=='shutdown':self.vocal_files.close()
                    value=self.window.vocal.invoke(op,body.get('body'))
                result={'ok':True,'value':value}
            except Exception as exc:result={'ok':False,'error':str(exc)}
            finally:self.vocal_slots.release()
            try:self.vocalReady.emit(request_id,json.dumps(result,ensure_ascii=False,allow_nan=False))
            except RuntimeError:pass
        threading.Thread(target=work,daemon=True).start()

    @pyqtSlot(str,str)
    def task(self,request_id,raw):
        if len(request_id)>64:return
        try:
            from .task_requests import decode_task_request
            decoded=decode_task_request(raw)
        except (ValueError,TypeError):
            self.taskReady.emit(request_id,json.dumps({'ok':False,'error':'请求结构或大小不正确。'}));return
        # Component transfer can take minutes. Keep catalogue/progress reads and
        # unrelated task operations responsive while serializing installations.
        op=decoded.get('op')
        manual=op=='manual_packs'
        task_lock=None if op=='m05_cancel_export' else self.manual_slots if manual else self.neural_lock if op=='neural_denoise' else self.m11_component_lock if op in ('m11_component','m09_vocoder_download') else self.task_lock
        if task_lock is not None and not task_lock.acquire(False):
            self.taskReady.emit(request_id,json.dumps({'ok':False,'error':'manual.pack.installBusy' if manual else '任务操作正在进行，请稍候。'}));return
        def work():
            try:result={'ok':True,'value':self.tasks.invoke(decoded)}
            except FileAccessError as exc:result=native_error_payload(exc)
            except Exception as exc:
                import logging
                logging.getLogger(__name__).error('desktop_task_failed type=%s',type(exc).__name__)
                result={'ok':False,'error':'任务操作失败，请检查文件关联、目录权限或任务服务。'}
            finally:
                if task_lock is not None:task_lock.release()
            try:self.taskReady.emit(request_id,json.dumps(result,ensure_ascii=False,allow_nan=False))
            except RuntimeError:pass
        threading.Thread(target=work,daemon=True).start()

    @pyqtSlot(str,str)
    def preview(self,request_id,raw):
        if len(request_id)>64 or len(raw)>8192:return
        if not self.preview_lock.acquire(False):
            self.previewReady.emit(request_id,json.dumps({'ok':False,'error':'preview_busy'}));return
        def work():
            try:
                body=json.loads(raw)
                if set(body)!={'id','channel','start','end','width'}:raise ValueError('invalid_preview')
                payload,source_sha=self.provider.spectrogram_payload(body.pop('id'))
                value=self.service.preview(payload,body)
                value['sha256']=source_sha
                result={'ok':True,'value':value}
            except Exception as exc:
                code=str(exc)
                if code not in ('preview_busy','preview_runtime_unavailable','preview_timeout','preview_memory_exceeded','invalid_spectrogram_input'):code='preview_failed'
                result={'ok':False,'error':code}
            finally:self.preview_lock.release()
            try:self.previewReady.emit(request_id,json.dumps(result,ensure_ascii=False,allow_nan=False))
            except RuntimeError:pass  # The owned window may have closed during I/O.
        threading.Thread(target=work,daemon=True).start()

    @pyqtSlot(str,result=str)
    def applicationIcon(self, raw):
        try:
            if len(raw) > 600_000:
                raise ValueError('图标请求过大。')
            value = self.window.icon_preferences.request(json.loads(raw))
            return json.dumps({'ok': True, 'value': value}, ensure_ascii=False)
        except (ValueError, TypeError, OSError) as error:
            return json.dumps({'ok': False, 'error': str(error)}, ensure_ascii=False)

    @pyqtSlot(str,result=str)
    def invoke(self,raw):
        try:
            if len(raw)>8192:raise FileAccessError('请求过长。')
            body=json.loads(raw)
            if not isinstance(body,dict) or set(body)-{'op','id','purpose'}:raise FileAccessError('不支持的请求。')
            op=body.get('op')
            if op=='hello':
                health=self.service.get('/api/v1/health')
                value={'kind':'desktop','session':self.provider.session,'api_version':health['api_version'],'tasks':bool(self.service.local_files_root),'integrated_titlebar':getattr(self.window,'integrated_chrome',False),'window_maximized':getattr(self.window,'isMaximized',lambda:False)(),'ui_locale':getattr(getattr(self.window,'native_locale',None),'locale','zh-CN')}
            elif op=='locale':
                code=body.get('purpose')
                if not isinstance(code,str) or code not in NativeLocale.supported:raise FileAccessError('unsupported_locale')
                if not hasattr(self.window,'native_locale'):self.window.native_locale=NativeLocale()
                value=self.window.native_locale.select(code)
            elif op=='clear_all_caches':
                if body.get('purpose')!='confirmed':raise FileAccessError('请先确认清除缓存及退出。')
                if getattr(self.window,'cache_context',None) is not None:raise FileAccessError('native.cache.qaExitCleanupUnavailable')
                from .updates import UpdateError
                try:value=self.window.update_coordinator.clear_caches()
                except UpdateError as exc:raise FileAccessError(str(exc)) from None
            elif op=='cache_location':
                from .legacy_cache import cache_location
                try:value=cache_location(getattr(self.window,'cache_context',None))
                except (OSError,ValueError) as exc:raise FileAccessError(str(exc)) from None
            elif op=='open_cache_directory':
                if body.get('purpose') not in ('current','legacy'):raise FileAccessError('不支持的缓存目录。')
                from .legacy_cache import open_cache_directory
                try:value=open_cache_directory(legacy=body['purpose']=='legacy',context=getattr(self.window,'cache_context',None))
                except (OSError,ValueError) as exc:raise FileAccessError(str(exc)) from None
            elif op=='open_cache_candidate':
                from .legacy_cache import open_candidate
                try:value=open_candidate(body.get('id'),getattr(self.window,'cache_context',None))
                except (OSError,ValueError) as exc:raise FileAccessError(str(exc)) from None
            elif op=='clear_graphics_cache':
                if body.get('purpose')!='confirmed':raise FileAccessError('请先亲自核对目录，再确认清理。')
                if getattr(self.window,'cache_context',None) is not None:raise FileAccessError('native.cache.qaExitCleanupUnavailable')
                if not isinstance(body.get('id'),str):raise FileAccessError('请选择需要核对的图形缓存目录。')
                from .updates import UpdateError
                try:value=self.window.update_coordinator.clear_caches(graphics_key=body.get('id'))
                except (OSError,ValueError,UpdateError) as exc:raise FileAccessError(str(exc)) from None
            elif op=='m05_media':
                if self._recording_bridge is not None and self._recording_bridge.capturing:
                    raise FileAccessError('录音模块正在使用输入设备，请先停止录音或录前检测。')
                value=self.window.m05_media.arm(body.get('purpose','capture'))
            elif op=='m05_media_status':
                value=self.window.m05_media.status()
            elif op=='m16_choose':
                value=self.recording_bridge().choose(body.get('purpose'))
            elif op=='fonts':
                from PyQt6.QtGui import QFontDatabase
                value=sorted(QFontDatabase.families())
            elif op=='capture':
                from .m09_capture import capture_spectrogram
                captured=capture_spectrogram(self.window)
                if captured is None:value=None
                else:
                    pixmap,corners=captured;buffer=QBuffer();buffer.open(QIODevice.OpenModeFlag.WriteOnly)
                    if not pixmap.save(buffer,'PNG'):raise FileAccessError('截图失败。')
                    value={**self.provider.capture(bytes(buffer.data())),'corners':corners}
            elif op=='m09_pick_python':
                path,_=QFileDialog.getOpenFileName(self.window,native_text(self.window,'files.pythonPicker'),'','Python (python.exe)')
                value=self.tasks.m09.grant(path) if path else None
            elif op=='m11_pick':
                purpose=body.get('purpose')
                if purpose in ('runtime','corpus'):
                    path=QFileDialog.getExistingDirectory(self.window,native_text(self.window,'mfa.directory',purpose=native_text(self.window,'mfa.'+purpose)),'')
                elif purpose in ('model','dictionary','archive','manifest'):
                    filters={'model':'MFA model (*.zip)','dictionary':'Dictionary (*.dict *.txt)','archive':'Component (*.zip)','manifest':'Manifest (*.json)'}
                    path,_=QFileDialog.getOpenFileName(self.window,native_text(self.window,'mfa.file',purpose=native_text(self.window,'mfa.'+purpose)),'',filters[purpose])
                else:raise FileAccessError('不支持的 MFA 资源。')
                value=self.tasks.m11.grant(purpose,path) if path else None
            elif op=='choose':
                purpose=body.get('purpose')
                def picker():
                    options=QFileDialog.Option.ShowDirsOnly
                    if self.test_dialog:options|=QFileDialog.Option.DontUseNativeDialog
                    return QFileDialog.getExistingDirectory(self.window,native_text(self.window,'files.directory',purpose=native_text(self.window,{'input':'files.audio','output':'files.results','association':'files.association'}.get(purpose,''))),'',options)
                value=self.provider.choose(purpose,picker)
            elif op=='list':value=self.provider.list_with_imported(body.get('id'))
            elif op in ('read','textgrid'):
                payload,sha=self.provider.read(body.get('id'))
                if op=='read':value={'base64':base64.b64encode(payload).decode('ascii'),'sha256':sha}
                else:
                    text=payload.decode('utf-16' if payload[:2] in (b'\xff\xfe',b'\xfe\xff') else 'utf-8-sig')
                    value={'sha256':sha,'tiers':[asdict(t) for t in parse_textgrid(text)]}
            else:raise FileAccessError('不支持的操作。')
            return json.dumps({'ok':True,'value':value},ensure_ascii=False,allow_nan=False)
        except FileAccessError as exc:return json.dumps(native_error_payload(exc),ensure_ascii=False)
        except Exception:return json.dumps({'ok':False,'error':'读取失败，请检查文件格式或重新选择目录。'},ensure_ascii=False)


class Page(QWebEnginePage):
    def __init__(self,*args):
        super().__init__(*args)
        # target=_blank, modified clicks and links in embedded modules share
        # this path. External documents stay in the system browser.
        self.newWindowRequested.connect(self.open_external_window)

    @staticmethod
    def external_url(url):
        return url.isValid() and url.scheme() in ('http','https') and bool(url.host())

    def open_external_window(self,request):
        if request.isUserInitiated() and self.external_url(request.requestedUrl()):
            QDesktopServices.openUrl(request.requestedUrl())

    def acceptNavigationRequest(self,url,navigation_type,is_main_frame):
        if self.external_url(url) and navigation_type==QWebEnginePage.NavigationType.NavigationTypeLinkClicked:
            QDesktopServices.openUrl(url);return False
        return url.scheme()=='ptbapp' and url.host()=='app'
    def javaScriptConfirm(self,origin,message):
        allowed=QMessageBox.question(self.parent(),native_text(self.parent().window(),'close.unsavedTitle'),native_text(self.parent().window(),'close.unsavedBody'),QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes
        window=self.parent().window()
        if not allowed and hasattr(window,'update_coordinator'):window.update_coordinator.cancel()
        return allowed


class Workbench(QMainWindow):
    def __init__(self,dist,*,test=False,jobs_path=None,local_files_root=None,reaper_binary=None,vocal_resources=None,vocal_profile=None,start_module=None,cache_context=None):
        super().__init__();self.setWindowTitle('PhoneticToolbox 3.0');self.resize(1440,900)
        self.cache_context=cache_context
        if test and self.cache_context is None:
            import tempfile
            from .legacy_cache import isolated_context
            self._cache_test_directory=tempfile.TemporaryDirectory(prefix='ptb-cache-qa-')
            self.cache_context=isolated_context(self._cache_test_directory.name)
        self.manual_pack_root=self.cache_context.checked(self.cache_context.owned_root/'manual-packs') if self.cache_context is not None else None
        from .platform_paths import user_data_root
        self.native_locale=NativeLocale(None if test else user_data_root()/'language.json')
        self.integrated_chrome=sys.platform=='win32'
        if self.integrated_chrome:self.setWindowFlag(Qt.WindowType.FramelessWindowHint,True)
        self._caption_colors=('#f9f9f9','#34404a')
        from .app_icon import configure_app_icon
        self.setWindowIcon(configure_app_icon(dist))
        self.fit_screen(initial=True)
        self.provider=FileProvider();self.service=LocalService(jobs_path,local_files_root=local_files_root,reaper_binary=reaper_binary);self.service.start();self.closing=False
        from .vocal_tract.client import VocalTractClient
        data=Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
        if sys.platform=='win32':
            from .platform_paths import windows_workbench_storage
            data=windows_workbench_storage().parent
        legacy=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'PhoneticToolbox/vocal_tract'
        self.vocal=VocalTractClient(vocal_resources or dist.parent.parent/'resources/vocal_tract/native',
            vocal_profile or data/'vocal-tract',legacy_profile=None if test else legacy)
        if not test and sys.platform=='win32':
            from .graphics_cache import cleanup_requested, profile_lease
            cleanup_requested()
            self._browser_cache_lease=profile_lease()
        self.profile=QWebEngineProfile(self) if test else QWebEngineProfile('ptb-v3-workbench',self)
        if hasattr(self,'_browser_cache_lease'):
            self.profile.destroyed.connect(self._browser_cache_lease.close)
        # Local resource filenames may be stable between EXE revisions.
        self.profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.NoCache)
        if not test:
            data=QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
            if sys.platform=='win32':
                from .platform_paths import windows_workbench_storage
                storage=windows_workbench_storage()
            else:storage=Path(data)/'workbench'
            self.profile.setPersistentStoragePath(str(storage))
            from .cache_location import browser_directory
            self.profile.setCachePath(str(browser_directory() if sys.platform=='win32' else storage/'http-cache'))
        # Local research data stays beside the portable EXE, independently of its
        # verified runtime cache. This narrowly scoped mount serves data only.
        from .startup_cache import external_executable
        from .web_assets import geolinguistics_directory
        geo_data=geolinguistics_directory(dist,external_executable(),frozen=getattr(sys,'frozen',False))
        self.assets=Assets(dist,self.profile,geolinguistics_root=geo_data);self.interceptor=LocalOnly(self.service.url,self.profile)
        self.profile.installUrlSchemeHandler(b'ptbapp',self.assets);self.profile.setUrlRequestInterceptor(self.interceptor)
        self.view=QWebEngineView(self);self.page=Page(self.profile,self.view);self.view.setPage(self.page)
        from .presentation import FirstMaximizePresentation
        self._first_maximize=FirstMaximizePresentation(self.view,self.page)
        self.set_surface_color(QColor('#f9f9f9'))
        self._render_refresh=QTimer(self);self._render_refresh.setSingleShot(True)
        self._render_refresh.timeout.connect(self.refresh_surface)
        self.view.loadFinished.connect(lambda ok:self.queue_surface_refresh() if ok else None)
        self.profile.downloadRequested.connect(self.save_download)
        from .m05_permissions import MediaPermission
        self.m05_media=MediaPermission(self)
        self.page.permissionRequested.connect(self.m05_media.requested)
        self.page.settings().setAttribute(QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture,True)
        self.page.settings().setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows,False)
        # LocalOnly is installed before this page and still blocks every URL
        # except the exact read-only public feeds and existing local resources.
        self.page.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls,True)
        self.page.settings().setAttribute(QWebEngineSettings.WebAttribute.FullScreenSupportEnabled,True)
        self.page.fullScreenRequested.connect(self.reader_fullscreen)
        self.channel=QWebChannel(self.page);self.bridge=Bridge(self.provider,self.service,self,test_dialog=test)
        self.channel.registerObject('files',self.bridge)
        if sys.platform=='darwin':
            from .macos_updates import MacUpdatesBridge as UpdatesBridge
        else:
            from .updates_bridge import UpdatesBridge
        from .platform_paths import user_data_root
        version_file=dist.parent.parent/'release/version.json'
        from . import __version__
        update_version=json.loads(version_file.read_text('utf8'))['frontend_version'] if version_file.is_file() else __version__
        from .cache_location import update_directory
        if test:
            import tempfile
            self._updates_test_directory=tempfile.TemporaryDirectory(prefix='ptb-updates-qa-')
            updates_root=Path(self._updates_test_directory.name)
            updates_state_root=updates_root
        else:
            updates_root=update_directory()
            updates_state_root=user_data_root()/'updates'
        from .icon_preferences import IconPreferences
        icon_root = updates_root / 'icons-qa' if test else user_data_root() / 'icons'
        self.icon_preferences = IconPreferences(icon_root, self.windowIcon(), self, dist)
        try:
            self.icon_preferences.apply(self.icon_preferences.read())
        except (ValueError, OSError):
            pass  # Settings reports the read error; retain the original preference file.
        from .update_coordinator import UpdateCoordinator
        from .update_apply import package_kind
        self.update_coordinator=UpdateCoordinator(self)
        frozen=sys.platform=='win32' and getattr(sys,'frozen',False)
        kind=package_kind() if frozen else 'portable'
        self.updates_bridge=UpdatesBridge(self,current_version=update_version,data_root=updates_root,state_root=updates_state_root,
            package_kind=kind,apply_handler=self.update_coordinator.apply if frozen and not test else None)
        self.updates_bridge.close_reply=self.update_coordinator.reply
        if test:self.updates_bridge.service.set_preferences({'autoCheck':False})
        else:self.updates_bridge.service.start_maintenance()
        self.channel.registerObject('updates',self.updates_bridge)
        from .papers_bridge import PapersBridge
        papers_root=updates_root/'papers-qa' if test else user_data_root()/'papers'
        self.papers_bridge=PapersBridge(papers_root,self,export_picker=self.pick_paper_export,root_picker=self.pick_paper_library,import_picker=self.pick_local_papers,capture_workbench=self.capture_workbench)
        self.channel.registerObject('papers',self.papers_bridge)
        from .feedback_bridge import FeedbackBridge
        feedback_root=updates_root/'feedback-qa' if test else user_data_root()/'feedback'
        self.feedback_bridge=FeedbackBridge(feedback_root,self,client_info={
            'source':'desktop','version':update_version,'packageKind':kind if frozen else 'source'})
        self.channel.registerObject('feedback',self.feedback_bridge)
        if not test:self.papers_bridge.start_maintenance()
        self.page.setWebChannel(self.channel)
        self.page.windowCloseRequested.connect(self.accept_close)
        self.setCentralWidget(self.view)
        self._startup_presentation=None
        if os.environ.get('PTB_STARTUP_READY_EVENT'):
            from .startup_presentation import StartupPresentation
            self._startup_presentation=StartupPresentation(self.view)
        self.view.load(QUrl('ptbapp://app/index.html'+('#'+start_module if start_module in {f'M{i:02d}' for i in range(1,20)} else '')))

    def set_surface_color(self,color):
        self.page.setBackgroundColor(color)
        self._first_maximize.set_color(color)
        for widget in (self,self.view):
            palette=widget.palette();palette.setColor(QPalette.ColorRole.Window,color);palette.setColor(QPalette.ColorRole.Base,color)
            widget.setPalette(palette);widget.setAutoFillBackground(True)

    def set_caption_colors(self,background,foreground):
        self._caption_colors=(background,foreground)
        self.apply_caption_colors()

    def apply_caption_colors(self):
        from .window_chrome import apply_caption_colours
        handle=self.windowHandle()
        if handle is not None:
            self._caption_applied=apply_caption_colours(int(handle.winId()),*self._caption_colors)

    def refresh_surface(self):
        if self.closing:return
        self._first_maximize.attach()
        self.view.update()
        # The Chromium child surface owns the pixels of QWebEngineView.
        child=self.view.focusProxy()
        if child is not None:child.update()
        handle=self.windowHandle()
        if handle is not None:handle.requestUpdate()

    def queue_surface_refresh(self):
        if hasattr(self,'_render_refresh'):
            self.refresh_surface();self._render_refresh.start(80)

    def resizeEvent(self,event):
        super().resizeEvent(event);self.queue_surface_refresh()

    def nativeEvent(self,event_type,message):
        if getattr(self,'integrated_chrome',False):
            from .window_chrome import integrated_frame_event
            handled=integrated_frame_event(message,self)
            if handled is not None:return handled
        guard=getattr(self,'_first_maximize',None)
        if sys.platform=='win32' and guard is not None and not guard.used:
            from ctypes.wintypes import MSG
            msg=MSG.from_address(int(message))
            # SC_MAXIMIZE covers titlebar clicks/double clicks and the system
            # menu. SIZE_MAXIMIZED covers OS paths without that command, before
            # Qt delivers the WebEngine Resize event.
            if (msg.message==0x112 and msg.wParam & 0xfff0==0xf030) or (msg.message==0x5 and msg.wParam==2):
                guard.prepare()
        return False,0

    def showMaximized(self):
        if hasattr(self,'_first_maximize'):
            self._first_maximize.prepare(capture=self.isVisible())
        super().showMaximized()

    def changeEvent(self,event):
        if event.type()==QEvent.Type.WindowStateChange and hasattr(self,'_first_maximize'):
            if self.isMaximized():self._first_maximize.begin()
            elif self._first_maximize.active:self._first_maximize.cancel()
        super().changeEvent(event)
        if event.type()==QEvent.Type.WindowStateChange:self.queue_surface_refresh()
        if event.type()==QEvent.Type.WindowStateChange and hasattr(self,'bridge'):
            self.bridge.windowStateChanged.emit(self.isMaximized())
        if event.type()==QEvent.Type.ActivationChange and hasattr(self,'_caption_colors'):
            self.apply_caption_colors()

    def capture_workbench_image(self):
        # QWidget's backing store can still contain the assistant after Chromium
        # hides it. Render the owned Quick surface directly without capture.
        self._first_maximize.attach()
        quick=self._first_maximize.quick
        if quick is not None and quick.size()==self.view.size():
            image=quick.grabFramebuffer()
            if not image.isNull():
                return image
        return self.view.grab().toImage()

    def capture_workbench(self):
        image=self.capture_workbench_image()
        if max(image.width(),image.height())>1600:
            image=image.scaled(1600,1600,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
        for quality in (88,70,50):
            buffer=QBuffer()
            buffer.open(QIODevice.OpenModeFlag.WriteOnly)
            if image.save(buffer,'JPEG',quality) and buffer.size()<=2*1024*1024:
                return 'data:image/jpeg;base64,'+bytes(buffer.data().toBase64()).decode('ascii')
        raise ValueError('工作台截图失败。')

    def fit_screen(self,screen=None,*,initial=False):
        screen=screen or self.screen()
        if screen is None:return
        area=screen.availableGeometry()
        width=max(1,area.width()-32);height=max(1,area.height()-64)
        self.setMinimumSize(min(800,width),min(500,height))
        if not self.isMaximized() and not self.isFullScreen():
            self.resize(min(1440 if initial else self.width(),width),min(900 if initial else self.height(),height))

    def showEvent(self,event):
        super().showEvent(event)
        if self.integrated_chrome and not getattr(self,'_integrated_frame_ready',False):
            self._integrated_frame_ready=True
            from .window_chrome import configure_integrated_frame
            configure_integrated_frame(int(self.winId()))
        self.apply_caption_colors()
        if not getattr(self,'_screen_connected',False) and self.windowHandle():
            self.windowHandle().screenChanged.connect(self.fit_screen)
            self._screen_connected=True

    def reader_fullscreen(self,request):
        self._reader_fullscreen_generation=getattr(self,'_reader_fullscreen_generation',0)+1
        generation=self._reader_fullscreen_generation
        if request.toggleOn():
            if not getattr(self,'_reader_return_active',False):
                self._reader_previous_state=self.windowState()
                self._reader_previous_geometry=self.saveGeometry()
                self._reader_return_active=True
            request.accept();self.showFullScreen()
        else:
            request.accept()
            previous=getattr(self,'_reader_previous_state',Qt.WindowState.WindowNoState)
            geometry=getattr(self,'_reader_previous_geometry',None)
            if previous & Qt.WindowState.WindowFullScreen:
                self._reader_return_active=False
                return
            # Chromium completes its native fullscreen transition after this
            # signal returns. Restore the host in the following event turn.
            def restore(attempt=0):
                if self.closing or generation!=self._reader_fullscreen_generation:return
                if sys.platform=='darwin':
                    from .window_chrome import macos_window_fullscreen
                    # Native Spaces may finish entering after showNormal().
                    # Wait for the actual native state before restoring size.
                    native=macos_window_fullscreen(self.winId(),leave=attempt>=12 and attempt%20==12)
                    if native:
                        if attempt<300:QTimer.singleShot(50,lambda:restore(attempt+1))
                        return
                if previous & Qt.WindowState.WindowMaximized:self.showMaximized()
                else:
                    self.showNormal()
                    if geometry is not None:self.restoreGeometry(geometry)
                if sys.platform=='win32':
                    # Chromium may apply its own showNormal after our first
                    # restore. Confirm the target state across event turns,
                    # and only repair it while this fullscreen exit owns it.
                    target_geometry=self.geometry()
                    def confirm(attempt=0,stable=0):
                        if self.closing or generation!=self._reader_fullscreen_generation:return
                        maximized=bool(previous & Qt.WindowState.WindowMaximized)
                        matches=not self.isFullScreen() and self.isMaximized()==maximized
                        if matches and not maximized:matches=self.geometry()==target_geometry
                        if not matches:
                            if maximized:self.showMaximized()
                            else:self.showNormal();self.setGeometry(target_geometry)
                        stable=stable+1 if matches else 0
                        if stable<2 and attempt<20:QTimer.singleShot(50,lambda:confirm(attempt+1,stable))
                        else:self._reader_return_active=False
                    QTimer.singleShot(50,confirm)
                else:self._reader_return_active=False
            if sys.platform=='darwin':self.showNormal()
            QTimer.singleShot(0,restore)

    def pick_paper_export(self,name):
        options=QFileDialog.Option.DontUseNativeDialog if self.bridge.test_dialog else QFileDialog.Option(0)
        return QFileDialog.getSaveFileName(self,native_text(self,'papers.export'),name,native_text(self,'files.pdfFilter'),options=options)[0]

    def pick_paper_library(self):
        options=QFileDialog.Option.DontUseNativeDialog if self.bridge.test_dialog else QFileDialog.Option(0)
        return QFileDialog.getExistingDirectory(self,native_text(self,'papers.library'),options=options)

    def pick_local_papers(self):
        options=QFileDialog.Option.DontUseNativeDialog if self.bridge.test_dialog else QFileDialog.Option(0)
        return QFileDialog.getOpenFileNames(self,native_text(self,'papers.import'),'',native_text(self,'files.pdfFilter'),options=options)[0]

    def save_download(self,download):
        # Only renderer-generated supported artifacts from this owned page.
        name=Path(download.suggestedFileName()).name
        if download.page()!=self.page or download.url().scheme()!='blob' or not name.lower().endswith(('.svg','.png','.textgrid','.lip.json','.json','.csv','.xlsx','.docx','.txt')):
            download.cancel();return
        options=QFileDialog.Option.DontUseNativeDialog if self.bridge.test_dialog else QFileDialog.Option(0)
        title,filter=(native_text(self,'download.text'),native_text(self,'download.textFilter')) if name.lower().endswith('.txt') else (native_text(self,'download.annotation'),native_text(self,'download.annotationFilter')) if name.lower().endswith('.textgrid') else (native_text(self,'download.lip'),native_text(self,'download.lipFilter')) if name.lower().endswith('.lip.json') else (native_text(self,'download.document'),native_text(self,'download.documentFilter')) if name.lower().endswith('.docx') else (native_text(self,'download.experiment'),native_text(self,'download.experimentFilter')) if name.lower().endswith(('.json','.csv','.xlsx')) else (native_text(self,'download.image'),native_text(self,'download.imageFilter'))
        selected=QFileDialog.getSaveFileName(self,title,name,filter,options=options)[0]
        if not selected:download.cancel();return
        target=Path(selected);download.setDownloadDirectory(str(target.parent));download.setDownloadFileName(target.name);download.accept()

    def request_update_close(self):
        if self.update_coordinator.pending:self.page.triggerAction(QWebEnginePage.WebAction.RequestClose)

    def accept_close(self):self.closing=True;self.close()
    def closeEvent(self,event):
        if not self.closing:
            event.ignore();self.page.triggerAction(QWebEnginePage.WebAction.RequestClose);return
        if not self.bridge.close_recording():
            self.closing=False;event.ignore()
            self.update_coordinator.cancel(native_text(self,'close.recordingUpdateCancelled'))
            QMessageBox.warning(self,native_text(self,'close.recordingTitle'),native_text(self,'close.recordingBody'))
            return
        try:self.update_coordinator.closed()
        except Exception:
            self.closing=False;event.ignore();self.update_coordinator.cancel(native_text(self,'close.incompleteUpdateCancelled'))
            QMessageBox.warning(self,native_text(self,'close.incompleteTitle'),native_text(self,'close.incompleteBody'))
            return
        self._first_maximize.dispose()
        if self._startup_presentation:self._startup_presentation.cancel()
        if hasattr(self,'updates_bridge'):self.updates_bridge.close()
        self.papers_bridge.close()
        self.feedback_bridge.close()
        self.bridge.tasks.close()
        self.bridge.vocal_files.close();self.vocal.close();self.provider.close();self.service.close();event.accept()


def run(dist,**options):
    if not (dist/'index.html').is_file():raise RuntimeError('请先构建共同前端。')
    register_scheme();app=QApplication(['PhoneticToolbox']);app.setApplicationName('PhoneticToolbox-v3')
    window=Workbench(dist,**options)
    app.aboutToQuit.connect(window.service.close);app.aboutToQuit.connect(window.provider.close)
    app.aboutToQuit.connect(window.vocal.close)
    app.aboutToQuit.connect(window.bridge.close_recording)
    app.aboutToQuit.connect(window.bridge.tasks.close)
    window.show();code=app.exec();window.page.deleteLater();app.processEvents()
    window.profile.deleteLater();app.sendPostedEvents(None,QEvent.Type.DeferredDelete);app.processEvents()
    if not getattr(sys,'frozen',False):
        from .startup_cache import clear_if_idle
        from .cache_cleanup import disposable_caches
        clear_if_idle(requested_only=True,extra_cleanup=disposable_caches)
        if sys.platform=='win32':
            from .graphics_cache import cleanup_requested
            cleanup_requested()
    return code
