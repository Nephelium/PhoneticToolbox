from __future__ import annotations

import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QBuffer, QIODevice, QObject, Qt, pyqtSignal, pyqtSlot

from .ai_agent_server import AiAgentServer
from .ai_service import (
    PERMISSION_ANALYZE_ONLY,
    AiApiClient,
    AiConfigStore,
    normalize_permission_mode,
)


class AiBridge(QObject):
    """Qt WebChannel bridge connecting the frontend AI bubble/settings to Python AI APIs and the local Agent server."""

    ready = pyqtSignal(str, str)
    event = pyqtSignal(str, str)
    _capture_requested = pyqtSignal()

    def __init__(self, data_root: Path, window: Any = None):
        super().__init__(window)
        self.root = Path(data_root)
        self.window = window
        self.store = AiConfigStore(self.root)
        self.client = AiApiClient(self.store)
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix='ptb-ai')
        self._permission_mode = PERMISSION_ANALYZE_ONLY
        self._closed = False
        self._capture_lock = threading.Lock()
        self._capture_event = threading.Event()
        self._last_capture: dict[str, Any] = {}
        self._capture_requested.connect(self._perform_gui_capture, Qt.ConnectionType.QueuedConnection)

        cfg = self.store.public_config()
        self.agent_server = AiAgentServer(
            self.root,
            preferred_port=int(cfg.get('agentPreferredPort', 0)),
            on_agent_reply=self._on_agent_reply,
            on_action_request=self._on_action_request,
            on_capture_screenshot=self._capture_screenshot_from_any_thread,
        )
        if cfg.get('agentAutoStart', True):
            try:
                self.agent_server.start()
            except Exception:
                pass

    def _emit_ready(self, request_id: str, ok: bool, data: Any = None, error: str = '') -> None:
        if self._closed:
            return
        payload = {'ok': ok, 'data': data, 'error': error}
        self.ready.emit(request_id, json.dumps(payload, ensure_ascii=False))

    def _emit_event(self, event_type: str, payload: Any) -> None:
        if self._closed:
            return
        self.event.emit(event_type, json.dumps(payload, ensure_ascii=False))

    def _on_agent_reply(self, reply_obj: dict[str, Any]) -> None:
        self._emit_event('agent_reply', reply_obj)

    def _on_action_request(self, action_obj: dict[str, Any]) -> None:
        self._emit_event('action_request', action_obj)

    def _grab_view_png(self) -> dict[str, Any]:
        view = getattr(self.window, 'view', None) if self.window is not None else None
        if view is None:
            return {}
        pixmap = view.grab()
        if pixmap.isNull():
            return {}
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        pixmap.save(buf, 'PNG')
        b64 = base64.b64encode(bytes(buf.data())).decode('ascii')
        return {
            'dataUrl': f'data:image/png;base64,{b64}',
            'width': int(pixmap.width()),
            'height': int(pixmap.height()),
        }

    @pyqtSlot()
    def _perform_gui_capture(self) -> None:
        try:
            self._last_capture = self._grab_view_png()
        except Exception:
            self._last_capture = {}
        finally:
            self._capture_event.set()

    def _capture_screenshot_from_any_thread(self) -> dict[str, Any]:
        with self._capture_lock:
            self._capture_event.clear()
            self._capture_requested.emit()
            if self._capture_event.wait(timeout=2.0):
                return dict(self._last_capture)
            return dict(self._last_capture)

    def _state_payload(self, locale: str = 'zh-CN') -> dict[str, Any]:
        return {
            'config': self.store.public_config(),
            'permissionMode': self._permission_mode,
            'agent': self.agent_server.snippets(locale),
        }

    @pyqtSlot(str)
    def setPermissionMode(self, mode: str) -> None:
        normalized = normalize_permission_mode(mode)
        self._permission_mode = normalized
        self.agent_server.set_permission_mode(normalized)
        self._emit_event('permission_changed', {'permissionMode': normalized})

    @pyqtSlot(str, str)
    def resolveAction(self, action_id: str, body: str) -> None:
        try:
            parsed = json.loads(body or '{}')
            if not isinstance(parsed, dict):
                parsed = {'ok': False, 'error': 'invalid_result'}
        except Exception as exc:
            parsed = {'ok': False, 'error': str(exc)}
        self.agent_server.resolve_action(action_id, parsed)

    @pyqtSlot(str, str)
    def request(self, request_id: str, body: str) -> None:
        if self._closed:
            return
        try:
            payload = json.loads(body or '{}')
            if not isinstance(payload, dict):
                raise ValueError('Payload must be a JSON object')
            action = str(payload.get('action') or '')
            args = payload.get('args') if isinstance(payload.get('args'), dict) else {}
        except Exception as exc:
            self._emit_ready(request_id, False, error=str(exc))
            return

        if action == 'captureScreenshot':
            shot = self._grab_view_png()
            self._emit_ready(request_id, True, shot)
            return

        def worker() -> None:
            try:
                if action == 'getState':
                    locale = str(args.get('locale') or 'zh-CN')
                    self._emit_ready(request_id, True, self._state_payload(locale))
                elif action == 'saveConfig':
                    locale = str(args.get('locale') or 'zh-CN')
                    cfg = self.store.save(args)
                    self.agent_server.preferred_port = int(cfg.get('agentPreferredPort', 0))
                    if cfg.get('agentAutoStart', True) and not self.agent_server.is_running:
                        self.agent_server.start()
                    self._emit_ready(request_id, True, self._state_payload(locale))
                elif action == 'testConnection':
                    res = self.client.test_connection(args.get('config') if isinstance(args.get('config'), dict) else None)
                    self._emit_ready(request_id, True, res)
                elif action == 'chatTurn':
                    messages = args.get('messages') if isinstance(args.get('messages'), list) else []
                    context = args.get('context') if isinstance(args.get('context'), dict) else None
                    include_shot = bool(args.get('includeScreenshot', self.store.public_config().get('sendScreenshot', True)))
                    shot_url = str(args.get('screenshotDataUrl') or '')
                    if include_shot and not shot_url:
                        shot = self._capture_screenshot_from_any_thread()
                        shot_url = str(shot.get('dataUrl') or '')
                    res = self.client.chat_turn(
                        messages=messages,
                        context=context,
                        permission_mode=self._permission_mode,
                        screenshot_data_url=shot_url,
                        config_override=args.get('config') if isinstance(args.get('config'), dict) else None,
                    )
                    self._emit_ready(request_id, True, res)
                elif action == 'startAgentBridge':
                    port = args.get('port')
                    self.agent_server.start(int(port) if port is not None else None)
                    self._emit_ready(request_id, True, self._state_payload(str(args.get('locale') or 'zh-CN')))
                elif action == 'stopAgentBridge':
                    self.agent_server.stop()
                    self._emit_ready(request_id, True, self._state_payload(str(args.get('locale') or 'zh-CN')))
                elif action == 'rotateAgentToken':
                    self.agent_server.rotate_token()
                    self._emit_ready(request_id, True, self._state_payload(str(args.get('locale') or 'zh-CN')))
                elif action == 'getAgentSnippets':
                    self._emit_ready(request_id, True, self.agent_server.snippets(str(args.get('locale') or 'zh-CN')))
                elif action == 'updateContext':
                    ctx = args.get('context') if isinstance(args.get('context'), dict) else {}
                    shot_url = str(args.get('screenshotDataUrl') or '')
                    self.agent_server.update_context(ctx, shot_url or None)
                    self._emit_ready(request_id, True, {'ok': True})
                elif action == 'enqueueAgentPrompt':
                    prompt = str(args.get('prompt') or '')
                    ctx = args.get('context') if isinstance(args.get('context'), dict) else {}
                    shot_url = str(args.get('screenshotDataUrl') or '')
                    if bool(args.get('includeScreenshot', True)) and not shot_url:
                        shot = self._capture_screenshot_from_any_thread()
                        shot_url = str(shot.get('dataUrl') or '')
                    item = self.agent_server.enqueue_prompt(prompt, context=ctx, screenshot_data_url=shot_url)
                    self._emit_ready(request_id, True, item)
                else:
                    self._emit_ready(request_id, False, error=f'Unknown AI bridge action: {action}')
            except Exception as exc:
                self._emit_ready(request_id, False, error=str(exc))

        self._executor.submit(worker)

    def close(self) -> None:
        self._closed = True
        try:
            self.agent_server.stop()
        except Exception:
            pass
        self._executor.shutdown(wait=False)
