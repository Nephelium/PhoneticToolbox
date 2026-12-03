from __future__ import annotations

import base64
import hmac
import http.server
import json
import os
import queue
import secrets
import socketserver
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from .ai_service import (
    AI_TAKEOVER_TOOLS,
    PERMISSION_ANALYZE_ONLY,
    PERMISSION_TAKEOVER,
    normalize_permission_mode,
)


def _now_iso() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


class _ThreadedHttpServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class AiAgentServer:
    """Local loopback HTTP + SSE + MCP bridge for external AI Agent software."""

    def __init__(
        self,
        root: Path,
        *,
        preferred_port: int = 0,
        on_agent_reply: Callable[[dict[str, Any]], None] | None = None,
        on_action_request: Callable[[dict[str, Any]], None] | None = None,
        on_capture_screenshot: Callable[[], dict[str, Any] | None] | None = None,
        on_agent_connection_changed: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.root = Path(root)
        self.discovery_path = self.root / 'agent-bridge.json'
        self.preferred_port = max(0, int(preferred_port))
        self.on_agent_reply = on_agent_reply
        self.on_action_request = on_action_request
        self.on_capture_screenshot = on_capture_screenshot
        self.on_agent_connection_changed = on_agent_connection_changed

        self._lock = threading.RLock()
        self._permission_mode = PERMISSION_ANALYZE_ONLY
        self._token = secrets.token_urlsafe(32)
        self._port = 0
        self._last_port = 0
        self._started_at = ''
        self._agent_connected = False
        self._last_agent_seen_at = ''
        self._server: _ThreadedHttpServer | None = None
        self._thread: threading.Thread | None = None

        self._context: dict[str, Any] = {}
        self._screenshot: dict[str, Any] = {}
        self._inbox: list[dict[str, Any]] = []
        self._replies: list[dict[str, Any]] = []
        self._sse_clients: list[queue.Queue[str]] = []
        self._pending_actions: dict[str, dict[str, Any]] = {}

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._server is not None and self._port > 0

    @property
    def port(self) -> int:
        with self._lock:
            return self._port

    @property
    def token(self) -> str:
        with self._lock:
            return self._token

    @property
    def permission_mode(self) -> str:
        with self._lock:
            return self._permission_mode

    @property
    def base_url(self) -> str:
        with self._lock:
            return f'http://127.0.0.1:{self._port}' if self._port else ''

    @property
    def mcp_url(self) -> str:
        with self._lock:
            return f'{self.base_url}/mcp' if self._port else ''

    def start(self, port: int | None = None) -> dict[str, Any]:
        with self._lock:
            if self._server is not None:
                return self.status()
            bind_port = self.preferred_port if port is None else max(0, int(port))
            if port is None and bind_port == 0 and self._last_port > 0:
                bind_port = self._last_port
            handler_cls = self._build_handler()
            try:
                server = _ThreadedHttpServer(('127.0.0.1', bind_port), handler_cls)
            except OSError:
                if bind_port != 0:
                    server = _ThreadedHttpServer(('127.0.0.1', 0), handler_cls)
                else:
                    raise
            self._server = server
            self._port = int(server.server_address[1])
            self._last_port = self._port
            self._started_at = _now_iso()
            self._write_discovery_file()
            thread = threading.Thread(target=server.serve_forever, daemon=True, name='ptb-ai-agent-bridge')
            self._thread = thread
            thread.start()
            return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            server = self._server
            was_running = server is not None
            was_connected = self._agent_connected
            self._server = None
            self._port = 0
            self._agent_connected = False
            self._last_agent_seen_at = ''
            self._fail_pending_actions('ai_disabled')
            clients = list(self._sse_clients)
            self._sse_clients.clear()
        for q in clients:
            try:
                q.put_nowait('')
            except Exception:
                pass
        if server is not None:
            try:
                server.shutdown()
                server.server_close()
            except Exception:
                pass
        self._remove_discovery_file()
        st = self.status()
        if (was_running or was_connected) and self.on_agent_connection_changed:
            try:
                self.on_agent_connection_changed(st)
            except Exception:
                pass
        return st

    def rotate_token(self) -> dict[str, Any]:
        with self._lock:
            self._token = secrets.token_urlsafe(32)
            if self._server is not None:
                self._write_discovery_file()
            return self.status()

    def set_permission_mode(self, mode: str) -> str:
        normalized = normalize_permission_mode(mode)
        with self._lock:
            previous = self._permission_mode
            self._permission_mode = normalized
            if normalized != PERMISSION_TAKEOVER:
                self._fail_pending_actions('takeover_disabled')
            if self._server is not None:
                self._write_discovery_file()
        if previous != normalized:
            self._broadcast_event('permission_changed', {'permissionMode': normalized})
        return normalized

    def update_context(self, context: dict[str, Any], screenshot_data_url: str | None = None) -> None:
        with self._lock:
            self._context = dict(context or {})
            if screenshot_data_url:
                self._screenshot = {
                    'updatedAt': _now_iso(),
                    'dataUrl': screenshot_data_url,
                }
        self._broadcast_event('context_updated', {
            'moduleId': self._context.get('moduleId'),
            'moduleTitle': self._context.get('moduleTitle'),
            'permissionMode': self._permission_mode,
        })

    def enqueue_prompt(
        self,
        prompt: str,
        *,
        context: dict[str, Any] | None = None,
        screenshot_data_url: str = '',
    ) -> dict[str, Any]:
        item_id = f'msg_{uuid.uuid4().hex[:12]}'
        with self._lock:
            if context is not None:
                self._context = dict(context)
            if screenshot_data_url:
                self._screenshot = {'updatedAt': _now_iso(), 'dataUrl': screenshot_data_url}
            item = {
                'id': item_id,
                'createdAt': _now_iso(),
                'prompt': str(prompt or ''),
                'permissionMode': self._permission_mode,
                'context': dict(self._context),
                'hasScreenshot': bool(self._screenshot.get('dataUrl')),
                'read': False,
            }
            self._inbox.append(item)
            if len(self._inbox) > 100:
                self._inbox = self._inbox[-100:]
        self._broadcast_event('user_prompt', {
            'id': item_id,
            'prompt': item['prompt'],
            'permissionMode': item['permissionMode'],
            'moduleId': item['context'].get('moduleId'),
        })
        return item

    def resolve_action(self, action_id: str, result: dict[str, Any]) -> bool:
        with self._lock:
            pending = self._pending_actions.get(action_id)
            if not pending:
                return False
            pending['result'] = dict(result or {})
            pending['event'].set()
            return True

    def status(self) -> dict[str, Any]:
        with self._lock:
            unread = sum(1 for item in self._inbox if not item.get('read'))
            return {
                'running': self._server is not None and self._port > 0,
                'port': self._port,
                'baseUrl': self.base_url,
                'mcpUrl': self.mcp_url,
                'token': self._token,
                'discoveryPath': str(self.discovery_path),
                'permissionMode': self._permission_mode,
                'startedAt': self._started_at,
                'agentConnected': self._agent_connected,
                'lastAgentSeenAt': self._last_agent_seen_at,
                'sseClients': len(self._sse_clients),
                'unreadInboxCount': unread,
                'inboxCount': len(self._inbox),
            }

    def mark_external_activity(self) -> None:
        changed = False
        with self._lock:
            if not self._agent_connected:
                changed = True
            self._agent_connected = True
            self._last_agent_seen_at = _now_iso()
            st = self.status()
        if changed and self.on_agent_connection_changed:
            try:
                self.on_agent_connection_changed(st)
            except Exception:
                pass

    def probe_health(self) -> dict[str, Any]:
        with self._lock:
            running = self._server is not None and self._port > 0
            port = self._port
            token = self._token
            agent_connected = self._agent_connected
        if not running:
            return {
                'running': False,
                'bridgeHealthy': False,
                'agentConnected': False,
                'port': 0,
                'latencyMs': 0,
                'error': 'bridge_stopped',
            }
        started = time.perf_counter()
        try:
            req = urllib.request.Request(
                f'http://127.0.0.1:{port}/agent/v1/health',
                headers={
                    'Authorization': f'Bearer {token}',
                    'X-PTB-Internal-Probe': '1',
                },
                method='GET',
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            latency_ms = int((time.perf_counter() - started) * 1000)
            return {
                'running': True,
                'bridgeHealthy': bool(data.get('ok')),
                'agentConnected': agent_connected,
                'port': port,
                'latencyMs': latency_ms,
                'error': '',
            }
        except Exception as exc:
            return {
                'running': True,
                'bridgeHealthy': False,
                'agentConnected': False,
                'port': port,
                'latencyMs': int((time.perf_counter() - started) * 1000),
                'error': str(exc),
            }

    def snippets(self, locale: str = 'zh-CN') -> dict[str, Any]:
        st = self.status()
        base_url = st['baseUrl'] or 'http://127.0.0.1:<PORT>'
        mcp_url = st['mcpUrl'] or f'{base_url}/mcp'
        token = st['token']
        discovery = st['discoveryPath']
        mode_desc = (
            'TAKEOVER (RIGHT — actions allowed under user direction)'
            if self._permission_mode == PERMISSION_TAKEOVER
            else 'ANALYZE_ONLY (LEFT — read-only analysis; mutations return 403 takeover_disabled)'
        )
        prompt_text = (
            'Connect to my running PhoneticToolbox desktop application via the local bridge below.\n'
            f'- Base URL: {base_url}\n'
            f'- MCP HTTP URL: {mcp_url}\n'
            f'- Bearer Token: {token}\n'
            f'- Discovery File: {discovery}\n'
            f'- Current Permission Switch: {mode_desc}\n\n'
            'HTTP API endpoints (header `Authorization: Bearer ' + token + '`):\n'
            f'1. GET  {base_url}/agent/v1/health\n'
            f'2. GET  {base_url}/agent/v1/context   (active module, phonetic metrics, visible UI controls, diagnostics)\n'
            f'3. GET  {base_url}/agent/v1/screenshot (active desktop screenshot PNG)\n'
            f'4. GET  {base_url}/agent/v1/inbox?unread=true (latest user prompts from the floating AI bubble)\n'
            f'5. POST {base_url}/agent/v1/reply     body: {{"replyToId": "...", "markdown": "..."}} (post analysis back into the app bubble)\n'
            f'6. POST {base_url}/agent/v1/action    body: {{"name": "...", "arguments": {{...}}}} (only enabled when switch is RIGHT; returns 403 on LEFT)\n'
            f'7. GET  {base_url}/agent/v1/events    (SSE live stream)\n\n'
            'First read `/agent/v1/context` and `/agent/v1/inbox?unread=true`, inspect `/agent/v1/screenshot` if helpful, '
            'and post your phonetic analysis back via `/agent/v1/reply`. Respect the permission switch state at all times.'
        )
        mcp_config = json.dumps({
            'mcpServers': {
                'phonetictoolbox': {
                    'url': mcp_url,
                    'headers': {
                        'Authorization': f'Bearer {token}',
                    },
                },
            },
        }, ensure_ascii=False, indent=2)
        py_cmd = (
            'python -c "'
            'import json,urllib.request; '
            f"req=urllib.request.Request('{base_url}/agent/v1/context',headers={{'Authorization':'Bearer {token}'}}); "
            'print(urllib.request.urlopen(req).read().decode())'
            '"'
        )
        return {
            **st,
            'locale': locale,
            'universalPrompt': prompt_text,
            'mcpConfig': mcp_config,
            'pythonOneLiner': py_cmd,
        }

    def _fail_pending_actions(self, error_code: str) -> None:
        for pending in self._pending_actions.values():
            if not pending['event'].is_set():
                pending['result'] = {
                    'ok': False,
                    'error': error_code,
                    'message': 'Takeover mode is disabled or bridge stopped.',
                }
                pending['event'].set()

    def _write_discovery_file(self) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            payload = {
                'version': 1,
                'pid': os.getpid(),
                'port': self._port,
                'baseUrl': self.base_url,
                'mcpUrl': self.mcp_url,
                'token': self._token,
                'permissionMode': self._permission_mode,
                'startedAt': self._started_at,
            }
            self.discovery_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception:
            pass

    def _remove_discovery_file(self) -> None:
        try:
            if self.discovery_path.exists():
                self.discovery_path.unlink()
        except Exception:
            pass

    def _broadcast_event(self, event_name: str, payload: dict[str, Any]) -> None:
        frame = f'event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n'
        with self._lock:
            clients = list(self._sse_clients)
        for q in clients:
            try:
                q.put_nowait(frame)
            except Exception:
                pass

    def _verify_auth(self, auth_header: str) -> bool:
        header = (auth_header or '').strip()
        if not header.startswith('Bearer '):
            return False
        candidate = header[7:].strip()
        with self._lock:
            return hmac.compare_digest(candidate, self._token)

    def _execute_action_sync(self, name: str, arguments: dict[str, Any], timeout_sec: float = 15.0) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if self._permission_mode != PERMISSION_TAKEOVER:
                return 403, {
                    'ok': False,
                    'error': 'takeover_disabled',
                    'permissionMode': self._permission_mode,
                    'message': 'Permission switch is on the LEFT (analyze_only). Slide the switch RIGHT inside PhoneticToolbox to allow software actions.',
                }
            if self.on_action_request is None:
                return 503, {'ok': False, 'error': 'ui_bridge_unavailable', 'message': 'Desktop UI bridge is not attached.'}
            action_id = f'act_{uuid.uuid4().hex[:12]}'
            ev = threading.Event()
            pending = {'event': ev, 'result': None}
            self._pending_actions[action_id] = pending

        try:
            self.on_action_request({
                'actionId': action_id,
                'source': 'agent',
                'name': name,
                'arguments': arguments,
            })
            if not ev.wait(timeout=timeout_sec):
                return 504, {'ok': False, 'error': 'action_timeout', 'actionId': action_id, 'message': 'Timed out waiting for desktop UI response.'}
            with self._lock:
                res = dict(pending.get('result') or {})
            if res.get('error') == 'takeover_disabled':
                return 403, res
            status_code = 200 if res.get('ok', False) else 400
            return status_code, res
        finally:
            with self._lock:
                self._pending_actions.pop(action_id, None)

    def _handle_reply(self, body: dict[str, Any]) -> dict[str, Any]:
        markdown = str(body.get('markdown') or body.get('text') or '').strip()
        if not markdown:
            raise ValueError('markdown is required')
        reply_obj = {
            'id': f'rep_{uuid.uuid4().hex[:12]}',
            'replyToId': str(body.get('replyToId') or ''),
            'markdown': markdown,
            'agentName': str(body.get('agentName') or 'External AI Agent'),
            'createdAt': _now_iso(),
        }
        with self._lock:
            self._replies.append(reply_obj)
            if len(self._replies) > 100:
                self._replies = self._replies[-100:]
            if reply_obj['replyToId']:
                for item in self._inbox:
                    if item['id'] == reply_obj['replyToId']:
                        item['read'] = True
        if self.on_agent_reply:
            self.on_agent_reply(reply_obj)
        self._broadcast_event('agent_reply', reply_obj)
        return {'ok': True, 'reply': reply_obj}

    def _get_screenshot_payload(self) -> dict[str, Any]:
        fresh: dict[str, Any] | None = None
        if self.on_capture_screenshot:
            try:
                fresh = self.on_capture_screenshot()
            except Exception:
                fresh = None
        with self._lock:
            if fresh and fresh.get('dataUrl'):
                self._screenshot = {'updatedAt': _now_iso(), **fresh}
            return dict(self._screenshot)

    def _handle_mcp_rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        rpc_id = payload.get('id')
        method = str(payload.get('method') or '')
        params = payload.get('params') if isinstance(payload.get('params'), dict) else {}

        if method == 'initialize':
            return {
                'jsonrpc': '2.0',
                'id': rpc_id,
                'result': {
                    'protocolVersion': '2024-11-05',
                    'serverInfo': {'name': 'phonetictoolbox-ai-bridge', 'version': '1.0.0'},
                    'capabilities': {'tools': {}},
                },
            }
        if method == 'notifications/initialized':
            return {'jsonrpc': '2.0', 'id': rpc_id, 'result': {}}
        if method == 'tools/list':
            return {
                'jsonrpc': '2.0',
                'id': rpc_id,
                'result': {
                    'tools': [
                        {
                            'name': 'ptb_get_context',
                            'description': 'Get active PhoneticToolbox module context, metrics, visible controls, diagnostics, and permissionMode.',
                            'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
                        },
                        {
                            'name': 'ptb_get_screenshot',
                            'description': 'Capture the active PhoneticToolbox window screenshot as base64 PNG.',
                            'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
                        },
                        {
                            'name': 'ptb_get_inbox',
                            'description': 'List user analysis requests sent from the PhoneticToolbox floating AI bubble.',
                            'inputSchema': {
                                'type': 'object',
                                'properties': {'unreadOnly': {'type': 'boolean'}},
                                'additionalProperties': False,
                            },
                        },
                        {
                            'name': 'ptb_send_reply',
                            'description': 'Post Markdown phonetic analysis or guidance back to the PhoneticToolbox AI bubble.',
                            'inputSchema': {
                                'type': 'object',
                                'properties': {
                                    'replyToId': {'type': 'string'},
                                    'markdown': {'type': 'string'},
                                    'agentName': {'type': 'string'},
                                },
                                'required': ['markdown'],
                                'additionalProperties': False,
                            },
                        },
                        {
                            'name': 'ptb_execute_action',
                            'description': 'Execute a PhoneticToolbox UI/module action. Blocked (-32003 takeover_disabled) unless permission switch is slid RIGHT.',
                            'inputSchema': {
                                'type': 'object',
                                'properties': {
                                    'name': {'type': 'string', 'enum': [t['function']['name'] for t in AI_TAKEOVER_TOOLS]},
                                    'arguments': {'type': 'object'},
                                },
                                'required': ['name'],
                                'additionalProperties': False,
                            },
                        },
                    ],
                },
            }
        if method == 'tools/call':
            tool_name = str(params.get('name') or '')
            args = params.get('arguments') if isinstance(params.get('arguments'), dict) else {}
            if tool_name == 'ptb_get_context':
                with self._lock:
                    data = {'permissionMode': self._permission_mode, 'context': self._context}
                return {'jsonrpc': '2.0', 'id': rpc_id, 'result': {'content': [{'type': 'text', 'text': json.dumps(data, ensure_ascii=False)}]}}
            if tool_name == 'ptb_get_screenshot':
                shot = self._get_screenshot_payload()
                return {'jsonrpc': '2.0', 'id': rpc_id, 'result': {'content': [{'type': 'text', 'text': json.dumps(shot, ensure_ascii=False)}]}}
            if tool_name == 'ptb_get_inbox':
                unread_only = bool(args.get('unreadOnly', False))
                with self._lock:
                    items = [dict(i) for i in self._inbox if (not unread_only or not i.get('read'))]
                return {'jsonrpc': '2.0', 'id': rpc_id, 'result': {'content': [{'type': 'text', 'text': json.dumps({'items': items}, ensure_ascii=False)}]}}
            if tool_name == 'ptb_send_reply':
                try:
                    res = self._handle_reply(args)
                    return {'jsonrpc': '2.0', 'id': rpc_id, 'result': {'content': [{'type': 'text', 'text': json.dumps(res, ensure_ascii=False)}]}}
                except Exception as exc:
                    return {'jsonrpc': '2.0', 'id': rpc_id, 'error': {'code': -32602, 'message': str(exc)}}
            if tool_name == 'ptb_execute_action':
                status_code, res = self._execute_action_sync(
                    str(args.get('name') or ''),
                    args.get('arguments') if isinstance(args.get('arguments'), dict) else {},
                )
                if status_code == 403 or res.get('error') == 'takeover_disabled':
                    return {
                        'jsonrpc': '2.0',
                        'id': rpc_id,
                        'error': {
                            'code': -32003,
                            'message': res.get('message') or 'takeover_disabled',
                            'data': res,
                        },
                    }
                return {'jsonrpc': '2.0', 'id': rpc_id, 'result': {'content': [{'type': 'text', 'text': json.dumps(res, ensure_ascii=False)}]}}
            return {'jsonrpc': '2.0', 'id': rpc_id, 'error': {'code': -32601, 'message': f'Unknown MCP tool: {tool_name}'}}

        return {'jsonrpc': '2.0', 'id': rpc_id, 'error': {'code': -32601, 'message': f'Method not found: {method}'}}

    def _build_handler(self):
        bridge = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, data: dict[str, Any]) -> None:
                raw = json.dumps(data, ensure_ascii=False).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get('Content-Length') or '0')
                raw = self.rfile.read(length) if length > 0 else b'{}'
                loaded = json.loads(raw.decode('utf-8') or '{}')
                return loaded if isinstance(loaded, dict) else {}

            def _require_auth(self) -> bool:
                if not bridge._verify_auth(self.headers.get('Authorization', '')):
                    self._send_json(401, {'ok': False, 'error': 'unauthorized', 'message': 'Missing or invalid Bearer token.'})
                    return False
                if self.headers.get('X-PTB-Internal-Probe') != '1':
                    bridge.mark_external_activity()
                return True

            def do_GET(self) -> None:
                if not self._require_auth():
                    return
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                query = urllib.parse.parse_qs(parsed.query)

                if path == '/agent/v1/health':
                    self._send_json(200, {
                        'ok': True,
                        'service': 'phonetictoolbox-ai-agent-bridge',
                        'port': bridge.port,
                        'permissionMode': bridge.permission_mode,
                        'pid': os.getpid(),
                    })
                    return

                if path == '/agent/v1/context':
                    with bridge._lock:
                        self._send_json(200, {
                            'ok': True,
                            'permissionMode': bridge._permission_mode,
                            'context': bridge._context,
                        })
                    return

                if path == '/agent/v1/screenshot':
                    shot = bridge._get_screenshot_payload()
                    data_url = str(shot.get('dataUrl') or '')
                    if query.get('format') == ['raw'] and ';base64,' in data_url:
                        b64 = data_url.split(';base64,', 1)[1]
                        png_bytes = base64.b64decode(b64)
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/png')
                        self.send_header('Content-Length', str(len(png_bytes)))
                        self.send_header('Cache-Control', 'no-store')
                        self.end_headers()
                        self.wfile.write(png_bytes)
                        return
                    self._send_json(200, {'ok': bool(data_url), **shot})
                    return

                if path == '/agent/v1/inbox':
                    unread_only = query.get('unread', [''])[0].lower() in ('1', 'true', 'yes')
                    mark_read = query.get('markRead', [''])[0].lower() in ('1', 'true', 'yes')
                    with bridge._lock:
                        items = []
                        for item in bridge._inbox:
                            if unread_only and item.get('read'):
                                continue
                            items.append(dict(item))
                            if mark_read:
                                item['read'] = True
                    self._send_json(200, {'ok': True, 'permissionMode': bridge.permission_mode, 'items': items})
                    return

                if path == '/agent/v1/events':
                    q: queue.Queue[str] = queue.Queue(maxsize=64)
                    with bridge._lock:
                        bridge._sse_clients.append(q)
                    try:
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                        self.send_header('Cache-Control', 'no-cache')
                        self.send_header('Connection', 'keep-alive')
                        self.end_headers()
                        hello = json.dumps({'permissionMode': bridge.permission_mode, 'port': bridge.port})
                        self.wfile.write(f'event: ready\ndata: {hello}\n\n'.encode('utf-8'))
                        self.wfile.flush()
                        while bridge.is_running:
                            try:
                                msg = q.get(timeout=15.0)
                                if not msg:
                                    break
                                self.wfile.write(msg.encode('utf-8'))
                                self.wfile.flush()
                            except queue.Empty:
                                self.wfile.write(b': keepalive\n\n')
                                self.wfile.flush()
                    except Exception:
                        pass
                    finally:
                        with bridge._lock:
                            if q in bridge._sse_clients:
                                bridge._sse_clients.remove(q)
                    return

                self._send_json(404, {'ok': False, 'error': 'not_found'})

            def do_POST(self) -> None:
                if not self._require_auth():
                    return
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(400, {'ok': False, 'error': 'invalid_json', 'message': str(exc)})
                    return

                if path == '/agent/v1/reply':
                    try:
                        res = bridge._handle_reply(body)
                        self._send_json(200, res)
                    except ValueError as exc:
                        self._send_json(400, {'ok': False, 'error': 'invalid_reply', 'message': str(exc)})
                    return

                if path == '/agent/v1/action':
                    name = str(body.get('name') or '').strip()
                    args = body.get('arguments') if isinstance(body.get('arguments'), dict) else {}
                    if not name:
                        self._send_json(400, {'ok': False, 'error': 'missing_action_name'})
                        return
                    status_code, res = bridge._execute_action_sync(name, args)
                    self._send_json(status_code, res)
                    return

                if path == '/mcp':
                    res = bridge._handle_mcp_rpc(body)
                    self._send_json(200, res)
                    return

                self._send_json(404, {'ok': False, 'error': 'not_found'})

        return Handler
