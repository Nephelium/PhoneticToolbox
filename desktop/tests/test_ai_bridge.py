from __future__ import annotations

import http.server
import json
import socketserver
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ptb_desktop.ai_agent_server import AiAgentServer
from ptb_desktop.ai_service import (
    PERMISSION_ANALYZE_ONLY,
    PERMISSION_TAKEOVER,
    AiApiClient,
    AiConfigStore,
)


class _MockUpstreamServer:
    def __init__(self, handler_fn):
        self.requests: list[tuple[str, dict]] = []
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                parent.requests.append((self.path, {}))
                code, resp = handler_fn(self.path, {})
                encoded = json.dumps(resp).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_POST(self):
                length = int(self.headers.get('Content-Length') or '0')
                raw = self.rfile.read(length).decode('utf-8')
                body = json.loads(raw)
                parent.requests.append((self.path, body))
                code, resp = handler_fn(self.path, body)
                encoded = json.dumps(resp).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        self._server = Server(('127.0.0.1', 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._server.shutdown()
        self._server.server_close()


class AiBridgeTests(unittest.TestCase):
    def test_config_store_encrypts_and_masks_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AiConfigStore(Path(tmp))
            public = store.save({
                'preset': 'deepseek',
                'protocol': 'openai_compatible',
                'baseUrl': 'https://api.deepseek.com/v1',
                'model': 'deepseek-chat',
                'apiKey': 'sk-test-secret-9876',
            })
            self.assertTrue(public['hasApiKey'])
            self.assertEqual(public['apiKeyMask'], 'sk-...9876')
            self.assertEqual(store.get_api_key(), 'sk-test-secret-9876')
            raw = json.loads((Path(tmp) / 'ai_config.json').read_text(encoding='utf-8'))
            self.assertNotIn('sk-test-secret-9876', raw.get('apiKeyEncrypted', ''))

            cleared = store.save({'clearApiKey': True})
            self.assertFalse(cleared['hasApiKey'])
            self.assertEqual(store.get_api_key(), '')

    def test_api_client_enforces_analyze_only_and_parses_takeover_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AiConfigStore(Path(tmp))

            def fake_upstream(path: str, _body: dict):
                if path.endswith('/chat/completions'):
                    return 200, {
                        'model': 'mock-gpt',
                        'choices': [{
                            'message': {
                                'content': 'Inspecting F0 contour.',
                                'tool_calls': [{
                                    'id': 'call_1',
                                    'type': 'function',
                                    'function': {'name': 'navigate_module', 'arguments': '{"target":"M02"}'},
                                }],
                            },
                        }],
                    }
                if path.endswith('/v1/messages'):
                    return 200, {
                        'model': 'mock-claude',
                        'content': [
                            {'type': 'text', 'text': 'Adjusting pitch range.'},
                            {'type': 'tool_use', 'id': 'tu_1', 'name': 'click_control', 'input': {'label': 'Run'}},
                        ],
                    }
                return 200, {
                    'candidates': [{
                        'content': {
                            'parts': [
                                {'text': 'Checking formant peaks.'},
                                {'functionCall': {'name': 'get_active_context', 'args': {}}},
                            ],
                        },
                    }],
                }

            with _MockUpstreamServer(fake_upstream) as mock:
                base = f'http://127.0.0.1:{mock.port}'
                store.save({'protocol': 'openai_compatible', 'baseUrl': f'{base}/v1', 'model': 'mock-gpt', 'apiKey': 'sk-mock'})
                client = AiApiClient(store)

                # Analyze-only mode MUST strip upstream tool_calls and NOT send tools.
                res_left = client.chat_turn(
                    messages=[{'role': 'user', 'content': 'Analyze'}],
                    permission_mode=PERMISSION_ANALYZE_ONLY,
                    screenshot_data_url='data:image/png;base64,iVBORw0KGgo=',
                )
                self.assertEqual(res_left['toolCalls'], [])
                self.assertNotIn('tools', mock.requests[-1][1])

                # Takeover mode MUST attach tools and preserve parsed toolCalls across all 3 protocols.
                res_right = client.chat_turn(
                    messages=[{'role': 'user', 'content': 'Open M02'}],
                    permission_mode=PERMISSION_TAKEOVER,
                )
                self.assertIn('tools', mock.requests[-1][1])
                self.assertEqual(res_right['toolCalls'][0]['name'], 'navigate_module')
                self.assertEqual(res_right['toolCalls'][0]['arguments'], {'target': 'M02'})

                res_anth = client.chat_turn(
                    messages=[{'role': 'user', 'content': 'Run'}],
                    permission_mode=PERMISSION_TAKEOVER,
                    config_override={'protocol': 'anthropic', 'baseUrl': base, 'model': 'mock-claude'},
                )
                self.assertEqual(res_anth['toolCalls'][0]['name'], 'click_control')

                res_gem = client.chat_turn(
                    messages=[{'role': 'user', 'content': 'Inspect'}],
                    permission_mode=PERMISSION_TAKEOVER,
                    config_override={'protocol': 'gemini', 'baseUrl': base, 'model': 'gemini-2.5-flash'},
                )
                self.assertEqual(res_gem['toolCalls'][0]['name'], 'get_active_context')

    def test_agent_server_auth_discovery_inbox_reply_and_permission_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            replies: list[dict] = []
            server = AiAgentServer(
                root,
                on_agent_reply=replies.append,
                on_action_request=lambda req: server.resolve_action(
                    req['actionId'],
                    {'ok': True, 'message': f"executed {req['name']}"},
                ),
            )
            status = server.start(0)
            self.addCleanup(server.stop)
            self.assertTrue(status['running'])
            self.assertTrue(server.discovery_path.exists())
            base = status['baseUrl']
            headers = {'Authorization': f"Bearer {status['token']}", 'Content-Type': 'application/json'}

            # Missing auth -> 401
            with self.assertRaises(urllib.error.HTTPError) as unauth_ctx:
                urllib.request.urlopen(f'{base}/agent/v1/health', timeout=5)
            self.assertEqual(unauth_ctx.exception.code, 401)

            # Enqueue context + prompt, read inbox, post reply
            server.update_context({'moduleId': 'M04', 'moduleTitle': 'LPC'}, 'data:image/png;base64,iVBORw0KGgo=')
            queued = server.enqueue_prompt('Explain F1/F2')
            req_inbox = urllib.request.Request(f'{base}/agent/v1/inbox?unread=true', headers=headers)
            with urllib.request.urlopen(req_inbox, timeout=5) as resp:
                inbox_data = json.loads(resp.read().decode('utf-8'))
            self.assertEqual(len(inbox_data['items']), 1)
            self.assertEqual(inbox_data['items'][0]['id'], queued['id'])

            req_reply = urllib.request.Request(
                f'{base}/agent/v1/reply',
                data=json.dumps({'replyToId': queued['id'], 'markdown': 'F1 is elevated.'}).encode('utf-8'),
                headers=headers,
                method='POST',
            )
            with urllib.request.urlopen(req_reply, timeout=5) as resp:
                self.assertEqual(json.loads(resp.read().decode('utf-8'))['ok'], True)
            self.assertEqual(len(replies), 1)

            # Default LEFT switch blocks POST /agent/v1/action (403) and MCP ptb_execute_action (-32003)
            req_act_blocked = urllib.request.Request(
                f'{base}/agent/v1/action',
                data=json.dumps({'name': 'navigate_module', 'arguments': {'target': 'M02'}}).encode('utf-8'),
                headers=headers,
                method='POST',
            )
            with self.assertRaises(urllib.error.HTTPError) as blocked_ctx:
                urllib.request.urlopen(req_act_blocked, timeout=5)
            self.assertEqual(blocked_ctx.exception.code, 403)

            req_mcp_blocked = urllib.request.Request(
                f'{base}/mcp',
                data=json.dumps({
                    'jsonrpc': '2.0',
                    'id': 1,
                    'method': 'tools/call',
                    'params': {'name': 'ptb_execute_action', 'arguments': {'name': 'click_control', 'arguments': {'label': 'Run'}}},
                }).encode('utf-8'),
                headers=headers,
                method='POST',
            )
            with urllib.request.urlopen(req_mcp_blocked, timeout=5) as resp:
                mcp_blocked = json.loads(resp.read().decode('utf-8'))
            self.assertEqual(mcp_blocked['error']['code'], -32003)

            # Slide switch RIGHT -> takeover allowed
            server.set_permission_mode(PERMISSION_TAKEOVER)
            with urllib.request.urlopen(req_act_blocked, timeout=5) as resp:
                act_ok = json.loads(resp.read().decode('utf-8'))
            self.assertTrue(act_ok['ok'])
            self.assertEqual(act_ok['message'], 'executed navigate_module')

            snippets = server.snippets('zh-CN')
            self.assertIn(base, snippets['universalPrompt'])
            self.assertIn('phonetictoolbox', snippets['mcpConfig'])

            server.stop()
            self.assertFalse(server.discovery_path.exists())

    def test_master_switch_defaults_off_auto_enables_on_config_and_health_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = AiConfigStore(root)
            initial = store.public_config()
            self.assertFalse(initial['isConfigured'])
            self.assertFalse(initial['aiEnabled'])
            self.assertFalse(initial['agentAutoStart'])

            # Cannot stay enabled while unconfigured
            forced = store.save({'aiEnabled': True})
            self.assertFalse(forced['aiEnabled'])

            # Configuring API auto-enables AI by default
            configured = store.save({
                'connectionMode': 'api',
                'protocol': 'openai_compatible',
                'baseUrl': 'http://127.0.0.1:9/v1',
                'model': 'mock-model',
                'apiKey': 'sk-1234567890',
            })
            self.assertTrue(configured['isConfigured'])
            self.assertTrue(configured['aiEnabled'])

            # Manual OFF stays OFF; manual ON restores ON
            disabled = store.save({'aiEnabled': False})
            self.assertTrue(disabled['isConfigured'])
            self.assertFalse(disabled['aiEnabled'])
            reenabled = store.save({'aiEnabled': True})
            self.assertTrue(reenabled['aiEnabled'])

            def health_handler(path: str, _body: dict):
                if path == '/v1/models':
                    return 200, {'data': [{'id': 'mock-model'}]}
                return 401, {'error': 'unauthorized'}

            client = AiApiClient(store)
            with _MockUpstreamServer(health_handler) as mock:
                store.save({'baseUrl': f'http://127.0.0.1:{mock.port}/v1'})
                ok_health = client.check_health()
                self.assertTrue(ok_health['connected'])
                self.assertEqual(ok_health['model'], 'mock-model')

                bad_health = client.check_health({'baseUrl': f'http://127.0.0.1:{mock.port}/bad'})
                self.assertFalse(bad_health['connected'])
                self.assertIn('401', bad_health['error'])

            # Agent connection tracking: internal probe does not mark external agent connected
            conn_events: list[dict] = []
            server = AiAgentServer(root, on_agent_connection_changed=conn_events.append)
            st = server.start(0)
            self.addCleanup(server.stop)
            probe1 = server.probe_health()
            self.assertTrue(probe1['bridgeHealthy'])
            self.assertFalse(probe1['agentConnected'])
            self.assertEqual(len(conn_events), 0)

            req = urllib.request.Request(
                f"{st['baseUrl']}/agent/v1/context",
                headers={'Authorization': f"Bearer {st['token']}"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)

            probe2 = server.probe_health()
            self.assertTrue(probe2['bridgeHealthy'])
            self.assertTrue(probe2['agentConnected'])
            self.assertGreaterEqual(len(conn_events), 1)

            server.stop()
            probe3 = server.probe_health()
            self.assertFalse(probe3['running'])
            self.assertFalse(probe3['agentConnected'])


if __name__ == '__main__':
    unittest.main()
