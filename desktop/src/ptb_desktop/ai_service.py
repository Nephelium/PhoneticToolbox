from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

PERMISSION_ANALYZE_ONLY = 'analyze_only'
PERMISSION_TAKEOVER = 'takeover'
SUPPORTED_PROTOCOLS = ('openai_compatible', 'anthropic', 'gemini')

DEFAULT_PROVIDER_PRESETS: list[dict[str, str]] = [
    {
        'id': 'openai',
        'protocol': 'openai_compatible',
        'baseUrl': 'https://api.openai.com/v1',
        'model': 'gpt-4o-mini',
    },
    {
        'id': 'deepseek',
        'protocol': 'openai_compatible',
        'baseUrl': 'https://api.deepseek.com/v1',
        'model': 'deepseek-chat',
    },
    {
        'id': 'qwen',
        'protocol': 'openai_compatible',
        'baseUrl': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        'model': 'qwen-plus',
    },
    {
        'id': 'moonshot',
        'protocol': 'openai_compatible',
        'baseUrl': 'https://api.moonshot.cn/v1',
        'model': 'moonshot-v1-8k',
    },
    {
        'id': 'openrouter',
        'protocol': 'openai_compatible',
        'baseUrl': 'https://openrouter.ai/api/v1',
        'model': 'openai/gpt-4o-mini',
    },
    {
        'id': 'anthropic',
        'protocol': 'anthropic',
        'baseUrl': 'https://api.anthropic.com',
        'model': 'claude-3-7-sonnet-latest',
    },
    {
        'id': 'gemini',
        'protocol': 'gemini',
        'baseUrl': 'https://generativelanguage.googleapis.com/v1beta',
        'model': 'gemini-2.5-flash',
    },
    {
        'id': 'ollama',
        'protocol': 'openai_compatible',
        'baseUrl': 'http://127.0.0.1:11434/v1',
        'model': 'qwen2.5:7b',
    },
]

AI_TAKEOVER_TOOLS: list[dict[str, Any]] = [
    {
        'type': 'function',
        'function': {
            'name': 'get_active_context',
            'description': 'Inspect the currently active PhoneticToolbox module, metrics, visible controls, and diagnostics.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'includeControls': {'type': 'boolean', 'description': 'Include visible UI control descriptors.'},
                },
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'list_controls',
            'description': 'List visible interactive controls inside the current PhoneticToolbox workspace (excluding protected AI controls).',
            'parameters': {
                'type': 'object',
                'properties': {
                    'filter': {'type': 'string', 'description': 'Optional substring filter matched against label, selector, or control_id.'},
                },
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'navigate_module',
            'description': 'Open or switch to a PhoneticToolbox view or module tab (M01-M19, home, settings, help).',
            'parameters': {
                'type': 'object',
                'properties': {
                    'target': {'type': 'string', 'description': 'Target module or view id such as M01, M02, ..., M19, home, settings, help.'},
                },
                'required': ['target'],
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'click_control',
            'description': 'Click a visible button, toggle, radio, checkbox, or tab inside PhoneticToolbox.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'controlId': {'type': 'string', 'description': 'Stable controlId from list_controls.'},
                    'label': {'type': 'string', 'description': 'Accessible text/aria-label fallback when controlId is not specified.'},
                },
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'set_input_value',
            'description': 'Set the value of an input, range slider, textarea, or select element in the active module.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'controlId': {'type': 'string', 'description': 'Stable controlId from list_controls.'},
                    'label': {'type': 'string', 'description': 'Label fallback when controlId is not provided.'},
                    'value': {'description': 'Value to assign (string, number, or boolean).'},
                },
                'required': ['value'],
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'set_app_setting',
            'description': 'Update a global PhoneticToolbox setting (theme: light|dark|system, palette, locale, settingsSection).',
            'parameters': {
                'type': 'object',
                'properties': {
                    'theme': {'type': 'string', 'enum': ['light', 'dark', 'system']},
                    'palette': {'type': 'string'},
                    'locale': {'type': 'string', 'description': 'Supported UI locale code (e.g. zh-CN, en, ja).'},
                    'settingsSection': {'type': 'string'},
                },
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'scroll_view',
            'description': 'Scroll the active PhoneticToolbox workspace container.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'direction': {'type': 'string', 'enum': ['top', 'up', 'down', 'bottom']},
                    'pixels': {'type': 'number'},
                },
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'vocal_tract_control',
            'description': 'Send an instruction or parameter adjustment to M10 Vocal Tract module.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'command': {'type': 'string', 'description': 'Preset or parameter action (e.g. preset, slider, toggle, play).'},
                    'target': {'type': 'string', 'description': 'Preset name or control label.'},
                    'value': {'description': 'Optional numeric or boolean value.'},
                },
                'required': ['command'],
                'additionalProperties': False,
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'get_diagnostics',
            'description': 'Retrieve recent runtime diagnostics and frontend error states.',
            'parameters': {
                'type': 'object',
                'properties': {},
                'additionalProperties': False,
            },
        },
    },
]


def normalize_permission_mode(value: Any) -> str:
    return PERMISSION_TAKEOVER if value == PERMISSION_TAKEOVER else PERMISSION_ANALYZE_ONLY


def mask_secret(secret: str) -> str:
    cleaned = (secret or '').strip()
    if not cleaned:
        return ''
    if len(cleaned) <= 8:
        return '*' * len(cleaned)
    return f'{cleaned[:3]}...{cleaned[-4:]}'


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ('cbData', ctypes.wintypes.DWORD),
        ('pbData', ctypes.POINTER(ctypes.c_ubyte)),
    ]


def _dpapi_protect(plaintext: str) -> str:
    if not plaintext:
        return ''
    raw = plaintext.encode('utf-8')
    if os.name == 'nt':
        try:
            in_buf = ctypes.create_string_buffer(raw)
            in_blob = _DataBlob(len(raw), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_ubyte)))
            out_blob = _DataBlob()
            ok = ctypes.windll.crypt32.CryptProtectData(
                ctypes.byref(in_blob),
                'PhoneticToolboxAiKey',
                None,
                None,
                None,
                0x01,
                ctypes.byref(out_blob),
            )
            if ok:
                try:
                    encrypted = ctypes.string_at(out_blob.pbData, out_blob.cbData)
                    return 'dpapi:' + base64.b64encode(encrypted).decode('ascii')
                finally:
                    ctypes.windll.kernel32.LocalFree(out_blob.pbData)
        except Exception:
            pass
    return 'plain:' + base64.b64encode(raw).decode('ascii')


def _dpapi_unprotect(stored: str) -> str:
    value = (stored or '').strip()
    if not value:
        return ''
    if value.startswith('dpapi:') and os.name == 'nt':
        try:
            payload = base64.b64decode(value[6:].encode('ascii'))
            in_buf = ctypes.create_string_buffer(payload)
            in_blob = _DataBlob(len(payload), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_ubyte)))
            out_blob = _DataBlob()
            ok = ctypes.windll.crypt32.CryptUnprotectData(
                ctypes.byref(in_blob),
                None,
                None,
                None,
                None,
                0x01,
                ctypes.byref(out_blob),
            )
            if ok:
                try:
                    decrypted = ctypes.string_at(out_blob.pbData, out_blob.cbData)
                    return decrypted.decode('utf-8')
                finally:
                    ctypes.windll.kernel32.LocalFree(out_blob.pbData)
        except Exception:
            return ''
    if value.startswith('plain:'):
        try:
            return base64.b64decode(value[6:].encode('ascii')).decode('utf-8')
        except Exception:
            return ''
    return value


class AiConfigStore:
    """Thread-safe configuration persistence for PhoneticToolbox AI connections."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = self.root / 'ai_config.json'
        self._lock = threading.RLock()

    def _defaults(self) -> dict[str, Any]:
        return {
            'connectionMode': 'api',
            'preset': 'deepseek',
            'protocol': 'openai_compatible',
            'baseUrl': 'https://api.deepseek.com/v1',
            'model': 'deepseek-chat',
            'apiKeyEncrypted': '',
            'apiConfigured': False,
            'agentConfigured': False,
            'aiEnabled': False,
            'temperature': 0.3,
            'maxTokens': 2048,
            'systemPrompt': '',
            'sendScreenshot': True,
            'timeoutSec': 60,
            'agentAutoStart': False,
            'agentPreferredPort': 0,
        }

    def _is_local_url(self, base_url: str) -> bool:
        clean = (base_url or '').strip().lower()
        return '127.0.0.1' in clean or 'localhost' in clean

    def _is_configured(self, raw: dict[str, Any], api_key: str) -> bool:
        mode = 'agent' if raw.get('connectionMode') == 'agent' else 'api'
        if mode == 'agent':
            return bool(raw.get('agentConfigured', False))
        base_url = str(raw.get('baseUrl') or '').strip()
        model = str(raw.get('model') or '').strip()
        if not base_url or not model:
            return False
        if api_key:
            return True
        return bool(raw.get('apiConfigured', False) and self._is_local_url(base_url))

    def load_raw(self) -> dict[str, Any]:
        with self._lock:
            data = self._defaults()
            if self.path.exists():
                try:
                    loaded = json.loads(self.path.read_text(encoding='utf-8'))
                    if isinstance(loaded, dict):
                        data.update(loaded)
                except Exception:
                    pass
            return data

    def get_api_key(self) -> str:
        raw = self.load_raw()
        return _dpapi_unprotect(str(raw.get('apiKeyEncrypted') or ''))

    def public_config(self) -> dict[str, Any]:
        raw = self.load_raw()
        api_key = _dpapi_unprotect(str(raw.get('apiKeyEncrypted') or ''))
        is_configured = self._is_configured(raw, api_key)
        ai_enabled = bool(raw.get('aiEnabled', False)) and is_configured
        return {
            'connectionMode': 'agent' if raw.get('connectionMode') == 'agent' else 'api',
            'preset': str(raw.get('preset') or 'deepseek'),
            'protocol': raw.get('protocol') if raw.get('protocol') in SUPPORTED_PROTOCOLS else 'openai_compatible',
            'baseUrl': str(raw.get('baseUrl') or 'https://api.deepseek.com/v1').strip(),
            'model': str(raw.get('model') or 'deepseek-chat').strip(),
            'hasApiKey': bool(api_key),
            'apiKeyMask': mask_secret(api_key),
            'apiConfigured': bool(raw.get('apiConfigured', False) or bool(api_key)),
            'agentConfigured': bool(raw.get('agentConfigured', False)),
            'isConfigured': is_configured,
            'aiEnabled': ai_enabled,
            'temperature': float(raw.get('temperature', 0.3)),
            'maxTokens': int(raw.get('maxTokens', 2048)),
            'systemPrompt': str(raw.get('systemPrompt') or ''),
            'sendScreenshot': bool(raw.get('sendScreenshot', True)),
            'timeoutSec': max(10, min(180, int(raw.get('timeoutSec', 60)))),
            'agentAutoStart': bool(raw.get('agentAutoStart', False)),
            'agentPreferredPort': max(0, int(raw.get('agentPreferredPort', 0))),
            'presets': DEFAULT_PROVIDER_PRESETS,
        }

    def save(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self.load_raw()
            prev_key = _dpapi_unprotect(str(current.get('apiKeyEncrypted') or ''))
            was_configured = self._is_configured(current, prev_key)

            if 'connectionMode' in patch:
                current['connectionMode'] = 'agent' if patch['connectionMode'] == 'agent' else 'api'
            for key in ('preset', 'baseUrl', 'model', 'systemPrompt'):
                if key in patch and patch[key] is not None:
                    current[key] = str(patch[key]).strip()
            if 'protocol' in patch and patch['protocol'] in SUPPORTED_PROTOCOLS:
                current['protocol'] = patch['protocol']
            if 'temperature' in patch and patch['temperature'] is not None:
                current['temperature'] = max(0.0, min(2.0, float(patch['temperature'])))
            if 'maxTokens' in patch and patch['maxTokens'] is not None:
                current['maxTokens'] = max(128, min(32768, int(patch['maxTokens'])))
            if 'timeoutSec' in patch and patch['timeoutSec'] is not None:
                current['timeoutSec'] = max(10, min(180, int(patch['timeoutSec'])))
            if 'sendScreenshot' in patch:
                current['sendScreenshot'] = bool(patch['sendScreenshot'])
            if 'agentAutoStart' in patch:
                current['agentAutoStart'] = bool(patch['agentAutoStart'])
            if 'agentPreferredPort' in patch and patch['agentPreferredPort'] is not None:
                current['agentPreferredPort'] = max(0, min(65535, int(patch['agentPreferredPort'])))
            if 'agentConfigured' in patch:
                current['agentConfigured'] = bool(patch['agentConfigured'])
            elif patch.get('configureAgent'):
                current['agentConfigured'] = True

            if patch.get('clearApiKey'):
                current['apiKeyEncrypted'] = ''
                current['apiConfigured'] = bool(patch.get('apiConfigured', False)) and self._is_local_url(str(current.get('baseUrl') or ''))
            elif isinstance(patch.get('apiKey'), str) and patch['apiKey'].strip():
                current['apiKeyEncrypted'] = _dpapi_protect(patch['apiKey'].strip())
                current['apiConfigured'] = True
            elif (
                current.get('connectionMode') == 'api'
                and ('baseUrl' in patch or 'model' in patch or 'preset' in patch)
                and self._is_local_url(str(current.get('baseUrl') or ''))
                and str(current.get('model') or '').strip()
            ):
                current['apiConfigured'] = True

            new_key = _dpapi_unprotect(str(current.get('apiKeyEncrypted') or ''))
            now_configured = self._is_configured(current, new_key)
            if 'aiEnabled' in patch:
                current['aiEnabled'] = bool(patch['aiEnabled']) and now_configured
            elif now_configured and not was_configured:
                current['aiEnabled'] = True
            elif not now_configured:
                current['aiEnabled'] = False
            else:
                current['aiEnabled'] = bool(current.get('aiEnabled', False)) and now_configured

            self.root.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding='utf-8')
            return self.public_config()


def _system_instruction(permission_mode: str, custom_prompt: str, context: dict[str, Any] | None) -> str:
    mode = normalize_permission_mode(permission_mode)
    base_rules = [
        'You are the integrated AI Phonetic Assistant inside PhoneticToolbox.',
        'Provide accurate, practical acoustic and phonetic analysis tailored to the active PhoneticToolbox module and user language.',
    ]
    if mode == PERMISSION_ANALYZE_ONLY:
        base_rules.append(
            'CURRENT PERMISSION MODE: ANALYZE_ONLY (switch is on the LEFT). '
            'You have ZERO permission to modify any software state, settings, inputs, modules, or files. '
            'Do NOT attempt tool calls or software mutations. If the user asks you to operate or adjust the software, '
            'explain clearly that the permission switch must first be slid to the RIGHT (Takeover mode).'
        )
    else:
        base_rules.append(
            'CURRENT PERMISSION MODE: TAKEOVER (switch is on the RIGHT). '
            'Under user guidance, you may use the provided tools to inspect controls, navigate modules, adjust parameters, '
            'toggle themes/languages, scroll views, control M10 vocal tract, and inspect diagnostics. '
            'Do not modify anything related to the AI bubble/controls themselves, and summarize every concrete adjustment you made.'
        )
    if custom_prompt.strip():
        base_rules.append(f'User custom instructions:\n{custom_prompt.strip()}')
    if context:
        compact_ctx = json.dumps(context, ensure_ascii=False)
        base_rules.append(f'Active PhoneticToolbox context snapshot (JSON):\n{compact_ctx}')
    return '\n\n'.join(base_rules)


def _strip_data_url(image_data: str) -> tuple[str, str]:
    text = (image_data or '').strip()
    if text.startswith('data:') and ';base64,' in text:
        header, b64 = text.split(';base64,', 1)
        mime = header[5:] or 'image/png'
        return mime, b64
    return 'image/png', text


def _anthropic_tools() -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for item in AI_TAKEOVER_TOOLS:
        fn = item['function']
        tools.append({
            'name': fn['name'],
            'description': fn['description'],
            'input_schema': fn['parameters'],
        })
    return tools


def _gemini_tools() -> list[dict[str, Any]]:
    decls: list[dict[str, Any]] = []
    for item in AI_TAKEOVER_TOOLS:
        fn = item['function']
        decls.append({
            'name': fn['name'],
            'description': fn['description'],
            'parameters': fn['parameters'],
        })
    return [{'functionDeclarations': decls}]


def _join_url(base_url: str, suffix: str) -> str:
    clean = (base_url or '').strip().rstrip('/')
    if not clean:
        raise ValueError('API Base URL is required')
    if clean.endswith(suffix):
        return clean
    return clean + suffix


class AiApiClient:
    """Protocol-agnostic desktop proxy client for custom AI API providers."""

    def __init__(self, store: AiConfigStore):
        self.store = store

    def _effective_config(self, override: dict[str, Any] | None = None) -> tuple[dict[str, Any], str]:
        cfg = self.store.public_config()
        api_key = self.store.get_api_key()
        if override:
            for k in ('protocol', 'baseUrl', 'model', 'systemPrompt'):
                if isinstance(override.get(k), str) and override[k].strip():
                    cfg[k] = override[k].strip()
            if override.get('protocol') in SUPPORTED_PROTOCOLS:
                cfg['protocol'] = override['protocol']
            if 'temperature' in override and override['temperature'] is not None:
                cfg['temperature'] = float(override['temperature'])
            if 'maxTokens' in override and override['maxTokens'] is not None:
                cfg['maxTokens'] = int(override['maxTokens'])
            if 'timeoutSec' in override and override['timeoutSec'] is not None:
                cfg['timeoutSec'] = int(override['timeoutSec'])
            if isinstance(override.get('apiKey'), str) and override['apiKey'].strip():
                api_key = override['apiKey'].strip()
        return cfg, api_key

    def _http_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_sec: int,
    ) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(
            url,
            data=body,
            headers={'Content-Type': 'application/json', 'Accept': 'application/json', **headers},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode('utf-8', errors='replace')
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')
            raise RuntimeError(f'HTTP {exc.code}: {detail[:500]}') from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f'Network error: {exc.reason}') from exc

    def test_connection(self, override: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg, api_key = self._effective_config(override)
        result = self.chat_turn(
            messages=[{'role': 'user', 'content': 'Reply with OK.'}],
            context={'moduleId': 'settings', 'moduleTitle': 'Connection Test'},
            permission_mode=PERMISSION_ANALYZE_ONLY,
            screenshot_data_url='',
            config_override={
                **(override or {}),
                'maxTokens': 32,
                'temperature': 0.0,
            },
        )
        return {
            'ok': True,
            'protocol': cfg['protocol'],
            'model': result.get('model') or cfg['model'],
            'replyPreview': (result.get('text') or '')[:160],
            'hasApiKey': bool(api_key),
        }

    def check_health(self, override: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg, api_key = self._effective_config(override)
        protocol = cfg['protocol']
        base_url = cfg['baseUrl']
        model = cfg['model']
        timeout_sec = min(10, int(cfg.get('timeoutSec', 60)))
        is_local_ollama = '127.0.0.1' in base_url or 'localhost' in base_url
        if protocol in ('openai_compatible', 'anthropic', 'gemini') and not api_key and not is_local_ollama:
            return {
                'connected': False,
                'protocol': protocol,
                'model': model,
                'latencyMs': 0,
                'error': 'API Key is missing',
            }

        started = time.perf_counter()
        try:
            if protocol == 'anthropic':
                headers = {'x-api-key': api_key, 'anthropic-version': '2023-06-01', 'Accept': 'application/json'}
                try:
                    req = urllib.request.Request(_join_url(base_url, '/v1/models'), headers=headers, method='GET')
                    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                        resp.read(256)
                except urllib.error.HTTPError as exc:
                    if exc.code in (404, 405):
                        self._http_json(
                            _join_url(base_url, '/v1/messages'),
                            {'model': model, 'max_tokens': 1, 'messages': [{'role': 'user', 'content': 'ping'}]},
                            {'x-api-key': api_key, 'anthropic-version': '2023-06-01'},
                            timeout_sec,
                        )
                    else:
                        detail = exc.read().decode('utf-8', errors='replace')
                        raise RuntimeError(f'HTTP {exc.code}: {detail[:200]}') from exc
            elif protocol == 'gemini':
                clean_base = (base_url or '').strip().rstrip('/')
                model_path = model if model.startswith('models/') else f'models/{model}'
                url = f'{clean_base}/{model_path}?key={urllib.parse.quote(api_key)}'
                req = urllib.request.Request(url, headers={'Accept': 'application/json'}, method='GET')
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    resp.read(256)
            else:
                headers = {'Accept': 'application/json'}
                if api_key:
                    headers['Authorization'] = f'Bearer {api_key}'
                try:
                    req = urllib.request.Request(_join_url(base_url, '/models'), headers=headers, method='GET')
                    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                        resp.read(256)
                except urllib.error.HTTPError as exc:
                    if exc.code in (404, 405):
                        self._http_json(
                            _join_url(base_url, '/chat/completions'),
                            {'model': model, 'max_tokens': 1, 'messages': [{'role': 'user', 'content': 'ping'}]},
                            {'Authorization': f'Bearer {api_key}'} if api_key else {},
                            timeout_sec,
                        )
                    else:
                        detail = exc.read().decode('utf-8', errors='replace')
                        raise RuntimeError(f'HTTP {exc.code}: {detail[:200]}') from exc
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return {
                'connected': True,
                'protocol': protocol,
                'model': model,
                'latencyMs': elapsed_ms,
                'error': '',
            }
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')
            return {
                'connected': False,
                'protocol': protocol,
                'model': model,
                'latencyMs': int((time.perf_counter() - started) * 1000),
                'error': f'HTTP {exc.code}: {detail[:200]}',
            }
        except Exception as exc:
            return {
                'connected': False,
                'protocol': protocol,
                'model': model,
                'latencyMs': int((time.perf_counter() - started) * 1000),
                'error': str(exc),
            }

    def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
        permission_mode: str = PERMISSION_ANALYZE_ONLY,
        screenshot_data_url: str = '',
        config_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg, api_key = self._effective_config(config_override)
        mode = normalize_permission_mode(permission_mode)
        allow_tools = mode == PERMISSION_TAKEOVER
        protocol = cfg['protocol']
        base_url = cfg['baseUrl']
        model = cfg['model']
        timeout_sec = int(cfg.get('timeoutSec', 60))
        system_prompt = _system_instruction(mode, cfg.get('systemPrompt', ''), context)

        is_local_ollama = '127.0.0.1' in base_url or 'localhost' in base_url
        if protocol in ('openai_compatible', 'anthropic', 'gemini') and not api_key and not is_local_ollama:
            raise ValueError('API Key is missing')

        if protocol == 'anthropic':
            result = self._call_anthropic(
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                messages=messages,
                screenshot_data_url=screenshot_data_url,
                allow_tools=allow_tools,
                temperature=float(cfg.get('temperature', 0.3)),
                max_tokens=int(cfg.get('maxTokens', 2048)),
                timeout_sec=timeout_sec,
            )
        elif protocol == 'gemini':
            result = self._call_gemini(
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                messages=messages,
                screenshot_data_url=screenshot_data_url,
                allow_tools=allow_tools,
                temperature=float(cfg.get('temperature', 0.3)),
                max_tokens=int(cfg.get('maxTokens', 2048)),
                timeout_sec=timeout_sec,
            )
        else:
            result = self._call_openai(
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                messages=messages,
                screenshot_data_url=screenshot_data_url,
                allow_tools=allow_tools,
                temperature=float(cfg.get('temperature', 0.3)),
                max_tokens=int(cfg.get('maxTokens', 2048)),
                timeout_sec=timeout_sec,
            )

        if not allow_tools:
            result['toolCalls'] = []
        result['permissionMode'] = mode
        return result

    def _call_openai(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        screenshot_data_url: str,
        allow_tools: bool,
        temperature: float,
        max_tokens: int,
        timeout_sec: int,
    ) -> dict[str, Any]:
        url = _join_url(base_url, '/chat/completions')
        api_messages: list[dict[str, Any]] = [{'role': 'system', 'content': system_prompt}]
        last_user_idx = max((i for i, m in enumerate(messages) if m.get('role') == 'user'), default=-1)
        for idx, msg in enumerate(messages):
            role = msg.get('role')
            if role == 'tool':
                api_messages.append({
                    'role': 'tool',
                    'tool_call_id': str(msg.get('toolCallId') or ''),
                    'content': str(msg.get('content') or ''),
                })
            elif role == 'assistant':
                entry: dict[str, Any] = {'role': 'assistant', 'content': msg.get('content') or ''}
                if allow_tools and isinstance(msg.get('toolCalls'), list) and msg['toolCalls']:
                    entry['tool_calls'] = [
                        {
                            'id': str(tc.get('id') or f'call_{idx}_{i}'),
                            'type': 'function',
                            'function': {
                                'name': str(tc.get('name') or ''),
                                'arguments': json.dumps(tc.get('arguments') or {}, ensure_ascii=False),
                            },
                        }
                        for i, tc in enumerate(msg['toolCalls'])
                    ]
                api_messages.append(entry)
            else:
                text = str(msg.get('content') or '')
                if idx == last_user_idx and screenshot_data_url:
                    mime, b64 = _strip_data_url(screenshot_data_url)
                    if b64:
                        api_messages.append({
                            'role': 'user',
                            'content': [
                                {'type': 'text', 'text': text},
                                {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{b64}'}},
                            ],
                        })
                        continue
                api_messages.append({'role': 'user', 'content': text})

        payload: dict[str, Any] = {
            'model': model,
            'messages': api_messages,
            'temperature': temperature,
            'max_tokens': max_tokens,
        }
        if allow_tools:
            payload['tools'] = AI_TAKEOVER_TOOLS
            payload['tool_choice'] = 'auto'

        headers: dict[str, str] = {}
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'

        started = time.perf_counter()
        raw = self._http_json(url, payload, headers, timeout_sec)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        choice = ((raw.get('choices') or [{}])[0]) if isinstance(raw.get('choices'), list) else {}
        message = choice.get('message') or {}
        content = message.get('content')
        if isinstance(content, list):
            text = '\n'.join(str(p.get('text') or '') for p in content if isinstance(p, dict)).strip()
        else:
            text = str(content or '').strip()

        parsed_calls: list[dict[str, Any]] = []
        if allow_tools and isinstance(message.get('tool_calls'), list):
            for idx, tc in enumerate(message['tool_calls']):
                fn = tc.get('function') or {}
                raw_args = fn.get('arguments')
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args or {})
                except Exception:
                    args = {}
                parsed_calls.append({
                    'id': str(tc.get('id') or f'call_{idx}'),
                    'name': str(fn.get('name') or ''),
                    'arguments': args if isinstance(args, dict) else {},
                })

        return {
            'protocol': 'openai_compatible',
            'model': str(raw.get('model') or model),
            'text': text,
            'toolCalls': parsed_calls,
            'usage': raw.get('usage') or {},
            'elapsedMs': elapsed_ms,
        }

    def _call_anthropic(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        screenshot_data_url: str,
        allow_tools: bool,
        temperature: float,
        max_tokens: int,
        timeout_sec: int,
    ) -> dict[str, Any]:
        url = _join_url(base_url, '/v1/messages')
        api_messages: list[dict[str, Any]] = []
        last_user_idx = max((i for i, m in enumerate(messages) if m.get('role') == 'user'), default=-1)
        for idx, msg in enumerate(messages):
            role = msg.get('role')
            if role == 'tool':
                api_messages.append({
                    'role': 'user',
                    'content': [{
                        'type': 'tool_result',
                        'tool_use_id': str(msg.get('toolCallId') or ''),
                        'content': str(msg.get('content') or ''),
                    }],
                })
            elif role == 'assistant':
                blocks: list[dict[str, Any]] = []
                if msg.get('content'):
                    blocks.append({'type': 'text', 'text': str(msg['content'])})
                if allow_tools and isinstance(msg.get('toolCalls'), list):
                    for tc in msg['toolCalls']:
                        blocks.append({
                            'type': 'tool_use',
                            'id': str(tc.get('id') or 'tool_1'),
                            'name': str(tc.get('name') or ''),
                            'input': tc.get('arguments') or {},
                        })
                api_messages.append({'role': 'assistant', 'content': blocks or [{'type': 'text', 'text': ''}]})
            else:
                text = str(msg.get('content') or '')
                if idx == last_user_idx and screenshot_data_url:
                    mime, b64 = _strip_data_url(screenshot_data_url)
                    if b64:
                        api_messages.append({
                            'role': 'user',
                            'content': [
                                {'type': 'image', 'source': {'type': 'base64', 'media_type': mime, 'data': b64}},
                                {'type': 'text', 'text': text},
                            ],
                        })
                        continue
                api_messages.append({'role': 'user', 'content': text})

        payload: dict[str, Any] = {
            'model': model,
            'system': system_prompt,
            'messages': api_messages,
            'temperature': temperature,
            'max_tokens': max_tokens,
        }
        if allow_tools:
            payload['tools'] = _anthropic_tools()

        headers = {
            'x-api-key': api_key,
            'anthropic-version': '2023-06-01',
        }
        started = time.perf_counter()
        raw = self._http_json(url, payload, headers, timeout_sec)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        text_parts: list[str] = []
        parsed_calls: list[dict[str, Any]] = []
        for block in raw.get('content') or []:
            if not isinstance(block, dict):
                continue
            if block.get('type') == 'text':
                text_parts.append(str(block.get('text') or ''))
            elif allow_tools and block.get('type') == 'tool_use':
                parsed_calls.append({
                    'id': str(block.get('id') or f'tool_{len(parsed_calls)}'),
                    'name': str(block.get('name') or ''),
                    'arguments': block.get('input') if isinstance(block.get('input'), dict) else {},
                })

        return {
            'protocol': 'anthropic',
            'model': str(raw.get('model') or model),
            'text': '\n'.join(text_parts).strip(),
            'toolCalls': parsed_calls,
            'usage': raw.get('usage') or {},
            'elapsedMs': elapsed_ms,
        }

    def _call_gemini(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        screenshot_data_url: str,
        allow_tools: bool,
        temperature: float,
        max_tokens: int,
        timeout_sec: int,
    ) -> dict[str, Any]:
        clean_base = (base_url or '').strip().rstrip('/')
        model_path = model if model.startswith('models/') else f'models/{model}'
        url = f'{clean_base}/{model_path}:generateContent?key={urllib.parse.quote(api_key)}'
        contents: list[dict[str, Any]] = []
        last_user_idx = max((i for i, m in enumerate(messages) if m.get('role') == 'user'), default=-1)
        for idx, msg in enumerate(messages):
            role = msg.get('role')
            if role == 'tool':
                try:
                    response_obj = json.loads(str(msg.get('content') or '{}'))
                except Exception:
                    response_obj = {'result': str(msg.get('content') or '')}
                contents.append({
                    'role': 'user',
                    'parts': [{
                        'functionResponse': {
                            'name': str(msg.get('name') or 'action'),
                            'response': response_obj if isinstance(response_obj, dict) else {'result': response_obj},
                        },
                    }],
                })
            elif role == 'assistant':
                parts: list[dict[str, Any]] = []
                if msg.get('content'):
                    parts.append({'text': str(msg['content'])})
                if allow_tools and isinstance(msg.get('toolCalls'), list):
                    for tc in msg['toolCalls']:
                        parts.append({
                            'functionCall': {
                                'name': str(tc.get('name') or ''),
                                'args': tc.get('arguments') or {},
                            },
                        })
                contents.append({'role': 'model', 'parts': parts or [{'text': ''}]})
            else:
                parts = [{'text': str(msg.get('content') or '')}]
                if idx == last_user_idx and screenshot_data_url:
                    mime, b64 = _strip_data_url(screenshot_data_url)
                    if b64:
                        parts.append({'inlineData': {'mimeType': mime, 'data': b64}})
                contents.append({'role': 'user', 'parts': parts})

        payload: dict[str, Any] = {
            'systemInstruction': {'parts': [{'text': system_prompt}]},
            'contents': contents,
            'generationConfig': {
                'temperature': temperature,
                'maxOutputTokens': max_tokens,
            },
        }
        if allow_tools:
            payload['tools'] = _gemini_tools()

        started = time.perf_counter()
        raw = self._http_json(url, payload, {}, timeout_sec)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        candidate = ((raw.get('candidates') or [{}])[0]) if isinstance(raw.get('candidates'), list) else {}
        parts = ((candidate.get('content') or {}).get('parts') or [])
        text_parts: list[str] = []
        parsed_calls: list[dict[str, Any]] = []
        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            if 'text' in part:
                text_parts.append(str(part.get('text') or ''))
            elif allow_tools and isinstance(part.get('functionCall'), dict):
                fc = part['functionCall']
                parsed_calls.append({
                    'id': f'gemini_call_{idx}',
                    'name': str(fc.get('name') or ''),
                    'arguments': fc.get('args') if isinstance(fc.get('args'), dict) else {},
                })

        return {
            'protocol': 'gemini',
            'model': model,
            'text': '\n'.join(text_parts).strip(),
            'toolCalls': parsed_calls,
            'usage': raw.get('usageMetadata') or {},
            'elapsedMs': elapsed_ms,
        }
