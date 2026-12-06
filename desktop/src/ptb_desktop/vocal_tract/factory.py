"""Fetch a selected public factory pack from the official static catalogue."""
import json
import socket
import time
import urllib.error
import urllib.request

ROOT_URL = 'https://www.phonetictoolbox.com/app/vocal-tract/factory/'
MAX_BYTES = 8_000_000
TOTAL_TIMEOUT_SECONDS = 30.0
CHUNK_BYTES = 65536


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def download_factory_pack(body, *, timeout=TOTAL_TIMEOUT_SECONDS):
    if not isinstance(body, dict):
        raise ValueError('无效的默认构型包')
    speaker, kind = body.get('speaker'), body.get('kind')
    if speaker not in ('JD2', 'JD2-2D', 'W02', 'W02-2D') or kind not in ('ipa', 'pinyin'):
        raise ValueError('无效的默认构型包')
    url = f'{ROOT_URL}{speaker}/{kind}.json'
    opener = urllib.request.build_opener(_NoRedirect)
    deadline = time.monotonic() + float(timeout)
    chunks = bytearray()
    try:
        with opener.open(url, timeout=min(20.0, max(0.1, float(timeout)))) as response:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('下载默认构型包超时，请稍后重试')
                # HTTPResponse releases fp as soon as Content-Length is read.
                # The final EOF read must not reuse the socket from the preceding chunk.
                raw_socket = getattr(getattr(response, 'fp', None), 'raw', None)
                sock = getattr(raw_socket, '_sock', None)
                if sock is not None and hasattr(sock, 'settimeout'):
                    sock.settimeout(min(20.0, remaining))
                chunk = response.read(min(CHUNK_BYTES, MAX_BYTES + 1 - len(chunks)))
                if not chunk:
                    break
                chunks.extend(chunk)
                if len(chunks) > MAX_BYTES:
                    raise ValueError('默认构型包超过 8 MB')
    except (TimeoutError, socket.timeout) as exc:
        raise ValueError('下载默认构型包超时，请稍后重试') from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise ValueError('下载默认构型包超时，请稍后重试') from exc
        raise
    try:
        pack = json.loads(bytes(chunks))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError('下载的构型包格式无效') from exc
    if not isinstance(pack, dict) or pack.get('format') != 'phonetic-toolbox-vocal-presets' or pack.get('speaker') != speaker:
        raise ValueError('下载的构型包与所选模型不匹配')
    return pack
