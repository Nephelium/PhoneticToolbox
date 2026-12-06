"""Real ``ptb_worker.vocal_child`` subprocess: startup, meta and a preview pull.

Runtime is built with ``live=None`` and BrowserAudio is attached afterwards, so
Runtime construction must not touch ``live``; a missing source means the
speaker's modal shape (see ``Engine.glottis``).
"""
import base64
import json
import subprocess
from pathlib import Path
import numpy as np
from ptb_worker import process_entry

ROOT = Path(__file__).resolve().parents[2]
RESOURCES = ROOT / 'resources/vocal_tract/native'


def test_vocal_child_starts_and_previews_default_source():
    child = subprocess.Popen(process_entry.command('ptb_worker.vocal_child', '--resources', str(RESOURCES)),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8',
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def ask(op, body):
        child.stdin.write(json.dumps({'request_id': op, 'op': op, 'body': body}) + '\n'); child.stdin.flush()
        line = child.stdout.readline()
        assert line, child.stderr.read()[-2000:]
        reply = json.loads(line)
        assert reply['ok'], reply
        return reply['value']

    try:
        meta = ask('meta', {})
        assert meta['section_count'] > 0 and meta['default_flutter'] >= 0
        state = ask('preview', {'duration': .5})
        assert state['active'] and state['mode'] == 'preview' and state['audio_error'] is None
        samples = []
        for _ in range(200):
            packet = ask('audio/pull', {'playback_generation': state['playback_generation']})
            samples.append(np.frombuffer(base64.b64decode(packet['base64']), dtype=np.float32))
            if packet['eof']:
                break
        audio = np.concatenate(samples)
        assert packet['eof'] and audio.size > 0 and np.isfinite(audio).all() and np.abs(audio).max() > 0
    finally:
        child.stdin.close()
        try:
            child.wait(timeout=30)
        finally:
            if child.poll() is None:
                child.terminate(); child.wait(timeout=5)
            child.stdout.close(); child.stderr.close()
    assert child.returncode == 0
