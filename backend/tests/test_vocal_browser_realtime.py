"""Browser (Wasm) host policy: continuous live synthesis is allowed locally.

``BrowserVocalRuntime`` is the exact Python state machine the Worker runs in
Pyodide; here it drives the native desktop library. The server fallback
(``vocal_child``) keeps the bounded 0.5 s preview policy, see test_vocal_web.
"""
import base64
from pathlib import Path
import numpy as np
from ptb_worker.browser_vocal import BrowserVocalRuntime

ROOT = Path(__file__).resolve().parents[2]
RESOURCES = ROOT / 'resources/vocal_tract/native'


def pull_seconds(host, generation, seconds, position):
    """Pull like the page does: acknowledge played position, never exceed 1 s lead."""
    chunks, pulled = [], 0.
    while pulled < seconds:
        packet = host.invoke('audio/pull', {'playback_generation': generation, 'position': position})
        assert packet['eof'] is False and packet['samples'] > 0
        pcm = np.frombuffer(base64.b64decode(packet['base64']), dtype=np.float32)
        chunks.append(pcm)
        pulled += len(pcm) / packet['sample_rate']
        position += len(pcm) / packet['sample_rate']
    return np.concatenate(chunks), position


def test_browser_host_runs_continuous_live_synthesis_with_pose_edits():
    host = BrowserVocalRuntime(str(RESOURCES))
    try:
        meta = host.invoke('meta', {})
        assert meta['execution'] == 'browser-wasm' and meta['continuous_audio'] is True
        state = host.invoke('live', {'active': True})
        assert state['active'] and state['mode'] == 'live' and state['audio_error'] is None
        generation = state['playback_generation']
        first, position = pull_seconds(host, generation, .4, 0.)
        # Edit the posture while sounding: accepted without stopping playback.
        params = host.runtime.live.params.tolist()
        edited = host.invoke('pose', {'params': params, 'revision': 1, 'f0': 180.})
        assert edited['revision'] == 1 and host.runtime.live.active and host.runtime.live.f0 == 180.
        second, position = pull_seconds(host, generation, .4, position)
        for audio in (first, second):
            assert np.isfinite(audio).all() and np.sqrt(np.mean(audio ** 2)) > 1e-4
        stopped = host.invoke('live', {'active': False, 'position': position})
        assert stopped['active'] is False and stopped['mode'] == 'idle'
        tail = host.invoke('audio/pull', {'playback_generation': generation, 'position': position})
        assert tail['eof'] is True and tail['samples'] == 0
    finally:
        host.invoke('shutdown', {})
