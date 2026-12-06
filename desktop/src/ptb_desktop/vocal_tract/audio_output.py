"""One explicit output device for live phonation, previews, and test tones."""
import json
import threading
import time
import numpy as np
import sounddevice as sd
from pathlib import Path
from phonetic_core.vocal_tract.monitor import OutputHistory
from phonetic_core.vocal_tract.envelope import attack_envelope, audition_samples
from phonetic_core.vocal_tract.trills import live_tube_block
from phonetic_core.playback_gain import peak_gain,sample_peak


def output_devices():
    hosts=sd.query_hostapis(); devices=sd.query_devices()
    preferred=[i for i,d in enumerate(devices) if d['max_output_channels']>0 and hosts[d['hostapi']]['name']=='Windows WASAPI']
    if not preferred:preferred=[i for i,d in enumerate(devices) if d['max_output_channels']>0 and d['hostapi']==sd.default.hostapi]
    return [{'id':hosts[devices[i]['hostapi']]['name']+'|'+devices[i]['name'],'index':i,'name':devices[i]['name'],'channels':min(2,devices[i]['max_output_channels'])} for i in preferred]

class LiveAudio:
    def __init__(self,engine,*,playback_allowed=False,config_path=None):
        self.trill_cycle=None
        # Tests can explicitly prohibit all physical-device access.
        self.playback_allowed=playback_allowed
        self.engine=engine;self.params=engine.params.copy();self.f0=engine.default_f0;self.volume=.8;self.lip_width=1.;self.larynx_height=0.;self.tongue_shape=[0.]*4;self.lip_shape=[0.]*4;self.tube=None
        self.source=None;self.gain_db=0.;self.pitch_gain=1.;self.auto_gain=True
        self.output_history=OutputHistory(engine.sr)
        devices=output_devices() if playback_allowed else []
        # User explicitly chose the built-in speakers on 2026-09-08.
        selected=next((d for d in devices if 'Realtek' in d['name']),devices[0] if devices else None)
        self.device_key=selected['id'] if selected else ''
        self.config=Path(config_path) if config_path else None
        if self.config and self.config.exists():
            saved=json.loads(self.config.read_text(encoding='utf-8'))
            self.device_key=saved.get('device',self.device_key);self.volume=float(np.clip(saved.get('volume',.8),0,1))
            self.gain_db=float(np.clip(saved.get('gain_db',0),0,24))
        self.device_fallback=False
        if playback_allowed and devices and self.device_key not in [d['id'] for d in devices]:
            self._resolve_device(devices)
        self.active=False;self.thread=None;self.error=None;self.heartbeat=time.monotonic();self.mode='idle';self.buffer=None;self.envelope=None
        self.stats={};self.guard=threading.Lock();self.clock_start=None;self.completed=False;self.last_position=0.;self._reset_stats()

    def position(self):
        if self.completed and self.buffer is not None:return len(self.buffer)/self.engine.sr
        if not self.active:return self.last_position
        if self.clock_start is None:return 0.
        latency=(self.stats.get('device_latency_ms') or 0)/1000
        return max(0.,min(self.stats['generated_samples']/self.engine.sr,time.monotonic()-self.clock_start-latency))

    def _reset_stats(self):
        self.stats={'blocks':0,'underflows':0,'generated_samples':0,'compute_ms':0.,'device_latency_ms':None,'rms':0.,'peak':0.,'device':self.device_key.split('|')[-1]}

    def _resolve_device(self,devices):
        if self.device_key in [d['id'] for d in devices]:return
        if not devices:
            self.error='没有可用的音频输出设备，请连接设备后重试'
            raise ValueError(self.error)
        default_index=sd.default.device[1]
        selected=next((d for d in devices if d['index']==default_index),devices[0])
        self.device_key=selected['id'];self.device_fallback=True

    def configure(self,device=None,volume=None,gain_db=None):
        if not self.playback_allowed:raise PermissionError('静音建模已锁定，禁止音频输出')
        # Validate the entire request before changing or stopping playback.
        if volume is not None and (not np.isfinite(volume) or not 0<=volume<=1):raise ValueError('Invalid volume')
        if gain_db is not None and (not np.isfinite(gain_db) or not 0<=gain_db<=24):raise ValueError('Invalid audition gain')
        if device is not None:
            if device not in [d['id'] for d in output_devices()]:raise ValueError('所选输出设备不可用，请重新选择')
            self.stop();self.device_key=device;self.device_fallback=False
        if volume is not None:
            self.volume=float(volume)
        if gain_db is not None:self.gain_db=float(gain_db)
        if self.config is None:return
        self.config.parent.mkdir(parents=True,exist_ok=True)
        self.config.write_text(json.dumps({'device':self.device_key,'volume':self.volume,'gain_db':self.gain_db},ensure_ascii=False,indent=2),encoding='utf-8')

    def start(self,buffer=None,mode='live',envelope=None):
        if not self.playback_allowed:raise PermissionError('静音建模已锁定，禁止音频输出')
        self.stop()
        with self.guard:
            self._resolve_device(output_devices())
            self.buffer=buffer;self.envelope=envelope;self.mode=mode;self.active=True;self.error=None;self.heartbeat=time.monotonic();self._reset_stats();self.clock_start=None;self.completed=False;self.last_position=0.
            self.output_history.reset()
            if buffer is None:
                self.tube=self.engine.prepare_tube(self.params,self.lip_width,self.larynx_height,self.tongue_shape,self.lip_shape)
                self.pitch_gain=self.engine.pitch_level_gain(self.tube,self.f0,self.source)
            self.thread=threading.Thread(target=self._run,daemon=True);self.thread.start()

    def stop(self):
        self.last_position=self.position()
        self.active=False
        if self.thread and self.thread is not threading.current_thread():self.thread.join(timeout=3)
        if self.thread and self.thread.is_alive():raise RuntimeError('Audio thread did not stop')

    def _run(self):
        ended=False
        try:
            if not self.playback_allowed:raise PermissionError('Audio output is locked')
            device=next((d for d in output_devices() if d['id']==self.device_key),None)
            if device is None:raise ValueError('输出设备已断开，请选择其他设备')
            glottis=lambda:self.engine.glottis(self.f0,source=self.source) if self.source is not None else self.engine.glottis(self.f0)
            n=960;offset=0;g=glottis();tube=self.tube;pitch_gain=self.pitch_gain
            # Estimate before the volume slider and envelope so both stay effective.
            audition_peak=sample_peak(audition_samples(self.buffer,1,self.gain_db)) if self.buffer is not None and self.auto_gain else 0.
            if self.buffer is None:
                with self.engine.lock:self.engine.reset_tube(tube,g)
            # VTL produces 48 kHz PCM. A shared WASAPI endpoint may run at
            # 44.1 kHz (e.g. UR22C); let the Windows mixer convert at playback.
            # Keep synthesis/export samples and their animation clock unchanged.
            extra=sd.WasapiSettings(exclusive=False,auto_convert=True) if device['id'].startswith('Windows WASAPI|') else None
            with sd.OutputStream(samplerate=self.engine.sr,channels=device['channels'],dtype='float32',blocksize=n,latency=.04,device=device['index'],extra_settings=extra) as stream:
                self.stats['device_latency_ms']=stream.latency*1000;self.stats['device']=device['name']
                while self.active and time.monotonic()-self.heartbeat<5:
                    t=time.perf_counter()
                    envelope=None
                    if self.buffer is None:
                        target=self.tube;g=glottis()
                        with self.engine.lock:
                            tube,block=live_tube_block(self.engine,tube,target,g,n,self.stats['generated_samples'],self.trill_cycle)
                        target_gain=self.pitch_gain
                        block=block*np.linspace(pitch_gain,target_gain,n)*10**((self.source or {}).get('audition_gain_db',0)/20)
                        pitch_gain=target_gain
                        envelope=attack_envelope(self.stats['generated_samples'],n,self.engine.sr)
                    else:
                        if offset>=len(self.buffer):ended=True;break
                        if self.envelope is not None:
                            envelope=self.envelope[offset:offset+n]
                            if len(envelope)<n:envelope=np.pad(envelope,(0,n-len(envelope)))
                        block=self.buffer[offset:offset+n];offset+=len(block)
                        if len(block)<n:block=np.pad(block,(0,n-len(block)))
                    self.stats['compute_ms']=(time.perf_counter()-t)*1000
                    # The same fixed audition gain is used on every route.
                    if self.buffer is None and self.auto_gain:audition_peak=max(audition_peak,sample_peak(audition_samples(block,1,self.gain_db)))
                    block=audition_samples(block,self.volume,self.gain_db,envelope)*peak_gain(audition_peak,self.auto_gain)
                    self.stats['rms']=float(np.sqrt(np.mean(block*block)));self.stats['peak']=float(np.max(np.abs(block)))
                    stereo=np.repeat(block.astype(np.float32)[:,None],device['channels'],axis=1)
                    if self.clock_start is None:self.clock_start=time.monotonic()
                    self.stats['underflows']+=int(stream.write(stereo));self.stats['blocks']+=1;self.stats['generated_samples']+=n
                    self.output_history.append(block)
                # Short release avoids clicks on a user stop.
                if self.stats['blocks'] and not ended:
                    tail=block*np.linspace(1,0,n)
                    stream.write(np.repeat(tail.astype(np.float32)[:,None],device['channels'],axis=1))
                    self.output_history.append(tail)
        except Exception as exc:self.error=str(exc)
        finally:self.completed=ended and not self.error;self.last_position=self.position();self.active=False;self.mode='idle';self.stats['rms']=0.;self.stats['peak']=0.

    def test_tone(self):
        if not self.playback_allowed:raise PermissionError('静音建模已锁定，禁止音频输出')
        t=np.arange(int(self.engine.sr*.5))/self.engine.sr
        audio=.035*np.sin(2*np.pi*440*t)*np.minimum(1,t/.02)*np.minimum(1,(.5-t)/.02)
        self.start(audio,mode='test')
