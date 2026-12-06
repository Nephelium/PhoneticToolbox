"""Explicit device identity, supported-format checks and bounded output routing."""
import hashlib
import json
import threading
from queue import Queue,Empty,Full
import numpy as np
from .storage import iter_audio,read_range
from ..native_i18n import native_error
from phonetic_core.playback_gain import peak_gain,sample_peak


def devices(backend=None):
    if backend is None:
        import sounddevice as backend
    hosts=backend.query_hostapis();result=[]
    # WASAPI enumerates DEVICE_STATE_ACTIVE endpoints. Other Windows APIs also
    # expose aliases, duplicate endpoints and disconnected legacy driver pins.
    wasapi=next((i for i,h in enumerate(hosts) if h['name']=='Windows WASAPI'),None)
    for i,d in enumerate(backend.query_devices()):
        if wasapi is not None and d['hostapi']!=wasapi:continue
        item={'index':i,'name':d['name'],'hostapi':hosts[d['hostapi']]['name'],'inputs':int(d['max_input_channels']),'outputs':int(d['max_output_channels']),'default_rate':int(d['default_samplerate'])}
        item['id']=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()[:24]
        if wasapi is not None:
            # Format queries do not open or start a capture/playback stream.
            for key,check in [('inputs',backend.check_input_settings),('outputs',backend.check_output_settings)]:
                if item[key]:
                    try:check(device=i,channels=min(2,item[key]),dtype='float32',samplerate=item['default_rate'])
                    except Exception:item[key]=0
        if item['inputs'] or item['outputs']:result.append(item)
    return result


def validate_config(config,backend=None):
    if backend is None:
        import sounddevice as backend
    candidates=devices(backend);device=next((d for d in candidates if d['id']==config.get('device')),None)
    if not device or device['inputs']<1:raise ValueError('输入设备身份已变化或不存在，请刷新并重新选择')
    rate=int(config.get('sample_rate',48000));channels=int(config.get('channels',min(2,device['inputs'])));roles=config.get('roles',['microphone']*channels)
    if rate not in (16000,22050,32000,44100,48000,88200,96000) or not 1<=channels<=min(8,device['inputs']):raise ValueError('采样率或输入通道数不支持')
    if len(roles)!=channels or any(r not in ('microphone','egg','other') for r in roles):raise ValueError('每个物理输入必须显式设置通道角色')
    gain=float(config.get('gain_db',0))
    if not np.isfinite(gain) or not -60<=gain<=24:raise ValueError('数字增益超出范围')
    backend.check_input_settings(device=device['index'],channels=channels,dtype='float32',samplerate=rate)
    return {'device':device['id'],'device_index':device['index'],'device_name':device['name'],'hostapi':device['hostapi'],'sample_rate':rate,'channels':channels,'roles':roles,'gain_db':gain,'sample_format':'float32','system_processing':'unknown','raw_semantics':'application-received PCM; no software gain/AGC/normalization'}


class PlaybackStartError(RuntimeError):
    """A failed output start whose native stream still needs an owning retry."""
    def __init__(self,message,player):super().__init__(message);self.player=player


class _StreamResampler:
    """Continuous-phase linear resampler for real-time playback rate adaptation."""
    def __init__(self,in_rate,out_rate):
        self.step=float(in_rate)/float(out_rate);self.pos=0.0;self.tail=None

    def push(self,chunk):
        n=len(chunk)
        if n==0:return np.empty(0,np.float32)
        if self.tail is None:buf=chunk;offset=0.0
        else:buf=np.concatenate((np.array([self.tail],dtype=np.float32),chunk));offset=1.0
        if self.pos>n-1:self.pos-=n;self.tail=float(chunk[-1]);return np.empty(0,np.float32)
        count=int(np.floor((n-1-self.pos)/self.step))+1
        positions=np.minimum(self.pos+np.arange(count,dtype=np.float64)*self.step,n-1.0)
        out=np.interp(positions+offset,np.arange(len(buf),dtype=np.float64),buf).astype(np.float32)
        self.pos=float(self.pos+count*self.step-n);self.tail=float(chunk[-1])
        return out

    def flush(self):
        if self.tail is not None and self.pos<=0.0:self.pos+=self.step;return np.array([self.tail],dtype=np.float32)
        return np.empty(0,np.float32)


class Playback:
    def __init__(self,root,spans,config,device_id,channel=0,volume=.7,backend=None,reference_spans=None,auto_gain=True):
        if backend is None:
            import sounddevice as backend
        found=next((d for d in devices(backend) if d['id']==device_id and d['outputs']>0),None)
        if not found:raise ValueError('请选择有效的扬声器或耳机设备')
        if not 0<=channel<config['channels'] or not 0<=volume<=1:raise ValueError('试听通道或音量无效')
        self.in_rate=int(config['sample_rate'])
        self.out_rate=self.in_rate
        try:backend.check_output_settings(device=found['index'],channels=1,dtype='float32',samplerate=self.in_rate)
        except Exception:
            fallback_rate=int(found.get('default_rate') or 0)
            if fallback_rate<=0 or fallback_rate==self.in_rate:raise
            backend.check_output_settings(device=found['index'],channels=1,dtype='float32',samplerate=fallback_rate)
            self.out_rate=fallback_rate
        self.backend=backend
        self.root=root
        self.spans=spans
        self.reference_spans=reference_spans
        self.channel=channel
        self.volume=volume
        self.queue=Queue(16)
        if type(auto_gain) is not bool:raise ValueError('试听自动增益须为开关值')
        self.auto_gain=auto_gain
        self.done=threading.Event()
        self.finished=threading.Event()
        self.error=''
        self.error_display=None
        self.position=0
        self._out_position=0
        self.stream=None
        self.current=np.empty(0,np.float32)
        self.offset=0
        self.worker=threading.Thread(target=self._read,daemon=True,name='ptb-m16-play-reader')
        self.worker.start()
        try:
            # Preload before opening the stream, bounded to one block wait.
            try:self.current=self.queue.get(timeout=3)
            except Empty:raise ValueError(self.error or '试听数据读取超时')
            self.stream=backend.OutputStream(device=found['index'],samplerate=self.out_rate,channels=1,dtype='float32',blocksize=1024,callback=self._callback,finished_callback=self.finished.set)
            self.stream.start()
        except BaseException as exc:
            try:self.stop()
            except Exception as cleanup:raise native_error(PlaybackStartError('试听启动失败且输出流尚未释放，请重试停止：'+str(cleanup),self),'errors.recording.playbackStartCleanup',reason=str(cleanup)) from exc
            raise

    def _read(self):
        try:
            peak=0.;fixed=sum(s['end']-s['start'] for s in self.spans)<=8_000_000
            if self.auto_gain and fixed:
                offset=0
                for block in iter_audio(self.root,self.spans,8192):
                    if self.done.is_set():return
                    if self.reference_spans is not None:block=read_range(self.root,self.reference_spans,offset,offset+len(block))-block
                    offset+=len(block);peak=max(peak,sample_peak(block[:,self.channel]))
            offset=0
            resampler=_StreamResampler(self.in_rate,self.out_rate) if self.out_rate!=self.in_rate else None
            for block in iter_audio(self.root,self.spans,8192):
                if self.reference_spans is not None:block=read_range(self.root,self.reference_spans,offset,offset+len(block))-block
                offset+=len(block)
                if self.auto_gain and not fixed:peak=max(peak,sample_peak(block[:,self.channel]))
                chunk=(block[:,self.channel]*self.volume*peak_gain(peak,self.auto_gain)).astype(np.float32,copy=False)
                if resampler is not None:chunk=resampler.push(chunk)
                if len(chunk)==0:continue
                while not self.done.is_set():
                    try:self.queue.put(chunk.copy(),timeout=.1);break
                    except Full:pass
                if self.done.is_set():break
            if resampler is not None and not self.done.is_set():
                tail=resampler.flush()
                while len(tail) and not self.done.is_set():
                    try:self.queue.put(tail,timeout=.1);break
                    except Full:pass
        except BaseException as exc:self.error=str(exc);self.error_display=getattr(exc,'display',None)
        finally:self.finished_read=True

    def _callback(self,out,frames,clock,status):
        out.fill(0)
        if status:self.error='播放设备发生欠载或中断：'+str(status);self.error_display=native_error(RuntimeError(self.error),'errors.recording.playbackStreamStatus',reason=str(status)).display;raise self.backend.CallbackAbort
        pos=0
        while pos<frames:
            if self.offset>=len(self.current):
                try:self.current=self.queue.get_nowait();self.offset=0
                except Empty:
                    if getattr(self,'finished_read',False):raise self.backend.CallbackStop
                    self.error='试听缓冲不足，已停止';self.error_display=None;raise self.backend.CallbackAbort
            count=min(frames-pos,len(self.current)-self.offset);out[pos:pos+count,0]=self.current[self.offset:self.offset+count];pos+=count;self.offset+=count;self._out_position+=count;self.position=self._out_position if self.out_rate==self.in_rate else int(round(self._out_position*self.in_rate/self.out_rate))

    def stop(self):
        self.done.set()
        failure=None
        if self.stream:
            stream=self.stream
            try:stream.abort()
            except Exception as exc:self.error='试听中止异常：'+str(exc);self.error_display=native_error(RuntimeError(self.error),'errors.recording.playbackAbortFailed',reason=str(exc)).display
            finally:
                try:stream.close();self.stream=None
                except Exception as exc:failure=exc;self.error='输出流关闭失败：'+str(exc);self.error_display=native_error(RuntimeError(self.error),'errors.recording.playbackCloseFailed',reason=str(exc)).display
        if hasattr(self,'worker'):self.worker.join(2)
        if failure is not None:raise RuntimeError('输出流仍未释放，请重试停止') from failure
        if hasattr(self,'worker') and self.worker.is_alive():raise RuntimeError('试听读取线程尚未结束，请重试停止')
        self.finished.set()
