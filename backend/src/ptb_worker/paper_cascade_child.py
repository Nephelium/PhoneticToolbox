"""Isolated frozen amplitude -> Aoki GL -> BASE80 Mel -> NAFNet -> BigVGAN."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def normalize(wave,cfg):
    """Frozen deployment gain; no corpus/training-module imports."""
    import numpy as np
    wave=np.asarray(wave,dtype=np.float32)
    rms=float(np.sqrt(np.mean(wave.astype(np.float64)**2)))
    if not np.isfinite(wave).all() or rms<1e-8:raise ValueError('Invalid or silent waveform')
    gain=min(cfg['rms']/rms,cfg['peak']/max(float(np.abs(wave).max()),1e-9))
    return wave*gain,gain


def image_excitation(gray,plot,dynamic):
    import numpy as np
    from nspp_amplitude_frontend import interpolate,FREQ,RATE
    from aoki_phase_reconstruction import pulse_source
    amplitudes=np.power(10.,-gray[::-1].astype(np.float64)/255*dynamic/20)
    amplitudes[gray[::-1]>=252]=0
    amplitudes=interpolate(amplitudes,plot.frequencies(gray.shape[0]),FREQ)
    amplitudes[(FREQ<plot.lower)|(FREQ>plot.upper)]=0
    times=np.linspace(0,plot.seconds,gray.shape[1])
    source,details=pulse_source(amplitudes,times,RATE,plot.samples)
    return source,len(details['peak_times'])


def coverage(h,lower,upper):
    import numpy as np
    from librosa.filters import mel
    fb=mel(sr=h['sampling_rate'],n_fft=h['n_fft'],n_mels=h['num_mels'],fmin=h['fmin'],fmax=h['fmax'])
    freq=np.arange(h['n_fft']//2+1)*h['sampling_rate']/h['n_fft']
    return (fb[:,(freq>=lower)&(freq<=upper)].sum(1)/fb.sum(1)).astype(np.float32)


def infer(gray, applied, binding, component):
    import math
    import numpy as np
    import torch

    sys.path.insert(0,str(Path(binding['research_root'])/'scripts'))
    from infer_paper_amplitude import load_repair,canonical_gray
    from aoki_phase_reconstruction import reconstruct
    from nspp_amplitude_frontend import RATE,FFT,WIN,HOP,Plot
    # Application-owned inference classes and the existing vocoder adapter.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from m09_neural_models import ConditionalNAFNet
    from vocoder_child import select_device,synthesize

    device=select_device(applied.get('inference_device','auto'))
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    duration=applied['time_end']-applied['time_start']
    plot=Plot(duration,applied['freq_start'],applied['freq_end'],applied['frequency_axis'])
    saved=torch.load(binding['nafnet']['path'],map_location='cpu',weights_only=True)
    cfg=saved['config']
    if (RATE,FFT,WIN,HOP)!=(16000,1024,320,80) or cfg['gl_momentum']!=.99:
        raise ValueError('Frozen amplitude/GL grid changed')
    net,restore,calibration=load_repair(Path(binding['amplitude']['path']),device)
    gray=canonical_gray(gray,getattr(net,'color_reader',None))
    window=float(applied['win_length_ms']);dynamic=float(applied['dynamic_range_db'])
    window_known=bool(applied['window_known']);dynamic_known=bool(applied['dynamic_known'])
    conditions=[math.log2(window/20),dynamic/60-1,window_known,not window_known,dynamic_known,not dynamic_known]
    estimator=lambda image,extent:np.array([window,dynamic],np.float32)
    with torch.inference_mode():
        log_amp=restore(gray,plot,net,estimator,calibration,
            window_ms=window if window_known else None,dynamic_db=dynamic if dynamic_known else None,
            estimate_window=not window_known,estimate_dynamic=not dynamic_known)
        if log_amp.shape!=(513,1+plot.samples//80) or not torch.isfinite(log_amp).all():
            raise ValueError('Invalid repaired amplitude')
        excitation,pulse_count=image_excitation(gray,plot,dynamic)
        waves,curve=reconstruct(log_amp.float().exp()[None],WIN,HOP,plot.samples,
            cfg['gl_iterations'],cfg['gl_momentum'],
            sources=torch.from_numpy(excitation[None]).to(device),seed=applied['seed'])
        gl,gain=normalize(waves[cfg['gl_iterations']][0],cfg)
        naf=ConditionalNAFNet(80,width=cfg['width'],depths=tuple(cfg['depths']),middle=cfg['middle']).eval().to(device)
        naf.load_state_dict(saved['model'],strict=True)
        mel_proof={}
        def transform(features,h):
            if tuple(h[k] for k in ('sampling_rate','n_fft','win_size','hop_size','num_mels','fmax'))!=(22050,1024,1024,256,80,8000):
                raise ValueError('BASE80 Mel configuration differs from training')
            support=torch.from_numpy(coverage(h,plot.lower,plot.upper)[None]).to(device)
            cond=torch.tensor([conditions],dtype=torch.float32,device=device)
            result=naf(features,cond,support,torch.ones_like(features[:,0]))
            if result.shape!=features.shape or not torch.isfinite(result).all():
                raise ValueError('Invalid repaired Mel')
            mel_proof.update(shape=list(features.shape),minimum=float(features.min()),maximum=float(features.max()),
                             repaired_minimum=float(result.min()),repaired_maximum=float(result.max()))
            return result
        audio,vocoder=synthesize(gl,RATE,component/'model',feature_transform=transform,
                                 device=device,training_frontend=True)
    rms=float(np.sqrt(np.mean(audio.astype(np.float64)**2)));peak=float(np.abs(audio).max())
    output_gain=min(.08/rms,.95/peak) if rms>1e-12 else 1.
    audio=audio*output_gain
    if not np.isfinite(audio).all() or rms<1e-8:
        raise ValueError('Invalid or silent cascade output')
    metadata=dict(phase_method='amplitude-repair+aoki-griffin-lim+mel+nafnet+bigvgan',
        pipeline=['amplitude-repair','aoki-initialization','griffin-lim','native-80-mel','nafnet','bigvgan'],
        phase_initialization='pulse',pulse_count=pulse_count,n_iter=cfg['gl_iterations'],momentum=cfg['gl_momentum'],
        source_window_ms=window,source_dynamic_range_db=dynamic,window_ms=20,hop_ms=5,n_fft=1024,
        window_known=window_known,dynamic_known=dynamic_known,seed=applied['seed'],
        sample_rate=RATE,samples=len(audio),duration=len(audio)/RATE,requested_duration=duration,
        device=device,gpu=torch.cuda.get_device_name() if device=='cuda' else None,
        torch_version=str(torch.__version__),training_torch_version=binding['python']['torch'],
        amplitude_step=binding['amplitude']['step'],amplitude_sha256=binding['amplitude']['sha256'],
        nafnet_step=saved['step'],nafnet_sha256=binding['nafnet']['sha256'],
        generated_outside_visible_band=True,visible_frequency_range=[plot.lower,plot.upper],
        gl_gain=gain,gl_magnitude_error=curve[-1]['relative_magnitude_error'][0],mel=mel_proof,vocoder=vocoder,
        output_gain=output_gain,output_rms=rms*output_gain,output_peak=peak*output_gain,
        source_ids=['REF-GRIFFINLIM','WEBSITE-AOKI-SHORT-WINDOWS','REF-NAFNET',
                    'MODEL-PAPER-AMPLITUDE-8000','MODEL-PAPER-AOKI-MEL','PKG-BIGVGAN-BASE'])
    return np.asarray(audio,dtype=np.float32),metadata


def main():
    import numpy as np
    binding=json.loads(Path(sys.argv[1]).read_text('utf-8'))
    component=Path(sys.argv[2])
    for key in ('amplitude','nafnet'):
        if sha(binding[key]['path'])!=binding[key]['sha256']:
            raise ValueError('Pinned cascade checkpoint changed')
    checking=len(sys.argv)==4 and sys.argv[3]=='--check'
    if checking:
        gray=np.tile(np.arange(128,dtype=np.uint8),(48,1))
        config=dict(time_start=0,time_end=.06,freq_start=0,freq_end=8000,frequency_axis='linear',
            win_length_ms=10,dynamic_range_db=60,window_known=True,dynamic_known=True,seed=0,inference_device='auto')
    else:
        raw=sys.stdin.buffer.read(8_000_001)
        if not 0<len(raw)<=8_000_000:
            raise ValueError('Invalid cascade input size')
        with np.load(io.BytesIO(raw),allow_pickle=False) as data:
            gray=data['gray'];config=json.loads(str(data['config']))
    with redirect_stdout(sys.stderr):
        audio,metadata=infer(gray,config,binding,component)
    for key in ('amplitude','nafnet'):
        if sha(binding[key]['path'])!=binding[key]['sha256']:
            raise ValueError('Pinned cascade checkpoint changed during inference')
    if checking:
        if audio.shape!=(960,) or not np.isfinite(audio).all():raise ValueError('Invalid cascade trial output')
        print(json.dumps(dict(success=True,samples=960,sample_rate=16000,amplitude_step=metadata['amplitude_step'],nafnet_step=metadata['nafnet_step'])))
    else:
        stream=io.BytesIO();np.savez(stream,audio=audio,sr=16000,metadata=json.dumps(metadata,allow_nan=False))
        sys.stdout.buffer.write(stream.getvalue())


if __name__=='__main__':main()
