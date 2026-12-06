"""Decode, calibrate and reconstruct in an owned, memory/time-limited child."""
import os
import sys
import json
import struct


def source(raw, settings, *, color=False):
    import io
    import cv2
    import numpy as np
    import soundfile as sf
    from phonetic_core.spec2wav.editing import rectify, rectify_rgb, analyze_audio
    if settings.mode == 'audio_draw':
        if not 0 < len(raw) <= 64_000_000:raise ValueError('spectrogram_budget')
        try:
            with sf.SoundFile(io.BytesIO(raw)) as handle:
                if not 8000 <= handle.samplerate <= 96000 or not 1 <= handle.channels <= 2 or not 2 <= handle.frames <= handle.samplerate*30:
                    raise ValueError('invalid_spectrogram_audio')
                audio=handle.read(dtype='float64',always_2d=True);sr=handle.samplerate
        except (RuntimeError,ValueError):raise ValueError('invalid_spectrogram_audio') from None
        _,_,gray,meta=analyze_audio(audio,sr,channel=settings.channel,n_fft=settings.audio_fft,dynamic_range=settings.dynamic_range)
        return gray,meta,(audio,sr)
    if not 0<len(raw)<=16_000_000:raise ValueError('spectrogram_budget')
    full_color=color or settings.algorithm=='amplitude_pipeline'
    try:gray=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR if full_color else cv2.IMREAD_GRAYSCALE)
    except cv2.error:raise ValueError('invalid_spectrogram_image') from None
    if gray is None:raise ValueError('invalid_spectrogram_image')
    if full_color:
        gray=cv2.cvtColor(gray,cv2.COLOR_BGR2RGB)
        if not color:
            from PIL import Image
            gray=np.asarray(Image.fromarray(gray).convert('L'))
    gray,sampling=(rectify_rgb if color else rectify)(gray,[p.model_dump() for p in settings.corners] if settings.corners else None,return_sampling=True)
    if settings.invert_image:gray=255-gray
    return gray,dict(width=gray.shape[1],height=gray.shape[0],image_sampling=sampling),None


def preview(raw,config):
    import base64
    import cv2
    import numpy as np
    from ptb_api.spec2wav_models import Spec2WavConfig
    from .segmentation import digest
    settings=Spec2WavConfig.model_validate(config)
    gray,meta,_=source(raw,settings)
    meta.pop('image_sampling',None)
    if settings.mode!='audio_draw' and settings.auto_parameters:
        from .m09_parameters import predict
        rgb,_,_=source(raw,settings,color=True)
        meta['prediction']=predict(rgb,settings.model_dump())
    png=cv2.imencode('.png',np.rint(gray).astype(np.uint8))[1].tobytes()
    return dict(image_base64=base64.b64encode(png).decode('ascii'),source_sha256=digest(raw),**meta)


def prepare(raw,config):
    import io
    import cv2
    import numpy as np
    import soundfile as sf
    from phonetic_core.spec2wav import reconstruct
    from phonetic_core.spec2wav.editing import paint, edit_audio
    from ptb_api.spec2wav_models import Spec2WavConfig
    from .segmentation import digest
    from .io.limits import FormatError
    settings=Spec2WavConfig.model_validate(config)
    try:
        gray,source_meta,audio=source(raw,settings)
        strokes=[s.model_dump() for s in settings.strokes]
        if audio is not None:
            result=edit_audio(*audio,strokes,channel=settings.channel,n_fft=settings.audio_fft,dynamic_range=settings.dynamic_range)
            gray=result['target']
        else:
            rgb=source(raw,settings,color=True)[0] if settings.auto_parameters else None
            if strokes:gray=np.rint(paint(gray,strokes)[0]).astype(np.uint8)
            if strokes and rgb is not None:
                rgb=np.stack([np.rint(paint(rgb[:,:,i],strokes)[0]).astype(np.uint8) for i in range(3)],axis=-1)
            if settings.algorithm=='amplitude_pipeline':
                from .m09_parameters import predict
                from .paper_cascade import reconstruct as cascade
                prediction=predict(rgb,settings.model_dump()) if settings.auto_parameters else None
                effective=dict(prediction or dict(win_length_ms=settings.win_length_ms,
                    dynamic_range_db=settings.max_db-settings.min_db),
                    window_known=settings.window_known if settings.window_known is not None else not settings.auto_parameters,
                    dynamic_known=settings.dynamic_known if settings.dynamic_known is not None else not settings.auto_parameters)
                calibration={key:getattr(settings,key) for key in ('time_start','time_end','freq_start','freq_end','frequency_axis')}
                result=cascade(gray,calibration,effective,device=settings.inference_device,seed=settings.seed)
                from scipy.signal import resample_poly
                from math import gcd
                raw_sr = settings.target_sr or int(np.ceil(2 * settings.freq_end))
                if settings.target_sr:
                    output_sr = int(settings.target_sr)
                else:
                    # Round auto output rate up to nearest 100 Hz (clamped >= 8000) so
                    # resample_poly never constructs a huge coprime filter for fractional freq_end.
                    output_sr = max(8000, int(np.ceil(raw_sr / 100.0)) * 100)
                if output_sr != result['sr']:
                    factor = gcd(output_sr, result['sr'])
                    result['audio'] = resample_poly(
                        result['audio'],
                        output_sr // factor,
                        result['sr'] // factor,
                    )[:round((settings.time_end - settings.time_start) * output_sr)]
                    result['sr'] = output_sr
                result['metadata'].update(schema_version='m09-calibrated-amplitude/1',native_sr=16000,time_origin=settings.time_start,
                    win_length=320,hop_length=80,seed=settings.seed,sample_rate=result['sr'],
                    samples=len(result['audio']),duration=len(result['audio'])/result['sr'])
                if prediction:result['metadata']['prediction']=prediction
            elif settings.algorithm=='neural_pipeline':
                from .vocoder_components import pipeline
                result=pipeline(gray,settings.model_dump(),prediction_pixels=rgb)
            else:
                applied=settings.model_dump()
                prediction=None
                if settings.auto_parameters:
                    from .m09_parameters import predict
                    prediction=predict(rgb,applied)
                    for key in ('win_length_ms','min_db','max_db'):applied[key]=prediction[key]
                args={k:v for k,v in applied.items() if k not in {'corners','mode','invert_image','vocoder','strokes','channel','audio_fft','dynamic_range','algorithm','auto_parameters','frequency_axis','reconstruction_profile','inference_device','phase_initialization','window_known','dynamic_known'}}
                if settings.reconstruction_profile=='calibrated' or prediction or settings.frequency_axis=='log' or settings.phase_initialization!='auto':
                    from phonetic_core.spec2wav.adaptive import reconstruct_calibrated
                    result=reconstruct_calibrated(gray,frequency_axis=settings.frequency_axis,phase_initialization=settings.phase_initialization,**args)
                else:result=reconstruct(gray,**args)
                result['metadata']['phase_method']='griffin-lim'
                if prediction:
                    result['metadata'].update(prediction=prediction,applied_config=applied,
                                              parameter_backend='builtin-numpy-float32')
            if settings.vocoder=='bigvgan' and settings.algorithm=='griffin_lim':
                from .vocoder_components import apply
                result=apply(result,device=settings.inference_device)
            from phonetic_core.spec2wav.adaptive import auto_gain
            result['audio'],gain=auto_gain(result['audio'])
            gain['output_gain']*=result['metadata'].get('output_gain',1.)
            result['metadata'].update(gain)
            result['metadata']['pcm16_clipped_samples']=0
            from phonetic_core.spec2wav.adaptive import comparison_image
            result['image']=comparison_image(result['audio'],result['sr'],result['metadata'],settings.model_dump(),gray.shape)
            result['metadata']['comparison_grid']=dict(shape=list(gray.shape),freq_start=settings.freq_start,
                freq_end=settings.freq_end,frequency_axis=settings.frequency_axis,time_start=settings.time_start,time_end=settings.time_end)
            if settings.mode=='image_draw':result['metadata']['schema_version']='m09-image-draw/1'
            if source_meta['image_sampling']['halving_steps']:
                if 'image_sampling' in result['metadata']:
                    result['metadata']['reconstruction_grid_sampling']=result['metadata']['image_sampling']
                result['metadata']['image_sampling']=source_meta['image_sampling']
    except ValueError as exc:
        from .acoustic_errors import public_error
        raise FormatError(public_error(exc)) from None
    wav=io.BytesIO();sf.write(wav,result['audio'],result['sr'],format='WAV',subtype='FLOAT' if audio is not None else 'PCM_16')
    from ptb_api.protocol_version import CORE_VERSION
    sources=list(dict.fromkeys(['REF-GRIFFINLIM','M01-PY-NUMPY','M01-PY-SCIPY','PKG-OPENCV-CONTRIB-PYTHON','PKG-SOUNDFILE']+result['metadata'].get('source_ids',[])))
    metadata=result['metadata']|dict(config=settings.model_dump(),image_sha256=digest(raw),source_ids=sources,core_version=CORE_VERSION,image_shape=list(gray.shape))
    if (settings.vocoder=='bigvgan' or settings.algorithm!='griffin_lim') and 'PKG-BIGVGAN-BASE' not in metadata['source_ids']:metadata['source_ids'].append('PKG-BIGVGAN-BASE')
    if result['metadata'].get('prediction'):metadata['source_ids'].append('MODEL-M09-PARAMETERS')
    if result['metadata'].get('phase_initialization')=='pulse':metadata['source_ids'].append('WEBSITE-AOKI-SHORT-WINDOWS')
    metadata.update(source_sha256=digest(raw),source_kind='audio' if audio is not None else 'image',geometry='perspective-four-corners' if settings.corners else 'full-source',stroke_count=len(strokes))
    blobs=[cv2.imencode('.png',gray)[1].tobytes(),cv2.imencode('.png',result['image'])[1].tobytes(),wav.getvalue(),json.dumps(metadata,allow_nan=False).encode()]
    names=[('calibrated.png','png'),('reconstructed.png','png'),('reconstructed.wav','wav'),('reconstruction.ptb.json','json')]
    manifest=dict(kind='prepared_spec2wav',image_sha256=digest(raw),files=[dict(name=n,format=f,size_bytes=len(b),sha256=digest(b)) for (n,f),b in zip(names,blobs)])
    header=json.dumps(manifest).encode()
    return struct.pack('<Q',len(header))+header+b''.join(blobs)


def main():
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['OPENCV_IO_MAX_IMAGE_PIXELS']='25000000'
    os.environ['OPENCV_IO_MAX_IMAGE_WIDTH']='1000000'
    os.environ['OPENCV_IO_MAX_IMAGE_HEIGHT']='1000000'
    from .segmentation import digest
    with open(sys.argv[1],'rb') as handle:
        header=json.loads(handle.readline(1_000_000));raw=handle.read(64_000_001)
    if len(raw)>64_000_000 or digest(raw)!=header['sha256']:raise ValueError('Input changed')
    payload=prepare(raw,header['config'])
    with open(sys.argv[2],'wb',buffering=0) as handle:
        for offset in range(0,len(payload),65536):handle.write(payload[offset:offset+65536])


if __name__=='__main__':
    try:main()
    except Exception as exc:
        from .acoustic_errors import public_error
        header=json.dumps({'error':public_error(exc)}).encode()
        try:
            with open(sys.argv[2],'wb',buffering=0) as out:out.write(struct.pack('<Q',len(header))+header)
        except Exception:raise SystemExit(2) from None
