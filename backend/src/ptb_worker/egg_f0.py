"""M03-R5 shared F0 orchestration for interactive and persistent tasks."""
from contextlib import contextmanager
from .acoustic_errors import AcousticFailure

NATIVE_BYTES = 4_000_000  # 120 s at 16 kHz PCM16 plus WAV header.


def bounds(settings):
    low,high = (30.,800.) if settings.f0_policy == 'audio-f0/2' else (75.,600.)
    return (settings.f0_min_hz if settings.f0_min_hz is not None else low,
            settings.f0_max_hz if settings.f0_max_hz is not None else high)


@contextmanager
def native_engine(header):
    if not header.get('native_scratch') or not header.get('reaper_binary'):
        yield None
        return
    from .managed_scratch import ReservedNativeScratch
    from .native.reaper import Reaper
    from .io.limits import Limits
    with ReservedNativeScratch(header['native_scratch'],NATIVE_BYTES) as scratch:
        try:
            native=Reaper(header['reaper_binary'],scratch,Limits(input_bytes=NATIVE_BYTES,
                samples=5_760_000,output_bytes=2_000_000,process_bytes=1_000_000_000,timeout_seconds=25))
        except (ValueError,OSError):raise AcousticFailure('egg_reaper_unavailable') from None
        yield native


def populate(result, settings, reaper=None, *, praat=False, span=None, egg_praat=None):
    from phonetic_core.egg.f0 import praat_pitch, reaper_pitch
    low, high = bounds(settings)
    want_egg_praat = (
        bool(settings.keep_gci_f0 and settings.egg_f0_method == 'praat/2')
        if egg_praat is None
        else bool(egg_praat)
    )
    need_egg_praat = want_egg_praat and getattr(result, 'egg_praat_f0_times', None) is None
    need_swift = bool(settings.keep_swift_f0) and getattr(result, 'swift_f0_times', None) is None
    if need_egg_praat or need_swift:
        import numpy as np
        from phonetic_core.models.audio import AudioInput
        from .neural_runtime import swift
        frames = len(result.time_vector)
        fs = result.fs
        begin, end = span if span is not None else (0, frames)
        tasks = (
            (
                need_egg_praat,
                'egg_praat',
                result.egg_signal_processed,
                lambda y: praat_pitch(y, fs, pitch_floor=low, pitch_ceiling=high),
            ),
            (
                need_swift,
                'swift',
                result.audio_signal,
                lambda y: swift(AudioInput(y, fs), low, high),
            ),
        )
        for requested, prefix, signal, compute in tasks:
            if not requested:
                continue
            times = []
            values = []
            confidence = []
            for first in range(begin, end, fs * 20):
                last = min(end, first + fs * 20)
                left = max(0, first - fs)
                right = min(frames, last + fs)
                track = compute(np.asarray(signal[left:right]))
                t = track.times + left / fs
                take = (t >= first / fs) & (t < last / fs)
                times.extend(t[take])
                values.extend(track.values[take])
                if prefix == 'swift':
                    confidence.extend(track.confidence[take])
            setattr(result, prefix + '_f0_times', np.asarray(times, dtype=float))
            setattr(result, prefix + '_f0_values', np.asarray(values, dtype=float))
            if prefix == 'swift':
                result.swift_f0_confidence = np.asarray(confidence, dtype=float)
    if result.method_version == 'egg-bounded/2':
        import numpy as np
        for requested,prefix,compute in ((praat,'audio',lambda y:praat_pitch(y,result.fs,pitch_floor=low,pitch_ceiling=high)),
            (settings.keep_reaper_f0,'reaper',lambda y:reaper_pitch(y,result.fs,reaper,pitch_floor=low,pitch_ceiling=high))):
            if not requested or getattr(result,prefix+'_f0_times') is not None:continue
            if prefix=='reaper' and reaper is None:raise AcousticFailure('egg_reaper_unavailable')
            times=[];values=[];fs=result.fs;frames=len(result.time_vector)
            begin,end=span if span is not None else (0,frames)
            for first in range(begin,end,fs*20):
                last=min(end,first+fs*20);left=max(0,first-fs);right=min(frames,last+fs)
                track=compute(result.audio_signal[left:right])
                t=track.times+left/fs;take=(t>=first/fs)&(t<last/fs)
                times.extend(t[take]);values.extend(track.values[take])
            setattr(result,prefix+'_f0_times',np.asarray(times));setattr(result,prefix+'_f0_values',np.asarray(values))
        return
    if praat and result.audio_f0_times is None:
        track=praat_pitch(result.audio_signal,result.fs,pitch_floor=low,pitch_ceiling=high)
        result.audio_f0_times,result.audio_f0_values=track.times,track.values
    if settings.keep_reaper_f0 and result.reaper_f0_times is None:
        if reaper is None:raise AcousticFailure('egg_reaper_unavailable')
        try:track=reaper_pitch(result.audio_signal,result.fs,reaper,pitch_floor=low,pitch_ceiling=high)
        except Exception as exc:
            from .io.limits import Cancelled,LimitError
            if isinstance(exc,(Cancelled,LimitError)):raise
            raise AcousticFailure('egg_reaper_failed') from exc
        result.reaper_f0_times,result.reaper_f0_values=track.times,track.values


def evidence(settings,reaper=None):
    low,high=bounds(settings)
    return dict(revision=settings.f0_policy,
        egg=dict(method=settings.egg_f0_method,input='filtered EGG' if settings.egg_f0_method=='praat/2' else 'GCI events',time_step_s=.01 if settings.egg_f0_method=='praat/2' else None),
        swift=dict(backend='swift-f0/0.3.0',effective_range_hz=[max(46.875,low),min(2093.75,high)],native_step_s=.016,confidence_threshold=.5) if settings.keep_swift_f0 and settings.mode!='inverse' else None,
        praat=dict(method='autocorrelation',floor_hz=low,ceiling_hz=high,time_step_s=.01),
        reaper=(dict(backend='native_reaper',binary_sha256=reaper.sha256,floor_hz=low,ceiling_hz=high,
            time_step_s=.01,resample_hz=16000,hilbert=False,highpass=True,time_axis='native EST')
            if settings.keep_reaper_f0 and reaper is not None else None))
