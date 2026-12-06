"""Bounded media probing, WAV extraction, and FFmpeg-equivalent conversion via PyAV.

Runs inside the existing isolated PTB_M05_PYTHON runtime (av, numpy, PIL).
No Qt, FastAPI, network protocols, or arbitrary host paths are accessed here.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import sys


SUPPORTED_AUDIO_FORMATS = ('wav', 'mp3', 'flac', 'ogg', 'opus', 'm4a', 'aac', 'aiff')
SUPPORTED_VIDEO_FORMATS = ('mp4', 'mkv', 'mov', 'webm', 'avi')
MAX_SOURCE_BYTES = 512 * 1024 * 1024


def _hex_rgb(value, default=(18, 24, 34)):
    if isinstance(value, str) and len(value) == 7 and value.startswith('#'):
        try:
            return (int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16))
        except ValueError:
            pass
    return default


def _clamp_rate(rate):
    if not isinstance(rate, int) or isinstance(rate, bool) or rate <= 0:
        return 44100
    if rate < 8000:
        return 8000
    if rate > 96000:
        return 96000
    return rate


def _open_input(av_mod, path):
    return av_mod.open(str(path), mode='r', options={'protocol_whitelist': 'file', 'enable_drefs': '0'})


_DEFAULT_LAYOUTS = {1: 'mono', 2: 'stereo', 3: '2.1', 4: 'quad', 5: '5.0', 6: '5.1', 7: '6.1', 8: '7.1'}


def _audio_layout(src_channels, out_ch, src_layout_name):
    if out_ch <= 1:
        return 'mono', 1
    if out_ch == 2:
        return 'stereo', 2
    if 3 <= out_ch <= 8:
        if src_channels == out_ch and src_layout_name and src_layout_name != 'stereo':
            return src_layout_name, out_ch
        return _DEFAULT_LAYOUTS.get(out_ch, 'stereo'), out_ch
    return 'stereo', 2


def _codec_for_audio(fmt, subtype='PCM_16'):
    if fmt == 'wav':
        if subtype == 'FLOAT':
            return 'pcm_f32le', 'flt', 'wav'
        if subtype == 'PCM_24':
            return 'pcm_s24le', 's32', 'wav'
        return 'pcm_s16le', 's16', 'wav'
    if fmt == 'aiff':
        if subtype == 'FLOAT':
            return 'pcm_f32be', 'flt', 'aiff'
        if subtype == 'PCM_24':
            return 'pcm_s24be', 's32', 'aiff'
        return 'pcm_s16be', 's16', 'aiff'
    if fmt == 'flac':
        return 'flac', 's16', 'flac'
    if fmt == 'mp3':
        return 'libmp3lame', 'fltp', 'mp3'
    if fmt == 'ogg':
        return 'libvorbis', 'fltp', 'ogg'
    if fmt == 'opus':
        return 'libopus', 's16', 'ogg'
    if fmt == 'm4a':
        return 'aac', 'fltp', 'ipod'
    if fmt == 'aac':
        return 'aac', 'fltp', 'adts'
    raise ValueError(f'Unsupported audio format: {fmt}')


def _container_for_video(fmt):
    if fmt == 'mp4':
        return 'mp4', 'libx264', 'aac', {'movflags': '+faststart'}
    if fmt == 'mov':
        return 'mov', 'libx264', 'aac', {'movflags': '+faststart'}
    if fmt == 'mkv':
        return 'matroska', 'libx264', 'aac', {}
    if fmt == 'webm':
        return 'webm', 'libvpx', 'libopus', {}
    if fmt == 'avi':
        return 'avi', 'libx264', 'libmp3lame', {}
    raise ValueError(f'Unsupported video format: {fmt}')


def probe_media(source):
    import av

    source = Path(source)
    with _open_input(av, source) as container:
        duration_s = float(container.duration / av.time_base) if container.duration else 0.0
        audio_streams = []
        video_streams = []
        for a in container.streams.audio:
            if not duration_s and a.duration and a.time_base:
                duration_s = float(a.duration * a.time_base)
            audio_streams.append({
                'index': a.index,
                'codec': a.codec_context.name,
                'sample_rate': a.codec_context.sample_rate,
                'channels': a.codec_context.channels,
            })
        for v in container.streams.video:
            if not duration_s and v.duration and v.time_base:
                duration_s = float(v.duration * v.time_base)
            fps = float(v.average_rate) if v.average_rate else None
            video_streams.append({
                'index': v.index,
                'codec': v.codec_context.name,
                'width': v.codec_context.width,
                'height': v.codec_context.height,
                'fps': round(fps, 3) if fps else None,
            })
        return {
            'format': container.format.name,
            'duration_s': round(duration_s, 3),
            'size_bytes': source.stat().st_size,
            'has_audio': bool(audio_streams),
            'has_video': bool(video_streams),
            'audio_streams': audio_streams,
            'video_streams': video_streams,
        }


def to_wav(source, target, *, sample_rate=None, channels=None, subtype='PCM_16', preserve_bounds=True):
    import av

    source, target = Path(source), Path(target)
    with _open_input(av, source) as inp:
        if not inp.streams.audio:
            raise ValueError('No audio stream found in media file')
        stream = inp.streams.audio[0]
        src_rate = stream.codec_context.sample_rate or 44100
        src_channels = stream.codec_context.channels or 1
        out_rate = int(sample_rate) if sample_rate else (_clamp_rate(src_rate) if preserve_bounds else src_rate)
        req_ch = int(channels) if channels else (min(8, max(1, src_channels)) if preserve_bounds else src_channels)
        src_layout = getattr(getattr(stream.codec_context, 'layout', None), 'name', None)
        layout, out_channels = _audio_layout(src_channels, req_ch, src_layout)
        codec_name, sample_fmt, _ = _codec_for_audio('wav', subtype)
        resampler = av.AudioResampler(format=sample_fmt, layout=layout, rate=out_rate)
        total_samples = 0
        with av.open(str(target), mode='w', format='wav') as out:
            track = out.add_stream(codec_name, rate=out_rate)
            track.layout = layout
            for frame in inp.decode(stream):
                for converted in resampler.resample(frame):
                    converted.pts = None
                    total_samples += converted.samples
                    for pkt in track.encode(converted):
                        out.mux(pkt)
            for converted in resampler.resample(None):
                converted.pts = None
                total_samples += converted.samples
                for pkt in track.encode(converted):
                    out.mux(pkt)
            if total_samples <= 0:
                raise ValueError('Decoded audio stream is empty')
            for pkt in track.encode(None):
                out.mux(pkt)
    return {'sample_rate': out_rate, 'channels': out_channels, 'samples': total_samples}


def _mux_audio_stream(inp, audio_stream, out, out_audio_stream, *, out_rate, layout, sample_fmt, bit_rate=None):
    import av

    if bit_rate and out_audio_stream.codec_context.name not in ('pcm_s16le', 'pcm_s24le', 'pcm_f32le', 'pcm_s16be', 'pcm_s24be', 'pcm_f32be', 'flac'):
        out_audio_stream.bit_rate = int(bit_rate)
    resampler = av.AudioResampler(format=sample_fmt, layout=layout, rate=out_rate)
    frame_size = out_audio_stream.codec_context.frame_size or 0
    fifo = av.AudioFifo() if frame_size > 0 else None
    pts = 0
    total = 0

    def emit_frame(frame):
        nonlocal pts, total
        frame.pts = pts
        frame.time_base = Fraction(1, out_rate)
        pts += frame.samples
        total += frame.samples
        for pkt in out_audio_stream.encode(frame):
            out.mux(pkt)

    def push_resampled(converted_frames):
        for frame in converted_frames:
            if fifo is None:
                emit_frame(frame)
            else:
                frame.pts = None
                fifo.write(frame)
                while fifo.samples >= frame_size:
                    emit_frame(fifo.read(frame_size))

    for frame in inp.decode(audio_stream):
        push_resampled(resampler.resample(frame))
    push_resampled(resampler.resample(None))
    if fifo is not None and fifo.samples > 0:
        emit_frame(fifo.read())
    if total <= 0:
        raise ValueError('No audio samples decoded')
    for pkt in out_audio_stream.encode(None):
        out.mux(pkt)
    return total


def _decode_mono_for_visual(audio_path, rate=22050):
    import av
    import numpy as np

    chunks = []
    with _open_input(av, audio_path) as inp:
        if not inp.streams.audio:
            raise ValueError('Audio stream missing')
        stream = inp.streams.audio[0]
        resampler = av.AudioResampler(format='fltp', layout='mono', rate=rate)
        for frame in inp.decode(stream):
            for c in resampler.resample(frame):
                arr = c.to_ndarray()
                if arr.size:
                    chunks.append(arr[0].copy())
        for c in resampler.resample(None):
            arr = c.to_ndarray()
            if arr.size:
                chunks.append(arr[0].copy())
    if not chunks:
        raise ValueError('Audio stream is empty')
    return np.concatenate(chunks).astype(np.float32, copy=False), rate


def _render_audio_to_video(audio_source, target, config):
    import av
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps

    fmt = config.get('output_format', 'mp4')
    container_fmt, v_codec, a_codec, opts = _container_for_video(fmt)
    width = max(64, min(4096, int(config.get('width', 1280))))
    height = max(64, min(4096, int(config.get('height', 720))))
    width -= width % 2
    height -= height % 2
    fps = max(1, min(60, int(config.get('fps', 30))))
    visual = config.get('visual_mode') or config.get('visual', 'waveform')
    bg_rgb = _hex_rgb(config.get('bg_color'), (16, 22, 32))
    fg_rgb = _hex_rgb(config.get('fg_color'), (92, 184, 255))
    title_text = str(config.get('title_text') or '')[:120]

    samples_vis, vis_rate = _decode_mono_for_visual(audio_source, rate=22050)
    duration_s = len(samples_vis) / vis_rate
    total_frames = max(1, math.ceil(duration_s * fps))

    base_image = Image.new('RGB', (width, height), bg_rgb)
    cover_path = config.get('cover_image')
    if visual == 'image' and cover_path and Path(cover_path).is_file():
        with Image.open(cover_path) as cover:
            if cover.width * cover.height > 64_000_000:
                raise ValueError('Cover image exceeds pixel budget')
            fitted = ImageOps.contain(cover.convert('RGB'), (width, height))
            x_off = (width - fitted.width) // 2
            y_off = (height - fitted.height) // 2
            base_image.paste(fitted, (x_off, y_off))
    elif title_text:
        draw = ImageDraw.Draw(base_image)
        draw.text((max(24, width // 20), max(24, height // 14)), title_text, fill=fg_rgb)

    base_rgb = np.asarray(base_image, dtype=np.uint8)
    spec_bars = 48
    hanning = np.hanning(1024).astype(np.float32)

    with _open_input(av, audio_source) as a_inp, av.open(str(target), mode='w', format=container_fmt, options=opts) as out:
        a_src = a_inp.streams.audio[0]
        src_rate = a_src.codec_context.sample_rate or 44100
        req_rate = config.get('sample_rate')
        out_rate = int(req_rate) if req_rate else (48000 if a_codec == 'libopus' else min(48000, max(8000, src_rate)))
        if a_codec == 'libopus' and out_rate not in (8000, 12000, 16000, 24000, 48000):
            out_rate = 48000
        req_ch = config.get('channels')
        src_ch = a_src.codec_context.channels or 1
        out_ch = int(req_ch) if req_ch else (1 if src_ch == 1 else 2)
        layout = 'mono' if out_ch == 1 else 'stereo'
        sample_fmt = 's16' if a_codec == 'libopus' else 'fltp'

        v_stream = out.add_stream(v_codec, rate=fps)
        v_stream.width = width
        v_stream.height = height
        v_stream.pix_fmt = 'yuv420p'
        v_stream.time_base = Fraction(1, fps)
        if v_codec == 'libx264':
            v_stream.options = {'crf': '20', 'preset': 'veryfast', 'bf': '0'}
        if config.get('video_bitrate'):
            v_stream.bit_rate = max(64_000, min(50_000_000, int(config['video_bitrate'])))

        a_stream = out.add_stream(a_codec, rate=out_rate)
        a_stream.layout = layout
        bit_rate = int(config['audio_bitrate']) if config.get('audio_bitrate') else int(config.get('bitrate_kbps', 192)) * 1000

        if visual in ('image', 'solid'):
            static_frame = av.VideoFrame.from_ndarray(base_rgb, format='rgb24')
            for idx in range(total_frames):
                frame = static_frame
                frame.pts = idx
                frame.time_base = Fraction(1, fps)
                for pkt in v_stream.encode(frame):
                    out.mux(pkt)
        else:
            win_half = int(0.4 * vis_rate)
            bar_w = max(4, (width - width // 8) // spec_bars)
            gap = max(2, bar_w // 4)
            bar_draw_w = max(2, bar_w - gap)
            start_x = (width - bar_w * spec_bars) // 2
            mid_y = height // 2
            amp_y = int(height * 0.34)
            for idx in range(total_frames):
                center = int((idx + 0.5) / fps * vis_rate)
                canvas = base_image.copy()
                draw = ImageDraw.Draw(canvas)
                if visual == 'waveform':
                    lo = center - win_half
                    hi = center + win_half
                    segment = np.zeros(2 * win_half, dtype=np.float32)
                    src_lo = max(0, lo)
                    src_hi = min(len(samples_vis), hi)
                    if src_hi > src_lo:
                        dst_lo = src_lo - lo
                        segment[dst_lo:dst_lo + (src_hi - src_lo)] = samples_vis[src_lo:src_hi]
                    cols = min(len(segment), max(80, width // 4))
                    if cols > 0:
                        bins = segment[: (len(segment) // cols) * cols].reshape(cols, -1)
                        mins = bins.min(axis=1)
                        maxs = bins.max(axis=1)
                        xs = np.linspace(width * 0.06, width * 0.94, cols)
                        for c_i in range(cols):
                            x = float(xs[c_i])
                            y1 = mid_y - float(maxs[c_i]) * amp_y
                            y2 = mid_y - float(mins[c_i]) * amp_y
                            draw.line((x, min(y1, y2 - 1), x, max(y2, y1 + 1)), fill=fg_rgb, width=2)
                    draw.line((width * 0.5, height * 0.14, width * 0.5, height * 0.86), fill=(255, 255, 255), width=1)
                else:
                    lo = max(0, center - 512)
                    chunk = np.zeros(1024, dtype=np.float32)
                    part = samples_vis[lo:lo + 1024]
                    chunk[:len(part)] = part
                    mag = np.abs(np.fft.rfft(chunk * hanning))
                    db = np.clip((20.0 * np.log10(np.maximum(mag[1:220], 1e-6)) + 70.0) / 70.0, 0.04, 1.0)
                    grouped = db[: (len(db) // spec_bars) * spec_bars].reshape(spec_bars, -1).max(axis=1)
                    base_y = int(height * 0.82)
                    max_h = int(height * 0.62)
                    for b_i, val in enumerate(grouped):
                        x0 = start_x + b_i * bar_w
                        h_px = int(val * max_h)
                        draw.rectangle((x0, base_y - h_px, x0 + bar_draw_w, base_y), fill=fg_rgb)
                vf = av.VideoFrame.from_ndarray(np.asarray(canvas, dtype=np.uint8), format='rgb24')
                vf.pts = idx
                vf.time_base = Fraction(1, fps)
                for pkt in v_stream.encode(vf):
                    out.mux(pkt)

        for pkt in v_stream.encode(None):
            out.mux(pkt)
        _mux_audio_stream(a_inp, a_src, out, a_stream, out_rate=out_rate, layout=layout, sample_fmt=sample_fmt, bit_rate=bit_rate)


def _convert_video_to_video(source, target, config):
    import av

    fmt = config.get('output_format', 'mp4')
    container_fmt, v_codec, a_codec, opts = _container_for_video(fmt)
    audio_override = config.get('audio_override_wav')
    remove_audio = bool(config.get('remove_audio', False))
    target_height = config.get('height')
    target_fps = config.get('fps')
    bit_rate = int(config['audio_bitrate']) if config.get('audio_bitrate') else int(config.get('bitrate_kbps', 192)) * 1000

    with _open_input(av, source) as inp:
        if not inp.streams.video:
            raise ValueError('Input file has no video stream')
        v_src = inp.streams.video[0]
        src_w, src_h = v_src.codec_context.width, v_src.codec_context.height
        if target_height:
            out_h = max(64, min(4096, int(target_height)))
            out_w = max(64, min(4096, int(round(src_w * out_h / max(1, src_h)))))
        else:
            out_w = max(64, min(4096, src_w))
            out_h = max(64, min(4096, src_h))
        out_w -= out_w % 2
        out_h -= out_h % 2
        out_fps = int(target_fps) if target_fps else max(1, min(120, round(float(v_src.average_rate or 30))))

        has_audio = not remove_audio and (bool(audio_override) or bool(inp.streams.audio))
        with av.open(str(target), mode='w', format=container_fmt, options=opts) as out:
            v_stream = out.add_stream(v_codec, rate=out_fps)
            v_stream.width = out_w
            v_stream.height = out_h
            v_stream.pix_fmt = 'yuv420p'
            v_stream.time_base = Fraction(1, 90000)
            if v_codec == 'libx264':
                v_stream.options = {'crf': '20', 'preset': 'veryfast', 'bf': '0'}
            if config.get('video_bitrate'):
                v_stream.bit_rate = max(64_000, min(50_000_000, int(config['video_bitrate'])))

            a_stream = None
            a_inp_ctx = None
            try:
                if has_audio:
                    a_inp_ctx = _open_input(av, audio_override) if audio_override else inp
                    a_src = a_inp_ctx.streams.audio[0]
                    src_rate = a_src.codec_context.sample_rate or 44100
                    req_rate = config.get('sample_rate')
                    out_rate = int(req_rate) if req_rate else (48000 if a_codec == 'libopus' else min(48000, max(8000, src_rate)))
                    if a_codec == 'libopus' and out_rate not in (8000, 12000, 16000, 24000, 48000):
                        out_rate = 48000
                    req_ch = config.get('channels')
                    src_ch = a_src.codec_context.channels or 1
                    out_ch = int(req_ch) if req_ch else (1 if src_ch == 1 else 2)
                    layout = 'mono' if out_ch == 1 else 'stereo'
                    sample_fmt = 's16' if a_codec == 'libopus' else 'fltp'
                    a_stream = out.add_stream(a_codec, rate=out_rate)
                    a_stream.layout = layout
                last_pts = -1
                for frame in inp.decode(v_src):
                    if frame.width != out_w or frame.height != out_h or frame.format.name != 'yuv420p':
                        frame = frame.reformat(width=out_w, height=out_h, format='yuv420p')
                    if frame.pts is not None and v_src.time_base is not None:
                        pts = round(float(frame.pts * v_src.time_base) * 90000)
                    else:
                        pts = last_pts + round(90000 / out_fps)
                    if pts <= last_pts:
                        pts = last_pts + 1
                    last_pts = pts
                    frame.pts = pts
                    frame.time_base = Fraction(1, 90000)
                    for pkt in v_stream.encode(frame):
                        out.mux(pkt)
                for pkt in v_stream.encode(None):
                    out.mux(pkt)
                if a_stream is not None and a_inp_ctx is not None:
                    a_inp_ctx.seek(0)
                    _mux_audio_stream(
                        a_inp_ctx, a_inp_ctx.streams.audio[0], out, a_stream,
                        out_rate=out_rate, layout=layout, sample_fmt=sample_fmt, bit_rate=bit_rate,
                    )
            finally:
                if a_inp_ctx is not None and a_inp_ctx is not inp:
                    a_inp_ctx.close()


def convert_media(source, target, config):
    import av

    source, target = Path(source), Path(target)
    mode = config.get('mode', 'audio_to_audio')
    fmt = str(config.get('output_format', 'wav')).lower()
    audio_override = config.get('audio_override_wav')

    if mode in ('audio_to_audio', 'video_to_audio'):
        if fmt not in SUPPORTED_AUDIO_FORMATS:
            raise ValueError(f'Unsupported audio output format: {fmt}')
        audio_input = Path(audio_override) if audio_override else source
        with _open_input(av, audio_input) as inp:
            if not inp.streams.audio:
                raise ValueError('Input media has no audio stream')
            a_src = inp.streams.audio[0]
            src_rate = a_src.codec_context.sample_rate or 44100
            src_ch = a_src.codec_context.channels or 1
            out_rate = int(config['sample_rate']) if config.get('sample_rate') else src_rate
            if fmt == 'opus' and out_rate not in (8000, 12000, 16000, 24000, 48000):
                out_rate = 48000
            if fmt == 'ogg' and out_rate < 32000:
                out_rate = 44100
            req_ch = int(config['channels']) if config.get('channels') else min(8, max(1, src_ch))
            if fmt in ('mp3', 'ogg', 'opus', 'm4a', 'aac') and req_ch > 2:
                req_ch = 2
            src_layout = getattr(getattr(a_src.codec_context, 'layout', None), 'name', None)
            layout, out_ch = _audio_layout(src_ch, req_ch, src_layout)
            codec_name, sample_fmt, mux_fmt = _codec_for_audio(fmt, config.get('subtype', 'PCM_16'))
            bit_rate = int(config['audio_bitrate']) if config.get('audio_bitrate') else int(config.get('bitrate_kbps', 192)) * 1000
            if fmt == 'ogg' and out_ch == 1:
                bit_rate = min(bit_rate, 128000)
            with av.open(str(target), mode='w', format=mux_fmt) as out:
                a_stream = out.add_stream(codec_name, rate=out_rate)
                a_stream.layout = layout
                _mux_audio_stream(
                    inp, a_src, out, a_stream,
                    out_rate=out_rate, layout=layout, sample_fmt=sample_fmt, bit_rate=bit_rate,
                )
        return {'output': str(target), 'format': fmt}

    if mode == 'audio_to_video':
        if fmt not in SUPPORTED_VIDEO_FORMATS:
            raise ValueError(f'Unsupported video output format: {fmt}')
        audio_input = Path(audio_override) if audio_override else source
        _render_audio_to_video(audio_input, target, config)
        return {'output': str(target), 'format': fmt}

    if mode == 'video_to_video':
        if fmt not in SUPPORTED_VIDEO_FORMATS:
            raise ValueError(f'Unsupported video output format: {fmt}')
        _convert_video_to_video(source, target, config)
        return {'output': str(target), 'format': fmt}

    raise ValueError(f'Unsupported conversion mode: {mode}')


def remux_denoised_audio(source_video, audio_wav, target_video):
    """Replace audio track of a recorded video with denoised PCM WAV while keeping video PTS."""
    import av

    source_video, audio_wav, target_video = Path(source_video), Path(audio_wav), Path(target_video)
    with _open_input(av, source_video) as inp:
        if not inp.streams.video:
            raise ValueError('Recording has no video stream')
        vs = inp.streams.video[0]
        first = next(inp.decode(vs), None)
        if first is None or first.pts is None:
            raise ValueError('Recording has no valid video timestamps')
        first_video = first.pts * first.time_base
        width, height = first.width, first.height
        width -= width % 2
        height -= height % 2
        nominal = vs.average_rate or Fraction(30)

    is_webm = target_video.suffix.lower() == '.webm'
    container_fmt = 'webm' if is_webm else 'mp4'
    v_codec = 'libvpx' if is_webm else 'libx264'
    a_codec = 'libopus' if is_webm else 'aac'
    opts = {} if is_webm else {'movflags': '+faststart'}

    with _open_input(av, source_video) as v_inp, _open_input(av, audio_wav) as a_inp, av.open(str(target_video), mode='w', format=container_fmt, options=opts) as out:
        vs = v_inp.streams.video[0]
        v_out = out.add_stream(v_codec, rate=nominal)
        v_out.width, v_out.height, v_out.pix_fmt = width, height, 'yuv420p'
        v_out.time_base = Fraction(1, 90000)
        if v_codec == 'libx264':
            v_out.options = {'crf': '18', 'preset': 'veryfast', 'bf': '0'}

        a_src = a_inp.streams.audio[0]
        src_rate = a_src.codec_context.sample_rate or 48000
        out_rate = 48000 if a_codec == 'libopus' else src_rate
        out_ch = min(2, max(1, a_src.codec_context.channels or 1))
        layout = 'mono' if out_ch == 1 else 'stereo'
        sample_fmt = 's16' if a_codec == 'libopus' else 'fltp'
        a_out = out.add_stream(a_codec, rate=out_rate)
        a_out.layout = layout

        last_pts = -1
        for frame in v_inp.decode(vs):
            if frame.pts is None or frame.time_base is None:
                continue
            if frame.width != width or frame.height != height or frame.format.name != 'yuv420p':
                frame = frame.reformat(width=width, height=height, format='yuv420p')
            pts = round(float(frame.pts * frame.time_base - first_video) * 90000)
            if pts <= last_pts:
                pts = last_pts + 1
            last_pts = pts
            frame.pts = pts
            frame.time_base = Fraction(1, 90000)
            for pkt in v_out.encode(frame):
                out.mux(pkt)
        for pkt in v_out.encode(None):
            out.mux(pkt)
        _mux_audio_stream(a_inp, a_src, out, a_out, out_rate=out_rate, layout=layout, sample_fmt=sample_fmt, bit_rate=192000)
    return {'output': str(target_video)}


def main(argv=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ptb_worker.source_runtime import prepare_native_import_paths
    prepare_native_import_paths()
    request_path = Path(argv[0] if argv else sys.argv[1])
    request = json.loads(request_path.read_text('utf-8'))
    response = request_path.with_name('response.json')
    try:
        op = request.get('operation')
        if op == 'probe':
            data = probe_media(request['source'])
        elif op == 'to_wav':
            data = to_wav(
                request['source'], request['target'],
                sample_rate=request.get('sample_rate'),
                channels=request.get('channels'),
                subtype=request.get('subtype', 'PCM_16'),
                preserve_bounds=bool(request.get('preserve_bounds', True)),
            )
        elif op == 'convert':
            data = convert_media(request['source'], request['target'], request.get('config', {}))
        elif op == 'remux_denoised_audio':
            data = remux_denoised_audio(request['source'], request['audio_wav'], request['target'])
        else:
            raise ValueError(f'Unknown media operation: {op}')
        payload = {'ok': True, 'data': data}
    except Exception as exc:
        payload = {'ok': False, 'error': str(exc)}
    response.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
