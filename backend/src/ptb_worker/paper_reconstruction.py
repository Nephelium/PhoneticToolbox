"""Paper-reader reconstruction adapters. Scientific kernels remain owned by M09."""

import numpy as np
from phonetic_core.spec2wav.adaptive import GL_MOMENTUM, reconstruct_calibrated
from .m09_parameters import predict


def griffin_lim(gray, calibration, prediction):
    return reconstruct_calibrated(
        gray,
        **calibration,
        min_db=prediction["min_db"],
        max_db=0,
        win_length_ms=prediction["win_length_ms"],
        target_sr=0,
    )


def nspp_magnitude(gray, calibration, prediction):
    """Project the visible band onto the VCTK checkpoint grid."""
    low, high = calibration["freq_start"], calibration["freq_end"]
    if high > 8000:
        raise ValueError("NSPP 16 kHz 权重仅支持最高 8000 Hz。")
    length = round(16000 * (calibration["time_end"] - calibration["time_start"]))
    if length < 160 or length > 480000:
        raise ValueError("NSPP 实验支持 0.01 至 30 秒。")
    # Spectral peak is relative in printed figures. Preserve the observed band
    # and document the fixed scale used to condition the phase estimator.
    raw = (
        np.power(
            10.0,
            -np.flipud(gray).astype(float) / 255 * prediction["dynamic_range_db"] / 20,
        )
        * 16.0
    )
    frequency = (
        np.geomspace if calibration["frequency_axis"] == "log" else np.linspace
    )(low, high, len(raw))
    bins = np.fft.rfftfreq(1024, 1 / 16000)
    by_frequency = np.stack(
        [np.interp(bins, frequency, col, left=0, right=0) for col in raw.T], axis=1
    )
    frame_times = np.arange(length // 80 + 1) * 80
    times = np.linspace(0, length, gray.shape[1])
    amp = np.stack([np.interp(frame_times, times, r) for r in by_frequency]).astype(
        "float32"
    )
    return amp, length


def nspp_waveform(amp, length, gl_iterations=0):
    """Infer phase in the isolated environment; optionally refine it for comparisons."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import subprocess
    import json
    import os

    root = Path(__file__).resolve().parents[3]
    python = root / ".venv/nspp-cuda/Scripts/python.exe"
    folder = root / "output/components/nspp-local"
    if not python.is_file() or not (folder / "NSPP_02100000").is_file():
        raise ValueError("本机未安装 NSPP 实验组件。")
    with TemporaryDirectory(prefix="ptb-nspp-") as tmp:
        scratch = Path(tmp)
        np.save(scratch / "amp.npy", amp)
        command = [
            str(python),
            "-I",
            "-B",
            str(Path(__file__).with_name("paper_nspp_child.py")),
            str(folder),
            tmp,
            str(length),
            str(gl_iterations),
            str(GL_MOMENTUM),
        ]
        try:
            run = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=180,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except subprocess.TimeoutExpired:
            raise ValueError("NSPP 推理超时，请缩短语谱图片段。") from None
        if run.returncode:
            lines = run.stderr.decode(errors="replace").splitlines()
            detail = lines[-1][:220] if lines else f"进程退出码 {run.returncode}"
            raise ValueError("NSPP 推理失败：" + detail)
        if len(run.stdout) > 65536:
            raise ValueError("NSPP 推理元数据超出预算。")
        try:
            meta = json.loads(run.stdout)
        except json.JSONDecodeError:
            raise ValueError("NSPP 推理输出格式无效。") from None
        waveform = np.load(scratch / "wave.npy", allow_pickle=False)
    if waveform.shape != (length,) or not np.isfinite(waveform).all():
        raise ValueError("NSPP 波形无效。")
    return waveform, meta


def nspp(gray, calibration, prediction):
    from phonetic_core.spec2wav.adaptive import auto_gain

    amp, length = nspp_magnitude(gray, calibration, prediction)
    waveform, meta = nspp_waveform(amp, length)
    audio, gain = auto_gain(waveform)
    return dict(
        audio=audio,
        sr=16000,
        metadata=dict(
            phase_method="NSPP VCTK",
            source_window_ms=prediction["win_length_ms"],
            window_ms=20,
            hop_ms=5,
            n_fft=1024,
            amplitude_frontend="visible-band interpolation; relative peak 16",
            **meta,
            **gain,
        ),
    )


def amplitude_aoki_mel(gray,calibration,prediction):
    from .paper_cascade import reconstruct
    return reconstruct(gray,calibration,prediction)


RECONSTRUCTORS = {"griffin_lim": griffin_lim, "nspp": nspp,"amplitude_aoki_mel":amplitude_aoki_mel}


def reconstruct(crop, calibration, backend="griffin_lim", *, window=None, db_range=None, prediction_pixels=None):
    if backend not in RECONSTRUCTORS:
        raise ValueError("尚未安装所选合成模型。")
    from PIL import Image
    pixels = np.asarray(crop, dtype=np.uint8)
    prediction = predict(pixels if prediction_pixels is None else np.asarray(prediction_pixels,dtype=np.uint8), calibration)
    gray = np.asarray(Image.fromarray(pixels).convert('L')) if pixels.ndim==3 else pixels
    from phonetic_core.spec2wav.image_sampling import reduce_image, sampling_metadata
    original_shape = gray.shape
    gray = reduce_image(gray)
    effective = dict(prediction)
    for name, value in (("窗宽", window), ("动态范围", db_range)):
        if value is not None and (type(value) not in (float, int) or not 0 < value <= 160):
            raise ValueError(f"{name}须大于 0 且不超过 160。")
    if window is not None:
        effective["win_length_ms"] = window
    if db_range is not None:
        effective.update(dynamic_range_db=db_range, min_db=-db_range)
    if backend=='amplitude_aoki_mel':
        effective.update(window_known=window is not None,dynamic_known=db_range is not None)
    result = RECONSTRUCTORS[backend](gray, calibration, effective)
    sampling=sampling_metadata(original_shape, gray.shape)
    if sampling:result['metadata'].update(sampling)
    return prediction, result
