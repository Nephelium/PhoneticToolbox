"""Local M18 adapter for the pinned spectrogram locator and normalized PDF geometry."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import uuid

_STDLIB_SUBPROCESS_RUN = subprocess.run

from .papers import PaperError


def _manifest_sha256(component_id):
    try:
        from ptb_worker.neural_runtime import manifest
        item = next(
            (c for c in manifest().get("components", []) if c.get("id") == component_id),
            None,
        )
        return item["sha256"] if isinstance(item, dict) and isinstance(item.get("sha256"), str) else ""
    except (OSError, ValueError, KeyError, ImportError):
        return ""


WEIGHTS_SHA256 = _manifest_sha256("paper_locator")
POLICY_SHA256 = _manifest_sha256("paper_locator_policy")


def _check_no_links(path):
    from ptb_worker.mfa.components import no_links
    try:
        no_links(path)
    except (ValueError, OSError):
        raise PaperError("语谱图定位组件路径包含不允许的链接或重解析点。") from None


def detect_page(pdf, page):
    local_root = Path(os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share"))
    binding = local_root / "PhoneticToolbox" / "paper-locator" / "5783.json"
    _check_no_links(binding)
    if not binding.is_file():
        raise PaperError("本机尚未配置第 5783 步语谱图定位组件。")
    try:
        config = json.loads(binding.read_text("utf8"))
        if not isinstance(config, dict) or not isinstance(config.get("entry"), str) or not config["entry"]:
            raise ValueError("invalid binding")
        pdf_tool_dirs = config.get("pdf_tool_dirs", [])
        if not isinstance(pdf_tool_dirs, list) or not all(isinstance(d, str) for d in pdf_tool_dirs):
            raise ValueError("invalid tool dirs")
    except (OSError, ValueError, TypeError, KeyError):
        raise PaperError("语谱图定位组件配置无效。") from None
    _check_no_links(config["entry"])
    weights_sha = WEIGHTS_SHA256 or _manifest_sha256("paper_locator")
    policy_sha = POLICY_SHA256 or _manifest_sha256("paper_locator_policy")
    if not weights_sha or not policy_sha:
        raise PaperError("语谱图定位组件清单配置缺失。")
    try:
        from ptb_worker.model_runtime import interpreter
        python, _ = interpreter(fallback=config["python"])
        from ptb_worker.neural_runtime import component
        weights = component("paper_locator", local_path=config["weights"])
        policy = component(
            "paper_locator_policy",
            local_path=config.get("operating_point", str(Path(config["weights"]).with_name("operating-point.json"))),
        )
    except PaperError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise PaperError("语谱图定位运行环境不可用：" + str(exc)) from None
    try:
        with weights.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != weights_sha:
                raise PaperError("语谱图定位权重校验失败。")
    except PaperError:
        raise
    except OSError:
        raise PaperError("语谱图定位权重文件无法读取。") from None
    try:
        policy_raw = policy.read_bytes()
        policy_data = json.loads(policy_raw)
    except (OSError, ValueError):
        raise PaperError("语谱图定位校准配置校验失败。") from None
    if (
        policy != weights.with_name("operating-point.json")
        or hashlib.sha256(policy_raw).hexdigest() != policy_sha
        or not isinstance(policy_data, dict)
        or policy_data.get("weights_sha256") != weights_sha
    ):
        raise PaperError("语谱图定位校准配置校验失败。")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    existing_path = env.get("PATH", "")
    path_parts = [*pdf_tool_dirs, *([existing_path] if existing_path else [])]
    env["PATH"] = os.pathsep.join(path_parts)
    try:
        cmd = [str(python), "-E", "-s", "-B", "-X", "utf8", config["entry"], "batch",
               "--weights", str(weights), "--pdf", str(pdf), "--page", str(page)]
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if subprocess.run is not _STDLIB_SUBPROCESS_RUN:
            result = subprocess.run(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf8",
                errors="replace",
                timeout=180,
                creationflags=creation,
            )
        else:
            from .vocal_tract.process_guard import OwnedJob
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf8",
                errors="replace",
                creationflags=creation,
            )
            job = OwnedJob(proc)
            try:
                stdout, stderr = proc.communicate(timeout=180)
                result = subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
            except BaseException:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                raise
            finally:
                job.close()
    except subprocess.TimeoutExpired:
        raise PaperError("本地语谱图定位超时，请稍后重试。") from None
    except OSError:
        raise PaperError("无法启动本地语谱图定位进程，请检查运行环境。") from None
    if result.returncode:
        message = result.stderr.strip().splitlines()
        raise PaperError("本地语谱图定位失败。" + (message[-1][:350] if message else "请检查定位组件。"))
    try:
        record, = json.loads(result.stdout)
        if record["page"] != page or record["minimum_plot_pixels"] != [64, 44]:
            raise PaperError("本地定位结果的页码或尺寸规则异常。")
        return record["candidates"]
    except PaperError:
        raise
    except (ValueError, KeyError, TypeError):
        raise PaperError("本地定位结果格式无效。") from None


def overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def append_candidates(rows, page, candidates):
    occupied = [row["inner"] for row in rows if row["page"] == page]
    boxes = [c["box"] for c in candidates]
    for i, candidate in enumerate(candidates):
        rect = boxes[i]
        if any(overlaps(rect, other) for other in occupied):
            continue
        x, y, r, b = rect
        corners = [[x, y], [r, y], [r, b], [x, b]]
        refinement = candidate["refinement"]
        mode = "uncertain"
        grid = None
        if refinement["status"] == "suggested":
            points = refinement["corners"]
            xs, ys = zip(*points)
            refined = [min(xs), min(ys), max(xs), max(ys)]
            if all(math.isfinite(v) and 0 <= v <= 1 for v in refined) and not any(
                overlaps(refined, other) for other in occupied + boxes[:i] + boxes[i + 1:]
            ):
                corners, rect = points, refined
                mode = refinement.get("geometry_mode", "uncertain")
                if mode == "curved" and refinement.get("grid_status") == "dense":
                    grid = refinement.get("grid_page")
        occupied.append(rect)
        rows.append(dict(
            uid=uuid.uuid4().hex, page=page, outer=boxes[i], inner=rect,
            corners=corners, detector_box=boxes[i], locator_step=5783,
            geometry_mode=mode, **({"grid_page": grid} if grid is not None else {}),
            duration=None, low=None, high=None, axis=None,
            evidence="本地模型定位，四角可拖动。请按原图刻度填写时长和频率范围。",
        ))


def refresh_candidates(rows, page, candidates, legacy_page):
    if legacy_page:
        # A completed legacy scan may have user removals, calibration or saved audio.
        # Recompute only untouched suggestions that still exist.
        old = [
            r for r in rows if r.get("locator_step") == 5783 and r["page"] == page
            and not any(r.get(k) is not None for k in ("dirty", "wav", "prediction", "duration", "low", "high", "axis"))
        ]
        candidates = [c for c in candidates if any(overlaps(c["box"], r["inner"]) for r in old)]
        replace = [r for r in old if any(overlaps(c["box"], r["inner"]) for c in candidates)]
        rows[:] = [row for row in rows if row not in replace]
    append_candidates(rows, page, candidates)


def grid_crop(image, coordinates, *, mode="L"):
    import numpy as np
    from PIL import Image
    grid = np.asarray(coordinates, dtype=float)
    if grid.shape != (17, 33, 2) or not np.isfinite(grid).all() or grid.min() < 0 or grid.max() > 1:
        raise PaperError("局部网格坐标无效，请调整四角。")
    xy = grid * image.size
    a, b, c, d = xy[:-1, :-1], xy[:-1, 1:], xy[1:, 1:], xy[1:, :-1]

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    if any(np.any(cross(v - u, w - v) <= 0) for u, v, w in ((a, b, c), (b, c, d), (c, d, a), (d, a, b))):
        raise PaperError("局部网格出现折叠，请调整四角。")
    w = max(32, round(np.linalg.norm(np.diff(xy, axis=1), axis=2).sum(1).mean()))
    h = max(16, round(np.linalg.norm(np.diff(xy, axis=0), axis=2).sum(0).mean()))
    factor = min(1.0, 1200 / w, 800 / h)
    w, h = max(32, round(w * factor)), max(16, round(h * factor))
    xs, ys = np.linspace(0, w, 33).round().astype(int), np.linspace(0, h, 17).round().astype(int)
    mesh = [
        ((xs[j], ys[i], xs[j + 1], ys[i + 1]), tuple(xy[[i, i + 1, i + 1, i], [j, j, j + 1, j + 1]].ravel()))
        for i in range(16) for j in range(32)
    ]
    return image.convert(mode).transform((w, h), Image.Transform.MESH, mesh, Image.Resampling.BILINEAR)
