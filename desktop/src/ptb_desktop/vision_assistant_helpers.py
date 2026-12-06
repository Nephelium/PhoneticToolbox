"""Helper routines for the visual assistant: manual loading, code scan, locking, and crops."""

import base64
import heapq
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
from urllib.parse import urlsplit
import uuid
import wave

from PIL import Image

from .papers import PaperError

REPARSE_ATTRIBUTE = 0x400
CODE_DIRECTORIES = (
    "frontend/src",
    "backend/src",
    "desktop/src",
    "packages/phonetic_core/src",
    "packages/ptb_node/src",
    "contracts",
)
CODE_SUFFIXES = (".py", ".vue", ".ts", ".json", ".css")
WAV_NAME_RE = re.compile(r"^[0-9a-f]{64}\.wav$")


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def is_reparse_or_link(path):
    p = Path(path)
    if p.is_symlink() or getattr(p, "is_junction", lambda: False)():
        return True
    try:
        info = os.lstat(p)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & REPARSE_ATTRIBUTE)


def ensure_plain_relative(path, root):
    root_abs = Path(root).resolve()
    candidate = Path(path)
    rel = candidate.relative_to(root) if candidate.is_relative_to(root) else None
    if rel is not None:
        cursor = Path(root)
        for part in rel.parts:
            cursor = cursor / part
            if is_reparse_or_link(cursor):
                raise PaperError("资源路径包含不允许的链接或重解析点。")
    elif is_reparse_or_link(candidate):
        raise PaperError("资源路径包含不允许的链接或重解析点。")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_abs):
        raise PaperError("资源路径越界。")
    return resolved


class PaperLock:
    """Cross-platform advisory file lock limited to short JSON state I/O."""

    def __init__(self, path):
        self.path = Path(path)
        self.file = None

    def acquire(self, timeout=120):
        if is_reparse_or_link(self.path.parent) or is_reparse_or_link(self.path):
            raise PaperError("论文状态锁路径无效。")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+b")
        try:
            if self.path.stat().st_size == 0:
                self.file.write(b"0")
                self.file.flush()
            until = time.monotonic() + timeout
            while True:
                try:
                    self._lock_file()
                    return self
                except OSError:
                    if time.monotonic() >= until:
                        raise TimeoutError("论文状态正被其他窗口使用，请稍后重试。") from None
                    time.sleep(0.05)
        except BaseException:
            self.file.close()
            self.file = None
            raise

    def _lock_file(self):
        if sys.platform == "win32":
            import msvcrt
            self.file.seek(0)
            msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_file(self):
        if sys.platform == "win32":
            import msvcrt
            self.file.seek(0)
            msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)

    def close(self):
        if self.file is not None:
            try:
                self._unlock_file()
            except OSError:
                pass
            finally:
                self.file.close()
                self.file = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *args):
        self.close()


def empty_usage():
    return {"total": 0, "calls": 0, "reported": 0}


def add_usage(target, delta):
    for field, value in delta.items():
        target[field] = target.get(field, 0) + value


def request_usage(stats):
    delta = empty_usage() | {"calls": 1}
    if not isinstance(stats, dict):
        return delta

    def count(value):
        return value if type(value) is int and value >= 0 else None

    prompt = count(stats.get("prompt_tokens"))
    output = count(stats.get("completion_tokens"))
    cached = count(stats.get("prompt_cache_hit_tokens"))
    miss = count(stats.get("prompt_cache_miss_tokens"))
    details = stats.get("prompt_tokens_details")
    if cached is None and isinstance(details, dict):
        cached = count(details.get("cached_tokens"))
    if prompt is None and cached is not None and miss is not None:
        prompt = cached + miss
    total = count(stats.get("total_tokens"))
    if total is None and prompt is not None and output is not None:
        total = prompt + output
    if total is not None:
        delta.update(total=total, reported=1)
    if prompt is not None:
        delta.update(input=prompt, inputReported=1)
    if output is not None:
        delta.update(output=output, outputReported=1)
    if cached is not None and prompt is not None and cached <= prompt:
        delta.update(cached=cached, cacheInput=prompt, cacheReported=1)
    return delta


def explanation_text(text, references):
    """Keep source bookkeeping out of the user-facing explanation."""
    text = re.sub(
        r"〔([^〕\n]*)〕",
        lambda match: "" if any(ref in match[1] for ref in references) else match[0],
        text,
    )
    # A provider can echo the old evidence label despite the new instructions.
    # Drop that reporting sentence, retaining the actual explanation around it.
    text = re.sub(
        r"(?:^|(?<=[。！？\n]))[ \t]*(?:\*\*)?依据(?:\*\*)?[：:][^。！？\n]*(?:[。！？]|$)",
        "",
        text,
    )
    return text.strip()


def find_figure(rows, uid):
    row = next((r for r in rows if r.get("uid") == uid), None)
    if row is None:
        raise PaperError("图框已不存在，请重新打开。")
    return row


def validate_wav_path(folder, wav_name):
    if not isinstance(wav_name, str) or not WAV_NAME_RE.fullmatch(wav_name):
        raise PaperError("音频尚未生成或记录无效，请重新合成。")
    wav_path = Path(folder) / wav_name
    if is_reparse_or_link(wav_path) or not wav_path.is_file():
        raise PaperError("音频文件不存在，请重新合成。")
    resolved = wav_path.resolve()
    if not resolved.is_relative_to(Path(folder).resolve()):
        raise PaperError("音频路径无效，请重新合成。")
    return resolved


def resolve_manual_root(manual_dir, root):
    frozen = bool(getattr(sys, "frozen", False))
    candidates = []
    if not frozen and manual_dir is not None:
        candidates.append(Path(manual_dir))
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "frontend" / "dist" / "manual")
    if root is not None:
        candidates.append(Path(root) / "frontend" / "dist" / "manual")
    for base in candidates:
        for manifest_name in ("project.json", "index.json"):
            manifest_path = base / manifest_name
            if manifest_path.is_file() and not is_reparse_or_link(manifest_path):
                return base, manifest_path
    raise PaperError("说明书索引暂不可用，请检查安装完整性。")


def _chapter_sections(data, assets):
    body_obj = data.get("body") if isinstance(data, dict) else None
    if isinstance(body_obj, dict) and isinstance(body_obj.get("content"), list):
        sections, current = [], []
        for node in body_obj["content"]:
            if isinstance(node, dict) and node.get("type") == "heading" and current:
                sections.append(current)
                current = []
            current.append(node)
        sections.append(current)
        parsed = []
        for nodes in sections:
            raw = json.dumps(nodes, ensure_ascii=False)
            body = " ".join(json.loads(x) for x in re.findall(r'"text": ("(?:[^"\\]|\\.)*")', raw))
            ids = re.findall(r'"assetId": "([^"]+)"', raw)
            images = [assets[i] for i in ids if i in assets and assets[i].get("kind") == "image"]
            if body:
                targets = {n.get("attrs", {}).get("assetId"): n.get("attrs", {}).get("id", "") for n in nodes if isinstance(n, dict)}
                section_id = next((n.get("attrs", {}).get("id", "") for n in nodes if isinstance(n, dict) and n.get("type") == "heading"), "")
                parsed.append((body, images, targets, section_id))
        return parsed
    if isinstance(data, dict) and isinstance(data.get("sections"), list):
        parsed = []
        for sec in data["sections"]:
            if isinstance(sec, dict):
                text = sec.get("text") or sec.get("content") or ""
                if isinstance(text, str) and text.strip():
                    parsed.append((re.sub(r"<[^>]+>", " ", text).strip(), [], {}, str(sec.get("id", ""))))
        return parsed
    if isinstance(data, dict):
        text = data.get("text") or data.get("html") or data.get("content") or ""
        if isinstance(text, str) and text.strip():
            return [(re.sub(r"<[^>]+>", " ", text).strip(), [], {}, "")]
    return []


def load_manual_evidence(manual_dir, root, cfg, module, question, terms_fn, encoded_fn):
    base, manifest_path = resolve_manual_root(manual_dir, root)
    try:
        project = json.loads(manifest_path.read_text("utf8"))
    except (OSError, ValueError, TypeError):
        raise PaperError("说明书索引暂不可用，请检查安装完整性。") from None
    if not isinstance(project, dict) or not isinstance(project.get("chapters"), list):
        raise PaperError("说明书索引暂不可用，请检查安装完整性。")
    raw_assets = project.get("assets", [])
    assets = {a["id"]: a for a in (raw_assets if isinstance(raw_assets, list) else []) if isinstance(a, dict) and isinstance(a.get("id"), str)}
    tokens = terms_fn(question)
    choices, read_failures = [], 0
    for ch in project["chapters"]:
        if not isinstance(ch, dict) or not isinstance(ch.get("path"), str):
            continue
        try:
            chapter_path = ensure_plain_relative(base / ch["path"], base)
            data = json.loads(chapter_path.read_text("utf8"))
        except (OSError, ValueError, TypeError, PaperError):
            read_failures += 1
            continue
        title = str(ch.get("title", ""))
        for body, images, targets, section_id in _chapter_sections(data, assets):
            score = len(tokens & terms_fn(body + " " + title)) + (6 if ch.get("moduleId") == module else 0)
            choices.append((score, ch, body, images, targets, section_id))
    if not choices:
        if read_failures:
            raise PaperError("说明书索引暂不可用，请检查安装完整性。")
        raise PaperError("未找到可读取的说明书章节。")
    score, chapter, body, images, targets, section_id = max(choices, key=lambda c: c[0])
    title = str(chapter.get("title", ""))
    if not score:
        raise PaperError("未定位到相关配图，请补充模块或功能名称。")
    local = urlsplit(cfg["url"]).hostname in ("localhost", "127.0.0.1", "::1")
    permitted = [a for a in images if local or a.get("distribution") == "public" or cfg.get("allowScreens")]
    if images and not permitted:
        raise PaperError("本节仅有随附配图。可使用本机视觉端点，或在 AI 助手设置的知识范围中选择全部随附配图。")
    pictures, refs = [], []
    for a in permitted[:3]:
        try:
            img_path = ensure_plain_relative(base / a["path"], base)
            if not img_path.is_file():
                raise OSError("missing manual image")
            with Image.open(img_path) as im:
                im.thumbnail((1500, 1500))
                pictures.append(encoded_fn(im))
        except (OSError, KeyError, TypeError, PaperError):
            raise PaperError("说明书配图暂不可用，请检查安装完整性。") from None
        refs.append(a["id"])
    if section_id:
        refs.append(chapter["id"] + "#" + section_id)
    return chapter, title, body, permitted, pictures, refs, targets, section_id


def scan_code_snippets(root, tokens):
    snippets = []
    root_path = Path(root)
    root_resolved = root_path.resolve()
    for directory in CODE_DIRECTORIES:
        base_dir = root_path / directory
        if not base_dir.is_dir() or is_reparse_or_link(base_dir):
            continue
        for parent, dirs, files in os.walk(base_dir, followlinks=False):
            parent_path = Path(parent)
            dirs[:] = [d for d in dirs if not is_reparse_or_link(parent_path / d)]
            for name in files:
                p = parent_path / name
                if p.suffix not in CODE_SUFFIXES or is_reparse_or_link(p):
                    continue
                try:
                    info = os.lstat(p)
                    if not stat.S_ISREG(info.st_mode) or info.st_size > 900000:
                        continue
                    if not p.resolve().is_relative_to(root_resolved):
                        continue
                    lines = p.read_text("utf8", errors="replace").splitlines()
                except OSError:
                    continue
                for start in range(0, len(lines), 50):
                    chunk = "\n".join(lines[start : start + 50])[:4500]
                    rank = sum(term in chunk.lower() for term in tokens)
                    if rank:
                        match = (rank, str(p.relative_to(root_path)) + f":{start + 1}", chunk)
                        if len(snippets) < 3:
                            heapq.heappush(snippets, match)
                        elif match > snippets[0]:
                            heapq.heapreplace(snippets, match)
    return sorted(snippets, reverse=True)[:3]


def build_evidence_response(result, permitted, pictures, title, refs, targets, section_id, chapter):
    claims = result.get("claims") if isinstance(result, dict) else None
    if not isinstance(claims, list):
        raise PaperError("回答格式无法核对，请重试。")
    available_images = {
        asset["id"]: {"src": img, "caption": asset.get("caption") or "操作示意图"}
        for asset, img in zip(permitted[:3], pictures)
    }
    cited, shown, blocks, supported = set(), set(), [], []
    allowed_refs = [title, *refs]
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        citations = claim.get("sources")
        if (
            isinstance(claim.get("text"), str)
            and isinstance(citations, list)
            and citations
            and all(ref in allowed_refs for ref in citations)
        ):
            text = explanation_text(claim["text"], allowed_refs)
            if not text:
                continue
            cited.update(citations)
            supported.append(text)
            # Older endpoints may omit images; retain their cited illustrations.
            requested = claim.get("images", citations)
            illustrations = []
            if isinstance(requested, list):
                for ref in requested:
                    if isinstance(ref, str) and ref in citations and ref in available_images and ref not in shown:
                        illustrations.append(available_images[ref])
                        shown.add(ref)
            blocks.append(dict(text=text, images=illustrations))
    answer = "\n\n".join(supported) or "暂时还没找到这项操作的具体说明。可以补充一下工具名称或想完成的事情，再一起看看。"
    return dict(
        answer=answer,
        chapter=chapter["id"],
        title=title,
        refs=refs,
        blocks=blocks,
        images=[image for block in blocks for image in block["images"]],
        figure=next((targets[a["id"]] for a in permitted[:3] if a["id"] in cited and targets.get(a["id"])), section_id),
    )


def extract_figure_crops(snap, a, page_call, box_fn):
    rect = box_fn(a["inner"])
    corners = a.get("corners")
    if corners is not None and (
        not isinstance(corners, list)
        or len(corners) != 4
        or not all(
            isinstance(p, list) and len(p) == 2 and all(type(v) in (int, float) and 0 <= v <= 1 for v in p)
            for p in corners
        )
    ):
        raise PaperError("四角坐标无效。")
    same_geometry = corners == snap.get("corners") and rect == snap["inner"]
    if snap.get("api_candidate") is not None and snap.get("grid_page") is None:
        from .paper_vision import bounds as point_bounds, local_points
        area = point_bounds(corners) if corners is not None else rect
        area = [min(area[0], rect[0]), min(area[1], rect[1]), max(area[2], rect[2]), max(area[3], rect[3])]
        page = page_call({"width": 2400, "region": box_fn(area)})
        region = page["region"]
        local_rect = local_points([[rect[0], rect[1]], [rect[2], rect[3]]], region)
        rect = [*local_rect[0], *local_rect[1]]
        corners = local_points(corners, region) if corners is not None else None
    else:
        page = page_call(2400)
    with Image.open(io.BytesIO(base64.b64decode(page["image"].split(",")[1]))) as im:
        if snap.get("grid_page") is not None and same_geometry:
            from .paper_locator import grid_crop
            crop = grid_crop(im, snap["grid_page"])
            rgb_crop = grid_crop(im, snap["grid_page"], mode="RGB")
        elif corners is None or (same_geometry and snap.get("geometry_mode") == "rectangular"):
            crop_box = tuple(round(v * (im.height if i % 2 else im.width)) for i, v in enumerate(rect))
            crop = im.convert("L").crop(crop_box)
            rgb_crop = im.convert("RGB").crop(crop_box)
        else:
            import numpy as np
            from phonetic_core.spec2wav.editing import rectify, rectify_rgb
            left, top = map(min, zip(*corners))
            right, bottom = map(max, zip(*corners))
            bounds = (math.floor(left * im.width), math.floor(top * im.height), math.ceil(right * im.width), math.ceil(bottom * im.height))
            tile = im.crop(bounds).convert("RGB")
            gray_tile = im.crop(bounds).convert("L")
            if min(tile.size) < 2:
                raise PaperError("裁区太小。")
            points = [dict(x=(x * im.width - bounds[0]) / tile.width, y=(y * im.height - bounds[1]) / tile.height) for x, y in corners]
            tile.thumbnail((1000, 950))
            gray_tile.thumbnail((1000, 950))
            try:
                crop = Image.fromarray(rectify(np.asarray(gray_tile), points))
                rgb_crop = Image.fromarray(rectify_rgb(np.asarray(tile), points))
            except ValueError:
                raise PaperError("请调整四角，使裁区为有效凸四边形。") from None
        crop.thumbnail((1200, 800))
        rgb_crop.thumbnail((1200, 800))
    return crop, rgb_crop


def validate_reconstruction_params(a, crop):
    params = dict(time_start=0.0, time_end=a["duration"], freq_start=a["low"], freq_end=a["high"], frequency_axis=a["axis"])
    if not (
        type(a["duration"]) in (int, float)
        and 0 < a["duration"] <= 30
        and type(a["low"]) in (int, float)
        and type(a["high"]) in (int, float)
        and 0 <= a["low"] < a["high"] <= 48000
        and a["axis"] in ("linear", "log")
        and (a["axis"] != "log" or a["low"] > 0)
    ):
        raise PaperError("请补齐时长（0–30 秒）、有效频带和轴类型。")
    if min(crop.size) < 2:
        raise PaperError("裁区太小，请调整边界。")
    return params


def encode_wav_bytes(audio, sr):
    import numpy as np
    wav = io.BytesIO()
    with wave.open(wav, "wb") as out:
        out.setparams((1, 2, sr, 0, "NONE", ""))
        out.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return wav.getvalue()
