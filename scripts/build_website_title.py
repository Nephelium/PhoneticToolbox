"""Compose cropped transparent wordmark assets and pure-vector SVG yellow underline from the master."""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import struct
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def underline_path(underline):
    """Smooth both edges of a pressure-varying pen stroke, with rounded ends."""
    points = underline["points"]
    assert len(points) >= 4
    assert all(p[2] > 0 for p in points)
    assert all(a[0] < b[0] for a, b in zip(points, points[1:]))

    def curves(edge):
        parts = []
        for i, (start, end) in enumerate(zip(edge, edge[1:])):
            previous, following = edge[max(0, i - 1)], edge[min(len(edge) - 1, i + 2)]
            c1 = [start[j] + (end[j] - previous[j]) / 6 for j in range(2)]
            c2 = [end[j] - (following[j] - start[j]) / 6 for j in range(2)]
            parts.append("C" + " ".join(f"{v:.3f}" for p in [c1, c2, end] for v in p))
        return " ".join(parts)

    upper = [[x, y - width / 2] for x, y, width in points]
    lower = [[x, y + width / 2] for x, y, width in reversed(points)]
    first, last = points[0], points[-1]
    return (
        f"M{upper[0][0]} {upper[0][1]} "
        + curves(upper)
        + f" Q{last[0] + last[2] / 2} {last[1]} {lower[0][0]} {lower[0][1]} "
        + curves(lower)
        + f" Q{first[0] - first[2] / 2} {first[1]} {upper[0][0]} {upper[0][1]} Z"
    )


def crop_transparent_wordmark(raw: bytes, view_box: list[int]) -> Image.Image:
    """Crop the verified master to view_box and key the uniform warm paper background to clean alpha."""
    x0, y0, w, h = view_box
    img = Image.open(io.BytesIO(raw)).convert("RGB").crop((x0, y0, x0 + w, y0 + h))
    # Sample background cream color from crop corners.
    bg_r, bg_g, bg_b = img.getpixel((0, 0))
    rgba = Image.new("RGBA", (w, h))
    src = img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata()
    out = []
    # Smooth alpha ramp from background cream to dark purple ink preserves anti-aliased edges.
    for r, g, b in src:
        dist = max(bg_r - r, bg_g - g, bg_b - b, 0)
        if dist <= 10:
            out.append((r, g, b, 0))
        elif dist >= 145:
            out.append((r, g, b, 255))
        else:
            alpha = int(round((dist - 10) / 135 * 255))
            # Un-premultiply color against background cream so edges do not halo on any light paper.
            a = alpha / 255.0
            ur = max(0, min(255, int(round((r - bg_r * (1.0 - a)) / a))))
            ug = max(0, min(255, int(round((g - bg_g * (1.0 - a)) / a))))
            ub = max(0, min(255, int(round((b - bg_b * (1.0 - a)) / a))))
            out.append((ur, ug, ub, alpha))
    rgba.putdata(out)
    return rgba


def build_title(assets=ROOT / "temporary-site/assets", *, check=False):
    spec = json.loads((assets / "hero-lettering-source.json").read_text("utf-8"))
    assert spec["schema"] == "ptb-website-title/1"
    source = spec["source_image"]
    path = assets / source["file"]
    assert path.resolve().is_relative_to(assets.resolve())
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source["sha256"], "Selected lettering pixels changed"
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", raw[16:24]) == (source["width"], source["height"])

    width, height = spec["display_size"]
    vb = spec["view_box"]
    view_box = " ".join(str(v) for v in vb)
    underline = spec["underline"]
    text = html.escape(spec["text"], quote=True)

    # Pure vector SVG underline (~1.1 KB, zero embedded Base64 raster).
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="{view_box}" aria-hidden="true">'
        f'<title>{text} · 手写波浪下划线</title>'
        f'<path id="hero-underline" d="{underline_path(underline)}" '
        f'fill="{underline["color"]}"/></svg>\n'
    ).encode("utf-8")

    cropped = crop_transparent_wordmark(raw, vb)
    png_buf = io.BytesIO()
    cropped.quantize(colors=64, method=Image.Quantize.FASTOCTREE).save(png_buf, format="PNG", optimize=True)
    png_bytes = png_buf.getvalue()

    record = {
        "file": "hero-lettering.svg",
        "wordmark_png": "hero-lettering-wordmark.png",
        "source": "Cropped transparent 64-color quantized wordmark PNG derived from user-selected master I + pure vector SVG hand-drawn yellow wave; zero Base64 raster embedded in SVG",
        "source_image": source["file"],
        "source_sha256": source["sha256"],
        "recipe": "hero-lettering-source.json",
        "sha256": hashlib.sha256(svg).hexdigest(),
        "wordmark_png_sha256": hashlib.sha256(png_bytes).hexdigest(),
    }
    provenance = json.loads((assets / "provenance.json").read_text("utf-8"))
    if check:
        assert (assets / "hero-lettering.svg").read_bytes() == svg
        assert (assets / "hero-lettering-wordmark.png").read_bytes() == png_bytes
        assert provenance["hero_lettering"] == record
    else:
        (assets / "hero-lettering.svg").write_bytes(svg)
        (assets / "hero-lettering-wordmark.png").write_bytes(png_bytes)
        provenance["hero_lettering"] = record
        (assets / "provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build_title(check=args.check), ensure_ascii=False))
