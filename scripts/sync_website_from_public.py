"""Reconcile the local landing page with its explicitly selected public baseline.

Read-only by default. --apply adopts public, same-origin static files locally,
retains changed local text in the receipt directory, and never publishes files.
"""
from __future__ import annotations

import argparse
import hashlib
from http.client import IncompleteRead
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.error import URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "temporary-site"
TEMPLATE = SITE / "content/home.zh-CN.html"
ORIGIN = "https://www.phonetictoolbox.com/"
PREFIX = re.compile(r"/site-releases/[A-Za-z0-9_-]+/")
MAINTAINED_TOPLEVEL = {
    "site.css",
    "site.js",
    "ime-downloads.css",
    "ime-downloads.js",
    "site-stats.css",
    "site-stats.js",
    "site-languages.css",
    "site-languages.js",
}


def normalize_names(text: str) -> str:
    text = PREFIX.sub("", text)
    text = re.sub(
        r"((?:site|site-languages|ime-downloads|site-stats)\.(?:css|js))\?v=[0-9a-f]{8,16}",
        r"\1",
        text,
    )
    return text


def strip_generated_language_shell(html_text: str) -> str:
    """Unwrap generated multilingual controls so imported public HTML matches content/home.zh-CN.html."""
    html_text = re.sub(
        r'<link rel="stylesheet" href="site-languages\.css(?:\?v=[0-9a-f]+)?">\s*',
        "",
        html_text,
    )
    html_text = re.sub(
        r'<script src="site-languages\.js(?:\?v=[0-9a-f]+)?" defer></script>\s*',
        "",
        html_text,
    )
    html_text = re.sub(
        r'<link rel="alternate" hreflang="[^"]+" href="[^"]+">\s*',
        "",
        html_text,
    )
    marker = '</nav><div class="header-actions">'
    start = html_text.find(marker)
    if start != -1:
        body_start = start + len(marker)
        depth = 1
        end = -1
        for m in re.finditer(r"</?div\b[^>]*>", html_text[body_start:], re.I):
            depth += -1 if m.group(0).startswith("</") else 1
            if depth == 0:
                end = body_start + m.end()
                break
        if end != -1:
            inner = html_text[body_start:end - len("</div>")]
            github_match = re.search(r'<a class="header-github\b[\s\S]*?</a>', inner)
            if github_match:
                html_text = html_text[:start] + github_match.group(0) + "</nav>" + html_text[end:]
    return html_text


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "PTB-Website-Baseline/1"}), timeout=30) as response:
                if urlsplit(response.url).netloc != urlsplit(ORIGIN).netloc:
                    raise ValueError("Public baseline redirected outside the selected website")
                return response.read()
        except (IncompleteRead, URLError, TimeoutError):
            if attempt == 2:
                raise
    raise RuntimeError("Unreachable fetch retry end")


def local_name(url: str) -> str | None:
    parts = urlsplit(url)
    if parts.netloc != urlsplit(ORIGIN).netloc:
        return None
    path = normalize_names(parts.path).lstrip("/")
    if path.startswith("assets/") or path in MAINTAINED_TOPLEVEL:
        if ".." in Path(path).parts or not path.isascii():
            raise ValueError("Unexpected public asset path")
        return path
    return None


class References(HTMLParser):
    def __init__(self, base: str):
        super().__init__()
        self.base, self.urls = base, []

    def handle_starttag(self, tag: str, attrs):
        for key, value in attrs:
            if not value:
                continue
            if key in {"src", "href", "poster"}:
                url = urljoin(self.base, value)
                if local_name(url):
                    self.urls.append(url)
                elif PREFIX.search(urlsplit(url).path) and tag in {"script", "link"}:
                    raise ValueError(f"Map the new public stylesheet/script to its maintained filename first: {url}")
            elif key == "srcset":
                for part in value.split(","):
                    tokens = part.strip().split()
                    if not tokens:
                        continue
                    url = urljoin(self.base, tokens[0])
                    if local_name(url):
                        self.urls.append(url)


def normalized(data: bytes, *, strip_language_shell: bool = False) -> bytes:
    text = normalize_names(data.decode("utf-8"))
    if strip_language_shell:
        text = strip_generated_language_shell(text)
    return text.encode("utf-8")


def collect():
    raw = fetch(ORIGIN)
    raw_text = raw.decode("utf-8")
    parser = References(ORIGIN)
    parser.feed(raw_text)
    public, urls = {"index.html": raw}, {}
    pending = list(parser.urls)
    if not PREFIX.search(raw_text):
        raise ValueError("Expected a versioned public landing page")
    # A reused asset directory may contain older, unreferenced downloads.json.
    # Validate the maintained metadata against actual homepage links instead.
    downloads = json.loads((SITE / "assets/downloads.json").read_text("utf-8"))
    stable = json.loads(fetch(urljoin(ORIGIN, "releases/windows-x64/stable/latest.json")))
    if stable["version"] != downloads["version"]:
        raise ValueError("Local download metadata differs from the current stable channel")
    for file in downloads["files"]:
        if not file.endswith(".exe"):
            continue
        if f'/releases/windows-x64/{downloads["version"]}/{file}' not in raw_text:
            raise ValueError("Local Windows download identity differs from the public homepage")
    if downloads.get("macos", {}).get("url") not in raw_text:
        raise ValueError("Local macOS download identity differs from the public homepage")
    while pending:
        url = pending.pop(0)
        name = local_name(url)
        if name in public:
            continue
        data = fetch(url)
        public[name], urls[name] = data, url
        if name.endswith(".css"):
            for value in re.findall(r"url\(['\"]?([^)'\"\s]+)", data.decode("utf-8")):
                resolved = urljoin(url, value)
                if local_name(resolved):
                    pending.append(resolved)
    if fetch(ORIGIN) != raw:
        raise RuntimeError("Public homepage changed during collection; retry against a fresh baseline")
    norm_files = {}
    for name, data in public.items():
        if Path(name).suffix in {".html", ".css", ".js"}:
            norm_files[name] = normalized(data, strip_language_shell=(name == "index.html" and TEMPLATE.exists()))
        else:
            norm_files[name] = data
    return norm_files, public, urls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "output/validation/website/public-baseline")
    args = parser.parse_args()
    files, public, urls = collect()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "public-index.html").write_bytes(public["index.html"])
    rows = []
    for name, data in sorted(files.items()):
        target = TEMPLATE if name == "index.html" and TEMPLATE.exists() else SITE / name
        if not target.resolve().is_relative_to(SITE.resolve()) or target.is_symlink():
            raise ValueError(f"Unsafe local target: {name}")
        before = target.read_bytes() if target.exists() else None
        changed = before != data
        row = dict(
            path=name,
            public_url=urls.get(name, ORIGIN),
            public_sha256=sha(public[name]),
            normalized_sha256=sha(data),
            before_sha256=sha(before) if before is not None else None,
            changed=changed,
            bytes=len(data),
            local_target=target.relative_to(ROOT).as_posix(),
        )
        # Scientific listening assets are checked, never silently replaced.
        if changed and target.suffix == ".wav" and before is not None:
            raise ValueError(f"Public WAV differs from the local scientific baseline: {name}")
        rows.append(row)
    for row in rows:
        name = row["path"]
        target, data = ROOT / row["local_target"], files[name]
        before = target.read_bytes() if target.exists() else None
        if args.apply and row["changed"]:
            if before is not None:
                receipt = args.out / "local-before" / name
                receipt.parent.mkdir(parents=True, exist_ok=True)
                if not receipt.exists():
                    receipt.write_bytes(before)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + ".baseline-tmp")
            temp.write_bytes(data)
            temp.replace(target)
    result = dict(
        origin=ORIGIN,
        applied=args.apply,
        files=len(rows),
        changed=sum(r["changed"] for r in rows),
        public_index_sha256=sha(public["index.html"]),
        entries=rows,
    )
    (args.out / ("applied.json" if args.apply else "comparison.json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in result.items() if k != "entries"}, ensure_ascii=False))
    print(json.dumps([r["path"] for r in rows if r["changed"]], ensure_ascii=False))


if __name__ == "__main__":
    main()
