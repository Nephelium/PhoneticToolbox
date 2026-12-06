"""Build a standalone local comparison from the current title concept manifest."""
from pathlib import Path
import base64
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "design" / "website-titles"


def handwritten_preview():
    """Show generated wordmarks on the site's cream, without recreating its buttons."""
    spec = json.loads((OUT / "handwritten.json").read_text("utf-8"))
    cards = []
    for option in spec["options"]:
        raw = (OUT / option["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == option["sha256"]
        encoded = base64.b64encode(raw).decode("ascii")
        cards.append(f'<article class="candidate"><header><b>{option["key"]}</b><h2>{option["name"]}</h2></header><img src="data:image/png;base64,{encoded}" alt="语音学工具箱，{option["name"]}手写方案"></article>')
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>语音学工具箱 · 手写标题对比</title><style>
*{box-sizing:border-box}body{margin:0;color:#271331;background:#fffaf0;font-family:'Microsoft YaHei','PingFang SC',sans-serif}.sheet{max-width:1240px;margin:auto;padding:32px 38px 26px}.intro{display:flex;justify-content:space-between;align-items:end;margin-bottom:24px}.intro small{letter-spacing:.12em;color:#8d7898;font-size:11px}h1{font-size:29px;margin:8px 0 0}.intro p{font-size:12px;color:#796685;margin:0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}.candidate{min-width:0;border:1px solid #e3d4c3;border-radius:24px;background:#fffaf0;padding:20px 22px 10px}.candidate header{display:flex;align-items:center;gap:11px}.candidate b{width:30px;height:30px;border-radius:9px;background:#eee4f6;color:#79578b;display:grid;place-items:center;font-size:14px}.candidate h2{margin:0;font-size:17px;font-weight:600}.candidate img{display:block;width:100%;height:auto}.footer{font-size:11px;color:#87718d;line-height:1.7;margin:20px 0 0}@media(max-width:700px){.sheet{padding:22px 16px}.intro{display:block}.intro p{margin-top:12px}.grid{grid-template-columns:1fr;gap:18px}.candidate{padding:18px 12px 8px}h1{font-size:25px}}
</style><main class="sheet"><div class="intro"><div><small>PHONETICTOOLBOX · HAND LETTERING</small><h1>更质朴一些，更童趣一点</h1></div><p>同一奶油底 · 只设计标题字</p></div><div class="grid">CARDS</div><p class="footer">本轮只比较标题字。官网仍使用原手写标题，下方入口和下载按钮保持现有样式。</p></main></html>'''
    target = OUT / "index.html"
    target.write_text(document.replace("CARDS", "".join(cards)).replace("grid-template-columns:1fr 1fr", "grid-template-columns:repeat(3,minmax(0,1fr))" if len(cards) == 3 else "grid-template-columns:1fr 1fr"), encoding="utf-8")
    print(target)


def main():
    handwritten_preview()


if __name__ == "__main__":
    main()
