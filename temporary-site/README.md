# PhoneticToolbox 官网

静态产品介绍、桌面端与输入法正式下载、网页版公开测试入口、教程播放器与可听小实验页面，不承载计算或文件上传；仅问题反馈表单调用同源 `/api/v1/feedback/`，页尾统计读取同源 `/site-stats.json` 与 `/site-stats-history.json`。

## 维护源与生成文件

- **唯一中文模板**：`content/home.zh-CN.html`（正文不要直接改在生成的 `index.html`、`en/` 或 `ja/` 上）。
- **教程清单（SSOT）**：`content/tutorials.json`，与 `contracts/modules.json` 严格一致；当前上线 17 / 20 个视频频道（含 1 个工具箱介绍 + 16 个模块教程，另 3 个模块标记为录制中；语谱图转音频保留专题与本期教程两集）。
- **方法与引用（SSOT）**：由 `scripts/build_website_expansion.py` 直接读取 `frontend/src/generated/sources.json` 与 `contracts/modules.json` 生成全部 440 条公开来源（不再正则抓取 `registry.ts`）。
- **多语言目录**：`locales/en.json`、`locales/ja.json` 维护英文和日文翻译（含更新小记完整三语正文、本地化 Apple 官方支持链接及 `%s` 参数模板）。
- **样式与脚本**：`site.css`、`site.js`、`site-stats.css/js`、`site-languages.css/js`、`ime-downloads.css/js` 均为可读多行源码；生成文件为 `index.html`、`en/{index.html,site.js,site-stats.js,ime-downloads.js}`、`ja/{index.html,site.js,site-stats.js,ime-downloads.js}`。

## 当前发布版本与入口

- **网页版**：`/app/` 公开测试入口，与桌面端共享中、英、日三语界面。
- **Windows**：3.1.3（x64 免安装版 / 安装版，ARM 架构建议使用免安装版）；下载元数据与校验见 `assets/downloads.json`。
- **macOS**：3.1.1（Apple 芯片，macOS 14+ 测试版，ad hoc 签名）；下载按钮旁提供常显“安装说明”折叠开关，无 JS 时同样可用。
- **国际音标输入法**：0.1.7 测试版（Windows / macOS / iOS / Android），位于首屏统一 `.hero-actions` 动作区。

## 关键架构与资产约定

- **首屏与响应式**：桌面端 `>=1024px` 保持单行 64px 顶栏、统一左对齐 `.hero-actions`、单一黄色主 CTA 与 3 级轻盈层次；平板 `768–1023px` 采用 3×3 连续统网格并居中首屏动作区；移动端 `<=767px` 采用 56px 单行顶栏（品牌 + `Language` + 原生 `<details class="nav-drawer">` 抽屉菜单），叠放截图展示显式缩略图切换条，右下角仅保留不遮挡内容的返回顶部按钮。
- **渐进增强与无障碍**：无 JS 时全部 10 个版本的更新小记、全部 440 条引用目录、macOS 安装说明与移动端菜单均完整可见可读；启用 JS 后自动激活版本标签页与站内小节目录。所有音频、视频与 B 站教程播放器严格互斥。五路语谱图对比提供显式触屏/键盘按钮，无需悬停即可查看，且面板留在原 DOM 位置不搬运节点。
- **性能与字体合规**：
  - 首屏手写标题由 `scripts/build_website_title.py` 从核验母稿 `assets/hero-handwritten-i.png` 裁切透明 64 色 PNG（`hero-lettering-wordmark.png`）与纯矢量黄色波浪 `hero-lettering.svg` 叠合生成（SVG 内零 Base64 位图）。
  - 首屏背景语谱图使用预渲染 `hero-spectrum.webp`/`.png`；34 张工具截图页面内加载 1280px WebP 缩略图（`assets/screens/thumbs/*.webp`），点击灯箱仍加载 2560px 无损原图。
  - 小实验《人是猫》视频经 Web 优化 H.264/AAC（`+faststart`）转码，标签保持 `preload="none"`。
  - 页尾统计首屏仅拉取轻量 `/site-stats.json`，历史曲线 `/site-stats-history.json` 在接近视口或用户交互时懒加载，切回标签页按 30 秒节流刷新。
  - 字体均按 SIL OFL 1.1 合规子集化：`ZCOOLKuaiLe-Regular.ttf` 仅保留站点所需字形；`PTB-IPA-Regular.ttf` 为自 `DoulosSIL-Regular.ttf` 派生并遵循保留字体名条款重命名的 IPA 子集字体，原许可与版权声明保留在 `assets/licenses/` 与字体元数据内。
- **锁定科研音频红线**：`assets/audio/` 下 85 份科研试听 WAV 及 `assets/spectrogram-examples/{basic-gl-baseline.json,three-way-baseline.json,five-way-baseline.json}` 严格锁定，常规构建与优化只验证摘要、不重新生成音频。
- **历史昼夜预览已归档**：原 `day-night-preview.html` 与 `design-preview/` 已移至 `docs/archive/website-day-night-preview/`。

## 常用命令

```powershell
# 本地预览
python -m http.server 8765 --bind 127.0.0.1 --directory temporary-site

# 重建扩展区块（教程 / 440 条引用）与中英日三版
.\.venv\m14\Scripts\python.exe -B -X utf8 scripts/build_website_expansion.py

# 校验三语构建与占位符完整性
.\.venv\m14\Scripts\python.exe -B -X utf8 scripts/build_website_i18n.py --check

# 查看待翻译文案
.\.venv\m14\Scripts\python.exe -B -X utf8 scripts/build_website_i18n.py --inventory

# 校验锁定科研音频基线
.\.venv\m14\Scripts\python.exe -B -X utf8 scripts/website_audio_baseline.py

# 运行官网单元测试与架构/预算门禁
.\.venv\m14\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p "test_website_*.py" -v
.\.venv\m14\Scripts\python.exe -B -X utf8 scripts/check_website_architecture.py --report-baselines

# 运行独立 Chrome 端到端验证
node scripts/verify_website_feedback.cjs
node scripts/verify_website_languages.cjs
node scripts/verify_website.cjs
```

公网只读核对可设 `$env:WEBSITE_ORIGIN='https://www.phonetictoolbox.com/'`；从公网基准同步使用 `scripts/sync_website_from_public.py`（默认仅对比，`--apply` 才写本机，自动剥离生成的多语言顶栏外壳）。获明确部署授权后由 `deployment/temporary-site/publish.py` 打包并校验所有 `.webp`/`.woff2`/CSS `url()`/`srcset` 资源后发布。
