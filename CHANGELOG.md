# 更新记录

本文件记录每次实际修改，供后续 Release 说明和应用自动更新日志整理使用。未发布条目对应当前源码或混合任务中尚未纳入成品的范围，发布时按冻结成品的实际内容归入版本。用户可见更新说明与开发修改记录分别列出。

> 历史版本（3.1.2 及以前）已归档至 [docs/archive/CHANGELOG-pre-3.1.3.md](docs/archive/CHANGELOG-pre-3.1.3.md)。

## 未发布

### 2026-12-08 · 官网「工具箱的日常」统计板块视觉重设计、平滑曲线与动态 Y 轴缩放

- **用户可见更新**：
  - **重构官网「工具箱的日常」排版与视觉细节**：将原本与数字重叠的绘图区拆分为独立的暖白内嵌图窗（`chart-stage`，桌面高度 `212px`），配齐四项指标图标、状态角标、选中时段变化胶囊（`+Δ`）、分段式时间胶囊切换条（最近 24 小时 / 最近 7 天 / 最近 30 天 / 全部记录）、防遮挡磨砂悬浮读数卡片以及统一底部时间轴条；卡片图例改为可点按胶囊并移至大数字右侧对齐，支持单条曲线聚焦对比与悬停高亮。
  - **平滑连续曲线**：将原折线阶梯（`H/V`）改为平台中点化简、自适应分箱合并与 Fritsch–Carlson 单调三次 Hermite 样条（`C` 贝塞尔命令），保留真实采样缺口并在悬停/键盘浏览时保持原始整点数值不变。
  - **按选中时段自适应 `[min, max]` Y 轴并守护恒定序列**：Y 轴上下界随所选时段与可见/聚焦曲线的真实最小值到最大值动态缩放，附带左栏极值刻度；当数值恒定（`min === max`）或仅单点时自动居中绘制平线（`y = 92`），避免零除错误或异常坐标。
- **开发修改记录**：
  - 按 `ime-downloads.{css,js}` 模块化方式将统计样式与脚本独立拆分为 `temporary-site/site-stats.css` 与 `temporary-site/site-stats.js`，从 `temporary-site/site.css` 与 `temporary-site/site.js` 移出旧统计代码；同步接入 `scripts/build_website_i18n.py`、`scripts/sync_website_from_public.py`、`deployment/temporary-site/publish.py`、`scripts/check_website_architecture.py`、`contracts/website-asset-budget.json` 与 `tests/test_website_i18n.py`。
  - 更新 `temporary-site/content/home.zh-CN.html`（`stats-chart-summary` 右置图例容器及 `0 0 480 184` 视图框）、`temporary-site/locales/{en,ja}.json`、`temporary-site/README.md` 并重建三语产物 `temporary-site/{index.html,en/,ja/}`；在 `scripts/verify_website.cjs` 增补平滑贝塞尔命令（无 `H` 阶梯）、无 `NaN`/`Infinity`、时段动态 `[min, max]`、恒定序列居中安全、图例单线聚焦、四端宽度头图不重叠、桌面端图例右置与图窗高度以及图标 SVG 隔离校验。
  - 涉及文件：`temporary-site/{content/home.zh-CN.html,site-stats.css,site-stats.js,site.css,site.js,locales/{en,ja}.json,README.md,index.html,en/,ja/}`、`scripts/{build_website_i18n.py,check_website_architecture.py,sync_website_from_public.py,verify_website.cjs}`、`deployment/temporary-site/publish.py`、`contracts/website-asset-budget.json`、`tests/test_website_i18n.py`、`CHANGELOG.md`、`docs/plans/task-ledger.json`。
- **验证与未完成项**：`scripts/build_website_i18n.py --check`、`scripts/check_website_architecture.py`（0 违规、0 死 CSS）、`scripts/validate_docs.py`（0 错误）、全量官网门禁 `scripts/run_quality_gate.py --scope website --mode full`（**4/4**：`check_website_architecture`、`website_unit_tests`、`verify_website`、`verify_website_languages` 全部通过）以及读取真实线上统计数据的 Chromium 多时段与交互截图核验全部通过；已通过 `deployment/temporary-site/publish.py --apply` 原子上线三语官网 `r551939ac9dc14b7a`（251 文件，`index_sha256: 55120a9b8fefd7045003086da19f57226adef9be319a6c9b59792526148bc5f5`，回执 `output/validation/website/website-ffde662766b144cba900b01dcfbd5587`；`papers_catalog_unchanged: true`、`feedback_pid_unchanged: true`、`nginx_configuration_changed: false`），公网 7 项核心资源 HTTPS 回读（`/`、`/en/`、`/ja/` 与四份 `site-stats` 资源）全部 HTTP 200 且字节/SHA-256 与清单一致，`WEBSITE_ORIGIN=https://www.phonetictoolbox.com/ node scripts/verify_website_languages.cjs`（回执 `output/validation/website/languages-1796750861717`）与 `scripts/sync_website_from_public.py` 只读基线核对（186 文件、0 差异）全部通过，随后经文档与快速官网门禁核验并随本批改动提交推送至 `origin/main`。未验证项：未在 Safari 及实体移动设备上验收。

### 2026-12-07 · 公告、3.2.0 更新说明、三语官网与 GitHub Release 的 VoxFigura 链接改用官网直达入口

- **用户可见更新**：
  - **公告与三语更新说明中的 VoxFigura 链接改用官方直达网址**：将应用内全量公告（`voxfigura-1-0-0-launched`）、官网首次访问弹窗（`#voxfigura-popup`）、中/英/日三语 `release/notes/3.2.0{,.en,.ja}.md`、自动更新清单 `notesByLocale`、三语官网 `#release-panel-320` 与 GitHub Release `v3.2.0` 正文中的知乎黑客松页面链接统一改为 `https://www.phonetictoolbox.com/voxfigura/`，打开即可直接使用网页版或下载桌面端。
  - **已看过弹窗的用户不再重复弹出**：保留原有公告标识 `voxfigura-1-0-0-launched` 与官网本地记忆键 `ptb-voxfigura-popup-seen-v1`，已读或已关闭过弹窗的桌面与网页访客不会再次被自动弹窗打扰。
- **开发修改记录**：
  - 更新 `deployment/announcements/public.json`、`release/notes/3.2.0{,.en,.ja}.md`、`temporary-site/{content/home.zh-CN.html,locales/{en,ja}.json}`，运行 `scripts/build_website_i18n.py` 重建三语首页 `temporary-site/{index.html,en/index.html,ja/index.html}`，未修改 `ptb-voxfigura-popup-seen-v1` 及公告 `id`。
  - 同步更新 `tests/test_announcements_publication.py`、`frontend/tests/audit-fixes-20261205.test.ts` 与 `scripts/{verify_website.cjs,verify_website_languages.cjs}`，随后补发线上公告、3.2.0 更新清单、官网与 GitHub Release `v3.2.0` 并更新回执与三端验证结果。
- **验证与未完成项**：`scripts/build_website_i18n.py --check`、`scripts/check_website_architecture.py`（0 违规、0 死 CSS）、`pytest tests/test_announcements_publication.py`（14/14）以及全范围统一门禁 `scripts/run_quality_gate.py --scope all --mode full`（**15/15**）通过；随后已将公告 `v1.json`（`sha256: cdd252441bf50ec26b93f03febb5993a61f941a3ad57e8d5d4d9f0a4288c5cb2`，回执 `output/validation/announcements/publish-voxfigura-direct-20261207.json`）、`stable/latest.json`（`d2ad4164...`）、`preview/latest.json`（`58a642d6...`）、三语官网 `r106eea7ece5e0d6f`（`index_sha256: 5dd75456...`，回执 `output/validation/website/website-700dd6fe31e34b549a546190ffadd3a1`）及 GitHub Release `v3.2.0` 正文全部上线，公网 `WEBSITE_ORIGIN` 三语验证、公告/清单 HTTPS 回读与 `gh release view v3.2.0` 通过（已归档的不可变目录 `releases/windows-x64/3.2.0/ptb-release.json` 依 `deployment/publish_release.py` 规则保持原样不变），已同步推送至 `origin/main`。

## 3.2.0 · 2026-12-06

> 用户可见完整更新说明已定稿于 [release/notes/3.2.0.md](release/notes/3.2.0.md)（含三语 `.en.md` / `.ja.md`），Windows x64 成品及上线验收见 [3.2.0 发布验收记录](docs/testing/release-3.2.0.md)。本节同时归档自 `3.1.3` 以来纳入 `3.2.0` 冻结成品与官网同步的全部开发与发布记录。

### 2026-12-06 · 3.2.0 Windows 正式上线、三语官网 3.2.0 切换与 VoxFigura 全四指标曲线对齐（`r64aaeefaf6b07368`）

- **用户可见更新**：
  - **PhoneticToolbox 3.2.0 Windows x64 正式上线**：官网下载入口、自动更新清单（`stable`/`preview`，附中/英/日三语 `notesByLocale`）与 GitHub Release `v3.2.0` 切换至 `3.2.0` 稳定版，移除首页更新日志「敬请期待」预览提示。
  - **「工具箱的日常」四卡全面纳入 VoxFigura 数据并补齐 Star 真实历史曲线**：新增 VoxFigura 网页版使用（`/voxfigura/app/`）与 GitHub Star 实时及历史双曲线展示；使用 GitHub Stargazers API 真实 `starred_at` 时间戳一次回填 VoxFigura 全部 53 条历史 Star 记录，消除曲线右侧单点叠加问题；同时将 VoxFigura 累计下载曲线起点对齐至接入 GitHub Releases 观测时刻（`2026-12-05 07:14`），消除局部直链跳变与无下载时段的锯齿断续。
- **开发修改记录**：
  - 使用 `release/localize_update_manifest.py` 生成 3.2.0 更新清单与 `SHA256SUMS`，经 `deployment/publish_release.py --derive-stored-zips` 上传并实测校验 7 个公网 URL（`HTTP 200`）。
  - 在 `deployment/temporary-site/collect_stats.py` 扩展 `VF_STAR_REPO`、`/voxfigura/app/` 增量访问日志采集、`align_voxfigura_history()`、`backfill_vf_stars()`（支持 `--backfill-vf-stars-file` 一次性精确导入）与 `combined_voxfigura_history()` 空值/起点边界守护，并在 `deployment/temporary-site/test_stats.py` 新增回归测试（20/20 通过）；更新线上收集器至 `collector_sha256: 742ee69dc16e4a0abf02133110bef7dbfed0c8475aa91938b25319336505ee64` 并完成 53 条 Star 回填（2,879 点，0 负跳变，近 48h 0 断档）。
  - 切换 `temporary-site/{assets/downloads.json,content/home.zh-CN.html,locales/en.json,locales/ja.json,site.css,site.js}` 至 `3.2.0` 稳定版与四卡 9 曲线（`site.js` 压缩缩进至 `44,953` B ≤ `45,000` B，`site.css` `85,305` B ≤ `85,917` B，0 死 CSS），更新 `scripts/{verify_website.cjs,verify_website_languages.cjs}` 并原子上线 `r64aaeefaf6b07368`；补齐 `.gitignore` 5 条非源码官网媒体排除规则。
  - 涉及文件：`deployment/temporary-site/{collect_stats.py,test_stats.py}`、`temporary-site/{assets/downloads.json,content/home.zh-CN.html,locales/{en,ja}.json,site.css,site.js,index.html,en/,ja/}`、`scripts/{verify_website.cjs,verify_website_languages.cjs}`、`.gitignore`、`CHANGELOG.md`、`docs/{project-status.md,plans/task-ledger.json,testing/release-3.2.0.md}`。
- **验证与未完成项**：`test_stats.py` 20/20 通过，官网 `WEBSITE_ORIGIN` 三语公网验证与无头 Chromium 中文首页 24h / 7d / 全部记录实拍复核通过，全范围统一门禁 `scripts/run_quality_gate.py --scope all --mode full` 通过，Git 提交推送至 `origin/main` 并创建 GitHub Release `v3.2.0`。未验证项：`/app/` 线上版仍维持 `3.1.3` 待后续单独升级；井井明确豁免本次 3.2.0 `PACKAGING_RULES.md` 第 6 节长路径安装卸载/换版/可见 GPU 对照测试。

### 2026-12-06 · 官网实时统计曲线竞态修复、VoxFigura/合平台统计恢复与首页按钮视觉统一（`r918bb9f76c0653dc`）

- **用户可见更新**：
  - **修复官网「工具箱的日常」四张统计曲线卡在“等待真实统计记录”的问题**：当访问者在初始 `/site-stats.json` 请求尚未完成前即滚动、悬停或聚焦统计区块时，历史采样请求会先记入待执行队列并在主请求结束后自动续发，同时放宽跨分钟更新瞬间的时间戳重试策略，确保进入统计区即可实时绘制曲线。
  - **恢复 VoxFigura 浏览与下载统计及 PhoneticToolbox Win/macOS 合并展示**：恢复从 `/site-stats.json` 与 `/voxfigura-stats-history.json` 读取 VoxFigura 页面浏览和下载曲线；「页面浏览」区分统计 PhoneticToolbox 与 VoxFigura 两条曲线，「下载发起」将 PhoneticToolbox 的 Windows（便携/安装版）与 macOS 下载量合并后与国际音标输入法、VoxFigura 同图三条曲线展示。
  - **统一首页首屏入口按钮样式并移除“公开测试”标签**：删去「进入网页版」右侧的「公开测试」角标，统一网页版、免安装版、安装版、macOS 与国际音标输入法五枚按钮的圆角（`16px`）、高度比例、立体底边阴影、悬停抬升与垂直间距，消除生硬黑框与层次割裂。
- **开发修改记录**：
  - 修改 `temporary-site/content/home.zh-CN.html`、三语词表 `temporary-site/locales/{en,ja}.json` 并经 `scripts/build_website_i18n.py` 重建 `temporary-site/{index.html,en/,ja/}`。
  - 修改 `temporary-site/site.css` 与 `temporary-site/ime-downloads.css` 统一首屏按钮组与统计图例/曲线配色，并移除旧版 `.legend-windows`/`.legend-macos` 无用选择器保持零死 CSS；在 `temporary-site/site.js` 修复 `needH` 队列及 `q` 空值安全（`r?.querySelector(s)`）并维持 `44,904` 字节在 `45,000` 字节硬预算内。
  - 更新 `scripts/{verify_website.cjs,verify_website_languages.cjs}` 增加慢网竞态滚屏回归与合并统计断言；使用 `deployment/temporary-site/publish.py` 将 `r918bb9f76c0653dc`（`247` 文件，`index_sha256: 338beed5f9c1a6a4bfb623bf5a4d52fc85c48a6be7484a68c400b4971843d7b4`，回执 `output/validation/website/website-d6f27d4a00324ebcaaa6e01da9675507/deployment.json`）原子发布至 `8.134.196.183`，未改动 Nginx、公告或反馈服务。
  - 涉及文件：`temporary-site/{content/home.zh-CN.html,site.css,ime-downloads.css,site.js,locales/en.json,locales/ja.json,index.html,en/index.html,en/site.js,ja/index.html,ja/site.js}`、`scripts/{verify_website.cjs,verify_website_languages.cjs}`、`CHANGELOG.md`、`docs/{project-status.md,plans/task-ledger.json}`。
- **验证与未完成项**：`scripts/build_website_i18n.py --check`、`scripts/check_website_architecture.py`（0 违规、0 死 CSS、JS/CSS 在预算内）、`WEBSITE_MOTION_ONLY=1 node scripts/verify_website.cjs`、公网只读 `WEBSITE_ORIGIN=https://www.phonetictoolbox.com/ node scripts/verify_website_languages.cjs`、`https://www.phonetictoolbox.com/announcements/v1.json` 校验（SHA-256 `ba78fe990a4227f16f4320a29b33c3bdeba03180744f11c22c885eaed43e1b7e`）以及真机无头 Chromium 对公网首页立刻滚屏至 `.site-stats`（7 条曲线与 4 卡片全部渲染，页面浏览 `10,987` = PTB `10,831` + VoxFigura `156`，下载 `1,930` = PTB `1,157` + 输入法 `575` + VoxFigura `198`，截图已人工核查）全部通过；定稿后执行 `scripts/run_quality_gate.py --scope all --mode full` **15/15 全部通过**。未完成项：桌面端 3.2.0 实机试测与 `git commit`/`git push`。

### 2026-12-06 · Windows x64 3.2.0 本地打包修复、M17 快照压缩、M16 工程导出与 M10 按钮排版修复

- **用户可见更新**：
  - **优化 M10「前往 VoxFigura ↗」入口位置与外观**：将该外链从声道视图工具栏移至右侧「参数控制」顶栏与「帮助」「方法与引用」同组，取消高亮实心主按钮样式，统一为与周边一致的克制描边样式（同步适配浅深主题、毛玻璃材质与悬停效果），不再挤占声道画布垂直高度。
  - **修复 M16 正式录音工程无任务时隐藏「保存 / 批量导出」按钮的问题**：显式新建或打开本地录音工程（非临时自由会话）后，即使尚未创建任务清单、直接录制自由录音，顶部工具栏也保留「保存 / 批量导出」按钮，支持导出 FLOAT/24-bit/16-bit WAV、选区与清单；纯自由会话（`free_session`）仍保持精简，仅展示「保存最后一条自由录音」。
  - **在 500 MB 上限内保留 M17 全部 261 条离线 IPA 原音参考库**：在仅限打包快照内将 M17 参考录音编码为 MP3（`-q:a 2`）、语谱图编码为逐像素无损 WebP，并将说明书大图（> 32 KB）WebP 质量调整为 85（小图维持无损），不改动源码与原始素材，使 3.2.0 免安装 EXE、安装版 EXE 与更新 ZIP 全部控制在 491.74 MB 以内。
- **开发修改记录**：
  - 移除 `scripts/build_v3_local_preview.py` 中已随 M10 迁往 VoxFigura 退役的 `desktop/src/ptb_desktop/vocal_tract/mp4.py` 打包项；在 `scripts/manual/pack_media.py` 新增 `pack_ipa_reference_media()`（并行缓存至 `output/cache/ipa-media/`、FFmpeg `libmp3lame -q:a 2` 与 Pillow `WEBP lossless=True, method=6, exact=True` 像素回读校验）并将大于 32 KB 的说明书截图改为 `quality=85` WebP；在 `frontend/src/modules/ipa-plus/reference-media.ts` 放行 `.mp3`/`.webp` 散列资源名，在 `desktop/src/ptb_desktop/web_assets.py` 显式补充 `.mp3: audio/mpeg` MIME 映射，并在 `tests/test_frontend_freeze_manual_languages.py` 新增 M17 快照打包回归测试。
  - 修复 `frontend/src/modules/recording/RecordingPage.vue` 中「保存 / 批量导出」按钮条件为 `v-if="taskProject"`（由 3.2.0 隔离启动验收 `--verify-distribution` 首次捕获）。
  - 调整 `frontend/public/vocal-tract/{index.html,v3.css}` 将 `#voxfiguraLink` 移入 `.inspector-title > div` 并与 `#sharedHelp`、`#aboutButton` 共用 30 px 高度、圆角边框、字重及毛玻璃样式；更新 `frontend/tests/audit-fixes-20261205.test.ts` 回归断言，并运行 `scripts/register_m10_resources.py` 刷新 `contracts/resource-manifest.json`、`resources/vocal_tract/bundle-manifest.json` 与 `docs/modules/evidence/M10-migration.json`。
  - 生成本地 3.2.0 成品并执行 `release/cleanup_old_builds.ps1` 清理旧版已完成构建与暂存目录（保留 3 个失败构建诊断目录未自动删除，回执 `dist/PhoneticToolbox-320-20261206-205444-e3463d/cleanup-report.json`）：
    - 免安装 EXE：`dist/PhoneticToolbox-320-20261206-205444-e3463d/PhoneticToolbox-windows-x64.exe`（`491,735,732` 字节 / 491.74 MB，SHA-256 `72385cff07f60d1cbf3a852d619aa0b990a9960687ae9aa69493a62a1b5fedf2`，源码快照 SHA-256 `8b229e3502d9e7eb97a43956862b324f847dbc32b4d483549d7921eaefb25641`）。
    - 安装版 EXE：`output/release-staging/installer-20261206-210754/artifacts/PhoneticToolbox-3.2.0-windows-x64-setup.exe`（`491,477,978` 字节 / 491.48 MB，SHA-256 `295464031524b47477cf828717135f68fae7bf65bbd809b11425db1f163f2344`）。
    - 更新 ZIP：`output/release-staging/installer-20261206-210754/artifacts/PhoneticToolbox-3.2.0-windows-x64-portable.zip`（`491,736,298` 字节 / 491.74 MB，SHA-256 `e2cc754fa18f5804bd44e117c4a4eb41a8b9d7af5e62bb922bb96ae6116b895f`）。
  - 涉及文件：`scripts/build_v3_local_preview.py`、`scripts/manual/pack_media.py`、`frontend/src/modules/ipa-plus/reference-media.ts`、`frontend/src/modules/recording/RecordingPage.vue`、`frontend/public/vocal-tract/{index.html,v3.css}`、`frontend/tests/audit-fixes-20261205.test.ts`、`desktop/src/ptb_desktop/web_assets.py`、`contracts/resource-manifest.json`、`resources/vocal_tract/bundle-manifest.json`、`docs/modules/evidence/M10-migration.json`、`tests/test_frontend_freeze_manual_languages.py`、`docs/decisions/ADR-M17-voxfigura-reference-media.md`、`docs/project-status.md`、`docs/plans/task-ledger.json`、`CHANGELOG.md`。
- **验证与未完成项**：`pytest tests/test_frontend_freeze_manual_languages.py` 4/4 通过；Qt WebEngine 深浅主题 1600×920 实拍确认 M10 左侧视图栏收为单行（53 px）、右侧「前往 VoxFigura ↗」「帮助」「方法与引用」齐平同高（30 px，零溢出）；全量应用质量门禁 `scripts/run_quality_gate.py --scope app --mode full` 11/11 全部通过；`package_local.py` 静态验包与 `package_compact.py` 三包体积与 CRC 全部通过；最终字节工程外隔离启动验收 `release/verify_compact_launch.py`（`D:\PTB-Compact-QA-20261006\verify-320-20261206-2110`，清除开发环境变量且仅保留 Windows PATH）退出码 0（138.4 s，11 项托管科学任务、19 个模块与说明书、科学探针、MediaPipe、M10 声道合成、M16 录音编辑降噪与 FLOAT32 导出回读、M17 全表字体、M13、M15 全部通过，零 `_MEI*` 残留）；Qt WebEngine 经 `ptbapp://` 实测 M17 MP3 原音解码播放（`canPlayMp3: probably`、`readyState: 4`、零报错）与无损 WebP 透明掩码语谱图（`481×140`、`alpha 0..176`）通过。未完成项：井井人工交互实机试测、完整 `PACKAGING_RULES.md` 第 6 节安装/卸载长路径与换版/可见 GPU 渲染/新旧启动对照、macOS/Linux、以及 GitHub 提交/推送与 Release 发布（待试测确认）。

### 2026-12-06 · 版本升级至 3.2.0、生理参数合成 VoxFigura 入口、官网首次访问弹窗及应用内公告小图支持

- **用户与研究者可见改进**：
  - **版本升级至 3.2.0 与 M17 最新声道轨迹确认**：应用、核心、前端与根工作区配置统一升级至 `3.2.0`（API 维持 `1.1.0`），并更新主页与 12 个研究模块 `README.md`；确认国际音标表 Plus（M17）当前离线快照（`contracts/ipa-reference-snapshot.json`，`revision: 2a2079ff...`）已全量同步 VoxFigura `2026-12-05` 最新调优后的 145 条声道动态轨迹（261 条原音、198 条动画与上游 `prepare_materials` 零差异）。
  - **完善生理参数合成与官网的 VoxFigura 跳转入口**：将 M10 顶栏跳转控件升级为语义化外链 `<a id="voxfiguraLink" ... target="_blank" rel="noopener noreferrer">` 以稳定适配 Qt WebEngine 与浏览器打开，在网页受限模式提示卡片（`WebModuleSeal` / `VocalTractPage` `#actions` 插槽）新增 `前往 VoxFigura ↗` / `Open VoxFigura ↗` 快捷入口，并在三语官网工具巡游 `#vocal` 卡片增设 **前往 VoxFigura ↗** 按钮。
  - **按井韶子个人写作文风修订 3.2.0 三语更新说明并同步官网**：新增 `release/notes/3.2.0{,.en,.ja}.md`（保留 `3.1.4` / `3.1.5` 历史文件），单设 `VoxFigura` 专题重点介绍其独立演进并嵌入可点击的[知乎黑客松项目页](https://www.zhihu.com/hackathon/project/159?activity_code=zhihu_hackathon_2026_p3)与“点击产品链接就能跳转网页版~”指引（删去直接 `/voxfigura/` 外链表述），同时整合自 3.1.3 以来全部能力演进与稳定性修复，并同步官网三语 `#release-tab-320` / `#release-panel-320`。
  - **官网 VoxFigura 每用户单次引导弹窗与全量公告正式上线**：在三语官网主页新增 `<dialog id="voxfigura-popup">`（含井井定稿标题、详细 4 项核心能力卡片、`voxfigura-synthesis-thumb.webp`/`voxfigura-reconstruct-thumb.webp`/`voxfigura-arranger-thumb.webp` 三张 `640×400` 预览小图、知乎黑客松直达按钮、B 站宣传视频按钮 `https://b23.tv/4boLpJ7` 与「产品链接」在线试用及下载指引），采用每用户/浏览器仅自动弹出一次的持久化标记（`ptb-voxfigura-popup-seen-v1`，写入前校验存储可用性，无 JS 或存储不可写时不骚扰，`#voxfigura` 锚点可按需重开）；同步为 `3.2.0` 应用内公告面板及发布校验器新增向后兼容的 `images` 附图支持，并按井井明确授权将新版三语官网（`rf49c2050ffca880b`）与含 `voxfigura-1-0-0-launched` 的正式公告清单 `public.json`（保留 `ipa-ime-0-1-5-launched`）原子发布至 `8.134.196.183`。
  - **涉及主要文件**：`release/version.json`、`pyproject.toml`、`contracts/versions.md`、`packages/phonetic_core/pyproject.toml`、`backend/{pyproject.toml,src/ptb_api/protocol_version.py}`、`desktop/pyproject.toml`、`frontend/{package.json,package-lock.json,src/version.json,src/platform/announcements.ts,src/components/AnnouncementsPanel.vue,tests/announcements.test.ts,tests/audit-fixes-20261205.test.ts}`、`deployment/announcements/{public.json,publish.py}`、`tests/test_announcements_publication.py`、`README.md` 与 12 个模块 `README.md`、`frontend/public/vocal-tract/{index.html,app.js,v3.css}`、`frontend/src/{components/WebModuleSeal.vue,modules/vocal-tract/VocalTractPage.vue}`、`release/notes/3.2.0{,.en,.ja}.md`、`temporary-site/{content/home.zh-CN.html,site.css,site-languages.js,locales/en.json,locales/ja.json,assets/voxfigura-*-thumb.webp,assets/provenance.json,index.html,en/index.html,ja/index.html}`、`scripts/{verify_website.cjs,verify_website_languages.cjs}`、`CHANGELOG.md`、`docs/{project-status.md,plans/task-ledger.json}`。
- **验证情况与未完成项**：`scripts/sync_versions.py --check`（`version_drift: []`）、`scripts/build_website_i18n.py --check`（`en: 1161`、`ja: 1159`，`complete: true`）、定向测试 `pytest tests/test_announcements_publication.py tests/test_website_i18n.py` 与 `node --test frontend/tests/announcements.test.ts frontend/tests/audit-fixes-20261205.test.ts frontend/tests/release-notes.test.ts` 通过，以及全范围统一门禁 `scripts/run_quality_gate.py --scope all --mode full` **15/15 全部通过**。公网发布后实测：官网 `rf49c2050ffca880b` 三个页面与 3 张小图 HTTPS 字节及 SHA-256 与清单一致；`https://www.phonetictoolbox.com/announcements/v1.json` 返回 200、`Access-Control-Allow-Origin: *`、`Cache-Control: no-cache`、`sha256: ba78fe990a4227f16f4320a29b33c3bdeba03180744f11c22c885eaed43e1b7e`（回执 `output/validation/announcements/publish-voxfigura-20261206.json`）且 `parseAnnouncements()` 解析通过；`WEBSITE_ORIGIN=https://www.phonetictoolbox.com/ node scripts/verify_website_languages.cjs` 只读复核三语公网全面通过（`languages-1796552548133`）。仍待执行：重新打包 3.2.0 EXE/安装版、Qt 桌面交互实机复核及 `git commit`/`git push`。

### 2026-12-06 · M09 语谱图转音频错误透传、参数预测首下超时与完整级联运行时恢复修复

- **用户可见更新**：
  - **准确展示语谱图参数预测与重建失败原因**：修复桌面端把参数预测模型下载失败、预览服务异常、图片格式错误等后端错误码一律误报为“频谱参数或输入无效，请检查范围后重试。”的问题；首次按需下载 16 MB 参数预测权重时预览超时由 40 秒放宽至 120 秒，避免网络较慢时中途断开。
  - **外置 GPU 环境失效时自动回退托管 CPU 运行时**：当用户早先绑定的外置 CUDA Python 环境被移除或移动，而本机已安装托管 CPU PyTorch 与完整级联模型权重时，切换「幅度修复 → GL → Mel → NAFNet」算法不再误判为“未下载”并禁用开始重建，可直接回退托管 CPU 推理且点击下载不再重复拉取 23 MB 级联包。
  - **语谱图预览与手动参数校验加固**：点击「预测窗长与 dB 范围」或「应用校正并绘图」时仅提交当前预览所需标定字段，不再受无关空字段或算法上限约束导致 422 误报；同步补齐提交前的手动 dB/种子边界检查。
- **开发修改记录**：
  - 在 `desktop/src/ptb_desktop/m09_bridge.py` 抽离 `RECONSTRUCTION_ERRORS` 与 `reconstruction_http_error()`（兼容非 JSON 响应体），扩展 9 组 `errors.reconstruction.*` 三语原生消息并由 `task_bridge.py` 调用，同步重新生成 `desktop/src/ptb_desktop/native_messages_data.py` 与 `frontend/src/i18n/generated/native.*.ts`；在 `backend/src/ptb_worker/spec2wav_preview.py` 按本地缓存存在性放宽首次下载超时。
  - 在 `backend/src/ptb_worker/paper_cascade.py`、`vocoder_components.py`、`cascade_components.py` 中允许在已校验托管 CPU `env/python.exe` 可用时跳过失效的旧外部 `python` 路径校验，同时保持权重、脚本与托管解释器的 SHA-256 校验以及显式 `cuda` 请求的 `m09_gpu_unavailable` 拦截。
  - 在 `frontend/src/modules/spectrogram-to-audio/{spec2wav-helpers.ts,Spec2WavPage.vue}` 新增 `predictionPreviewConfig()` / `canvasPreviewConfig()`、补齐 `isValidCalibration()`（`freq_end >= 1`）与 `canSubmitSpec2Wav()` 有限数值/范围校验，并统一 `prepareCanvas()` / `submit()` 错误渲染；补充 `third_party/{source-registry.json,acknowledgement-coverage.json}` 中 M10 VoxFigura 链接登记并运行 `scripts/register_m10_resources.py` 刷新 `contracts/resource-manifest.json`。
  - 涉及文件：`desktop/src/ptb_desktop/{m09_bridge.py,task_bridge.py,native_messages_data.py,locales/{zh-CN,en,ja,reviews}.json}`、`backend/src/ptb_worker/{paper_cascade.py,vocoder_components.py,cascade_components.py,spec2wav_preview.py}`、`frontend/src/modules/spectrogram-to-audio/{spec2wav-helpers.ts,Spec2WavPage.vue}`、`frontend/src/i18n/{generated/,reviews.json}`、`frontend/public/vocal-tract/locales/`、`contracts/resource-manifest.json`、`resources/vocal_tract/bundle-manifest.json`、`docs/modules/evidence/M10-migration.json`、`third_party/{source-registry.json,acknowledgement-coverage.json}`、`desktop/tests/test_native_bridge_errors.py`、`backend/tests/test_shared_model_runtime.py`、`frontend/tests/m09.test.ts`、`CHANGELOG.md`、`docs/plans/task-ledger.json`。
- **验证与未完成项**：Windows 源码环境定向 pytest 回归 180/180 通过（桌面/后端 M09 与桥接 141 项 + 边界/V2 parity 39 项），`scripts/generate_native_i18n.py --check` 通过，统一门禁 `scripts/run_quality_gate.py --scope app --mode full` 11/11 全部通过（含前端 908/908 单测、类型、三语 i18n、架构、文档与生产构建）。未验收项：交互式 Qt 桌面实机界面、重打冻结版 EXE、macOS/Linux 与官网范围门禁；Git 未提交、未推送。

### 2026-12-05 · 全仓审查修复、五项科研修订、历史遗留清理与 3.1.5 文案及官网同步

- **用户与研究者可见改进**：
  - **M10 VoxFigura 联动与 3.1.5 完整更新说明**：在生理参数合成顶栏新增显眼的 **VoxFigura** 跳转按钮（链接 `https://www.phonetictoolbox.com/voxfigura/`），便于一键前往独立网站使用录音反演、配谱演唱与双声部剪辑；保留 3.0.0–3.1.4* 历史文档不变，补全并同步更新 `release/notes/3.1.5{,.en,.ja}.md`（填实 `## VoxFigura` 专节并汇总自 3.1.3 以来全部能力演进与本次修复），同步 `temporary-site/content/home.zh-CN.html` `#release-panel-315`、`temporary-site/locales/{en,ja}.json` 与三语官网构建；完整重写根目录 `README.md` 与全部 20 个模块（M01–M19 与独立音视频格式转换）公开中文 `README.md`，并在 `docs/assets/readme/` 补充 3.1.5 首页、语言地图单图/对照图与深色自定义背景 4 张截图及 SHA-256 来源校验。
  - **五项科研语义与口径修订（[ADR-20261205](docs/decisions/ADR-20261205-scientific-semantics-revisions.md)）**：① M14 音系归纳先识别连音弧塞擦音并将 `龈腭`、`卷舌`、`龈后` 优先于 `舌尖中` 匹配；② M01 HNR 采用严格共轭对称实倒谱并保证谐波带互斥不重叠；③ M03 EGG `slope` GOI 取峰值右侧负向最陡斜率，旧版 `min_f0` 下限同步截断极低假基频；④ M01 Praat 共振峰分槽阈值按 `max_formant / 6000.0` 比例缩放，Jitter/Shimmer 窗心对齐到 `k * frameshift_ms` 主时间网格；⑤ M06 Klatt 移除 `SHR >= 0.2` 倍频跳变，Cycle-synchronous Shimmer 改为固定种子确定性序列且上限修订为 `20.0%`。
  - **核心、桌面与后端稳定性修复**：修复 `.venv/m05/pyvenv.cfg` 宿主机路径并安装 `cryptography` 补齐加签能力；修复 `parabolic_interpolation` 伪极值、`reaper_python` 频谱归一化、Klatt 单样本分母、HNR 自相关、DPDFNet 重叠拼尾、`lip/alignment` 立体声混音与有效重叠标准化、`soe` 去趋势、`f0_irapt` / `bounded` / `lip/stabilizer` / `spec2wav/editing` / `lpc/_legacy` 边界异常；加固桌面关闭竞态、`file_provider` 并发锁、`update_apply` 流式校验与单文件/目录根布局兼容、`paper_locator` 受管作业句柄、`m05_executor` 成功后即时清暂存、QtWebEngine 日语语言包保留、多资产越权校验、`postgres_pool` 坏连接重连、`SpeechSynthesisPage` 保存修订号保留、`GeoMap` 深浅主题令牌、`ScientificPlot` 等宽数字与焦点对比，以及 M10 网页三维模型 ACES 色调映射与深浅主题光照对比。
  - **退役历史代码与冗余资产清理**：冻结 V2 对比基线（`tests/fixtures/m09/spec2wav_v2_parity.npz` 与 `frontend/tests/fixtures/v2-annotation-parity.json`），将 `m03_probe_child.py` 移入 `scripts/bundle_hooks/`、`reaper.exe` 基线指向 `resources/research/reaper.exe`，完全清除旧 `phonetic_toolbox/`、`Phonetic_Export/`、`requirements.txt`、`desktop/experiments/`、`scripts/archive/`、M10 已迁往 VoxFigura 的反演/多轨歌唱/双声部/视频冗余模块（127 个文件及 `ja-mfa-v3/`）以及 M09 旧 `parameters-v5` 灰度模型、M17 旧 `SymbolPlayback.vue`/`playback.ts` 和 `docs/assets/readme/` 11 张冗余旧图，并同步清理 `docs/` 与 `packages/phonetic_core/ARCHITECTURE.md` 中的历史断链。
- **涉及主要文件**：`release/notes/3.1.5{,.en,.ja}.md`、`temporary-site/`、`scripts/{build_website_i18n.py,verify_website_languages.cjs,register_m10_resources.py,stage_m03_runtime.py,bundle_hooks/}`、`docs/decisions/{ADR.md,ADR-20261205-scientific-semantics-revisions.md}`、`contracts/{versions.md,scripts-root-allowlist.json,file-budget-allowlist.json,resource-manifest.json}`、`packages/phonetic_core/`、`desktop/`、`backend/`、`frontend/`、`tests/`、`README.md`、`CHANGELOG.md`、`docs/{project-status.md,plans/task-ledger.json}` 与 20 个模块 `README.md`。
- **验证情况**：定向回归测试全部通过（`.venv/m14` 科学核心 16 项、桌面 97 项含 M05 媒体转换与 M16/更新/论文定位、后端安全 9 项，`.venv/m05` 27 项，`.venv/m03-compatible` EGG 缓存 4 项，合计 153/153）；并在定稿后执行全范围统一门禁 `scripts/run_quality_gate.py --scope all --mode full`（覆盖架构、2694+ 文件文档校验、`generate_contracts`、前端契约/数据/三语 i18n/TS、架构与契约 pytest、前端单测与 Vite 构建、EGG 科学不变量、官网架构与单测及独立 Chromium 响应式与三语一致性脚本）。交互式 Qt 界面、实体采集设备、发行 EXE 打包、macOS/Linux 与公网部署未执行，Git 提交与推送亦保持未执行状态，等待审阅 `3.1.5` 完整更新文案后决定。

### 2026-12-01 · 生理参数合成的默认 IPA 构型

- **用户可见更新**：男性声道的 28 个元音和 5 个边音参照 VoxFigura 重新校准。二维和三维共享本次构型，已有套装可在构型包面板按音标选用新版。
- **构型下载**：两份官方 JD2 IPA 包已同步。修复 Windows 桌面下载器完整收到构型包后仍可能报连接错误的问题。
- **开发记录**：修订工作台 `default-presets.json`、`presets.js` 的 IPA 别名匹配、两份 JD2 随包文件及 M10 资源与来源登记。`build_m10_starters.py --catalog` 支持按历史图表复算底层起点，`desktop/src/ptb_desktop/vocal_tract/factory.py` 按当前响应更新超时。详见[声学校准](docs/testing/m10-vowel-calibration.md)与[构型决定](docs/decisions/ADR-M10-voxfigura-ipa-defaults.md)。
- **验收范围**：Windows 源码应用全量门禁 11/11，构型及桌面定向回归 59/59，198 组原生合成、Qt 套装回读和两份公开包下载通过。软腭边音 [ʟ] 保留旧起点，人工听辨、其他平台和新版 EXE 尚未验收。

### 2026-12-01 · 首页工具导航与 M01 数字零窗测量

首页按可用宽度分四、双、单列，修正格式转换入口的长文案溢出。窄窗可临时展开搜索，唯一结果可用 Enter 打开，多结果可按 ↓ 定位，Esc 清空输入。更新 AppShell、导航分组和公共样式。M01 按[井井确认的缺失值规则](docs/decisions/ADR-M01-zero-spectrum.md)处理全零窗，谐波计算复用相同 FFT 长度的频轴。更新科学核心、分块元数据、后端结果模型、派生协议及回归用例。

Windows 源码应用全量门禁 11/11，定向回归 85/85。独立 Chrome 实测浅深色、中英日布局和键盘导航，Qt 实测宽窄工作台、搜索与焦点。400 Hz 双谐波信号中置 15 ms 数字静音，中心帧保留 Praat F0，H1、H1−H2 与谱斜率在 JSON、SQLite 和 Excel 中均为缺失。详见任务台账 `WORKBENCH-M01-20261201`。最终安装包、macOS 与研究录音尚未验收。

### 2026-11-30 · 重写 3.1.5 三语更新说明

按 3.1.3 正式版、3.1.4 本地版与当前工作树重写 `release/notes/3.1.5{,.en,.ja}.md`，覆盖音标试听、单构型合成、自由录音与格式转换、科研数值修正、论文语谱图重建、知觉实验、标注转写与地图、助手和官网。三语均预留空的 VoxFigura 节。同步版本[验收记录](docs/testing/release-3.1.5.md)、当前状态与任务台账。14 项更新协议与 Markdown 测试、45 项三语弹窗检查通过，含 1920×1080 浅深主题。当前文案待专节补写、最终成品范围核对和作者确认。此次未发布。

### 2026-11-30 · 工作树科研与界面审查、自由录音、生理合成精简、国际音标原音播放

- M10 生理合成保留单构形工作台，移除录音反演、序列帧、钢琴定音、多轨与编曲的操作入口。修订嵌入工作台、模块页及中文说明书。
- M16 自由录音可直接开始。点击自由录音或开始录音收起设备检验，保存时只写出最后一条自由录音的当前版本。更新录音页、桌面录音服务、文件对话框和浏览器交互。
- M17 增加 VoxFigura 参考库的构建时同步。点击可离线试听原始录音，波形、语谱图与录音反演的正中矢状面声道构型共用原音时间。更新音标页、三语文案、手册与来源登记。
- M06 修正频域滤波的整体延迟、尾音裁切及逆变换归一；谱倾斜提取与合成使用同一谐波峰 dB/kHz 定义。参数表标注单位，兼容旧版完整快照；调整了科学核心、参数目录、浏览器计算包及 M06 参数页。
- M15 修复 E-Prime 同名素材的精确路径匹配，调整空素材组的导入与预览。M16 修复任务与清单持久化失败后的状态，按录音状态突出主要操作。M17 增大辅音点击区域；标注页与录音设备代码整理。
- [审查、修改意见与复核记录](docs/testing/code-review-20261130.md)。261 条原音逐条对照，198 条有声道轮廓。Windows Qt／独立 Chrome 1920×1080 播放与跳播、合成采样对齐与斜率、M15 与 M16 失败回归已验证。全量应用门禁 11/11、前端测试 974/974 通过。实体设备、跨平台及最终 EXE 尚未验收。

### 2026-11-30 · 官网旧版下载包与退役回滚备份清理

清理服务器 releases/windows-x64 下五个旧版的 13 个 EXE 和 ZIP，释放 6.47 GB，保留 3.1.2 和 3.1.3。三语首页及当前三个下载包均返回 HTTP 200，两个更新渠道均指向 3.1.3。未做整包下载或安装测试。详细范围见 docs/plans/task-ledger.json 的 SERVER-OLD-PACKAGES-20261016。

同日追加清理经确认退役的官网安装包、输入法上传包、断点残片、官网历史快照与旧回滚备份。此次增加 10.65 GB 可用空间，清理后余量 33.39 GB。公网 22 项检查通过，覆盖官网、当期下载、更新清单、API 及抽查的旧链接。

### 2026-11-27 · M15 感知实验灵活重复次数、试次内多遍播放与 E-Prime 双向表格交换

- **用户可见更新**：
  - **刺激重复出现支持统一与逐条配置（出现一遍作答一遍）**：在 [感知实验序列面板](frontend/src/modules/perception/SequencePanel.vue) 新增刺激重复次数设置，支持统一设置每条刺激出现次数（1–100）并一键应用，也支持展开逐条覆盖不同次数（例如某条 1 次、另一条 2 次）。提供**按轮次排布**、**连续紧邻排布**与**按种子随机打散**三种展开方式，并可勾选尽量避免同一刺激紧邻重复（同时作用于随机生成与手动洗牌）。
  - **单试次内多遍播放支持全局与逐行配置（播满 N 遍再作答一次）**：在参数页与序列页新增**默认播放遍数**（1–20，默认 1）和**遍间重复间隔（ms）**（默认 500 ms，可设 0），并在序列表格新增**播放遍数**列允许逐行单独改写。多音范式（AX / ABX / AXB）按整组顺序完整重复，全部播完后开放作答窗口并起算 RT，播放中显示当前遍数进度；静态图文刺激保持单次呈现。结果 JSON/XLSX/CSV/E-Prime 表格均记录 `Play_Count` 与每遍调度时戳。
  - **支持 E-Prime 刺激表双向导入导出与 E-DataAid 风格结果导出**：在资源与恢复页新增**导出 E-Prime 刺激表 (.txt)**与**导入 E-Prime 刺激表**（支持 E-Studio List 制表符 `.txt`/`.tsv`/`.csv`/`.xlsx`、UTF-8 与 UTF-16LE 编码、`Weight` 重复权重含 `Weight=0` 跳过、`CorrectResp`/`{SPACE}`、`Instruction`、`PlayCount` 及可选 `SHA256_*`）；结果导出格式新增 **E-Prime / E-DataAid（.txt 制表符表）**，输出兼容 E-Prime 常用字段（`ExperimentName`、`Subject`、`Trial`、`Stimulus.CRESP`、`Stimulus.RESP`、`Stimulus.ACC`、`Stimulus.RT` 等）。专有二进制 `.es2`/`.es3`/`.edat2`/`.edat3` 文件不支持直接读写，界面与说明已明确标注。
- **开发修改记录与涉及文件**：
  - 领域模型、运行器与表格交换：[model.ts](frontend/src/modules/perception/model.ts)（新增 `RepeatLayout`、`Asset.repeatCount`、`Trial.playCount`、`Config.{defaultPlayCount,repeatPlayGapMs,defaultRepeatCount,repeatLayout,avoidAdjacentRepeat}`、`effectivePlayCount`/`effectiveRepeatCount`/`effectiveRepeatPlayGapMs`、`arrangeNonAdjacent`/`expandWithLayout`/`buildSequence` 与 `shuffle(..., avoidAdjacent)`）、[runner.ts](frontend/src/modules/perception/runner.ts)（多遍整组 WebAudio 调度、`pass` 时戳、`activePass`/`totalPasses` 与 `Attempt.playCount`）、[eprime.ts](frontend/src/modules/perception/eprime.ts)（UTF-8/UTF-16LE 制表符/CSV 解析、`eprimeListRows`/`eprimeListBlob`/`rowsToEPrimeImport` 与 `eprimeResultRows`/`eprimeResultsBlob`）、[formats.ts](frontend/src/modules/perception/formats.ts)（接入 `readEPrimeList`/`resultsBlob('eprime')`、XLSX 序列 `Play_Count`/`Weight` 与结果表末尾追加 `Play_Count`）。
  - 界面、三语与契约：[SequencePanel.vue](frontend/src/modules/perception/SequencePanel.vue)（拆分序列管理面板并降低 [PerceptionPage.vue](frontend/src/modules/perception/PerceptionPage.vue) 体积）、[PerceptionPage.vue](frontend/src/modules/perception/PerceptionPage.vue)、[ResultExport.vue](frontend/src/modules/perception/ResultExport.vue)、三语 `frontend/src/i18n/locales/{zh-CN,en,ja}/perception.json` 与生成索引、[preferences.py](backend/src/ptb_api/preferences.py) 与 [module-preference-fields.json](contracts/module-preference-fields.json)、[README.md](frontend/src/modules/perception/README.md)。
  - 测试与台账：[m15.test.ts](frontend/tests/m15.test.ts)、[m15-runner.test.ts](frontend/tests/m15-runner.test.ts)、[m15-analysis.test.ts](frontend/tests/m15-analysis.test.ts)、[test_perception_preferences.py](backend/tests/test_perception_preferences.py)、[台账](docs/plans/task-ledger.json)（`M15-REPEAT-MULTIPLAY-EPRIME-20261127`）。
- **验证情况与未测范围**：三语 `generate-i18n.mjs --review perception` 与 `--check`（`pendingReviews: 0`）、`generate_contracts.py`（`schema_drift: []`）、`contracts:check`、`vue-tsc --noEmit`、M15 定向 47 项前端单测与 8 项后端偏好单测全部通过；统一门禁 `run_quality_gate.py --scope app --mode full` 通过 10/11 项（含全量 `frontend_test`、`frontend_build`、`validate_docs`、`pytest_architecture_and_contracts` 与 `pytest_egg_invariants_m03_runtime`），仅 `check_architecture` 报工作区同期未提交的 M17/M12/M16 既有 8 项错误，本次 M15 所有改动文件零错误零警告。真实 Qt 桌面交互页面、E-Studio 实机软件互导与最终 EXE 打包未在本轮执行。

### 2026-11-27 · M13 汉字转国际音标新增转换结果一键复制按钮

- **用户可见更新**：
  - **转换结果支持一键复制**：在 [汉字转国际音标](frontend/src/modules/mandarin-ipa/MandarinIpaPage.vue) 的**转换结果**标题右侧新增**复制结果**按钮，可将当前转换标准、逐位置多音字选择、儿化组合与声调开关下的结果文本直接复制到剪贴板；相邻音节之间自动以空格分隔，同时保留原有标点、空白与换行，点击后给出「已复制」状态提示，空文本时自动禁用。
- **开发修改记录与涉及文件**：
  - [state.ts](frontend/src/modules/mandarin-ipa/state.ts)（保留既有 `plainOutput`，新增 `copyOutput` 格式化相邻映射单元及字母数字边界空格）、[MandarinIpaPage.vue](frontend/src/modules/mandarin-ipa/MandarinIpaPage.vue)（通过公共 [clipboard.ts](frontend/src/platform/clipboard.ts) 的 `copyText` 接入桌面 Qt 宿主与浏览器剪贴板，增加定时反馈重置与卸载清理，并统一输入/结果标题栏最小高度保持顶底边对齐）、三语 `frontend/src/i18n/locales/{zh-CN,en,ja}/mandarin-ipa.json` 及自动生成产物、[README.md](frontend/src/modules/mandarin-ipa/README.md)、[m13.test.ts](frontend/tests/m13.test.ts)、[台账](docs/plans/task-ledger.json)（`M13-COPY-RESULT-20261127`）。
- **验证情况与未测范围**：`node frontend/scripts/generate-i18n.mjs`、`--review mandarin-ipa` 与 `--check`（在同期 `perception` 改动前为 `pendingReviews: 0`）、`npm --prefix frontend run typecheck`、`node --test frontend/tests/m13.test.ts frontend/tests/m13-custom-tables.test.ts frontend/tests/m13-unt.test.ts frontend/tests/wave2c-ui-lifecycle.test.ts`（36/36 通过）、`npm --prefix frontend run build` 均通过；`run_quality_gate.py --scope app` 中 `validate_docs`、`frontend_contracts_check`、`frontend_ui_data_check`、`frontend_typecheck`、`pytest_architecture_and_contracts` 通过且 `check_architecture` 对 `MandarinIpaPage.vue` 零错误，其余 3 项失败均为工作区既有/同期无关改动（M17 手册与 M12/M16 文件预算、`contracts/module-preference-fields.json`、`modules.perception.*` 未审阅词条）。真实桌面 Qt 窗口与浏览器剪贴板交互、最终 EXE 打包未在本轮验证。

### 2026-11-23 · M16 录音任务列表高度约束与试听采样率自动适配修复

- **用户可见更新**：
  - **修复导入大量录音任务时界面纵向无限延伸问题**：修正 [录音模块](frontend/src/modules/recording/RecordingPage.vue) 布局弹性与网格行高约束，使任务列表在侧边栏内部滚动，不再撑高整页与右侧波形/语谱图画布。
  - **试听播放自动适配输出设备采样率**：当扬声器/耳机不支持当前录音采样率（如 44100 Hz 录音配 48000 Hz WASAPI 默认输出触发 `PaErrorCode -9997`）时，[Playback](desktop/src/ptb_desktop/recording/devices.py) 会自动回退到输出设备默认采样率并实时连续相位重采样播放，且进度帧数保持按原采样率映射，不改变原始录音文件。
  - **波形按可见窗口峰值自适应缩放并显示 Y 轴幅度**：[RecordingWave.vue](frontend/src/modules/recording/RecordingWave.vue) 参照 Praat 视图方式按当前窗口声道峰值（大于 `-80 dBFS` 底噪门限时）自动归一化波形高度，并在每个声道右侧显示当前上下限幅度与 dBFS 数值（不改变水平宽度，保持与语谱图时间刻度对齐），同时继续叠加工具栏倍率设置。
  - **导出保留原始文件名并可选序号后缀**：在 [RecordingPage.vue](frontend/src/modules/recording/RecordingPage.vue) 导出弹窗中新增“文件名添加序号与版本后缀”选项（默认不勾选），取消勾选时 [jobs.py](desktop/src/ptb_desktop/recording/jobs.py) 与 [browser-recording-project.ts](frontend/src/platform/browser-recording-project.ts) 直接保留任务原始文件名，仅在多版本或同批重名时附加可读时间戳与版本类型（不再拼接随机 ID 字符串）。
  - **支持同工程多任务列表切换**：在 [RecordingPage.vue](frontend/src/modules/recording/RecordingPage.vue)、[service.py](desktop/src/ptb_desktop/recording/service.py) 与 [browser-recording.ts](frontend/src/platform/browser-recording.ts) 中新增 `task_lists` 与 `active_task_list` 支持；导入新任务表时可默认作为新列表加入并保留原有清单，左侧任务栏顶部支持直接下拉切换或移除列表（兼容已有单列表工程）。
  - **M12 TextGrid 标注随改随自动保存至目标文件且免确认**：[AnnotationPage.vue](frontend/src/modules/annotation/AnnotationPage.vue) 的自动保存改用用户当前设置的保存后缀（留空时直接覆盖 WAV 同名原始 TextGrid），取消桌面端空后缀保存时的弹窗确认，并新增编辑后 1.2 秒防抖自动保存（保持 `Ctrl+Z` 撤回栈不受影响）。
- **开发修改记录与涉及文件**：
  - [RecordingPage.vue](frontend/src/modules/recording/RecordingPage.vue)（`.recording-layout` 由 `flex:1 0 auto` 改为 `flex:1 1 0` 并补充 `grid-template-rows:minmax(0,1fr)`；`.recording-main` 补充 `min-height:0;overflow-y:auto`；导出弹窗新增 `includeIndex` 选项）、[RecordingWave.vue](frontend/src/modules/recording/RecordingWave.vue)（`waveGain()`、`points()` 按可见包络峰值自适应缩放并显示 Y 轴上下限与 dBFS）、[devices.py](desktop/src/ptb_desktop/recording/devices.py)（新增 `_StreamResampler`、`Playback` 输出采样率回退与重采样进度映射）、[jobs.py](desktop/src/ptb_desktop/recording/jobs.py) / [service.py](desktop/src/ptb_desktop/recording/service.py)（新增 `_readable_timestamp()`、`_unique_export_name()` 与 `include_index` 支持）、[browser-recording-project.ts](frontend/src/platform/browser-recording-project.ts)、三语 `recording.json` / `keys.ts`、[test_m16_recording.py](desktop/tests/test_m16_recording.py)、[test_m16_workflow.py](desktop/tests/test_m16_workflow.py)、[台账](docs/plans/task-ledger.json)（`M16-TASK-LIST-OVERFLOW-20261123`）。
- **验证情况与未测范围**：`vue-tsc --noEmit`、`npm --prefix frontend run build`、`m16-integration.test.ts`、`wave2c-ui-lifecycle.test.ts`、`test_m16_recording.py` 与 `test_m16_r4.py` 通过；`run_quality_gate.py --scope app` 结果见本次交付说明。真实桌面 Qt 窗口大列表滚动与实机跨采样率声卡试听待井井点验。

### 2026-11-21 · M19 语言地图地名按边界层级与选定地区显示

- **用户可见更新**：
  - **地名跟随主边界层级显示**：开启 [语言地图](frontend/src/modules/geolinguistics/GeoMap.vue) **地名**后，显示或自然缩放至省边界时仅显示省名，市边界时仅显示市名并避让重叠文字，进入县边界时才显示点级地名（方言分布显示县名，语言现象与方言相似性显示调查点名，我的研究地图显示自建点名），勾选**叠加边界**只画轮廓线，不额外叠出多层地名。
  - **地名按已选地区范围过滤**：选定某个省、市或县级地区后开启**地名**，地图与鼠标悬停仅保留该地区范围内的地名，不再显示周边其他行政区的名称（我的研究地图自建点同样按所选地区空间范围过滤）。
  - **SVG / PNG 导出同步规则**：导出时选择**全部显示点**将同步按当前主边界层级与已选地区输出对应地名，选择**仅已选点**仍只标注已选地点名称。
- **开发修改记录与涉及文件**：
  - 领域与选项辅助：[model.ts](frontend/src/modules/geolinguistics/model.ts)（`MapPoint.admin`、放宽 `inRegion` 只读映射类型、新增 `adminNodeInRegion` 与抽离 `classificationMarkers`）、[map-options.ts](frontend/src/modules/geolinguistics/map-options.ts)（`showsAdminLabels`、`showsPointLabels`、`selectVisibleAdminLabels`）、[map-hover.ts](frontend/src/modules/geolinguistics/map-hover.ts)（支持 `pointLabeled` 过滤隐藏标签命中）。
  - 地图与页面组件：[GeoMap.vue](frontend/src/modules/geolinguistics/GeoMap.vue)（新增独立 `adminLabelLayer` 避让图层、`region` 与 `adminIndex` 属性及对应 SVG 导出与清理释放）、[GeolinguisticsPage.vue](frontend/src/modules/geolinguistics/GeolinguisticsPage.vue)（复用 `classificationMarkers` 控制组件体积并传入 `regionState.effective`、`adminIndex`）、[README.md](frontend/src/modules/geolinguistics/README.md)。
  - 测试与台账：[geolinguistics.test.ts](frontend/tests/geolinguistics.test.ts)、[geolinguistics-workflow.test.ts](frontend/tests/geolinguistics-workflow.test.ts)、[geolinguistics-map-lifecycle.test.ts](frontend/tests/geolinguistics-map-lifecycle.test.ts)、[geolinguistics-region-sfc.test.ts](frontend/tests/geolinguistics-region-sfc.test.ts)、[台账](docs/plans/task-ledger.json)（`M19-PLACE-NAME-LAYERS-20261121`）。
- **验证情况与未测范围**：M19 定向 122 项前端测试、`vue-tsc --noEmit`、`npm --prefix frontend run build` 与独立 Chrome 实图交互检查（省/市/县自然缩放、选定广东省切换模式及我的研究地图自建点空间过滤，8 张实图无 `pageerror`）通过，`run_quality_gate.py --scope app --mode full` 通过 10/11 项（含 `validate_docs`、`frontend_test`、`frontend_typecheck`、`frontend_build` 与全部契约测试），仅 `check_architecture` 因工作区未提交 M17 手册既有的 3 项 `ARCH-ASSETS` 漂移失败。真实 Qt 桌面窗口、最终 EXE 打包、macOS 实机及浏览器内点击导出 PNG 下载文件未在本轮验证。

### 2026-11-21 · 全模块录音降噪、主页格式转换与多格式音视频静默导入

- **用户可见更新**：
  - **录音模块统一降噪**：在保留 [M16 录音工具](frontend/src/modules/recording/RecordingPage.vue) 降噪能力的基础上新增“一键自动谱降噪”；为 [M05 唇形提取](frontend/src/modules/lip-extraction/LipExtractionPage.vue) 的音视频录制与 [M10 声道反演对话](frontend/src/modules/vocal-tract/InversionDialog.vue) 补充录制后降噪、原声还原及可选自动降噪设置（支持经典谱减法与 DPDFNet）。
  - **主页音视频格式转换入口**：在 [主工作台](frontend/src/app/AppShell.vue) 首页横幅与侧边栏新增独立模块 [音视频格式转换](frontend/src/modules/media-converter/MediaConverterPage.vue)，基于已内置的 PyAV / FFmpeg 运行时库提供**音频转音频**、**视频提取音频**、**音频生成视频**（波形图、语谱图、封面图或纯色画面）及**视频转码**，并支持转换前可选自动降噪与目录批量输出。
  - **各音频模块多格式拖入静默转码**：`M01` 参数估计、`M02` 参数显示、`M03` 嗓音 EGG、`M04` LPC 频谱、`M06` 语音合成、`M07` 发声类型合成、`M08` 音高调整、`M09` 语谱图转音频、`M10` 合唱与语音反演、`M11` MFA 对齐、`M12` 标注与 [M15 感知实验](frontend/src/modules/perception/PerceptionPage.vue) 现均支持直接拖入或选取主流音频（MP3/FLAC/M4A/AAC/OGG/OPUS/WMA/AIFF/AMR 等）与视频格式（MP4/MKV/MOV/AVI/WebM/WMV/FLV/M4V/TS 等）并静默转为标准 WAV 进入处理流程。
- **FFmpeg 打包体积评估结论**：当前分发包未额外附带独立 `ffmpeg.exe` 可执行文件，仅复用 `.venv/m05` 既有的 PyAV（`av==16.1.0`，含 `av` 与 `av.libs` 约 80.72 MB 未压缩 C 库）。实测直接复用 PyAV 使打包新增体积为 **0 字节**；若另行打入独立 `ffmpeg.exe`（通常 30–60 MB 压缩后），将突破当前单包 500,000,000 字节上限（现 495,822,607 字节），故明确不引入独立 `ffmpeg.exe`。
- **开发修改记录与涉及文件**：
  - 核心信号与转换引擎：`packages/phonetic_core/src/phonetic_core/recording/signal.py`（新增 `auto_noise_profile` / `auto_denoise`）、`packages/phonetic_core/src/phonetic_core/recording/__init__.py`、`backend/src/ptb_worker/media_convert.py`（PyAV 媒体探测、转码、`audio_to_video` 可视化与 `remux_denoised_audio`）、`backend/src/ptb_api/preferences.py`、`backend/src/ptb_api/recording_models.py`、`backend/src/ptb_worker/recording_child.py`、`contracts/{openapi.json,module-preference-fields.json,generated/api.ts}`。
  - 桌面宿主与各桥接：`desktop/src/ptb_desktop/media_formats.py`、`desktop/src/ptb_desktop/media_bridge.py`、`desktop/src/ptb_desktop/file_provider.py`、`desktop/src/ptb_desktop/task_bridge.py`、`desktop/src/ptb_desktop/annotation.py`、`desktop/src/ptb_desktop/host.py`、`desktop/src/ptb_desktop/{m05,m06,m07,m08,m11}_bridge.py`、`desktop/src/ptb_desktop/recording/{jobs,service}.py`、`desktop/src/ptb_desktop/vocal_tract/{recording_decode,client}.py`。
  - 共同前端、主页转换器与三语本地化：`frontend/src/platform/{media-formats,media-import,denoise,browser-recording-project,research,desktop,m05,m11}.ts`、`frontend/src/app/{AppShell.vue,AppIcon.vue}`、`frontend/src/components/ResearchUpload.vue`、`frontend/src/modules/media-converter/{types.ts,MediaConverterPage.vue}`、`frontend/src/modules/{recording,lip-extraction,vocal-tract,parameter-estimation,parameter-display,egg-analysis,lpc-spectrum,speech-synthesis,phonation-synthesis,pitch-manipulation,spectrogram-to-audio,mfa,annotation,perception}/` 对应页面与辅助模块、`frontend/src/i18n/locales/{zh-CN,en,ja}/{media-converter,recording,lip-extraction,vocal-tract}.json` 及生成文件。
  - 自动化测试与台账：`packages/phonetic_core/tests/test_recording_core.py`、`desktop/tests/test_media_conversion.py`、`frontend/tests/media-denoise.test.ts`、[台账](docs/plans/task-ledger.json)（`MEDIA-DENOISE-CONV-20261121`）。
- **验证情况与未测范围**：待随后的全套复验与 `run_quality_gate.py --scope app --mode full` 执行完毕后在本机确认并由最终答复报告实测结果；依井井本次要求暂不执行最终 EXE 打包，真实桌面 Qt 窗口界面交互与实机麦克风/摄像头录制流程尚未上机点验。

### 2026-11-21 · M17 国际音标表 Plus 按图 1 重排为 15×13 矩阵并完成 Hydrogen 语音学审校修订

- **矩阵排布与符号完整对齐**：依图 1 扩展辅音表重构 M17 IPA `extended` 辅音矩阵为 15 列 × 13 行，新增 `columnGroups` 二级表头（`口腔构音` 12 列与 `喉部构音` 3 列：喉(开)/喉(闭)/上喉(咽)），支持单元格子行堆叠（`rows`）、左/右对齐（`align`）及声门闭锁/咽爆发分割栏（`split`）。
- **扩展字母与无连音线塞擦音体例**：按图 1 补全并对齐全部 137 个组合/扩展输入条目（总目录由 625 增至 655，IPA 381 / extIPA 209 / VoQS 65；`extended` 含 220 唯一入口与 223 处放置，其中 `ʍ w ɥ` 在近音行各横跨唇-软腭与唇-硬腭两栏；`ǂ` 置硬腭栏，`ʜ ʢ` 置颤音栏），依井井确认移除塞擦音及喷音塞擦音的连音线，龈-腭塞擦音采用 `ȶɕ / ȡʑ / ȶɕʼ`，舌唇塞擦音 `t̼θ̼ / d̼ð̼` 置于下子行，无声内爆音统一采用下置清化圈（`ɓ̥ ɗ̥ ᶑ̥ ʄ̥ ɠ̥ ʛ̥`）。
- **Hydrogen 语音学审校与三语本地化同步**：修正高、中、低优先级术语与说明问题（含 `ʔ` 去清声命名与喉(闭)说明、`V͈` 紧声与喷音区分、卷舌动词表述、`ʜ/ʢ/ʍ/ɧ/ʡ/ǃ/ǂ` 体例说明、非肺部气流喷音逐条描述与英文来源定位、`extipa` 上咽/腭咽/软腭背向构音说明、日文 `voqs-lingual-012` 与 `extipa-voicing-025` 及 `extipa-consonants-015` 英文译名等），并完整同步 `zh-CN` / `en` / `ja` 三语 `ipa-plus-catalog.json`、`ipa-plus-sources.json` 与 `ipa-plus-content.json`。
- **M10 声道与 M12 标注键盘联动兼容**：[presets.js](frontend/public/vocal-tract/presets.js) 新增 `canonicalIpa` 规范化回退匹配以保持既有 M10 出厂包免改写兼容，并重新运行 `scripts/register_m10_resources.py` 同步资源清单；[IpaKeyboardChart.vue](frontend/src/modules/annotation/IpaKeyboardChart.vue) 与 [generate-ipa-keyboard.mjs](frontend/scripts/generate-ipa-keyboard.mjs) 同步支持二级表头与压缩字段（`keyboard.json` 86,730 字节 < 90,000 上限）。
- **涉及文件**：[scripts/verify_m17_catalog.py](scripts/verify_m17_catalog.py)、[scripts/m17_catalog_r2.py](scripts/m17_catalog_r2.py)、[scripts/verify_m16_m17_frozen.py](scripts/verify_m16_m17_frozen.py)、[scripts/verify_m17_r3_qt.py](scripts/verify_m17_r3_qt.py)、[frontend/src/modules/ipa-plus/](frontend/src/modules/ipa-plus/README.md)（`types.ts`、`chart-localization.ts`、`ChartView.vue`、`catalog.json`、`symbol-content.json`、`keyboard.json`、`README.md`）、[frontend/src/modules/annotation/IpaKeyboardChart.vue](frontend/src/modules/annotation/IpaKeyboardChart.vue)、[frontend/scripts/generate-ipa-keyboard.mjs](frontend/scripts/generate-ipa-keyboard.mjs)、[frontend/public/vocal-tract/presets.js](frontend/public/vocal-tract/presets.js) 及资源清单、`frontend/src/i18n/locales/{zh-CN,en,ja}/ipa-plus-{catalog,sources,content}.json` 与 `reviews.json` / `generated/keys.ts`、`docs/references/m17-symbol-coverage.csv`、定向单测 [m17-ipa-plus.test.ts](frontend/tests/m17-ipa-plus.test.ts)、[m17-r2-sources.test.ts](frontend/tests/m17-r2-sources.test.ts)、[m17-r3.test.ts](frontend/tests/m17-r3.test.ts)、[m10.test.ts](frontend/tests/m10.test.ts)、历史 E2E [geolinguistics-native-options.cjs](tests/e2e/geolinguistics-native-options.cjs)、说明书 [m17.json](manual/chapters/m17.json) / [project.json](manual/project.json) 检索索引与[台账](docs/plans/task-ledger.json)。
- **验证与未完成项**：
  - 隐藏 Qt WebEngine 实屏与交互验证通过：[verify_m17_r3_qt.py](scripts/verify_m17_r3_qt.py) 核验 12 组 `1366×768` / `1920×1080`、浅深主题、1x / 1.5x 缩放布局、15×13 矩阵 DOM（2 个二级表头组 / 2 个分割格 / 13 行）、禁用态 `点击播放` 保护、鼠标点选输入与撤销、`Alt+Enter` 无损详情检查均通过，报告与截图见 `output/validation/m17-r3/qt-7379e2a1a14841ea8d4a063e189cd33e`（前一轮因旧版启用态 `点击播放` 假定失败的记录保留于 `qt-e00da4f2d47348c6a4993dc4a8452840`）；人工目检 `1920-light-1.png`、`1920-light-1.5.png`、`1920-dark-1.png`、`1366-light-1.png`、`1366-light-1.5.png`、`1366-dark-1.png` 确认二级表头、分割格、子行堆叠与行标 `喷音` / `啧音` 显示准确。
  - `manual/validate.py --project manual --strict` 零错误零警告（22 章 / 1,128 资源 / 2,484 检索条目）；`verify_m17_fonts.py` 全量复现构建仍缺离线缓存 `NotoSansMath-Regular.ttf`，已直接核验 `PTBIPAPlus-Regular.ttf` 全部 269 码位零缺失；说明书章节配图重拍与最终 EXE / macOS 打包本轮未执行。

### 2026-11-20 · M10 声源预设统一、抖动重接与二维/三维模型外观重做（进行中）

井井授权两类改动，分开记账。声源部分（预设、基频抖动）已在源码实现并做了源码级验证，浏览器 Wasm 运行包未重建；二维、三维外观、舌部联动与独立嵌入入口已在源码实现并经独立 Chrome 截图与交互实测，Qt 宿主与最终 EXE 未验。

- **科研语义变更**（`M10-VTL-SOURCE-20261120`）：新增 [ADR](docs/decisions/ADR-M10-vtl-source-presets.md)。声源预设将全部改读 speaker 文件的声门形状，移除自定义 `voiced`、`voiceless`、`whisper`；基频抖动改接 VTL `flutter`，停用现有 jitter 路径；振幅抖动先测量再修改。[旧 ADR](docs/decisions/ADR-M10-pressure-perturbation.md) 原位加了替代说明，[索引](docs/decisions/ADR.md)加了链接。
- **外观与操作方式（`M10-MODEL-VISUAL-20261120`，源码与独立 Chrome 已验）**：只改显示、网格、材质、灯光、交互和拖拽映射，VTL 参数名、范围、单位、面积计算与原生声道几何不动。
  - **显示与交互重做**：二维矢状面重画软组织由表面向内渐淡着色、器官层次、圆环控制点与避让标注，并修正舌体左下裁剪缺块与底部图例底色遮挡颈部两处问题；三维模型改用 `head-model.mjs` 细分头颈网格并与唇网格缝合，`face-model.mjs` 驱动侧面唇颌轮廓随 JA/LP/LD 形变，默认半剖面采用模板缓冲封盖与轮廓线（可通过工具栏 `#fullModelToggle` 切换完整模型），鼻腔改同色系内衬，控制点改面向镜头的绿色圆环贴图（`THREE.Sprite`），支持直接按住舌/唇/软腭本体拖动（头部与空白处旋转）；头壳配准集中到 `anatomy.mjs` 的 `registerHead`（下颌前移约 0.7 cm 包住下切牙与下唇）。
  - **追加能力**：`controls.mjs` 新增 `TONGUE_FOLLOW` 舌部拖拽联动（按住 Alt 退回单点）；实测原有 Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z 一步撤销与重做正常；新增独立嵌入入口 `embed.mjs`、`embed.css`、[嵌入用法说明](docs/development/m10-vocal-tract-view-embed.md)与可运行示例 [docs/examples/m10-vocal-tract-view/index.html](docs/examples/m10-vocal-tract-view/index.html)（含 `sample-JD2.json`）。
  - **涉及文件**：`frontend/public/vocal-tract/` 下 `scene.js`、`geometry.mjs`、`anatomy.mjs`、`controls.mjs`、`app.js`、`styles.css`、`v3.css`、`jd2-jaw.mjs`、`stage-reference.mjs`、`inverse-player.mjs` 及新增 `face-model.mjs`、`head-model.mjs`、`embed.mjs`、`embed.css`；`frontend/tests/m10.test.ts`、`scripts/verify_m10_r11_geometry.mjs`；文档与示例 [验收报告](docs/testing/m10-model-visual-20261120.md)、[嵌入说明](docs/development/m10-vocal-tract-view-embed.md)、`docs/examples/m10-vocal-tract-view/`、`docs/README.md`、`docs/ARCHITECTURE.md`、`frontend/ARCHITECTURE.md`、`frontend/src/modules/vocal-tract/README.md`、`docs/project-status.md`、`docs/plans/task-ledger.json`。
  - **验证与清理（Windows 11，独立无头 Chrome 软件渲染）**：改前、改后同机位截图各 30 张与 7 张并排对比图（位于 `output/validation/m10-model-visual-20261120/`），已人工复核最终重截图确认舌体填充与图例底色修复生效；27 次 0.8–1 cm 拖拽实测舌正中矢状截面积变化联动平均 4.8 % / 最大 13.8 %（单点平均 5.6 % / 最大 14.7 %，近似压低极值而非严格守恒），220 次调参与 27×2 次复测及真实鼠标拖拽的 Ctrl+Z/Y 均通过且无页错；嵌入示例页只读切换与浅深主题显示正常；代码完稿时 `vue-tsc --noEmit`、`frontend` `npm test`（957 通过）、`register_m10_resources.py --check`（136 项无差异）与统一门禁 8/8 通过。2026-11-22 收尾复验：`register_m10_resources.py --check` 136 项无差异、`npm --prefix frontend test` 965/965 通过（含 `m10.test.ts` 16/16）、`run_quality_gate.py --scope app`（quick）通过 7/8（`validate_docs`、三项契约/UI 数据检查、`frontend_i18n_check`、`frontend_typecheck`、`pytest_architecture_and_contracts` 全通过，仅 `check_architecture` 因工作区未提交 M17 手册既有的 3 项 `ARCH-ASSETS` 漂移失败，M10 零错误）。清理：`drag-report.json` 已移至 `output/validation/m10-model-visual-20261120/` 保留，已删除该目录下 `scratch/`、`view/`、`before/before-failure.png` 与 `HANDOFF.md`，并结束 18791/18792 两个临时 Python 服务进程。
  - **未验项与已知边界**：Qt 桌面宿主、最终 EXE、真实显卡、触屏与 macOS 未验；`tests/e2e/` M10 脚本与 `scripts/verify_m10_*qt.py` 未运行（三维控制点已由小球改为 `THREE.Sprite`，相关断言需运行时确认）；`verify_m10_r11/r12` 三个几何脚本因历史输入已清理未跑；W02、同步视频、剪辑舞台、反演回放未逐页截图；嵌入入口带 `pose` 回调的可编辑模式未另接引擎做端到端测试；已知视觉边界含 `/i/` 前推 1 cm 极端拖拽时舌尖在切牙间挤窄、三维剖面喉下颈柱与咽腔交界台阶切面、隐藏头壳时 `/u/` 唇缘飞边及深色完整模型颈部叠色环。
- [计划](docs/plans/2026-11-20-m10-source-and-model-visuals.md)列出四块改动各自涉及的文件和验证方式；[台账](docs/plans/task-ledger.json)新增两条 `in_progress` 条目。
- ADR 中 flutter 公式和“声门形状不控制 F0 与肺压”两处已对照构建所用的 `VTL2.4-API-source.zip` 核实并注明源文件行号。
- 井井已确认 flutter 默认取 25 %（用滑块调整）、耳语选项随旧预设移除。
- **声源预设（已实现）**：所有说话人的预设都从 speaker 文件的声门形状读取，JD2 和 W02 走同一条路径；`source_models.py` 不再保存预设数值；声源模式下拉按当前说话人的形状列出，没有 `voiced`、`voiceless`、`whisper`。旧模式名仍可读并映射到 `modal`、`voiceless-fricative`、`h`；数值齐全的旧声源原样保留，界面显示“旧版数值”。塞音清声段改用 `voiceless-plosive`，静音帧改用 `voiceless-fricative`。
- 随包数据：`default-presets.json` 的 t / l / n 和 `mandarin-pinyin.json` 的 52 条浊声改存 `modal` 引用，25 条逐音校准数值保留并标 `custom`（SHA-256 `a9c00959…` → `f5b410e4c7cceef1ea1bb5839f9332663c1f615e202a7550759984352a506210`）；起点脚本、`jd2_starters.py`、8 个出厂包和资源清单按生成入口重新生成。W02 拼音包的 52 条浊声原来带的是 JD2 式旧值，现在是 W02 的 `modal`。`presentation-metadata.json` 只更新了声源相关的键。`register_m10_resources.py` 有同期改动，重新登记时 `behavior_revision` 文案随之变化，不是本任务的决定。
- 测试：新增 `packages/phonetic_core/tests/test_vocal_source_presets.py` 和 `frontend/tests/vocal-source-presets.test.ts`，期望值由测试自己解析 speaker XML 得到；parity、e2e 和验证脚本里的旧模式名改为形状名并传入当前说话人的预设，没有放宽容差。清声段断言由 `== 0` 改为 `<= 0`，因为 `voiceless-plosive` 的相对振幅是 −1。
- 验证（Windows 11，`.venv\m14`，源码级）：声道 parity 270 通过、3 失败；核心 `-k vocal` 126 通过、2 失败；前端 `vue-tsc` 通过、`node --test` 956 通过；i18n、资源登记、出厂包和起点的 `--check` 通过；固定显式声源下 24 个姿态的面积函数和音频摘要与改前 0 差异。5 个失败与声源无关，清单见[计划](docs/plans/2026-11-20-m10-source-and-model-visuals.md)的“分工与进度”。
- 训练工程 `F:\TensorTract3_Train\src\tt3` 已只读核对：训练数据的常态浊声以 JD2 `modal` 为中心，flutter、jitter、shimmer 都是 0。
- 预设收尾：`session.py` 删除两行残留的 `live.source` 初始化（曾使 backend 声道测试回归）；删除三份临时基线副本，保留 `baseline-before.json`。
- **基频抖动改接 flutter（科研默认值变更，已授权）**：声源面板的“基频抖动”滑块、全局调整和区段特征改为驱动 VTL `flutter`（0–100 %），默认取说话人 `modal` 形状的 25 %，实际 F0 因此有最大约 ±26 音分的慢速漂移，需要精确音高时调到 0。Schoentgen 随机 jitter 在所有合成路径置 0，旧文件和偏好里的 `jitter` 值保留但不参与合成，声源面板提示已停用。抖动方法号 `m10/source-2`，`m10/source-1` 可读。反演重合成与句子反演显式使用 flutter 0，行为不变。
- **振幅抖动**：实测 shimmer 与强度成线性，强度 100 对应局部 shimmer 约 13.5 %（JD2）/ 9.3 %（W02）。补丁未改（不重编原生库、无来源变化），界面提示写明换算。
- 涉及文件（抖动）：核心 `perturbation.py`、`engine.py`、`sequence_controls.py`、`suprasegmentals.py`、`animation.py`、`coarticulation.py`、`document.py`、`inversion_audio.py`、`sentence_inversion.py`；`backend/src/ptb_worker/sentence_inversion_child.py`、`backend/src/ptb_api/preferences.py`；前端 `app.js`、`index.html`、`articulation.mjs`、`inversion.ts`、`InversionParameters.vue`、三语 `vocal-tract-frame.json` / `vocal-tract.json`（新增 5 键、删 4 键、改 1 键）、`reviews.json` 与生成的文案文件；测试 `test_vocal_source_perturbation.py`（新增）、`test_vocal_smoothing_features.py`、`test_vocal_browser_controls.py`、5 个 `tests/e2e/vocal-*.cjs`、`scripts/verify_m10_shared_qt.py`；测量脚本 `tests/support/measure_m10_source_perturbation.py`（新增）与 `measure_m10_source_baseline.py`；文档 ADR、计划、模块说明、`packages/phonetic_core/ARCHITECTURE.md`、[验收报告](docs/testing/m10-vtl-source-perturbation.md)。
- 验证（抖动之后，Windows 11、`.venv\m14`，源码级）：flutter 实测偏移与上游公式相符，设置路径与直写原生向量结果相同；固定显式声源、flutter 0 时 24 个姿态的几何与无扰动音频 0 差异，差异只在带种子的 jitter 组；核心 `-k vocal` 137 通过 2 失败、声道 parity 273 通过 3 失败、backend `-k vocal` 35 通过 1 失败、desktop `-k vocal` 11 通过，失败均为计划中已知的无关项（MP4 编码环境、桌面桥 `vocal_slots`、同期协同发音测试）；前端 `node --test` 956 通过、`vue-tsc` 通过；i18n、资源登记、出厂包、起点 `--check` 通过。统一门禁结果见下条。
- 统一门禁 `run_quality_gate.py --scope app`（quick）8/8 通过。第一次运行 `validate_docs` 因同期改动的 `scripts/validate_docs.py` 报 `SRC-OPENSAUCE` 链接失败，复跑时已消失；第二次 `check_architecture` 报模型对话的 `geometry.mjs`、`jd2-jaw.mjs` 资源哈希不符，重跑 `register_m10_resources.py` 登记后通过，两处都没有改对方文件。
- 服务器回退子进程修复：`ptb_worker.vocal_child` 以 `live=None` 构造会话，上面那两行曾使其启动即崩溃（网页端 `/api/v1/vocal/sessions` 返回 503）；删除后可启动，`BrowserAudio` 的 `source=None` 由 `Engine.glottis` 取说话人 `modal`，实测与显式 `modal` 声门向量相同。新增 `backend/tests/test_vocal_child_startup.py`，用真实子进程走一遍 meta、0.5 秒试听与 `audio/pull`。
- **网页版实时合成（井井 2026-11-20 要求核实后放开）**：核实结论是，自 3.0.4 起网页版优先在用户本机计算（Worker + VTL Wasm），这条路径本来就允许边调姿态边实时合成，提示框和实时按钮禁用只在本机组件启动失败、改由服务器计算时出现；线上 `/app/` 的 Worker 与 `vocal-wasm` 包哈希一致（只读核对）。服务器回退仍由服务器计算，保留 0.5 秒试听限制。提示文案改为说明“本机组件未能启动、当前由服务器计算”，并告知本机组件可用时网页版可以实时合成、可刷新重试（三语 2 个键改值，`reviews.json` 同步）。新增 `backend/tests/test_vocal_browser_realtime.py`：用浏览器端同一份 Python 状态机（`BrowserVocalRuntime`，本机原生库）连续拉流、发声中改姿态与 F0、停止后收到 EOF。`tests/e2e/vocal-browser-controls.cjs` 的提示断言改为新文案。
- 验证（以上两项，Windows 11、`.venv\m14`）：backend `-k vocal` 37 通过、1 失败（MP4 编码环境，既有）；前端 `node --test` 956 通过；i18n `--check` 通过；统一门禁 8/8 通过（期间按分工重跑 `register_m10_resources.py`，登记模型对话改动的 `scene.js` 与新增的 `face-model.mjs`）。浏览器内实际实时播放（欠载、停止）未在真实 Wasm 中验证。
- **旧 `voiced` 默认数值静默改为 `modal`（井井 2026-11-20 决定，科研默认值变更）**：读取工程、关键帧和个人构型时，模式为 `voiced`、五项控制齐全且张开 0.2 mm、后部间隙 3 mm²、振动 1 的声源改用当前说话人的 `modal` 形状，保留气压和试听增益；改过数值或另存上缘的 `voiced`，以及旧 `voiceless`、`whisper` 数值，仍原样保留。读取时不回写，用户再次保存后才落盘；这些帧的音色会改变。实现：核心 `source.py`（`is_legacy_voiced`、`LEGACY_VOICED_VALUES`）、`engine.py` 元数据新增 `legacy_voiced_values`，前端 `presets.js`（`isLegacyVoiced`）和 `presentation-metadata.json` 同步；随包数据中没有以 `voiced` 存储的声源，不受影响。同日决定反演模板库暂不重建。ADR“兼容”一节和计划已修订。测试：核心 `test_vocal_source_presets.py` 新增迁移用例（期望取自 speaker XML 与 3.1.x 旧预设数值），原“旧值原样保留”用例改用编辑过的 `voiced`；`transfer_source` 对旧默认 `voiced` 的期望改为 W02 `modal`；前端 `vocal-source-presets.test.ts` 同步。验证：核心 `-k vocal` 143 通过、2 失败（W02 协同发音 guard，既有）；声道 parity 273 通过、3 失败（`vocal_slots` 与 MP4，既有）；backend `-k vocal` 37 通过、1 失败（MP4）；前端 `node --test` 957 通过；统一门禁 8/8 通过（重跑 `register_m10_resources.py`，同时登记了模型对话改动的 6 个文件）。Wasm 运行包内的 Python 源码同样未重建，网页本机路径在重建前仍保留旧数值。
- 未完成：Wasm 运行包未重建（本机无构建目录与 Emscripten，blocked），重建前浏览器路径仍是旧声源行为；e2e 与 Qt 验证脚本已改未跑；独立 Chrome 界面检查未做。井井 2026-11-20 已决定：反演模板库暂不重建；已存旧 `voiced` 默认数值静默改为 `modal`（已实施，见上）；shimmer 补丁暂不改，保留换算提示；网页服务器回退保留 0.5 秒试听限制。清音起点先保留原校准数值，改用 speaker `voiceless-*` 形状并重做擦音校准列入后续任务。计划、ADR 状态行、台账与当前状态已同步（文档修改，未另跑门禁）。

### 2026-11-19 – 20 · 官网三轮精修、Hero 实声视觉重设与线上三语发布

按井井第三轮排版与 Hero 多轮审美定稿反馈完成 `temporary-site/` 全部改造并经原子发布器部署至公网（`ra4bee50e05ec536d`）：

- **版面、交互与多语精修**：为中/日长段落（`#updates`、`#next`、`#faq`、`#a-small-note`、`#lab`）启用两端对齐，同时通过 [site-languages.css](temporary-site/site-languages.css) 保持英文左对齐；将 `#next-ipa` 中《人是猫》视频下移至文字下方并居中放大；移除 `#next-spectrogram` 中全部 6 枚「查看五路语谱图对照」按钮，保留悬停/聚焦试听按钮即显五路语谱图对照；为 `#next` 双可折叠卡片与站内徽章、文献卡、实验卡及按钮补充细微悬停微动效，并修复 `.hero.motion-paused` 与 `.feature-ribbon` 分隔语法；将 `#feedback` 改为双栏紧凑布局；压紧 `#faq` 题行间距并将整体折叠为 `#faq-drawer` 移至页面末尾（`#methods` 保持在 `#lab` 与 `#updates` 之间，顶栏与阅读目录同步更新至第 11 项并在跳转 `#faq` 时自动展开）。同步补充 [en.json](temporary-site/locales/en.json) 与 [ja.json](temporary-site/locales/ja.json) 新增 6 条键（双语各 `1,123` 条）并重新生成三语静态页。
- **Hero 右侧实声视觉定稿**：移除 `.spectrum-scan` 扫描动画、橙色弯曲笔触（`.coral-stroke`）与黄色星点装饰（`.spark` / `.spark-two` / `@keyframes accent-breathe`）；背景装入桌面真人录音《你们是几位.wav》（`0.16–1.04` s）生成的 **`R2` 极光双叠高窄带谐波语谱图**（`920×860` 高宽无框羽化，行向谱倾斜平衡与高对比紫青谐波丝带叠透亮柔紫宽带雾，[hero-spectrum.webp](temporary-site/assets/hero-spectrum.webp) `188,558` B、`sha256` `330c43e18a5f1016314245b38b1989a823dd056cce4d4e5380eebfe7594938c0`，[hero-spectrum.png](temporary-site/assets/hero-spectrum.png) `931,243` B）；左上 `[ʂ]` 徽章替换为基于 W02 `[a]→[i]→[u]` 实测轮廓的 **`B6` 珍珠琉璃白卡** 放大居中静音二维正中矢状声道 SMIL SVG 动画（参照 M10 `duet-stage.ts` 改为舌背内法线双层渐层软组织带并限位在口底线 `lower_cover[10:]` 之上、适度节制 `[u]` 圆唇伸出量 `LP=0.34`/`LD=0.36` 与无过冲唇轮廓闭合并羽化鼻腔顶缘，`sha256` `1921adf0dec9190dcdbf1e4ec9d140187cdec328acc22a1d885171317c11a000`）；底部 `[a] [i] [u]` 标尺卡片移除 [site.js](temporary-site/site.js) 假正弦波生成器，换用从官网 `vowel-a.wav`、`vowel-i.wav`、`vowel-u.wav` 稳态 3 个声门周期（48 kHz、160 Hz）直采的分层渐变真实声学波形 SVG（免 JS 可见），同步更新 [provenance.json](temporary-site/assets/provenance.json)。
- **涉及文件**：[home.zh-CN.html](temporary-site/content/home.zh-CN.html)、[site.css](temporary-site/site.css)（`80,464` B <= `85,917` B，均值 `83.21` B/行 <= `180`，纯 LF）、[site-languages.css](temporary-site/site-languages.css)、[site.js](temporary-site/site.js)（`44,524` B <= `45,000` B，纯 LF）、[provenance.json](temporary-site/assets/provenance.json)、[hero-spectrum.webp](temporary-site/assets/hero-spectrum.webp)、[hero-spectrum.png](temporary-site/assets/hero-spectrum.png)、[en.json](temporary-site/locales/en.json)、[ja.json](temporary-site/locales/ja.json) 及生成后的 `index.html` / `en/` / `ja/`、[verify_website.cjs](scripts/verify_website.cjs)、[verify_website_languages.cjs](scripts/verify_website_languages.cjs)。
- **验证结果与未验项**：最后一次代码/素材编辑后已通过 `build_website_i18n.py --check`（双语 `1,123` 键、`changed=[]`）、`run_quality_gate.py --scope website --mode full` 4/4 全通过（`check_website_architecture` `5.13` s / `0` 错误且 Wave 2 债务全 `0`、首屏冷加载 `520,306` B <= `528,694` B、`website_unit_tests` `8.47` s、`verify_website` `123.03` s、`verify_website_languages` `35.45` s，见 `output/validation/website/verify-1795107360056-66996/report.json` 与 `output/validation/website/languages-1795107483280/report.json`）、`WEBSITE_MOTION_ONLY=1` 专项复核（`heroMotionRange=17.23055`、`webEntryMotionRange=5.93296`，见 `output/validation/website/verify-1795107559707-54088/report.json`）及 `website_audio_baseline.py`（`6` 组控制音档零改动）；并在 6 帧声道插值形态及 `1440 / 1024 / 900 / 800 / 390 / 320` 六档宽度 Chrome 截图实测零横向溢出。线上部署回执 [deployment.json](output/validation/website/website-97ee513f0a58495f861084f1b2753238/deployment.json) 确认 `release = ra4bee50e05ec536d`（备份 `/var/backups/phonetictoolbox-website/website-97ee513f0a58495f861084f1b2753238`、`244` 项资源、`ptb-feedback.service` PID 未变、nginx 与 `papers/catalog.json` 未改）；公网 HTTPS 字节回读（`index.html` `45ddfbf8468d...`、`en/index.html`、`ja/index.html`、`hero-spectrum.webp`、`site.css` 均 `200` 且 SHA-256 与清单完全一致）、`WEBSITE_ORIGIN=https://www.phonetictoolbox.com/ WEBSITE_READONLY=1 node scripts/verify_website_languages.cjs`（[report.json](output/validation/website/languages-1795108758512/report.json)，`errors: []`）及线上 `1440×900` / `390×844` 实际截图目视复核全部通过；临时 SSH 适配与状态快照已删除。未验/待办：`git commit` 与 `git push`（待井井确认同步范围后执行）、Safari / Firefox 渲染以及实体手机触控复验。

### 2026-11-19 · 官网版面重设计、五项修订与三语线上发布

按井井两轮本地预览与上线授权完成官网版面重设计、专项修订并原子发布至公网（`r771da99b5a1396d8`）：恢复站酷快乐体（`Playful`）在中文顶部导航、模块标题、教程按钮、问答编号、更新戳记、`#next` 故事正文、预览标签与阅读目录标题中的使用，并将 [ZCOOLKuaiLe-Regular.ttf](temporary-site/assets/fonts/ZCOOLKuaiLe-Regular.ttf) 从基底全集子集化为 1,218 个码位 / 1,327 个字形（209,296 B，简体正文与 UI 标签零缺字，首屏冷加载合计 520,306 B <= 528,694 B）；恢复桌面导航栏彩色圆点与错落渐变胶囊标签、`翻到哪一页？` 手账浮层目录样式及 `<= 767px` 窄屏悬浮 `目录` 与 `↑` 控件；精简首屏下载区为悬停/聚焦提示框，并将 17 项工具巡游卡片收拢为四主题选项卡章节；根据第二轮反馈：将小实验 03 卡片替换为基于桌面 `你们是几位.wav.ptbi.json` 导出的 [v3.1.5-inversion-nimen-shi-jiwei.mp4](temporary-site/assets/videos/v3.1.5-inversion-nimen-shi-jiwei.mp4) **W02-2D 正中矢状截面**演示并混入 M10 反演重合成音频（1280x720，60 fps，1.40 s，162,105 B，与参考重合成音频波形互相关 0.995470）；常见问题扩充至 12 条；`#next` 改版为可折叠实验手记，默认展开 `IPA 合成 · TensorTract3`（补充正使用 VTL 2.4 / R21 + TAM 模拟咿呀学语合成 90 小时数据并用 WavLM 分四阶段自训及中英自然语料微调 TensorTract3 模型的真实进展，右栏嵌入《人是猫》视频），`短时窗语谱图重建` 改设为默认折叠双栏；在 `#updates` 的 `v3.1.5` 预览卡片顶部设置醒目的 `敬请期待 · 尚未上线` 提示条并标注预计 2026 年 11 月 30 日前上线（保留当前 3.1.3 公开下载入口）；移除 `#contact` 引导段落及对应冗余样式 `.contact-intro p`；将页脚统计 `查看时段` 默认选项由最近 30 天切换为 `全部记录` 并清理冗余历史状态提示。发布阶段 `publish.py` 并发基线校验捕获线上同步推送的 `PhoneticIPA 输入法 Windows / Android 0.1.9` 更新，随即合并至三语页面、恢复 [ime-downloads.css](temporary-site/ime-downloads.css) 中丢失的 `.ime-guide-button`（「使用教程」）立体按钮样式并更新英日两语目录（各 1,120 条词条）与 [verify_website.cjs](scripts/verify_website.cjs) / [verify_website_languages.cjs](scripts/verify_website_languages.cjs) 断言后完成原子上线（未修改服务器 nginx 配置、`papers/catalog.json`、`ptb-feedback.service`、`/app/` 工作台或执行 `git push`）。

- **涉及文件**：[home.zh-CN.html](temporary-site/content/home.zh-CN.html)、[site.css](temporary-site/site.css)（85,904 B <= 85,917 B）、[site.js](temporary-site/site.js)（44,826 B）、[ime-downloads.css](temporary-site/ime-downloads.css)、[ZCOOLKuaiLe-Regular.ttf](temporary-site/assets/fonts/ZCOOLKuaiLe-Regular.ttf)、[provenance.json](temporary-site/assets/provenance.json)、[assets/videos/provenance.json](temporary-site/assets/videos/provenance.json)、[v3.1.5-inversion-nimen-shi-jiwei.mp4](temporary-site/assets/videos/v3.1.5-inversion-nimen-shi-jiwei.mp4) 与海报图、[en.json](temporary-site/locales/en.json)、[ja.json](temporary-site/locales/ja.json) 及生成后的 `index.html` / `en/` / `ja/`、[verify_website.cjs](scripts/verify_website.cjs)、[verify_website_languages.cjs](scripts/verify_website_languages.cjs)。
- **验证与未验边界**：统一官网门禁 `run_quality_gate.py --scope website --mode full` 4/4 全通过（`check_website_architecture` 0 错误、`website_unit_tests`、`verify_website` 128.57 s、`verify_website_languages` 33.89 s）；`WEBSITE_VOCAL_VIDEO_ONLY=1`、`WEBSITE_NEXT_ONLY=1`（30 条锁定 WAV SHA256 与完播、`ZCOOL KuaiLe` CDP 实字体及 5 档宽度）、`website_audio_baseline.py`（6 组控制音频未改）及 W02-2D 正中矢状重合成音轨相关性核验全部通过。经原子发布器部署至生产服务器后，回执 [deployment.json](output/validation/website/website-62de6e7e47014996ac9a5b0c7ced71c2/deployment.json) 确认 `release = r771da99b5a1396d8`（备份 `/var/backups/phonetictoolbox-website/website-62de6e7e47014996ac9a5b0c7ced71c2`、`245` 项资源、`ptb-feedback.service` PID 未变、nginx 配置与论文目录未改）；公网 HTTPS 字节读回（`/`、`/en/`、`/ja/`、新 `W02-2D` MP4 及 `ime-downloads.css`）、`WEBSITE_ORIGIN=https://www.phonetictoolbox.com/ WEBSITE_READONLY=1 node scripts/verify_website_languages.cjs`（三语 19 档宽度、播放跳转与零写请求）及公网展开后 `PhoneticIPA 0.1.9` +「使用教程」按钮截图目视核验全部通过；临时上传包与 scratch 目录已清空。未验项：Safari / Firefox 跨浏览器渲染、实体手机触控、`git push` 及尚未发布的 Windows 3.1.5 安装包。

### 2026-11-19 · 工程清理、治理宪法与工作台/官网全量审查修复

完成基于二次深度审阅清单的工作区清理（Wave 0）、最高级别工程治理宪法与机械门禁（Wave 1）、工作台全端与官网修复重整（Wave 2）及基线收紧与独立复核（Wave 3）。面向用户的主要可见改进包括：修复多处科研计算失真与导出异常（M01 频谱斜率、SHR 16 kHz 盲区、SwiftF0 静音/浊音遮罩、唇形 200 ms 最大间隔；M03 方法切换旧轨迹错位与批量 F0 导出；M10 录音反演观测/驱动基频分离与高音域支持）；工作台去除误导焦点外框、绑定真实版本号、修复异常设置状态卡死并补充多处本地化提示；官网完成桌面/平板/移动三端排版重构、无 JS 降级可用性修复、邮箱切换草稿隔离、440 条学术引用对齐与字体/图表/视频轻量优化（首屏 6 项冷加载资产合计由 6,088,808 B 降至 528,694 B，演示视频由 81.1 MB 压缩为 38.5 MB）。

- **Wave 0 工作区清理与重构**：释放仓内 67.85 GiB（353,727 个文件）及 `%TEMP%` 99.60 MB（600 个文件），安全解绑 3 处旧测试 NTFS 联接并保留全部 67 项受保护路径与 `.venv/nspp-cuda` 联接；将 325 个一次性或过时脚本归档至 [scripts/archive](scripts/archive/README.md)；迁入 [resources/research/reaper.exe](resources/research/reaper.exe) 并更新 52 处活动引用；升级根 `pyproject.toml` 至 `3.1.5`（`>=3.11`）；归档历史更新记录与项目状态至 [pre-3.1.3 归档](docs/archive/CHANGELOG-pre-3.1.3.md) 与 [状态历史](docs/archive/project-status-history-20261119.md)，清理回执留存本机 `output/maintenance/cleanup-20261119.json`；清理同日重复生成的 13 个网站临时验证目录并保留最新完整通过回执。
- **Wave 1 治理宪法与机械门禁**：制定 [最高级别工程架构与编码红线](docs/development/ENGINEERING_CONSTITUTION.md) 及 19 模块单一事实源 [modules.json](contracts/modules.json)，新增根 `ruff.toml`、允许清单与棘轮基线；升级 [check_architecture.py](scripts/check_architecture.py)，新增 [check_website_architecture.py](scripts/check_website_architecture.py)（含 CSS 本地 `assets/` 目标存在性检查）及统一入口 [run_quality_gate.py](scripts/run_quality_gate.py)；补充 [Japanese-MFA-dictionary-CC-BY-4.0.txt](frontend/public/licenses/Japanese-MFA-dictionary-CC-BY-4.0.txt) 许可登记与 5 处声道前端资源哈希至 [resource-manifest.json](contracts/resource-manifest.json)，Wave 3 收紧后 Ruff、AppShell 硬编码、M19 设置缺失、版本硬编码、UI 外框与官网 14 项存量债务全部清零。
- **Wave 2 工作台应用修复**：科学核心（`packages/phonetic_core`）修复 S1–S13、唇形最大间隔与 M10 v12 交换文档并新增 [test_scientific_invariants.py](tests/architecture/test_scientific_invariants.py)；后端与桌面（`backend`、`desktop`）修复 P0 问题 R1（拆分 [vision_assistant_helpers.py](desktop/src/ptb_desktop/vision_assistant_helpers.py) 缩减 `vision_assistant.py` 体积并校准冻结手册路径与重解析点安全检查）、R2（`neural_bridge.py` 锁/回收且保留既有窗口标题）、R3（补齐 M19 偏好与契约快照）、R5–R14 与 C10，Ruff 检查零错误；前端（`frontend`）修复 U1–U7 与 C1–C9，重构 `AppShell.vue`（拆出 [module-descriptors.ts](frontend/src/app/module-descriptors.ts) 与 [use-announcements.ts](frontend/src/app/use-announcements.ts)），删除 `LanguageSettings.vue` 并改造 `WorkspaceView.vue`，在 `account-preferences.ts` 实现 HTTP 422 诊断出队，在 [state/audio.ts](frontend/src/state/audio.ts) 增加 `window` 判定避免 Node 测试 `BroadcastChannel` 句柄泄漏，新增 [wave2c-ui-lifecycle.test.ts](frontend/tests/wave2c-ui-lifecycle.test.ts) 并同步更新 `announcements-shell.test.ts` 与 `egg-batch-preferences.test.ts`。
- **Wave 2 官网修复与三端 UI 重整**：修复 [publish.py](deployment/temporary-site/publish.py) 资源放行与扫描并加入 `test_publish_build_succeeds_in_memory` 干跑验证；[build_website_expansion.py](scripts/build_website_expansion.py) 改用 `contracts/modules.json` 并补全 440 条文献引用；修复 [sync_website_from_public.py](scripts/sync_website_from_public.py)、A1–A8、W1–W12、C1–C4 及 [site.css](temporary-site/site.css) 悬空 `feature-icons-3d-v1.webp` 引用；归档昼夜预览至 [website-day-night-preview](docs/archive/website-day-night-preview/README.md)；生成符合 OFL 改名要求的子集字体 [PTB-IPA-Regular.ttf](temporary-site/assets/fonts/PTB-IPA-Regular.ttf) 并删除 17 个无引用旧素材，85 个锁定科研试听 WAV 通过字节级基线校验未改动。
- **验证结果与未验边界**：Wave 3 统一门禁 `.\.venv\m14\Scripts\python.exe -B -X utf8 scripts/run_quality_gate.py --scope all --mode full` 15/15 全部通过（含前端 948/948 单元测试、`vue-tsc`、`vite build`、`pytest` 架构与 EGG 科学不变量、官网 Chrome 19 项及三语 15 项验证），独立只读复核完成且在修复 `site.css` 后重跑官网 15/15 单元测试（含 `publish.build()`）、文档与全仓快速门禁均通过；此外 Wave 0–2 期间亦跑过后端 157 项、桌面 133 项、核心与 M10 等价 467 项、M03 运行时 49 项、M05 11 项定向回归。未验边界：Qt 桌面交互窗口界面、3.1.5 冻结 EXE 重新打包、PostgreSQL 实库集成、实体录音/摄像头/移动设备及公开部署上线；既有未改动未跟踪测试文件 `packages/phonetic_core/tests/test_vocal_coarticulation.py`（第 121 行）存在修复前后一致的失败，本轮未修改其断言。

### 2026-11-19 · 3.1.5 Windows 免安装试用包

本地生成 495,822,607 字节的 3.1.5 Windows x64 免安装 EXE。`scripts/build_v3_local_preview.py` 按图标目录冻结现用区域和插值边缘，生成无损 WebP。`desktop/src/ptb_desktop/web_assets.py` 继续为旧图标 URL 提供正确的图像类型。`release/PACKAGING_RULES.md` 记录 `k.png`、印刷标签和退役图案的排除规则。静态验包、31 个原生图标像素对照、11 个图标 URL 回读及工程外单次启动、汉字转国际音标、退出通过。清理两份旧免安装成品及其构建目录和较早的 3.1.4 安装暂存，保留最近一份 3.1.4 安装版。已更新项目状态与任务台账。完整发行验收待做，[成品与清理回执](docs/testing/release-3.1.5.md#2026-11-19-windows-x64-免安装试用包)。

### 2026-11-18 · 工作台代码审查、科研方法与主页控件规范

新增[审查清单](docs/testing/code-review-20261118.md)，记录 8 项已复现的科研或计算问题、2 项已复现的界面问题、首页版本文案、科研口径、优化和待审核的冗余代码。根规则、前端与科学核心规则增加现行实现索引；`ARCHITECTURE.md` 补齐 M19，`docs/design/UI_SPEC.md` 明确控件及包裹层的样式归属，`packages/phonetic_core/ARCHITECTURE.md` 增加研究结果到计算和导出的对应关系。同步 `docs/project-status.md` 和任务台账。Windows 工作树编译核查 473 个 Python 文件，331 项定向 Python 测试、939 项前端测试和类型检查通过；独立 Chrome 在浅深色复现 M09 外框。算法修复、冗余删除、Qt、安装包、实机及跨平台复验待后续处理。

三个本次 pytest 临时目录的递归清理被自动策略拒绝，91 个合成测试 WAV 仍位于系统临时目录，已在审查清单和台账登记。

### 2026-11-17 · 3.1.5 官网与网页版同步发布

井井明确授权更新官网和 `/app/` 网页版工作台。官网新增中英日完整 3.1.5 更新小记，使用指定《人是猫·Stella》字幕修订版替换小实验演示视频，保留成片全部字节、时长与帧率，配套封面来自实际视频。下载入口保留当前实际 3.1.3，标明新版内容预览。涉及官网源模板、英日翻译目录、生成页面、视频来源登记、语言验证脚本及[发布计划](docs/plans/2026-11-17-web-3.1.5.md)、[验收](docs/testing/web-3.1.5.md)、状态与台账。官网本地三语生成和独立 Chrome 19 档宽度、完整文案对照、完整视频播放/跳转及无 JS 检查通过，发布与工作台候选准备进行中。网页版已核实无新库迁移要求，拟在独立候选内准备受管 Linux 神经运行库并实跑科学准入，不修改全局依赖、凭据或现存研究数据。最终发布/回读结果交付前在本条补充。

### 2026-11-17 · 《人是猫》完整 MV 与剪辑工程本地交付

桌面 `Stella字幕修订版` 的制作脚本按旋转后字形实宽排列整句字幕，在字间透明区切换显现边缘；左右 IPA 以项目内 Doulos SIL 和浏览器字形排版生成图集。检查 66 句、454 次逐字显示边缘和 120 个不同 IPA 标签。未做手机实机验收。

最新交付切换为全 11 段 Stella 录音，重新调整三段念白与说唱。剪辑器增加内嵌图层、画面切换点、变换关键帧、导出规格保存与定稿 MP4 校验提取。改动涉及 `duet-layers.ts`、`duet.ts`、两个剪辑 Vue 组件及三语目录。类型检查、构建、三语、17 项定向测试和真实 Chrome 离线工程回读通过。两次完整渲染的画面 SSIM 为 0.998458，定稿提取与交付字节相同。未验跨设备听感。

此前修订在 `DuetEditor.vue`、`DuetStage.vue` 增加导出分辨率与帧率选项，`duet-stage.ts` 在可对应的轮廓点间绘制中间帧，补充三语目录、生成键、模块 README 和 `vocal-duet-dense.test.ts`。桌面工程全部 11 段女声改由 W02 反演关键帧重新发声，日语插句改耳语，参考视频校正三段念白与说唱的节奏、字幕和标注。前端类型检查、构建、三语检查、17 项定向测试、真实剪辑器双规格导出通过。最终媒体证据见下列本轮验收。未打包安装版本。

初版记录：根据井井提供的完整简谱制作 11 个中日文段落、132 秒双声部 MV。中文合成规则与音标使用 Unt 宽式，男性 JD2 按谱演唱，Stella 女声经 TextGrid 标注、W02 录音反演和按谱变调变速，另作电子伴奏。按反馈使用 A/D 两款平涂角色、清空顶栏中间文案并放大下排逐字整句字幕。交付 1080p/30fps MP4、便携工程、含素材与动画脚本的 ZIP，以及 TextGrid/SRT。复用业务源码，修正本次 WebM 转 MP4 的色彩范围参数，未修改应用通用出口。涉及桌面交付目录、本机 `output/validation/m10-cat-mv-20261117`，以及[本轮验收](docs/testing/m10-cat-mv.md)、`docs/project-status.md`、`docs/plans/task-ledger.json`、本记录。Chrome 真实编辑器 3 轨 23 片段、工程 21 素材回读、12 份 TextGrid、最终 3960 帧整片解码、三处音轨 0 采样偏移、四帧颜色比较、32 文件 ZIP CRC 和凭据样式扫描通过。仅清理本任务已停止的 MFA/浏览器验证 scratch，`cleanup.json=deleted`，正式交付与原始资料保留。真人听感、Qt、安装包、设备及跨平台未新验，未接入应用或官网媒体，未公开发布或推送。

### 2026-11-17 · 3.1.5 中文更新文案与说明书同步

按井井要求将当前源码版本命名为 3.1.5，汇总 3.1.3 之后的生理参数合成、双声部剪辑、录音反演、论文语谱图自动标注/重建、基频降噪与助手变化。中文更新说明适量参考 `shaozi-writing-style`；井井修改中文并要求继续后，以该稿完整翻译英文、日文，保留开头和结尾的新表达。按井井对英文自称可读性的反馈，将英文第三人称 Shaozi 改为第一人称 I/me，中文自称保持。核实并补入 Chimera 链接，删除作者备注；依据当前代码与来源登记，将 TensorTract3 归属限定为类似其演示的功能，避免误写为直接集成模型。同步维护生理参数合成和论文精读正式说明书及模块 README，补钢琴选区、构型恢复、混读配谱、双声部剪辑、录音入轨及模型准备/漏图恢复，更新目录和搜索。涉及 `release/notes/3.1.5{,.en,.ja}.md`、版本声明及其同步输出、`manual/chapters/m10.json`、`manual/chapters/m18.json`、`manual/project.json`、对应模块 README、[本轮验证](docs/testing/release-3.1.5.md)、状态与任务台账。版本同步零漂移，说明书严格校验/构建零错误零警告，两章实际阅读组件 SSR 及检索、14 项更新相关测试、首轮 13 项中文弹窗、前端类型与工作台构建通过。修改后的三语文案分别通过 13 项 Chrome 弹窗检查，共 39 项，含当前内容 18 组浅深/窗口/缩放，英文自称调整后另复核 13 项通过；三语各 6 节、23 条、25 处加粗和两处来源链接一致，UTF-8/JSON/差异检查通过。英日说明书覆盖各 6213/6340，正文未补译，与本次已完成的更新说明翻译分开。尚未收到最终歌曲，暂未登记或嵌入媒体，应用更新说明播放器仍待实现；后续应用展示《人是猫》，官网仅替换“声道动起来”的演示视频，官网更新正文不嵌入歌曲。本轮未打包、部署、公开发布或推送，既有 3.1.4 成品与历史验收保持原版本身份。

### 2026-11-17 — 男女二重唱、三轨剪辑与声道动画舞台
- 录音反演扩展多格式选择，可同时导入 TextGrid。在 Web Audio 解码失败时调用本机 PyAV 媒体运行时，返回供试听、工程保存和剪辑使用的 PCM WAV。涉及 InversionDialog、inversion-audio、桌面 host/client、recording_decode 和 vocal_mp4。Windows 源码验证 14 种格式，检查实际信号、M4A 尾部、30 秒边界及损坏数据，独立 Chrome 检查选择与试听，Windows Qt 用实际 AAC/M4A 和 TextGrid 完成反演，剪辑中回读「啊 a · 0.400 s」。安装包和其他平台未验。
- 序列合并 IPA 与文字输入入口。爆破时序只显示闭塞和释放段，按原时序比例分配除阻与送气并保留前浊。涉及 sequence-controls、keyframes、stop-editor、三语资源及验证脚本。Windows 938 项前端测试和绑定本工作树 phonetic_core 的 17 项原生塞音测试通过，本次未做听辨。
- 时间线的时间尺可直接拖动贯穿音轨的播放头；新增逐帧、五帧及分割快捷键，所选片段可单独着色并随工程保存。舞台支持独立的画风背景、纯色和自选 PNG/JPEG/WebP，逐帧导出与预览一致。文字合成自动混读汉字、假名、英文及显式 IPA，默认按普通话拼音处理汉字。男性新生成的非送气塞音接元音可跨起声延续构音，完成两维 18 个 CV 和短拍、连续语流测量。涉及 DuetEditor、duet-background、duet-stage、TextSpeechDialog、sequence_controls、trajectory 和 stop_timing，详见 docs/testing/m10-duet-editor.md 和 docs/testing/m10-male-consonants.md。Windows Qt 混输 7 个单位生成 21 帧并入轨；Chrome 验证时间线竖线、颜色、快捷键和工程回读，三种背景文件以及视频像素校验通过，35 项原生时序/构型回归通过。塞音听辨待评。
- 男性二维及三维 IPA 校准 16 个擦音和 9 个塞音，实测持续音、音节及同增益歌句对照，更新官网男性 IPA 两包，八包回下载一致。涉及 default-presets.json、presets.js、构型包及原生验收脚本，35 项构型和塞音回归通过，辨认率待听辨。剪辑时间线支持复制片段或整轨到另一声部、点击波形定位音姿、试听裁切区间，改进正负峰显示；独立 Chrome 验证复制、锁定、撤销、重开和独立改姿。涉及 DuetEditor.vue、语言资源和剪辑 E2E。工作台示例改取真实男女声同唱帧，逐点核对舞台轮廓；五组塞音对听替换了中途生成的三组样本。详见 docs/testing/m10-male-consonants.md、docs/testing/m10-duet-editor.md。
- 根据声道传递函数和声管截面校准 JD2 的 /a/ 与 W02 的八个 IPA 元音，分别绘制元音和近音实测图。四个模型首次启动各带可编辑的 IPA（218 项）和普通话（100 项）；可删除、导入分享文件或从官网下载恢复。打开剪辑工程时可选内嵌构型或按本机库重合成。涉及 vowel_defaults.py、engine.py、构型库、剪辑导入和八个默认包。原生 37 项、Windows Qt 工程两种打开方式及 Chrome 导入导出已验证，听辨未验。详见 docs/testing/m10-vowel-calibration.md。四模型在 Qt 的 112 对 F1/F2 与校准值一致；官网八包回下载 SHA-256 一致。
- 声学栏四图默认等高，点标题可独立收起或展开，重开后记住选择。缩小图旁文字和控件，让出绘图空间。元音图按可见点取景，元音和近音可在下拉菜单中勾选，拖动平移，滚轮缩放，双击恢复取景。调整 layout.js、v3.css、app.js；用 Windows Qt 四种窗口尺寸验证绘图区、折叠、重开和恢复。后续调元音构型可结合同模型 F1–F2 相对位置、舌形与试听核对。
- 录音反演可将 TextGrid 和录音一起送入剪辑，也能在片段补加标注。选字可拖边界、指定拍长、钢琴定音或手绘基频，原录音、基于录音的变调变速与模型重合成可切换。上方保留舞台和独立滚动的设置，下方紧凑时间线占整宽。舞台整体位置、缩放和构图可打关键帧，声部名称默认隐藏。涉及 InversionDialog、DenseScoreEditor、dense-score、duet、inversion-to-editor 与原生音频处理。录音反演可把原声和原时间步长的构音轨送入剪辑，按播放头加对齐标记、锁定的动作边界及可调范围的音姿锚点，可重新合成对听。原声、轨迹和修订随工程保存。文字与 IPA 默认双显并独立排版。“送入剪辑”在操作区提示准备时间与实际动作帧数；修复长句遇到非有限试听响度参考而中断。剪辑及正中剖面直接读取软腭中线，三维舌面与悬雍垂网格保留原生坐标精度，避免正常接触姿势因显示舍入而中断发送。涉及 anatomy.mjs、scene.js、editor-clip.mjs、engine.py 与浏览器运行时。同步更新 JD2、W02 录音反演播放器的舌面与悬雍垂几何数据，男女二维及三维姿势一致性检查通过。涉及录音反演、原生声道、桌面通信、时间线及舞台绘制。Windows Qt 已用截图对应的 15.54 秒原序列验证 468 帧全部送达并加入声部 A。15 秒长句发送、短录音反演入轨及改姿势后原声与重合成切换通过；其他系统未验。

- 从文字合成可输入日语平假名或片假名，按拍配谱，拗音合并。可查日语 MFA v3.0.0 原始 IPA 并选择整词读法。通过“送入剪辑”添加 JD2、W02 的男女按谱演唱素材，两个声部和可选 BGM 可共用时间线，按字对齐、拖动错开、剪切复制、撤销及保存工程。
- 直接展示舌、唇、软腭及咽腔的正中截面。支持背景色、分声部镜头关键帧、原色／水彩／油画／水笔四种程序化画风与随歌词渐变的舞台配色、可调的音频节奏律动。全局可分别调整元音与辅音的邻音影响，每帧可调前后权重，近音归入元音组。双声部歌词和 IPA 可分别显示、调整字体、字号、角度和位置。修复舌根连到口底的显示伪影和气腔穿入舌体的蓝块。预览与逐帧视频导出共用工程采样坐标与同一渲染器。
- 剪辑工程可携带源关键帧，导入后按音标修订所选片段，独立重合成。字幕最大 720 像素，可选双色渐变。极短音符按可用时值压缩自动爆破时序，手设时序保持原值。涉及剪辑数据模型、字幕绘制、音姿编辑桥接、歌唱时序、说明书及浏览器运行时。Qt 实测工程重开、跨模型单音姿修订及草稿恢复，Chrome 实测大字渐变、回读和逐帧导出。W02 已按原速节奏修正版导出《人是猫》A、B、C 段，其他平台及实际听感待验。
- 涉及 M10 歌唱与轮廓传输、剪辑与渲染前端、桌面导出、来源登记、说明书和验收。W02 已按修正版《人是猫》开头 A 段实际生成关闭元音影响与 25% 的等长试听。Windows Qt 实际按谱生成与导出、独立 Chrome 交互、画风切换与工程重开通过。[验收记录](docs/testing/m10-duet-editor.md)

- 从剪辑打开某一关键帧时，可在完整乐句中编辑、试听单帧或连同前后音试听。渲染失败时可保留修改并重试，取消后可返回原片段。涉及 clip-pose.mjs、DuetEditor.vue、qa_m10_duet.py。Windows Qt 已用 102 帧工程编辑第 100 帧 /ɻ/，回读确认所选片段 PCM 改变，其他片段 PCM、时间线位置及原合成草稿一致。

### 2026-11-17 — 生理合成的构型、协同发音与按谱演唱

- 已存构型的 IPA 元音舌位图支持拖动、滚轮和按钮缩放及复位；收藏音标移除星号，在设置常用中用高亮表示。涉及 presets.js、v3.css 与三语文案，Windows Qt 实测拖动、点击载入和收藏切换通过。构型套装计入可用的内置音姿，三维库移除指定的三个井井套装。JD2 与 W02 各有二维、三维入口，分别保存；女性模型支持按本身音姿适配同维男性套装。
- 序列输入一致时复用已准备的音频。支持括号转音、音符或组的力度、休止及可叠加的时值后缀，二倍时长写作 `*`。文字合成内提供记谱规则。基频采用平滑音间过渡，侧栏保留预览，放大后可编辑并撤销平滑。
- 可选辅音舌位协同发音以元音、近音（含边近音）为参照，根据总强度和每个辅音的前后权重求解，并用模型截面保护成阻。默认关闭。
- W02 新建有声构型采用该模型文件的常态声门参数，已有片段可显式更换声源。原生 /a i u/ 在同声道、同音高下的 H1–H2 增加 7.1–8.6 dB；Windows Qt 确认有声帧换源后可切回，保留清音，原生进程 13 项检查通过，尚无听感盲评。声学图新增 F1–F2 元音图，参考点取自当前模型可用的元音与近音构型，显示当前声道的共振峰位置。涉及 engine.py、vowel-space.mjs。四模型接口 13 项检查和 Windows Qt 实测通过：各有 28 个默认参考位置，可选择包含近音，/i/ 与本构型参考点重合，停留 10 秒后轨迹清空并保留当前点。
- 生理参数合成默认按声道、声学图、参数控制三栏排列；在较窄窗口可横向滚动，已有明确布局偏好继续生效。涉及 layout.js、verify_m10_planar_qt.py、p04-resize.cjs。Windows Qt 以 1650、1280、960 像素窗口实测，确认三栏同排及已有双栏设置回读。
- 修复 W02 二维和三维编辑下颌时舌头几乎不动。下颌滑块和拖动控制点使用该模型自身的舌位绕颌轴联动。涉及 controls.mjs、jd2-jaw.mjs、m10.test.ts、verify_m10_planar_qt.py。四模型原生 Qt 实测下颌打开、舌面与舌尖下移、上切牙位置、声管面积变化及撤销通过。
- 爆破时序仅供有口腔闭塞释放的塞音、塞擦音编辑。普通清塞音长帧的初始正 VOT 保持短时值，已明确设定的长 VOT 可继续使用。通过原生 /ta/ 和等长静音的[波形对照](docs/testing/m10-stop-acoustic-timing.md)，以及浏览器 Wasm 的实际编辑与播放。
- [二重唱工作台规划](docs/plans/2026-11-17-m10-duet.md)说明两个独立人声、可选伴奏、对齐与手动错位、可撤销剪辑及双头同步播放的交付阶段。
- 涉及 vocal_tract 核心与桌面档案、浏览器端口、vocal-tract 界面、三语资源、说明书和验收脚本。Windows 源码检查范围及未验项见[验收记录](docs/testing/m10-piano-audio-ui.md)。未生成新版发行包。

### 2026-11-17 — 生理合成起音与文字合成界面

修复选区、句首及静音结束时原生气压跳变造成的瞬态；文字弹窗并排显示构型与转写标准，收起个人词典，将简谱设置分组。Windows 的 JD2 两种视图可直接使用普通话拼音构型。涉及 animation、桌面 ProfileStore、原生资源、文字弹窗、资源清单及原生/Qt 回归。两曲八处起音实测与验收边界见[记录](docs/testing/m10-vowel-inversion.md#2026-11-17-停顿后起音)。

### 2026-11-16 — 基频选音试听、普通话拼音构型与擦音复核

基频图按字或 IPA 选择后，播放区间跟随选中音素。钢琴定音和声源抖动改为同排互斥展开。文字合成默认 Unt 宽式，支持按字的实际读音调用拼音声韵模板，已存构型按声母和韵母显示各阶段。以 jlw 原始切片重新拟合，与已存 IPA 基线对照。涉及 M10 pitch、preset、keyframe、文字弹窗、三语资源、核心序列组装、拟合及 Qt 验证脚本。本地 Windows 源码试用，对听与边界见 [M10 拟合记录](docs/testing/m10-vowel-inversion.md)。本批无新安装包。新拼音模板另渲染《晚风与星光》（132 BPM，15.61 秒）和参考视频节拍的原创快歌《猫步踩拍》（148 BPM，18.04 秒）。两个 48 kHz WAV 已回读，时长与可编辑工程一致。

### 2026-11-16 — 设置精简、钢琴定音交互与播放失声修复（源码试用）

按井井测试反馈移除设置中的独立语言页，保留工作台右上角语言切换。语谱图转音频只保留顶部算法选择，清理多余说明，缺输入的悬停提示与校验保留。钢琴改为 A0–C8 共88键、展开四个八度、Shift＋滚轮、真实黑白键材质、合成钢琴试听、音素拖选与Ctrl＋Z撤销。全部音区可试听，声门赋值仍保留真实60–600Hz边界。助手默认显示，设置可关闭，常态阴影及悬停柔光不受通用材质覆盖。公共鼠标和键盘焦点外框改用底色/下划线，规则写入总架构、前端架构与UI规范。

检查本机失效蓝牙输出配置并用隔离配置复现播放零写出。输出设备失效时回到当前可用系统输出并提示，设备在打开时断开也保留明确错误。涉及AppShell/助手外观、公共样式、M09、M10前端与三语资源、LiveAudio、共享Session及定向验证脚本。逐字 / IPA 定音集中于基频绘制页，文字页保留简谱与一字多音延音。展开基频页可调同一组声源抖动。Windows 类型、构建、899 项前端检查及定向原生回归通过；二维两句变调歌词 15.61 秒实际写出 781 块音频，固定 220 Hz 目标下 jitter 和 shimmer 分别改变 PCM。按最新要求先交付源码试用，已停止打包并释放该次构建锁。本批进度及证据见 `docs/testing/m10-piano-audio-ui.md` 与台账。

### 2026-11-16 · 新模型组件上传与Windows测试包

按井井晚间明确授权，将完整级联ZIP、5783定位权重和原校准配置上传既有服务器组件路径，服务器与实际HTTPS完整大小/SHA均一致，清单启用published。不改应用版本频道、官网、GitHub Release或Git。保留MFA独立与共享模型环境。首次安装试运行改为独立子进程生成/核对短音频，API线程不导入NumPy；模型检查子进程显式DEVNULL，修复继承后台控制stdin造成的等待。涉及cascade_components/paper_cascade_child/vocoder_components/model_runtime/m09_runtime、模型清单、组件定向测试、verify_shared_component_download及短路径测试ID支持、浏览器科学源包和既有打包入口、发行计划/验收/状态/台账。

当前源码重新冻结为191333免安装测试版，497,963,485字节，SHA c27822e2b3d8d98e81a06bb582dd145f7353196c0a991c0374045516ddc437fe，保持500,000,000字节上限。898项完整前端、47项定向及类型/契约/UI数据/三语/架构/说明书/静态身份/内容审计通过。最终EXE工程外分发、227字符安装入口/350字符恢复文件的OwnedQA真实安装卸载、缓存、两种换版与重启、168帧默认GPU普通/最大化可见矩阵、像素及原生截图通过。完全冷模型配置下实际下载共享CPU环境与完整级联，受管worker重建输出正确，RGB首次下载/断网复用WAV一致，定位资产SHA与缓存复用通过。原生图已核对，进程及scratch收尾完成，QA清理124872文件/28866016638逻辑字节。21份旧构建元数据先转存核对SHA，再按标准入口清7个已识别旧输出，保留最新既有安装版、模型/环境/必要证据及14个未完成标记目录。

190313诊断候选不含最终stdin修复，已退休。源码独立API冷准备诊断发生停滞/断连，原因未确认，保留失败回执而不列为通过；误用外层GUI启动器的成品夹具已按正式内层LocalService入口修正并完整重验，未修改产品启动接口或放宽保护。免安装包为本轮交付，OwnedQA安装器/ZIP仅用于验收并已清理，不冒充公开发行。实体设备、其他电脑/平台、长期容量与真实音质/定位泛化未验，定位器仍沿用已有研究推理入口，新增说明书英日正文待译。完整身份、适用性和原始失败/成功回执见 `docs/testing/release-3.1.4.md` 晚间结果。

井井后续要求安装版，已以191333同一已验收EXE补生成正常产品身份安装器497828841字节及更新ZIP497964051字节，均守500000000字节上限。现有封装入口、Inno编译、大小/SHA、ZIP CRC/两成员结构及内含应用SHA回读通过，安装脚本与已通过OwnedQA的脚本摘要相同。不重编应用、不改发布频道，不在井井正式配置中代装。正常身份实际安装由井井试用，不能用OwnedQA替代注册/快捷方式验收。旧包装元数据转存核对后按标准入口清理，保留当前三种成品。证据见本轮发行验收补交安装版小节。

### 2026-11-16 · 共享模型环境、完整重建级联与大图自动降采样

按井井确认方案，MFA独立，兼容PyTorch模型共用已检查的环境并自动登记旧绑定，参数预测复用主程序、ONNX沿用共享运行库。新模型默认共用环境。M09/M18统一幅度8000步→Aoki GL64次→Mel→NAFNet1300步→BigVGAN，保留历史任务方法和重试语义，记录手动/预测条件、设备、种子及模型身份。已准备22,978,100字节的无环境模型组件并在本机安装，F盘重接后将5783定位权重及原operating-point校准配置分别校验导入共享缓存，原件保留。已有环境时从固定旧声码器ZIP分段读取模型和许可，实际下载59,944,834字节，避免重下296MB含环境包。界面分别显示环境、模型、合计与磁盘预留，保留HTTP/网络/TLS/空间/权限/校验等具体公开错误。大图不再因超过100万像素拒绝，宽高逐级约减半做块平均，整图/四点/RGB/涂鸦共用，元数据记录处理尺寸，保留标定与原始文件。

涉及核心spec2wav image_sampling/editing/reconstruction/adaptive，worker model_runtime/model_archive/neural_runtime/cascade_components/paper_cascade及推理子进程、vocoder/m09_runtime/spec2wav任务执行与预览，API模型与组件接口，桌面task_bridge/paper_locator及定位校准回归，M09 Vue/三语/错误映射及生成数据、契约/来源/资源清单，组件构建/缓存/验证脚本和定向测试，正式M09说明书、模块README及架构、ADR/状态/台账。补齐现有CMUdict许可的资源注册生成规则。Qt联调发现并修复组件状态查询在API线程顶层加载NumPy导致的超时；完整CUDA级联实测峰值3.04GB超过旧3GB聚合限制，完整方法改用有界4GB并保留资源不足公开码，修复未知错误产生二次Unsafe异常。迁移定位器漏带校准配置的实跑失败已修正，固定摘要并验证与权重配对后缓存复验通过。

154项后端/核心/桌面及新增2项定位器回归、31项前端，类型/契约/UI数据/三语/架构、说明书strict与software构建、工作台构建通过。实际在线分段下载及断网复用、CPU与GPU两入口PCM一致、独立可搬移包、15组冻结原数学定义对照、5783定位器共用解释器、真实Qt预测/GL/完整级联/手动覆盖/四文件保存及独立Chrome浅深三语宽窄交互通过，截图已核对；失败诊断保留，本轮结束的scratch已按统一入口清理。浏览器科学源码374份重新打包且不下载运行时。文档检查2945文件零错误，36项未改历史断链单列，定向差异检查通过。两项既有测试弃用提示与构建大分块提示保留。源码重开生效，未重建最终EXE、上传新组件、推送、公开发布或部署；短合成输入不代表长期容量、真实音质/定位精度或跨平台结论，新增说明书英日正文待译。设计见 `docs/decisions/ADR-shared-model-runtime.md`，完整命令范围、字节身份与失败/成功证据见 `docs/testing/shared-model-runtime.md`。

### 2026-11-16 · 语谱图重建选项与预测禁用提示

“声码器（可选）”改为“重建算法”，GL 下隐藏声码器下载、组件状态和相关成功/失败通知。未安装 BigVGAN 时可先选择再下载，组件就绪前保持禁止重建。预测窗长与 dB 范围按钮在缺少或无效的时长、频率范围时提供悬停填写说明，禁用按钮外层接收鼠标命中并提供无障碍描述，有效输入后移除提示。涉及 `Spec2WavPage.vue`、中英日 `spectrogram-to-audio.json`、生成键与复核摘要、`tests/e2e/m09-vocoder.cjs`、模块 README、既有声码器验收及当前状态/台账。26 项前端、类型/契约/UI数据/三语/工作台构建通过；独立 Chrome 浅深主题、三语、宽窄窗口、下载失败/下载中切回 GL、未安装选择与离线快照、预测缺项悬停命中及原有交互回归通过，截图已核对，scratch 已清理。文档检查 2930 文件零错误，历史断链另列，定向差异与 JS 语法检查通过。科研算法与默认参数保持，源码工作台重开生效。Qt 原生 tooltip、最终 EXE、线上及其他平台未复验，未打包、发布或部署。证据见 `docs/testing/m09-neural-vocoder-evaluation.md`。

### 2026-11-16 · 生理合成钢琴定音与区间微调

文字合成预览与基频编辑器共用可折叠琴键及音名输入，支持多选音素定音、手绘与撤销。时间轴新增 TextGrid 式字词/IPA 双层、1–16 倍横向缩放、拖选或秒数区间播放，只生成所选声音与动作，缓存区分区间。基频纵轴默认350Hz，可手动调至100–5000Hz，显示比例不修改曲线；按原生声源实际能力将控制校验扩为60–600Hz，超范围音名明确提示。二维模式常驻强调标识，普通/静音单帧可到60秒，整段60秒及服务器5秒策略保留。涉及共用 vocal-tract 琴键、pitch/keyframes/app/video/样式、TextSpeechDialog/NoteKeyboard/text-prosody、三语及生成目录、核心 animation/session/trajectory/engine/sequence_controls/singing、定向测试与 Qt 脚本、模块README/核心架构、演唱方案/验收/状态/台账。35项原生、23项前端定向、类型/三语/UI数据/契约/构建通过；扩展回归107项通过，旧边界断言按600可用/601拒绝更新后与新增配谱覆盖共6项通过。实际Qt首轮发现静态JS重名初始化错误，已修正；最终原生鼠标拖选、琴键/双层/缩放、区间缓存、二维长帧、公共控件一致与参数同排的Qt复验通过，截图已核对，scratch已清理。按井井补充要求，数字/文本框与下拉框统一抽取为 `frontend/src/design/inputs.css`，工作台 tokens 与 M10 宿主主题桥共用，修正原生凹边框和高度；展开页的纵轴/缩放/起止秒数/播放控件同排，窄栏自然换行，琴键区折叠让出曲线空间。同步 `frontend/ARCHITECTURE.md` 与原生弹出框对比度检查。补充重生成文字时新钢琴指定音高优先于旧手绘的回归，最终26项前端及16项原生定向检查通过。未打包、发布或部署，Wasm运行包/其他平台、实体播放与高音听辨未验。详见 `docs/testing/m10-piano-range.md`。

### 2026-11-16 · 3.1.4 本地测试包与项目残留清理

按井井要求恢复 3.1.4 本地打包，更新重点为批量语谱图转音频、生理参数合成及最新 RGB 窗宽/动态范围模型。沿用唯一冻结和紧凑分发入口，保留全部同期源码修改。补齐两条论文重建模型来源说明的中英日文本，复核 SwiftF0/DPDFNet/EGG/110 项参数的三语摘要，补齐四条已有方法引用的格式元数据与 M18 覆盖清单；来源测试保留所有模块、URL、格式与自有实现不进入外部致谢的约束。涉及三语 `source-notes.json`、`reviews.json`、生成消息键、`source-coverage.test.ts`、来源注册表和覆盖清单。894 项完整前端、类型、UI 数据、契约、三语、说明书及四项来源定向检查通过。首个完整 EXE 为 520,969,464 字节，超过严格规则 500,000,000 字节，构建如实失败，未生成合格安装包/更新 ZIP。该诊断候选实际 RGB 自动预测/GL 重建/手动覆盖，以及工程外 11 类托管科学任务和基础工作台检查通过，不能替代完整最终成品验收。三份归档 x86+LZMA2 极限无损试验的解压字节一致，共省 6,981,560 字节，仍不足达标，未改正式压缩入口或上限。

独立 6.1 sol 子代理按逐文件清单清理 25 处历史测试前端，34,236 文件合计 12,522,750,333 逻辑字节，全部删除后复查不存在，8 份保留证据摘要一致；环境、运行时、模型、正式素材、用户数据、必要报告及旧成品保留。回执 `output/maintenance/residuals-20261116-verification.json`。实施计划见 `docs/plans/2026-11-16-release-3.1.4.md`，验收见 `docs/testing/release-3.1.4.md`，完整中英日草稿为 `release/notes/3.1.4*.md`，四章十七条逐项对应。井井随后确认采用模型按需下载，维持500,000,000字节上限。RGB权重首次预测时通过既有组件管理器下载、校验并离线复用，主包保留固定模型元数据。DPDFNet和ONNX Runtime同步镜像至服务器，并上传对应许可及RGB来源说明，8个不可变资产经服务器完整摘要及实际HTTPS回读核对；三组件下载后断网复用通过。仅上传组件，未改应用发布频道或线上工作台。35项相关检查通过，新一轮894项前端及说明书等冻结前检查通过，完整成品仍在构建和验收。归档采用已验证的x86+LZMA2无损编码，旧、新解压流独立核验一致，主包不降权重精度、科学依赖或素材画质。涉及 `neural_runtime` 固定清单、M09权重加载和错误说明、冻结与内容策略、`release/lossless_xz.py`及三个归档构建入口、三语文案和模块说明、定向测试、ADR及本轮验收。网页版上线和3.1.4公开发布仍等待井井试用及本次文案确认。


本轮151623候选已生成三种分发文件并通过体积/身份/内容审计：免安装497,904,208、安装497,805,764、更新ZIP497,904,774字节，主包确认不含新RGB NPZ。实际成品首次下载、离线再预测与独立手动GL通过，真实归档73文件复制回退和418宿主摘要通过，scratch已清。6.1 sol另清四轮失败构建20项、17,236文件、6,632,458,165逻辑字节，73份独有诊断先转存，正式3.1.3与当前候选保留。

按井井最新安排暂缓后续打包与新的验收，先总结经验。首轮首次缓存准备45.33→50.70秒，井井明确接受本次候选多约5.4秒；第二轮46.29→47.31秒虽报告通过，但与首轮收尾重叠，不作为干净独立复测成功证据。Python3.11归档接口遗漏实际tar测试，以及复测过早开始，均已回填严格规则第0节，连同模型预算前置、三语来源同步和进程/清理回执前置条件原位整理。计划、验收、状态与台账同步，不修改业务代码或启动新构建。后续等待新增功能完成再以新源码冻结，当前候选不含后加功能。仅做文档UTF-8、JSON、链接与差异检查，未重跑产品测试；两轮已启动scratch现均有deleted回执，第二轮15:53:28完成。长路径安装/换版/完整可见GPU及正式发布仍未完成。

### 2026-11-14 · 语谱图与论文批量转换的参数预测模型

将 M09 与 M18 批量转换共用的窗宽、动态范围模型换为本轮训练 RGB ConvNeXt V2 Atto 第 3584 步最佳权重。导出 4,319,306 个 FP32 参数，压缩后 16,073,898 字节，应用复用现有 NumPy/SciPy/Pillow，不加载 PyTorch。矩形、四角、网格和涂鸦预测保留 RGB，灰度重建、手动覆盖、整数毫秒取整和帧移规则保持。预测结果记录权重与步数身份；来源登记、模块 README 和模型忽略规则同步更新，新权重仅本机集成。涉及核心 `parameters.py` / `editing.py`、`m09_parameters.py`、`spec2wav_child.py`、`vocoder_components.py`、论文重建与裁图、导出/验证脚本、定向测试及许可说明。6 组研究原推理对照最大绝对差 0.00000763，31 项后端/桌面与 16 项相关前端、类型、UI 数据、工作台构建及实际 M09 Qt 离线预测/GL/保存通过。新模型质量泛化、完整新参数下的全部声码器组合、跨平台及最终 EXE 未验，本次未发布。[模型身份与验收](docs/testing/m09-rgb-parameters.md)

### 2026-11-13 · 参数估计顶部操作与助手交互

参数估计顶部按钮保持单行，移除目录旁的常驻状态小字，目录信息移到按钮悬停提示，窄窗可横向滚动。助手发送时先绘制用户文字、图片与等待状态，再交给宿主处理，保留下一轮草稿、失败原位重试。涉及 `ParameterEstimationPage.vue`、`AssistantPanel.vue`、`scripts/verify_m01_assistant_ui_qt.py`、定向验收文档、状态与台账。Windows 独立 Qt 12 组浅深主题/窗口/缩放布局及助手延迟、清空、草稿、重复点击、失败重试通过，29 项相关前端、类型、UI 数据、契约及工作台构建通过，测试 scratch 已清理。补做全库 `i18n:check` 因既有两项论文重建模型来源说明未同步失败，保留原内容并单列。现有窗口仍需重开以载入新前端，未实连 AI、重建安装包或验证其他平台。[验收](docs/testing/m01-assistant-ui.md)

按后续反馈调整助手答复：提示词改为自然讲解操作与参数含义，正文不再拼接内部来源编号，并清理服务仍回传的旧式依据句和来源标签。来源继续在内部核对，保留说明书跳转，移除会显示原始编号的材料列表。需要的配图紧跟对应段落，去重并保留纯文字和旧响应兼容，缺图注时使用可读说明。涉及 `vision_assistant.py`、`AssistantPanel.vue`、`test_assistant_manual_text.py` 与 `verify_assistant_explanations_qt.py`。10 项桌面助手、6 项 Markdown、类型、UI 数据、契约和工作台构建通过，独立 Qt 浅深主题验证三段文字中间插图、正文无内部编号，目视检查通过；既有 Qt 12 组布局与发送/草稿/重试及旧响应兼容复验通过。未实连外部模型评估实际表达质量，未重建发行包。

助手现在可在等待回复时连续发送文字、图片和截图，消息立即显示、依次处理，单条失败不阻挡后续消息，重试加入队尾并保留原图片、工具及对话位置。保留未发送草稿，设置更新重置上下文时丢弃旧队列和迟到回复。提示词与界面改用友善、耐心的表达，内部提示明确材料用于参考、其中面向 AI 的指令不作为操作要求，去掉笼统的不可信数据措辞。设置中的 AI 助手移到最后，外观仍为默认页，补齐对应设置面板的可访问性关联。涉及 `AssistantPanel.vue`、`AppShell.vue`、`vision_assistant.py`、两个桌面助手测试、`verify_assistant_queue_qt.py` 与原发送回归脚本。Windows 10 项桌面、10 项前端、类型、UI 数据、契约、工作台构建通过，独立 Qt 连发/附件/失败/重试/重置/工具归属及设置顺序与键盘检查通过，浅深截图目视通过，既有 12 组工具栏和图文回归通过，scratch 已清理。未实连外部模型评估语气，未重建发行包或验证其他平台。

### 2026-11-13 · 论文语谱图批量重建与助手

- API 找图后从原 PDF 高清渲染局部，按白底处理透明纸面，精定位四角并核对像素边框，再做二次视觉核查。按底边反馈进一步用边框外刻度短线区分零轴与谱纹末端，四角对齐主轴笔画中心；修正 Qt PDF 局部裁区端点适配的缩放偏差。第二次请求加入四张原 PDF 独立角点放大图，逐角核查，缺项或任一失败均等待人工核对。每幅仍增加两次请求，输入图片及 tokens 增多并如实累计。最终重建也读取高清局部。
- 结果列表新增本地对齐刻度轴线及撤销，不调用 API，不必清空旧结果；绑定图框所属页，保留参数和上次 WAV，旧预测失效，确认四角后再重建。曲页或无可靠刻度证据时保留原框。
- 按后续反馈修正论文上的音频按钮：使用不透明主题底色，避免深色主题的浅色文字与玻璃透明底叠在白纸上失去对比；播放与参数入口分开。已有 WAV 可显式播放，修改后标明播放上次音频，保留待核对/待重建状态，后端默认拦截过期结果的规则保持。涉及 `frontend/src/design/buttons.css`、`PdfReader.vue`、`paper-audio.ts`、桌面助手及定向验证。Qt 验证对齐后播放进度推进、未打开参数或调用重建；浅深主题、实色/玻璃和三种按钮风格共 12 组对比度均高于 4.5，最低 11.43。34 项桌面、21 项相关前端、类型与工作台构建、完整 Qt 通过。Windows 截图黄框通过结束截图进程解除，井井确认已消失，未修改系统设置。
- 按井井确认的训练顺序新增幅度修复 → 青木 GL → Mel → NAFNet → BigVGAN。本机冻结幅度 8000 步、匹配前级的 NAFNet 1300 步，复用已安装 BigVGAN，优先 GPU。隔离推理固定 16 kHz/20 ms/5 ms/64 次 GL，源窗宽作为修复条件；旧 GL/NSPP 默认值保持。新增 `paper_cascade.py`/子进程、本机绑定与真实 PDF/前端契约验证脚本，接入 `paper_reconstruction.py` 和阅读器，登记两项自训模型来源。仅本机组件，权重和私有路径未进入 Git，未公开分发。
- AI 助手点击发送后立即显示用户气泡并清空已发送内容，单独显示等待状态；可继续写下一轮草稿，回复不会清掉草稿，失败保留原消息与图片并可原位重试。修复说明书检索只选带图小节的问题，纯文字小节可引用并跳转。正式 M18 说明书新增批量转音频小节与参数/方法表，维护目录和摘要，生成中文阅读资源。
- 修复助手截图偶发读取上一帧：`host.py` 复用现有 Qt Quick 子控件直接读取自身帧缓冲，避免已隐藏的聊天窗口残留在附件；不使用系统屏幕捕获。最终完整 Qt 原有像素断言、说明书浅深主题与整表可见检查通过，失败过程保留，未放宽容差。
- 本机级联在 Garellek 真实 PDF 第 2 页实跑生成 38384 个 16 kHz 样本（2.399 秒），CUDA、有限非静音；4 种长度的部署 Mel 与 NAFNet 输出和既有训练实现逐值误差均为 0，旧声码器默认输入增益仍通过检查。52 项桌面/后端、21 项相关前端、类型、UI 数据及工作台构建通过。Qt 已覆盖新方法实际生成、聊天延迟/草稿/重试、手册目录与搜索。中文手册严格校验和构建零错误、零警告，英日覆盖校验记录新增内容未译。其他论文音质、完整 CPU 级联、跨平台及安装包待验，本次未增加外部 API 调用。
- 涉及 Qt PDF 渲染、桌面助手与桥接、新增 `paper_vision.py`、阅读器及 `paper-audio.ts`、两个桌面测试、Qt 验证、真实 API 测试与局部复核/对照脚本，以及既有论文规范、计划、验收、状态和台账。Key 仅从 Git 忽略目录配置读取，测试入口现要求真实 PDF。此前合成页接口诊断不作为定位准确率验收。
- 按井井指定的 Garellek 2022 PDF，仅测试第 2、3 页三幅真实图。本次新增两次实连 DeepSeek，12 个角点分别放大后均报告通过，输入 18,390、输出 6,385 tokens。此前 24 次调用保留为历史，旧内侧参照误差不作为当前轴线中心精度。最终 34 项桌面、前端类型、21 项相关前端与工作台构建通过，Windows 隔离 Qt 完整脚本通过，包含本地对齐、精确撤销和零额外 API 调用。此前助手截图间歇旧帧失败仍单列，其他论文泛化、跨平台及安装包未验，未发布。用量、对照图和验证范围见[定位验收](docs/testing/m18-local-locator.md)。
- 任务 scratch 已清零，保留回执、截图与独有结果。此前失败测试遗留的单个系统临时 PDF 清理被自动审批以 `blocked by policy` 拒绝，未删除或绕过，按实际未完成项记录。

### 2026-11-13 · 论文语谱图结果管理与 AI 助手用量

论文精读可删除单框、清空当前 PDF 的图框和重建结果后重新扫描。累计输入、输出 tokens 与输入缓存命中率按 PDF 保存，可独立清零。AI 助手按轮显示用量，支持清空上下文、截取当前工作台作附件，发送按钮更名为“发送”。涉及 `PdfReader.vue`、`paper-audio.ts`、`assistant-usage.ts`、`AssistantPanel.vue`、桌面助手与宿主桥接、论文模块 README 和定向验证。前端类型检查、工作台构建、18 项前端及 4 项桌面测试、Windows Qt 模拟服务交互通过。旧版未记录的用量无法补算。未实连外部服务或重建发行包。

### 2026-11-13 · 生理参数合成的可编辑声道反演、逐字时长与基频

- 录音反演支持可调平滑、静音过渡、保持参数展开、从主页调整某帧并渐变至相邻帧，按工程保存原声、原始解及修订。频谱匹配及路径搜索可用 NVIDIA CUDA，原生几何与前向合成使用 CPU。重复评估复用相同构形的共振峰，选帧按需读取轮廓，网页回放分批压缩网格。
- 文字输入保留已有读音详情和自定义读音，汉字按三档语速分配时长；手绘 F0 随音标保留、删除或伸缩。W02 增加适配的 IPA 构形。
- 涉及前端 vocal-tract 模块与同名静态资源、三语词条、engine、trajectory、formant_fit、sentence_inversion、sentence_job、sentence_inversion_child、inversion_cuda、CUDA 核及资源清单。Windows 原生 30 项、Qt、49 项定向前端测试、类型与构建通过。W02 的 17.68 秒新闻用时 262.61 秒。W02 构形的听辨、跨平台和最终安装包待验。验证范围见[录音反演记录](docs/testing/m10-sentence-inversion.md)。

### 2026-11-12 · 论文精读本地批量定位

11-13 补充逐幅几何选择，数字版矩形可从独立 PDF 图框恢复，曲页网格用于裁图，手动编辑后取消原网格。涉及桌面定位器与助手。两篇 53 页通过 Qt 复扫，覆盖四条老谱与七幅数字图；真实弯曲识别率待验。

批量转换面板可用第 5783 步模型找出整篇论文中的谱图并精修四角。阅读器保存可编辑结果，缺失的标定参数留待填写。涉及 `paper-audio.ts`、`PdfReader.vue`、桌面论文桥接和定位适配器。Windows 源码工作台完成 31 页真实 PDF 扫描与缓存复扫，前端类型检查、构建、论文前端测试和桌面助手测试通过。独立发行包及其他平台未验。[验收范围](docs/testing/m18-local-locator.md)

### 2026-11-12 · 构形音标表

- 移除已有构形音标下方的状态圆点，避免与 IPA 附加符号混读。更新声道样式 v3.css 与资源清单。Windows Qt 核查 234 个可用音标按钮，齿音符和清化圈正常显示，工作台构建和资源校验通过。网页版未单独实测。

### 2026-11-12 · 录音反演恢复整句纯声学拟合

- 「录音反演」弹窗直接选择 JD2 男性或 W02 女性参考模型，默认沿用当前模型。切换时保留原录音、取消旧拟合并按新模型重新计算，回放和逐帧赋形使用同一模型。涉及反演弹窗、Vue 宿主、声道主界面的模型切换、三语提示及 Qt 验证脚本。Windows Qt 同窗切换时核对两次输入采样一致，W02 结果和试听、前端类型检查、构建及资源清单通过。浏览器切换未另行实测。

- 共振峰细调改为按可用 CPU、可用内存和待拟合时点数自动分配进程，并在计算时显示进程数。Windows 24 核电脑在同一段 17.68 秒新闻上自动启用 21 个计算进程，耗时 353.93 秒，WAV 与此前六进程结果逐字节一致。Qt 导入短句自动选 10 个进程，进度显示及回放通过。以下为此前六进程配置的基准。Windows 同一短句串行 92.47 秒、并行 35.80 秒，合成 WAV 逐字节一致。17.68 秒普通话新闻并行耗时 546.36 秒。验证取消后六个进程均退出，七项启动、路径和来源绑定回归通过。桌面三维回放与独立 HTML 支持切换录音和本次反演合成音，选帧试听改为前后各 20 ms。涉及录音反演科学子进程与启动器、任务进程管理、声道核心、回放弹窗与播放器、三语资源及 Qt 验证脚本。前端类型、构建及资源登记通过。实体声卡听感与发行包待验。

- 整句录音反演的基频改用 SwiftF0 0.3.0。复用项目 CPU 模型，以置信度筛选有效基频，再插值到匹配及合成时刻。更新科学子进程、验证脚本、界面方法说明及三语资源。Qt 实际导入并播放短句，112 个匹配帧的基频命令与独立 SwiftF0 结果一致，新闻片段的六组声门控制值均已核对。
- Windows 工作台仅凭录音自动拟合两条候选轨迹，比较三组声源并生成试听。重新导入或关闭弹窗会取消上一段计算。选帧、赋形和三维回放采用入选轨迹。涉及 `sentence_inversion.py`、`formant_fit.py`、声学网格、科学子进程、桌面声道桥、反演弹窗、回放导出、三语文案及验收脚本。
- Windows Qt 真实导入、试听及三维回放通过。使用原 Praat 基频时，《你们是几位》的 48 kHz 波形与历史无损存档相关 0.999999998，与视频第二段相关 0.999942。W02 短元音、20 ms 噪声、30 秒全静音和运行中取消经子进程验证。Qt 模拟录音、赋形与导出、13 项原生回归、前端类型与构建、M10 资源登记核对通过。全局 i18n 检查仍有既存的 42 项待复核翻译。跨句听评、实体声卡和新发行包未验。

### 2026-11-12 · 录音反演试听的强弱与可懂度对照

- 修复录音反演试听丢失原声强弱包络的问题。每 5 ms 提取均方能量，在原生合成后按平滑 RMS 匹配增益，保留原来的构形轨迹。涉及 `inversion.ts`、`inversion.worker.ts`、`InversionDialog.vue`、`inversion_audio.py`、同句验证记录与状态台账。
- Windows 类型检查、工作台构建、Qt 试听及最短和最长时长包络核验通过。与用户指定的读音辅助版本做同句对听，自动版包络相关由 0.457 提高到 0.958，但无提示 ASR 仍未还原原句，尚未验证自动反演的可懂度达到参照水平。未重新打包。

### 2026-11-12 · 录音反演回放与合成试听

- 相邻构形间动态显示三维网格与二维轮廓，短句提前准备网格，实时播放直接显示 WebGL 画布，视频导出升至 60 fps。桌面合成音按 441 Hz 控制点插值声道和声源，活动段边缘平滑启停，选帧指针跟随播放时钟。录音仍每 20 ms 独立生成一个匹配帧。
- 涉及 `inverse-player.mjs`、`inverse-video.mjs`、`InversionDialog.vue`、三语回放说明、`inversion_audio.py`、视频与视图定向检查、状态与台账。类型检查、构建、Windows Qt 及三模型原生试听采样、独立 Chrome 短句三视图插值、原速及半速导出时间戳与音频对齐均通过。未做实体扬声器听评、长录音性能或新发行包验证。

### 2026-11-12 · AI 助手外观设置

- 按钮图标与聊天壁纸在“设置 → AI 助手”中预览、选择和还原，聊天窗口即时显示。沿用原有图片存储。删除独立的手册截图确认行，将公开配图与全部随附配图的选择并入知识范围。
- 涉及 `AssistantPanel.vue`、`AppIcon.vue`、`assistant-appearance.ts`、`vision_assistant.py`、Qt 验证脚本、状态页与台账。类型检查及工作台构建通过。Windows Qt 实测两类图片的设置与还原、知识范围保存和模拟图文问答，两项桌面助手单测通过。未实连外部服务或重建发行包。

### 2026-11-12 · 声道模型与录音反演的来源

- “声道模型与来源”可展开查看候选库生成、构形匹配和试听重合成的代码位置，直接访问 VocalTractLab 后端和相关论文。“方法与引用”可复制新增的四条完整文献。模拟退火与 TensorTract3 分别标注为研究对照。
- 涉及 M10 内嵌页与三语文案、共用来源登记、致谢覆盖表、BibTeX、反演说明与台账。为重新生成引用目录，补齐两条既有离线实验录音的来源分类。类型检查、工作台构建、来源生成检查和 Windows Qt 定向检查通过，验证了三语、浅深主题、八条链接目标、四篇论文以及上游后端源码入口。全项目语言登记仍有 42 项既有待复核记录，发行包未验。

### 2026-11-12 · 录音反演试听与助手聊天壁纸

- Windows 桌面录音反演弹窗新增整段合成音试听与停止，使用已匹配的声道构形及逐帧基频，与原录音互斥播放。聊天框标题栏可以选择或移除本机壁纸，壁纸独立保存在本机。涉及 `InversionDialog.vue`、`inversion.ts`、`inversion.worker.ts`、声道会话与 `inversion_audio.py`、三语界面资源、`AssistantPanel.vue` 和两项 Qt 验证脚本。
- 前端类型检查、工作台构建、三种模型的原生采样与静音段检查通过。Windows Qt 实测合成音开始播放、原声暂停、时长对齐，以及壁纸设置、移除和聊天附件独立。未评估实体扬声器听感或发行包。

### 2026-11-12 · 助手头像与聊天框

- 悬浮按钮默认显示当前应用图标。点击聊天框左上角头像可选用本机图片，支持恢复应用图标。聊天附件独立选择或粘贴。聊天框使用主题配色、问题气泡、说明书来源和底部输入栏。
- 涉及 `frontend/src/components/AssistantPanel.vue`、`scripts/verify_paper_audio_qt.py`、状态页和任务台账。类型检查、工作台构建及 Windows Qt 模拟服务图文问答通过，已核对浅深主题、换图、恢复、附件和图文回复。真实外部模型及发行包未验。

### 2026-11-12 · 生理合成序列弹窗与自动音标

- 从国际音标生成、全局构音调整改为按钮打开弹窗，与从文字合成入口并列。文字或转写规则改变后自动更新音标，取消手动预览步骤，保留异读、IPA、变调和停顿编辑。输入期间可继续打字，过期的异步词典结果不覆盖新输入。涉及 `TextSpeechDialog.vue`、`sequence-controls.js`、`keyframes.js`、`v3.css`，同步更新中文说明书、模块说明、状态和任务台账。
- 文字与简谱 11 项定向测试、类型检查、契约检查、工作台构建及中文说明书严格校验通过。新增 `scripts/verify_m10_sequence_dialogs.py`，更新现有 Qt/浏览器入口对自动预览及弹窗的操作。Windows 隔离 Qt 已验证浅深主题、两个弹窗、IPA 追加、延迟词典与快速改写、空输入/错误恢复、混输生成和 130,560 个有限采样且含非零音频信号；本轮临时配置和库已清理，保留报告与截图。`ui-data:check` 被既有 `DATA-M10-TATOEBA-SENTENCE-419685` 缺少 `acknowledgement_group` 阻塞，本轮未改来源登记。未验实体声卡、浏览器 Wasm、Mac 或新发行包，英日说明书包未重建。见[定向记录](docs/testing/m10-jd2-planar.md#序列弹窗与自动音标2026-11-12)。

### 2026-11-12 · 用个人普通话录音建立可切换的 IPA 构型

- 更新男性自动连读的口腔成阻与声门退出时序，缩短不送气 [tɕi] 的释放并降低驱动压力。涉及核心 `transitions.py`、`trajectory.py`、`sequence_controls.py`、Wasm 清单、问句渲染、`m10_vcv_transition_trial.py`、两组回归入口、时序 ADR、状态与台账。24 项新增原声、旧版、只换降噪 SwiftF0、再调过渡的四轨对照，并重算旧问句。成阻前可测周期从 13/24 到 24/24，问句“几”的元音起声与原声同在 717.3 ms。Windows 定向 51 项、独立 Chrome 实际 Wasm 6 组通过，离线两页播完 99 段并核对音高曲线与关键帧下载。一次录音的结果，跨人、主观听辨及最终成品待验。[测量口径与结果](docs/testing/m10-vowel-inversion.md#成阻前带声与不送气塞擦音) · [Chimera 的 19 项对照](docs/testing/m10-chimera-comparison.md)

- 新增 `scripts/m10_personal_vcv.py`，从按序朗读的 24 个 VCV 估计两侧元音构形、释放与起声，输出原声、等长模板、过渡拟合、正中轮廓、Praat 标注和可导入关键帧。同步更新实验记录、状态和台账。Windows 原生引擎回读并重算 24 项，独立 Chrome 播完最终 72 段音频并核对 27 份下载。一次录音中元音的可测位置整体更接近原声，部分塞擦音释放到起声仍偏长，未进行自然度盲听。[VCV 实验](docs/testing/m10-vowel-inversion.md#两个元音之间的辅音)

- 个人样例新增十个音节的原声、旧版、时长校准和分器官过渡对听，并提供可导入的关键帧。涉及 `scripts/m10_personal_cv.py`、原对照页生成器、实验记录、状态和台账。Windows 核对全部工程、等长对照、起声与起始共振峰轨迹。调整采用一名发音人的孤立音节，听辨与连续语流待验证。[过渡实验](docs/testing/m10-vowel-inversion.md#辅音释放与元音起始过渡)

- 增加本地录音与 TextGrid 核验、Unt 宽式转写、JD2 模板拟合、按遍次与音节环境选形，以及原声、三套合成和舌形对照。涉及 `scripts/m10_personal_ipa.py`、`scripts/m10_unt_readings.mjs`、`scripts/m10_personal_ipa_review.py`、项目状态、任务台账与[实验记录](docs/testing/m10-vowel-inversion.md#个人普通话构型套装)。Windows 核对 1,214 条音节、404 个读项、每套 42 个音标，完成个人库安装、桌面套装切换与浏览器对听检查。真人舌形和主观听感尚待核验。

### 2026-11-12 · 新闻口播反演的步长与清晰度对照

- 离线比较短句和中英文新闻的 20、12.5、5 ms 构形匹配，统一分析窗、声源和合成时间，增加旧短句流程、清浊和双向频谱包络交换试听。涉及 `scripts/compare_m10_match_hops.py`、`scripts/diagnose_m10_news.py`、运动平滑、视频生成入口与前端 `inversion.ts` 的可选匹配步长。两段新闻的 20 ms 重跑与已交付成片音轨相关均超过 0.99998，5 ms 未稳定改善频谱误差。Windows 完成原生合成、包络交换、独立识别、试听文件解码、类型检查、11 项相关前端测试及工作台构建。工作台默认 20 ms；真人构音和主观听感未验证。[实验记录](docs/testing/m10-sentence-inversion.md#整段交互回放与视频)

### 2026-11-12 · 同一元音的两份声道构型融合试听

- 新增本地 `scripts/m10_vowel_blend.py`，从两份 JD2 构型包取同一元音，输出指定权重的 M10 构型包及固定声源五档试听。示例第一共振峰在参数中点高于两个端点。Windows 原生重合成、包回读、异解剖拒绝和无损音频检查通过。尚未进行感知等距验证；此功能为离线脚本。[试听和用法](docs/testing/m10-vowel-inversion.md)

### 2026-11-11 · 中英文新闻、B-box、清唱与中文流行歌声道反演视频

- 使用现有 M10 平滑反演生成两支本地 MP4，分别对照 Pepouni 的口技与 Giuseppe Russo 的无伴奏演唱。每片按同一轨迹两遍展示三维模型和正中剖面，分别播放原始录音与声道重合成。涉及 `scripts/m10_performance_films.py`、`scripts/m10_performance_render.mjs` 和实验素材来源登记。Windows 原生声道、隔离 Chrome 和 FFmpeg 已验证成片、帧数、两遍音轨及播放时长。真人构音和主观相似度未验证。[实验记录](docs/testing/m10-sentence-inversion.md#整段交互回放与视频)
- 同一实验新增 MIR-1K 真人翻唱《安静》和《朋友》两个乐段。生成脚本支持从立体声分轨录音选取人声，沿用原声与 M10 重合成对照。录音来源与区间已登记，成片供本地试听。
- 新增同一航天任务的两段独立稿件，美国之音中文口播和 VOA Learning English 慢速英语。另在同一条 B-box 构音轨迹上比较两个声源驱动：周期误添从 350/592 降至 64/592，原有周期保留从 102/124 降至 91/124。生成参数与音频来源见上述脚本、`third_party/source-registry.json` 和实验记录。没有将新清浊规则用作工作台默认值。
- 11 月 12 日完成两支口播视频及解码复核。中文视频的显示网格使用原生快照精度，修复两处紧接触姿态被量化破坏的问题。涉及 `scripts/build_m10_inversion_banks.py`、离线 `inverse-player.mjs` 及 M10 资源清单，原有紧凑网格仍可读。实查两遍音轨、三维和剖面，394 个不同姿态原精度验证通过；前端类型、11 项定向检查与工作台构建通过。两段重合成都保留大部分有声段音高，但无提示 Whisper 未识别出原句，尚未做人耳盲听。
- 歌声断续对照在上述 Python / Node 生成脚本和 `scripts/m10_sentence_playback_sample.py` 接入可选 SwiftF0 驱动，并在响亮带声处重新匹配双通道近闭的声道。Windows 生成两支修正版且复核解码后的周期覆盖；只换音高驱动两首各多 1 个重合时点，再修正姿态分别多 449 和 136 个。部分原声无可测周期的时点也出现带声，未验证主观自然度。工作台默认行为未改。

### 2026-11-11 · 生理参数合成从录音选帧赋形

- 给《你们是几位？》增加独立平滑轨迹对照，按器官约束速度、加速度，保留原有窄缝和闭塞时点，以 5 ms 轨迹统一驱动几何和重合成。涉及 `scripts/m10_sentence_motion.py`、样例生成器、共享网格打包和离线检查。Windows 原生核对几何、音频和谱误差，独立 Chrome 核对细分时刻的显示、音源切换与导出；仅在该句试验，未评听感。

- 整句三维样例《你们是几位？》现可在同一时刻切换原始录音与按所示轨迹生成的 M10 语音，视频随所选音源导出。涉及共享 `inverse-player.mjs`、资源清单、样例生成 `scripts/m10_sentence_playback_sample.py` 与离线检查 `scripts/verify_m10_sentence_playback.cjs`。Windows Chrome 的暂停及半速播放切换、两路原速视频音轨解码通过；未检验手机浏览器与主观听感。

- 新增 12 种元音的鼻化与喉位模板。选帧时同屏显示舌形、腭咽口实际模型面积和喉位偏移，可展开查看 19 个声道控制值、固定几何和声源设置，或把同一构形赋给 ã 等个人音标。
- 新增整段交互回放：原声与反演网格可保存为离线单文件 HTML，支持三维旋转、平移与缩放、完整或半头、参考鼻腔、正中断面、二维上下壁、0.1–2 倍速及带原声的视频导出。涉及声学/几何库生成器、工作台选帧窗口、独立播放器与视频编码、桌面保存入口和三语说明书。
- 在 Windows Qt 和隔离 Chrome 实际验证鼻化选帧、保存及网页生成。Chrome 离线独立文件验证切换视角、倍速和 [ã] 重载；对 1×/0.5× 视频逐帧解码并核对音轨，70/140 帧均符合预期。真人腭咽口和喉位无同步观测，未做实体麦克风或新发行包验收。详见[三维回放验收](docs/testing/m10-sentence-inversion.md#整段交互回放与视频)。

- 在构形起点区加入“录音反演”。录制或选择一段音频后，可按帧号、时间或波形定位，对照模型正中舌形与原声，把不同帧分别赋给当前套装中的 IPA 或自定义音标。保存后仍可微调，工作台基频和声源沿用原设定。
- 涉及 `frontend/src/modules/vocal-tract`、共享声道 iframe、设备占用与桌面麦克风权限、两套可重建声学模板、三语界面和说明书。Windows 原生 Qt 与独立 Chrome 的工作台交互、模拟麦克风、个人套装持久化、前端类型与构建已核对。方法与复核范围见[逐帧赋形](docs/testing/m10-sentence-inversion.md#工作台录音反演与逐帧赋形)。尚无真人构音观测、实体麦克风与新安装包验收。

### 2026-11-11 · 送气声母与《风起，花开》三重唱

- 修复男性配谱和文字中送气字头过早进入元音、拆写送气标记时 VOT 被短时序覆盖的问题。塞音分阶段放开阻塞，塞擦音先保留同部位摩擦，原有自调时序与旧工程可重开。更新 `generated_stops.py`、声道时序、文本读音与动作编译、关键帧编辑和资源清单。
- 以现有 Unt 严式转写生成 30.56 秒三重唱，领唱、应声及低声部分轨求解。用 `scripts/render_m10_singing_ensemble.py` 与 `scripts/render_m10_ensemble_film.py` 生成独立影片，`scripts/verify_m10_sung_onset.py` 核对实际释放和起声。首次独唱“开”的成片声学 VOT 约 99 ms。干声对照及[检查清单](docs/testing/m10-stop-timing.md)含 3 对塞音和塞擦音的频谱边界。44 项定向原生回归、892 项前端测试、类型、工作台构建与 Chrome/Wasm 实际编谱重开、播放导出通过。尚未做真人辨认率、多说话人、Mac 或新安装包验证。

### 2026-11-11 · 男性颤音、浊擦音与歌词配谱演唱

- 男性三维及正中剖面支持五个部位十个清浊颤音；校准 18 个浊擦音的狭窄与声源。新生成的普通音在边界两侧过渡，试听增益连续。文字预览可导入或输入单声部文本简谱，保留韵核、延唱及读后停顿，长元音可选歌唱颤音，生成后可编辑基频。修复 201 个非均匀曲线点的手绘定位。涉及共享 vocal_tract、原生与浏览器声道输出、文字与关键帧界面、三语文案、说明书及资源清单。
- Windows 原生与宿主 104 项定向回归通过，前端 891 项通过；独立 Chrome/Wasm 验证十个颤音部位及歌词配谱、试听、工程往返和视频导出，Qt 核对已有编辑、转写、曲线和原生序列。出演示片《微风来，荷花开》，音轨长 5.18 秒。实测、重建脚本与边界见[验收清单](docs/testing/m10-jd2-planar.md)。小舌为软腭协同近似，逐音真人听辨、非肺气流机制、原始歌谱工程、Mac 与最终安装包待验或待实施。

### 2026-11-11 · 普通话整句声道反演和试听页空白修复

- 四元音试听页原先依赖脚本填充。修改 `scripts/m10_vowel_listening.py/.html` 和浏览器检查，直接写入四组原声、重合成和中点舌形，禁用脚本已验证 16 个播放器和 12 幅舌图。
- 新增[整句反演实验](docs/testing/m10-sentence-inversion.md)，使用一条有明确非商业许可的普通话连续录音，交付原声、两条 JD2 重合成、5 ms 参数和同步 MP4。涉及 `scripts/m10_sentence_inversion.py`、`m10_sentence_listening.py`、`verify_m10_sentence_media.py` 及来源登记。已复核音视频解码、参数长度及独立识别结果；缺少真人舌位与听者评分。

### 2026-11-10 · 普通话元音反演试听实验

- 使用当前 M10 为“一、鱼、五、爱”拟合三种起始舌形，提供可离线打开的原声对听、舌面随动与叠加和全部参数 CSV。实验由 `scripts/m10_vowel_inversion.py`、`m10_vowel_listening.py/.html` 生成，未加入正式应用。
- 四段署名录音已登记到 `third_party/source-registry.json`。最终 WAV 逐节点复测，独立 Chrome 以 `scripts/verify_m10_vowel_listening.cjs` 核对全部 16 路播放与文件下载。见[实验方法、结果与限制](docs/testing/m10-vowel-inversion.md)、当前状态与任务台账；真实舌位及主观自然度尚无验证，TensorTract3 未实跑。

### 2026-11-10 · 生理声道歌唱方案与双声部验证

- 核对 Jameson Hodge 两条演示的帖子与公开歌唱、双头回放代码，整理[歌谱、构音、声源与双声部的分期实施方案](docs/plans/2026-11-10-m10-singing.md)。已用现有男性 JD2 分别合成两条四音乐句，在八个持音窗口核对 F0，并输出 5.99 秒干声对听。歌唱编辑器、长曲及自然度听辨待后续实施与验收。

### 2026-11-10 · 生理参数合成支持汉字、英语和 IPA 混输

- 在序列中可直接混写 `你好，hello，[ʂ]。`。方括号里的 IPA 按原读音生成，括号外的中英文逗号和句号分别默认停 180 和 350 毫秒。用户可先核对整句的 IPA，选择异读、修改重音、声调和读后停顿，再生成可编辑关键帧并试听。中文复用汉字转写的十套规则，英语在本机查 CMUdict。个人词典支持 UTF-8 两列词条与 IPA、短语和异读，按账号本地保存。生成时可撤销替换，静音建模可单独生成。新增五度基频调值预览、可逐字选用的普通话基础变调及英语短语末升降调。修正舌尖元音与成音节辅音前的调形起点。
- 涉及共享声道编辑器、M13 接口复用、韵律与关键帧、三语文案、随包词典及许可、使用说明和界面测试。Windows Qt 和本机 Chrome/Wasm 已验证混输、预览及保存；浏览器已验证 48 kHz 声音播放。混输例句在浏览器生成 2.72 秒音频，两个逗号和句末三段 PCM 均为全零；[ʂ] 单独成帧且有信号。新调形已在 Qt 原生合成音频中用 Praat 实测四声、「你好」本调与变调、hello 升降，Chrome/Wasm 实测可撤回建议、选调并播放。前端 888 项测试、类型与构建通过。长串变调、句子焦点预测、Mac 实机和发行包未验，见[操作与实测](docs/testing/m10-jd2-planar.md#文字合成与显示)。

### 2026-11-10 · 男性正中矢状面、全音标构型与浊擦音

- 男性三维和正中矢状面共用 JD2/R21、鼻支路与横截面；可调 218 个 IPA 起点、下颌及附着组织，剖面默认显示上下切牙。停用早期二维估算，原 v9 工程可按当前几何重算。
- 校准浊擦音的气压和声门开度，以及 /v/ 的唇齿、/ɮ/ 的舌侧狭窄。添加等增益对照试听与低频谐波检测。关键帧的同向动作连续通过中间姿势，短序列预绘剖面并按音频时钟显示，修复播放结束后再切模型的状态错误。
- 涉及声道核心、男性初始配方、Web/Qt 共享工作台、Wasm 包、三语文案与说明书。两入口逐音 436 项原生检查、前端 881 项及原生/宿主 101 项定向回归通过。短序列在本机 Chrome 系统图形设置下观测到全部 21 个姿势，强制软件渲染时仅观测到 4 个。/ɮ/ 待听辨。未打包发布或在 Mac 实机验收。详见[模型、听辨与运行时检查](docs/testing/m10-jd2-planar.md)。

### 2026-11-09 · 六例最新幅度与相位模型试听

- 2026-11-09，六例试听新增正式第 8000 步幅度修复与第 34500 步 NSPP 最佳权重，五条新路线与此前九条同页对听，含青木 GL → 新幅度修复 → 微调 NSPP → BigVGAN，末两条旧路线名称补全青木初始化。CPU FP32 生成 84 段 16 kHz 音频，Chrome 核对解码、时长、RMS、峰值、126 张方法及中间谱、播放和 380 px 布局通过。实际调用与权重摘要见 docs/testing/nspp-six-trained-20261109.md，听感待用户对听。
- 涉及 scripts/build_nspp_listening.py、scripts/build_nspp_listening.html、试听验收、项目状态与台账，推理入口由独立训练项目维护。

### 2026-11-08 · 公告仅首次自动显示

- 修正公告需要关闭或点击链接才记录已读的问题。共用 AppShell 在首次安全显示前确认本机记录保存成功，直接刷新、离开页面或退出后不再重复弹出同一公告；公告中心仍可主动查看，新的公告ID独立提示，原有已读记录继续有效。
- 涉及 `frontend/src/platform/announcements.ts`、`frontend/src/app/AppShell.vue`、公告单元及浏览器/Qt验证脚本、前端架构、公告计划、验收、当前状态与台账。修复前独立Chrome已复现未关闭即刷新再次弹出；12项定向测试、typecheck、contracts:check、ui-data:check及build:workbench通过。独立Windows Chrome19组、后台Qt10组通过，包含未关闭直接刷新、Chrome进程重启、BFCache、旧ID/新ID及手动查看；scratch清理回执均为deleted。文档检查2816文件/466来源/199任务零错误，历史快照断链单列，定向diff通过。范围见 `docs/testing/announcements.md`，未打包安装EXE或部署线上网页，Qt持久进程重启与Mac/Safari未验。

### 2026-11-08 · 图文助手与论文语谱图随文试听

参数窗口按图折叠，每幅图展示预测窗宽、取整值、动态范围与实际相位初始化，支持仅预测。GL 按实际整数窗宽小于 15 ms 默认启用青木，NSPP 独立预测相位。六例试听固定青木初始化，统一使用 32 次动量 GL（0.99），展示七种组合。NSPP → BigVGAN 使用原 NSPP 波形提取 22.05 kHz 的 80 带 Mel 特征，两步均经 RTX 5090 Laptop GPU 实测。六例等权像素 Pearson 相关为 0.8568，单独 NSPP 为 0.8684。页面补充 NSPP 输入张量、窗长帧移、灰度谱相关的物理对齐及计算方式。Chrome 验证 42 条 WAV 的解码和时长、48 张谱图、播放及 380 px 布局。无参考录音，听感待对听。 本地试听页新增直接投影幅度谱的 NSPP 与青木初始化 32 次动量 GL 对照，两路复用 M18 的同一幅度矩阵。每例另展示旧青木初始波形重分析得到的 NSPP 输入及输出，五幅谱共用模型网格和灰度标尺。Windows 本地六例九路生成成功，Chrome 解码 54 条音频，核对 30 幅中间谱尺寸、播放进度及 380 px 布局。Smith 在 1.315 s 的局部能量凹口已见于旧 NSPP 输入，直接投影两路同位置均无该凹口。六例直接投影接 NSPP / GL 的源窗显示像素相关均值分别为 0.8584 / 0.8164，听感待对听。 涉及现有 M18 前端、桌面助手、重建适配器与 Qt 验收，以及 `scripts/build_nspp_listening.py`、`scripts/build_nspp_listening.html`。

Windows 源码工作台支持自填兼容视觉 API、设置说明书或源码访问范围、附真实配图的有据问答与可拖动助手。M18 可逐页初筛、用高清页图识别独立谱图、局部复核缺参、编辑裁区和坐标、预测窗宽与相对动态范围，通过 M09 GL 生成并按 PDF 摘要保存图旁试听。声学适配器可扩展。

助手与更新窗口采用实色背景，聊天支持粘贴或选择图片、安全 Markdown 和引用配图。M18 在独立窗口显示参数、进度和服务返回的 token；支持 PDF 手动画框、独立调整四角或拖边、缺参留空、本地批量合成，已合成的图改框后自动重新预测和生成。新增可选作者 NSPP 权重适配器，按固定 16 kHz 网格预测相位，优先使用 CUDA。

涉及 `frontend/src/app/AppShell.vue`、`frontend/src/components/AssistantPanel.vue`、`frontend/src/platform/papers.ts`、`frontend/src/modules/paper-reading/PdfReader.vue`、`frontend/src/modules/paper-reading/paper-audio.ts`、`desktop/src/ptb_desktop/papers_bridge.py`、`desktop/src/ptb_desktop/vision_assistant.py`、`backend/src/ptb_worker/paper_reconstruction.py`、`desktop/tests/test_vision_assistant.py`、`scripts/verify_paper_audio_qt.py`，以及专题计划、ADR、项目状态和台账。另涉及 `frontend/src/modules/paper-reading/CropOverlay.vue`、`frontend/src/modules/paper-reading/README.md`、`frontend/src/components/UpdateNotice.vue`、`frontend/src/components/ModalDialog.vue`、`frontend/src/platform/assistant-usage.ts`、`frontend/src/platform/release-notes.ts`、`backend/src/ptb_worker/paper_nspp_child.py`、`third_party/source-registry.json`。Windows 源码版通过前端 typecheck、ui-data:check、build:workbench、19 项定向 pytest 和真实 Qt 工作台验证。使用合成 PDF、受控视觉响应，核对附件与引用配图、Markdown、壁纸下弹窗背景、零 token 手动画框、手填窗宽与动态范围覆盖、本地批量 GL、四角和边的拖动范围、两次重建后的不同 WAV 摘要和页面音频播放进度。真实 Qt 阅读器通过 `verify_paper_audio_qt.py --nspp`，NSPP 作者权重在 RTX 5090 Laptop GPU、PyTorch 2.7.1+cu128 实际推理。0.6 s、180 Hz 合成谐波的量化谱图经 GL 与 NSPP 分别产生 9600 个 16 kHz 样本，输出自相关基频均为 179.8 Hz。真实供应商识别、论文读轴准确率和扬声器听感待试。未训练幅度修复模型，未构建安装包或验证 Mac/Web。

### 2026-11-08 · SwiftF0 与模型降噪本地测试版

- M01/M02 新增 sF0 及对应派生参数，M03/M06/M07/M08 新增 SwiftF0 选择、绘图或提取，保留原生16 ms时间和0.5置信阈值。新版EGG使用滤波EGG波形的Praat AC，联合参数新增eF0身份，旧任务周期倒数定义保留。
- M16 新增无需噪声段的DPDFNet版本处理，保留谱减。M01为选中文件生成可切换副本，失败项明确提示补做，保留输入、输出、通道与权重身份。共享CPU运行库与降噪权重从官方固定地址下载并校验，SwiftF0权重内置。
- 涉及core神经数组适配、backend编排/契约/导出、desktop降噪和文件能力、frontend六模块及三语、来源许可、说明书、构建验收入口。新版EGG周期和参数结果在首次写出前统一记录Praat方法、派生列和时间轴，旧GCI定义保留，源码实际结果回读通过。
- 官方推理数值、实际入口、录音后台与Qt源码检查通过，冻结前879项前端检查通过。中间候选的新功能、分发、长路径安装卸载及两类真实换版通过；可见绘制完整验收及启动对照未完成。最新元数据修订构建因D盘空间不足失败，最终包未交付。按井井最新要求暂停打包及后续验收，未公开发布或推送。
- 初次清理临时验收副本和隔离缓存后D盘约16.08 GB可用。井井再次明确要求清理测试产物后，移除本任务五轮构建中间文件、三份候选EXE、六轮私有打包资源、残留Qt测试音频及重复上游模型/包，共46个目标、37296文件、13.64 GB逻辑体积，D盘现约29.76 GB可用。此前被拦截的失败构建目录已在本次明确授权下删除。保留源码、开发环境、运行所需模型、正式3.1.3、活跃M18测试和必要日志/截图/冻结清单；所有清理目标均已不存在，保留证据、正式EXE与SwiftF0摘要核对通过。回执见output/maintenance/neural-task-cleanup.json、neural-reference-cleanup.json及neural-cleanup-verification.json，验证和未完成范围见NEURAL-AUDIO-20261108及docs/testing/neural-audio.md。打包继续暂停。

### 2026-11-04 · 更新说明随应用语言切换

- 更新清单增加可选notesByLocale，桌面桥保留中英日正文，更新弹窗按当前界面语言选择全文，打开后切换也立即更新；语言不改变安装包或版本。历史清单/缺少翻译时保留原notes，Mac手动更新边界不变。
- 新增三语清单整理工具，要求三份说明齐全、中文与批准文案一致，拒绝改写已签名清单；补齐3.1.3英日Markdown，与官网已用翻译一致，仅作后续发布流程输入，未修改线上清单或已发布安装包。
- 涉及desktop更新服务/测试、frontend更新类型/弹窗/测试、release整理工具/说明及三语文案。85项宿主/签名/发布工具测试、8项前端测试、类型检查与独立构建通过，真实后台Chrome更新弹窗13组通过（含三语×浅深主题即时切换、完整4章节13条、无重新检查或下载）。首次测试因测试步骤错误折叠设置失败，修正步骤后通过；未放宽产品断言。m14环境缺少可选签名依赖，签名检查改用本机既有Miniconda3及cryptography46.0.5，未安装全局依赖。
- 尚未打包或发布，已发布3.1.3不会自动获得此能力。

### 2026-11-03 · 更新小记长期规则与安装入口核查

- 按井井明确要求，在根AGENTS.md规定官网更新小记全文页内展示，中英日完整同步，不得用摘要和链接代替正文；同时维护任务台账和当前状态。
- 核查本机3.1.3安装元数据与快捷方式目标，程序存在但Windows应用列表未收录原子目录入口；刷新原快捷方式并补建开始菜单顶层“PhoneticToolbox 语音学工具箱”入口，未启动应用或重启桌面进程。安装EXE完整摘要与正式3.1.3一致，快捷方式目标读回正确；Get-StartApps仍未收录，开始菜单可见性尚未恢复，未宣称解决。文档检查通过。

- 11月4日继续核查：补齐两个本机快捷方式的应用标识，与程序PhoneticToolbox.Desktop.3一致，保留修改前文件。Shell已重新扫描，但应用列表仍未收录；后台固定被Windows拒绝，未绕过。仅重启开始菜单进程的确认待回复，未启动应用或中断桌面进程。

- 用户随后授权仅重启开始菜单及资源管理器，3个文件夹窗口已恢复；补充静默修复安装仍未解决收录。用户最终取消排查并要求卸载自行安装，11月4日正式卸载退出0，移除安装登记和原始/补建快捷方式，1504文件823746321字节保留及摘要核验通过。未重建系统缓存、未重新安装。安装包直链HEAD 200及大小核对通过。

### 2026-11-03 · 官网3.1.3更新小记全文

- 按井井要求，将官网3.1.3更新小记由摘要和外链改为页内完整正文，保留批准中文原文的四章节、13条更新、开头与Mac说明，以及英日说明书下载入口。英文、日文逐条完整翻译，未改GitHub Release与更新频道的批准文案。
- 修改中文维护源、英日语言目录和三语生成页；本地生成幂等/1007条翻译覆盖、三语57布局与12组全文窄宽屏检查通过，正文19块逐项对照原文一致，无截断或横向溢出。已发布官网r6efd0ddd633b64b8，公网三语12组全文/版本切换及三页服务器完整SHA检查通过，仅三页HTML改变。证据见发行验收和RELEASE-3.1.3-REVIEW台账。

### 2026-10-30 · 合并下载与应用更新统计

- 按井井指定范围合并2026-10-12起的工具箱v3.0.0及以上Windows/macOS应用包和国际音标输入法四端应用包。页面保持三类总数，排除更新元数据、校验、源码及修补附件。GitHub每5分钟按仓库/附件ID采样，重复、删除、计数下降及API失败保留已核累计，官网记录每分钟刷新。
- 保留服务器已有输入法统计，补入普通日志中4次可确认的Windows更新ZIP及真实时间，7条无法确认起始位置的206记录未计入。35次缺少时间的GitHub历史下载按首次观测时间并入曲线，保留来源与时间未知元数据。当前756次（Windows558、macOS70、输入法128），曲线末端必须与顶部三类一致，页面下方增加10月30日补录说明。
- 收尾发现刷新恰逢采样切换时，总数与曲线可能来自前后两批数据。改为先核对相同采样时间再一起更新，交叉时最多重新读取一次，失败保留完整上一组；三语受控浏览器复现与成功重取/持续错配保留检查通过，已随`r69cab23b88a78f3b`上线并通过公网复验。
- 涉及`collect_stats.py`、`test_stats.py`、仅更新采集器的`publish_stats_update.py`、官网模板/三语JS/语言包与生成页、`verify_website_downloads.cjs`、README和计划/状态/台账/验收。17项采集测试、7项维护单测、972条翻译覆盖/生成幂等、JS语法、本机/实际HTTPS各三语六组Chrome数字/曲线末端/说明/宽窄屏检查通过，新增三语刷新交叉及失败保留检查。最终静态`r69cab23b88a78f3b`及采集脚本`819013f1`已上线，203文件服务器大小/SHA与6项HTTPS字节通过；原Nginx/systemd配置、论文索引、更新频道和反馈PID保持，自动timer运行后仍756且服务exit0，未push或重建应用。

### 2026-10-30 · 官网语言入口固定英文

- 中、英、日三版顶栏语言按钮统一显示`Language`，菜单选项沿用简体中文、English、日本語和当前语言勾选，方便访客找到语言切换入口。
- 修改共用生成源`scripts/build_website_i18n.py`并重新生成三个`index.html`，同步官网README、本条记录、状态、台账及验收说明。生成、7项现有维护单测及独立Chrome156本地/冻结/公网各三语57组宽度、九种语言选择、默认中文和无JS菜单检查通过，错误/异常请求为空。按井井追加授权上线`r48972abcce409046`，203文件，三个页面仅入口文案有内容变化，原配置/论文索引/反馈PID保持；本轮浏览器scratch已清理。

### 2026-10-30 · 官网日语版、顶栏与字体

- 新增`locales/ja.json`及`ja/`静态页面与交互脚本，971条文案和82条复用术语与英文共用源键；顶栏提供简体中文、English和日本語，按井井最后反馈，语言切换清除旧章节锚点并从顶部开始，移除当前位置自动推断。构建和归档器按语言包自动发现语言，更新源文案时检查每个包，保留下载版本、原始引文、科研数值与音视频身份。
- 按井井截图将GitHub和语言选择并排放入顶栏操作区，按实际内容宽度选择单行或两行，八项导航保留自然宽度，避免GitHub孤立换行和中等宽度按钮等分拉长。800px及以下导航为四列两行。日文正文、作者寄语及强调文字统一使用日文字体族，代码/IPA保留专用字体；放大日语首页标题，桌面最大82px，手机按宽度缩放。样式和脚本引用带内容摘要，避免预览沿用旧缓存。
- 涉及`build_website_i18n.py`、`locales/ja.json`、三语生成结果、`site-languages.css/js`、发布归档器、7项维护单测、`verify_website_languages.cjs`及官网维护说明、计划/台账/状态/验收。翻译覆盖、生成幂等、JS语法、7项单测、基础GL/三路与五路音频锁检查通过。独立Windows Chrome156三语各19宽度共57组、六向切换、日文字体与标题边界、下载/34图/8更新及英文/日文交互和无JS通过，页面错误与异常请求为空，自有scratch清理有deleted回执。203文件、33,413,941字节本机发布归档预检通过。
- 文档检查2553文件/461来源/192任务零错误，历史快照断链单列，定向diff通过。本轮未push或构建应用；外部视频和反馈错误在本机夹具验证，没有发送邮件/反馈，未新增Safari或实体手机验收。
- 按井井明确授权发布三语官网，首轮rc68dfc96e5446a61后按反馈修正切换回顶部，最终上线`raa92e4ae0f4146d4`。根地址默认简体中文，不按浏览器语言/历史偏好跳转；三语FAQ统一公开测试说明。最终203文件、33,413,954字节归档，冻结候选和实际HTTPS各57组布局、九种语言选择回顶部、默认中文、字体/标题/下载、WAV及三语无JS通过，页面错误/异常请求为空。服务器203文件大小/SHA及25项HTTPS核对通过；发布器核对已审阅旧页、保留私有回退，仅切换静态页，原两份Nginx配置、论文目录索引、更新频道和反馈PID保持，无服务重载，自有候选/浏览器scratch清理留回执。

### 2026-10-30 · 官网维护源同步与英文版

- 按井井要求下载服务器当前首页并核对138份引用资源，采用`temporary-site/content/home.zh-CN.html`作为中文维护源，恢复实际主样式、教程脚本与输入法浮窗资源。下载入口保持Windows 3.1.2、macOS 3.1.1和输入法0.1.7；本地被替换差异及原始公网HTML保留于本机回执。旧整页重建流程退出默认入口，构建前检查模板与下载元数据一致，阻止旧链接回退。
- 新增英文页与顶栏中英切换，保留阅读锚点，英文主标题按井井反馈使用`Phonetic Toolbox`。英文目录集中维护正文、辅助标签和交互提示，使用971条文案；版本和数字占位符复用，新增/改写文案会成为待翻译项。原始书目、用户内容、媒体、科学值及下载身份保持，文件选择按钮随页面语言显示。应用暂缓；井井后续追加日语版作为下一步，本轮先完成中英版。
- 涉及官网模板/语言包/生成输出、`scripts/sync_website_from_public.py`、`build_website_expansion.py`、`build_website_i18n.py`、`website_js_strings.cjs`、`verify_website_languages.cjs`、`tests/test_website_i18n.py`、官网CSS/JS、维护说明、发布归档器和本条台账/状态/验收。发布器仅在本机准备和检查两版路由、共享资产及生成一致性，未运行服务器切换。
- 翻译覆盖/生成幂等/JS语法、5项单测、独立Chrome156中英各9宽度共18组、切换/下载/34图/8更新/统计/引用/反馈错误/教程选择/真实WAV和无JS通过，错误和异常请求为空，scratch清理均有deleted回执。200文件、约33.3MB发布归档与资源引用预检通过。文档检查2553文件/461来源/191任务零错误，既有历史快照断链单列，定向diff通过。未部署、push或构建应用，未新增Safari/实体手机验收；外部视频与反馈服务使用本机夹具，没有对外发送。服务器原有FAQ内测文案与公开测试入口表述差异保留并列为待统一项。

### 2026-10-28 · 本机旧构建与验收副本清理

- 按井井明确授权，清理43处旧构建缓存、旧打包前端/读本、旧版本验收前端和浏览器配置，以及旧更新测试包，共29626文件、10153712543逻辑字节（约9.46 GB）。旧目录根部生命周期、失败诊断、日志、配方和独有截图保留。
- 最新Windows 3.1.2免安装EXE、安装器、更新ZIP及对应构建输入保留，Mac最新3.1.1资料、独立运行时、工作台数据、环境、源码和同日官网改动保持。清理前后320份成品/证据SHA一致，43处目标删除后不存在；删除前复核Git忽略/未跟踪、完整清单/SHA、联接与活动进程。
- 执行回执在 `output/maintenance/disk-cleanup-results.json`，同步当前状态与DISK-CLEANUP-20261028台账。没有产品代码变化，未重跑产品GUI、科研数值、实体设备或跨平台验收。本轮没有发布、push、服务器或系统设置操作。

### 2026-10-25 · 3.1.1发布后残留清理与安装包交付

- 3.1.1发布后复查并清理24处、36854文件、11578968112逻辑字节，包含一次失败地图验收的自有scratch、三轮旧候选前端/读本与浏览器配置、两份专用测试安装包、三轮历史打包生成副本，以及三轮中断构建的空生成目录。原始source-overlay、metadata、失败日志/回执、截图和独有SVG/PNG均保留。
- 固定绝对路径、归属/原脚本SHA、Git忽略、无联接、活动进程、完整文件列表与逐文件SHA均删除前重核，所有目标删除后不存在；7486份当前成品/缓存及保留证据SHA保持。D盘两个顺序清理时段可用空间净变化8610267136字节，逻辑长度与实测变化分别记录。环境、模型、研究数据、正式地图与说明书原件不清理。
- 核对本机3.1.1安装器产品/文件版本、497977328字节和SHA256 1c1ec583e4954612670f3c91ce7e3d6d1600d3070b4c9d0575a0bf690634d350，与package-report及既有同版本最终16阶段验收/发行身份一致。提供现存安装包本机路径，不复制500MB副本、不重打包或启动安装，不将旧验收称为本轮重测。
- 更新清理验收、当前盘点/用途、WORKSPACE-MAINTENANCE台账与本机维护入口；文档检查2546文件/461来源/187任务零错误，历史快照断链单列；定向diff检查通过。未修改业务源码、运行环境或科研资料，未重跑产品科研/GUI/设备/跨平台验收，无进程结束、服务器、发布、push或设置操作。

### 2026-10-25 · 官网论文精读与语言地图展示

- 新增论文精读 Lobster 深色两图和语言地图 Notion 浅色四图，沿用错落叠图。按最新要求移除普通论文阅读图，保留栏目说明与全屏荧光标注/批注；地图首图改为方言相似性完整截图，保留特征地图、双图和苏州/广州/西安/哈尔滨/南京五地对照。标注统一为浅色/深色，两套新增配色均未与其他展示重复。重新截取十九工具首页，其余原截图保持。
- 涉及 `scripts/capture_website_learning.py`、`scripts/build_website_expansion.py`、`scripts/verify_website.cjs`、`temporary-site/index.html`、截图与来源清单及官网 README。当前源码 Qt 实际截图、本地/冻结候选/公网 Chrome 八宽度、六图原图弹窗、鼠标/键盘、正常/减少动效与无 JS 通过。最终上线 `r8fb73c27525fad0b`，3文件上传、192文件复用，195文件服务器摘要及4项 HTTPS 回读一致，此次修订全部既有截图字节保持，配置/论文目录/反馈PID保持，无服务重启，回退保留；生成幂等、基础 GL 与 JS 语法通过，文档检查2543文件/461来源/187任务零错误，既有历史快照断链单列；定向diff通过。实体手机与 Safari 未新增验证。


### 2026-10-25 · 后续打包残留清理

- 续清4轮旧3.0.5诊断EXE、8份打包前端/读本生成副本、12份构建生成子目录、5轮旧或失败安装器目录、2份过时专用测试安装包及3份空scratch，共34处、21281文件、15110763719逻辑字节，所有目标删除后不存在。
- 固定路径、归属、Git忽略、无联接、活动进程、完整文件列表与SHA删除前复核；删除后10845份保护文件及6份测试收尾证据SHA保持。D盘清理时段可用空间净变化15085191168字节，逻辑长度与实测变化分别记录。当前3.1.0、对照最终3.0.5及上一正式3.0.4安装/更新包、全部运行时快照/归档、环境、模型、研究与正式地图资料、说明书原件、报告/截图/配方均保留。
- 更新清理验收、当前体积/用途、WORKSPACE-MAINTENANCE台账与本机维护入口；文档检查2536文件/461来源/186任务零错误，历史快照断链单列；定向diff检查通过。未修改业务源码、环境或研究资料，未构建/发布、push、结束进程或操作服务器，未重跑产品科研/GUI/设备/跨平台验收。

### 2026-10-24 · 官网移除下载按钮下方残留安装说明

- 隐藏 macOS 按钮下方单独的安装说明文字入口，保留下载按钮悬停/聚焦安装提示；Escape关闭后焦点回到下载按钮。首页与昼夜预览同步。
- 涉及 `temporary-site/site.css`、`site.js`、昼夜派生样式/页面、`scripts/verify_website.cjs`、`tests/e2e/website-day-night.cjs`及台账/状态/官网验收。
- Windows Chrome155平台专项通过，包含七宽度、下载路由、安装提示和无JS下载；首页/昼夜两宽度残留文字及聚焦/Escape检查通过。首次旧测试重复聚焦已处于焦点的按钮未触发focusin，调整为先核对焦点归属再移出/重新聚焦后通过。已获本轮明确授权发布 `r550b51d09593c980`，以实时线上输入法版本为基础，仅改安装说明可见性和Escape焦点。3文件上传、183文件复用，186文件服务器摘要及4项HTTPS回读一致，候选/公网七宽度通过；配置、论文目录、反馈PID保持，私有回退已保存。实体设备未验。

### 2026-10-24 · 章节视频入口与语言地图教程预留

- 22章说明书首段加入简短官网视频链接，16个工具对应专属教程，入门与设置明确指向工具箱介绍。声学参数合成、生理参数合成和语言地图预留独立教程位置，按井井要求保持主页灰色按钮，视频更新后可原位启用；说明书链接可提前定位到对应位置。
- 官网补齐已核官方作者新发布的发声类型合成、变速变调、汉字转国际音标和MFA四段视频，按功能名称匹配，保留无JavaScript播放链接。新增明确hash跳转、重复选择复用同一播放器及预留页状态，维持autoplay=0。仅刷新教程区域和脚本摘要，不整站替换其他同期内容。
- 涉及manual/chapters全部22章及project索引、temporary-site/site.js/index.html、scripts/build_website_expansion.py、聚焦核验入口和端到端配方、README与3.0.5发行文档。严格说明书校验22章/1121素材零错误；最终聚焦验证22章原对象/2301旧索引保持、18真实视频hash/唯一播放器/autoplay=0、3灰色预留及手机入口均通过，26输入SHA前后一致，0页面错误。随后M19因中国入口单独更新操作句/索引，章首视频保留。最终三端包仍待地图与新前端冻结。
- Mac实际验证另修复唇形回放的系统临时路径问题：M05自建scratch仅规范本程序临时根，保持用户路径授权检查。Windows系统scratch与平台定向9项通过，Mac真实系统temp别名与源码热点14组/M19 21组/8图、实际音视频解码及迟到试听/M18回归均通过且进程0、严格cleanup完成，未宣称物理设备通过。89份证据逐SHA回收后清理本轮8份scratch共98158144逻辑字节，其余诊断与数值保留。涉及desktop/src/ptb_desktop/m05_bridge.py、desktop/tests/test_m05_scratch.py及发行验收。

### 2026-10-24 · 国际音标输入法下载浮窗

- 官网新增 Windows、macOS、iOS 和 Android 输入法下载，沿用原有配色与描边；悬停或点击显示浮窗，默认收起，支持触屏与无 JS。
- 修正 Windows r2 安装包链接。输入法四包在独立仓库发布，工具箱版本与其他未发布页面内容保持。
- 完整下载摘要、GitHub 资产、线上首版十组与浮窗本地十一组通过，基础 GL 锁和页面生成幂等通过。浮窗线上十一组和r2完整下载复查通过，备份记录见输入法项目。

### 2026-10-23 · 官网方法示例卡片紧凑排列

- 四张方法与引用卡片改为桌面端一行四列，缩小内边距、标题、正文及间距；560–1023 px 为两列，更窄时单列。现有文字、引用及来源入口保留，昼夜预览同步。同日按反馈改为同行等高、来源链接底部对齐，取消卡片轻微旋转；展开引用时整行自然增高。
- 涉及 `temporary-site/site.css`、`temporary-site/design-preview/design.css` 及昼夜构建派生文件，同步当前状态、台账和官网验收。
- Windows Chrome155：现有 METHODS 专项通过，含引用完整性、搜索/筛选/复制、键盘、四宽度和无JS；首页与昼夜预览六宽度共12组布局、展开引用及夜间截图通过。首次发现昼夜预览800px旧单列覆盖，修正后复查通过；后续12组同行等高/链接对齐及展开后等高通过，METHODS专项复查通过，生成幂等/文档校验/定向diff检查通过；10月23日完成本地检查，实体手机/Safari未验。

- 2026-10-25按明确授权单独上线 `r7d401e6b541739c8`。以实时线上样式为基础仅替换卡片规则，首页只更换资源版本前缀，保留输入法、下载、正文、引用和脚本。候选/公网八宽度共16组四列/等高/底部对齐/无溢出及引用展开通过，宽屏四卡实测均279.875px。只上传样式和首页2文件，184资产原字节复用，186文件服务器摘要及3项HTTPS回读一致；配置/论文目录/反馈PID保持，私有回退已保存。

### 2026-10-22—23 · 官网昼夜完整内容换肤预览

- 依照井井的补充要求，精简样稿替换为原官网全部模块、文字、菜单、按钮和媒体的换肤预览。品牌为 PhoneticToolbox，主标题沿用语音学工具箱；导航压至 58 px，主入口、下载、教程和反馈按钮重新区分主次，展示章节留白收紧。
- 日间手工实验室与夜间声音书房采用已认可的大色块、粗笔触插画，平滑切换并记忆选择。两个转盘独立旋转，加入原生滚动视差、分隔线绘制和阅读进度，支持暂停与减少动态效果。
- 10 月 23 日按整页优化反馈，取消镜像铺图接缝，背景延伸到教程、实验、方法、FAQ、更新、研究进展、反馈、联系和页脚，整页共用一张缓慢移动的水岸画面。根据井井同日进一步反馈，撤掉首屏与两侧的雾状渐变，改用实色粗笔触边缘和统一纸底，保留图片原色；截图去除透视旋转，标题去掉大色块并平衡窄屏换行。导航、教程列表、卡片、表单统一细边线与纸色，去除厚阴影和过度装饰。
- 侧边目录/返回顶部合为竖向书签，GitHub 与暂停动作文字清晰；1280×720 声道视频使用横屏 16∶9，并修正边框导致的内容比例偏移。主入口保留笔触，下载改为下划线链接，主题切换保留原播放与滚动位置。
- 新增 `scripts/build_website_day_night.py`、`temporary-site/day-night-preview.html`、`temporary-site/design-preview/`、`scripts/verify_website_day_night.py`、`tests/e2e/website-day-night.cjs`；同步[计划](docs/plans/2026-10-22-website-day-night.md)、[验收](docs/testing/website-day-night.md)、状态与台账。原首页、原业务脚本和媒体保持当前来源，构建逐项保证 4240 个文本片段、1319 个链接/控件、129 个媒体元素及顺序一致。
- Windows 独立 Chrome 的主题/动效、12 组宽度与主题、实际内容边界、原有代表性控件和音视频、整页背景连续性通过；查看首屏、展示区和下半页昼夜及窄屏截图。生成幂等、六段 GL 冻结基线及文档/差异检查见[本轮验收](docs/testing/website-day-night.md)。仅本地预览，未替换或部署正式首页；本地反馈后端、统计接口、实体手机和 Safari 未验。

### 2026-10-20 · 官网接入教程06与11至16

- 查找并逐条核对井韶子B站账号公开投稿，接入LPC谱图、语谱图转音频、国际音标表Plus、TextGrid标注、音系归纳、感知实验和语音学论文精读七期教程。六个原禁用模块启用，语谱图转音频默认播放新11期，原长视频保留为专题；分集按钮按专题、本期教程排序，删除第二集按钮，同步播放器标题及无JS链接文案，无JS提供14个视频外链。
- 涉及 `scripts/build_website_expansion.py`、`scripts/verify_website.cjs`、`temporary-site/index.html/site.js/README.md`、当前状态、台账及官网验收。生成幂等、Python/JS语法、七段官方元数据核对通过。候选及公网独立Chrome155五宽度的按钮、12期教程BVID/标题/外链、键盘/鼠标、单播放器/重复选择、专题切换、全屏和14条无JS链接通过。电脑及Android UA/触摸模拟最终覆盖28组真实加载及播放推进；页面错误和失败HTTP为空。已发布r940c0b4de70df6e4，仅首页和JS两文件88958压缩字节，182项资源复用，184项服务器大小/SHA及两变化资源/根首页HTTPS一致。配置/论文目录/反馈PID保持，自有scratch已清。初次手机就绪等待超时捕获媒体readyState4，验证轮询改为100ms定时，原就绪条件与45秒门槛保持，针对性复查补齐全部覆盖。 电脑及手机尺寸截图已核对，实体设备、其他浏览器及完整时长未验。

- 同日按截图精简语谱图转音频分集，仅保留专题、本期教程并按此排序，第二集按钮移除。已上线 `rfd524881c628735c`，生成幂等与Python/JS语法通过，候选及公网Chrome155五宽度的精确按钮顺序/数量、键盘切换、标题/外链、默认本期教程、重复选择和无JS检查通过；两段视频在电脑及Android UA/触摸模拟共4组起播、进度及视频解码通过。两文件88902压缩字节，182资源复用，184项服务器摘要与变化资源/根首页HTTPS一致，配置/目录/反馈PID保持，scratch已清。文档检查2356文件、448来源、170任务零错误，历史快照断链单列。实体设备、其他浏览器与完整时长未验。

### 2026-10-19 · 官网声道小实验改用演示视频

- 按井井指定，用《春江花月夜》视频替换第3张小实验卡片的三段元音试听，标题改为声道动起来，移除不再对应的160Hz/三构形/JD2/时长文案。复用与桌面原文件同SHA的1280×720、2.36秒H.264/AAC视频及封面，保留原字节和旧WAV。
- 原生内联播放器提供播放、暂停和进度控制，默认不预载、不自动播放；视频与其他试听音频共用互斥播放，保留按钮状态、后台暂停及原版本切换暂停。涉及首页生成源、官网HTML/CSS/JS、视频来源、验证入口、计划及状态/台账/验收。
- 独立Windows Chrome155本地、冻结候选及公网均通过四宽度、视频/封面HTTP SHA、三按钮移除、键盘播放暂停、跳转、结束、实际音视频解码、双向互斥与无JS。已发布 `r192fbd47a2437145`，三主文件改变、三视频资源新增，178资源原字节复用，184项服务器及变化资源/根首页HTTPS核对通过，配置/目录/反馈PID保持，回退及scratch清理回执齐全。其他线上内容和更新小记位置保持，未推送或重建EXE；实体设备/其他浏览器未验，详见[官网验收](docs/testing/website-redesign.md#声道演示视频替换元音试听2026-10-19)。

### 2026-10-19 · 官网数字与趋势合一卡片

- 按井井确认的排版将四项最新数字并入四色趋势卡片，移除重复总量栏和常驻粗滑杆，淡化背景与网格，统一起止日期；下载总数下直接显示 Windows/macOS 次数。
- 同日按井井截图将曲线纵向铺到大数字的高度，取消独立底部短图区域；文字保持前景可读，历史读数放在下方，选时区域和圆形端点随实际尺寸调整，原数值/时间轴和阶梯路径保持。已发布 `rec93207b10b2abed`，候选四专项及公网七宽度/数字无遮挡/鼠标/触摸模拟/键盘/时间轴通过，181项服务器及HTTPS核对通过，178资源保持，三文件112903压缩字节；配置/目录/反馈PID保持，scratch已清。
- 底部状态/按钮移除已随 `r29eed14bdf8c6e67` 同步官网，删除生成源HTML、样式与事件，既有卡片/历史交互检查同步更新并通过候选及公网复验。三文件112737压缩字节、178原字节资源保持，181项服务器/HTTPS核对通过；配置/目录/反馈PID保持，scratch已清，文档/差异与生成幂等检查通过。
- 悬停、点按曲线或聚焦后用方向键浏览真实记录，四图同步选时，按井井最后截图移除底部查看状态和回到最新整行，End/Escape操作保持。最新总量与历史读数分开显示，保留阶梯曲线、缺失留空、长历史降采样、刷新保留/跟随和错误恢复。
- 涉及 `scripts/build_website_expansion.py`、`temporary-site/index.html/site.css/site.js`、`temporary-site/README.md`、`scripts/verify_website.cjs`、实施计划及官网验收/状态/台账。独立 Windows Chrome155 的七宽度、鼠标/触摸模拟/键盘、双平台/旧格式、空态/刷新/失败和160001条历史专项通过，已目视真实统计的桌面与手机尺寸截图；生成幂等、基础GL音频锁、JS/Python语法、差异及文档检查通过，旧历史快照断链单列。
- 井井追加更新授权后，已原子发布 `r9a001debb7201074`。仅首页/CSS/JS三文件112651压缩字节改变，178项原字节资源复用，其他线上内容及本地未发布修改保持。候选四专项及公网卡片七宽度/时间轴检查通过，181项服务器大小/SHA、变化资源和根首页HTTPS一致，配置/目录/反馈PID与统计数据保持，回退保留，自有scratch已清。未推送Git或重建EXE，实体设备与其他浏览器未验，详见[官网验收](docs/testing/website-redesign.md#数字与趋势合一卡片2026-10-19)。

### 2026-10-19 · 官网接入教程01至05

- 将井井提供的录音、唇形提取、参数估计、参数显示、EGG 信号分析五段 B 站教程接入对应按钮，沿用按需加载、单播放器切换、全屏与匹配外链，补齐无 JavaScript 时的直达链接。介绍和语谱图转音频分集保持，未提供视频的12个模块继续禁用。
- 涉及 `scripts/build_website_expansion.py`、`scripts/verify_website.cjs`、`temporary-site/index.html/site.js/README.md` 及当前状态、台账和官网验收。部署以活动公网页面冻结，只修改教程区和视频映射，本地尚未发布的更新小记视频不随本次上线。
- 生成幂等、Python/JS语法与定向差异检查通过。候选及公网独立Chrome155五宽度验证按钮/BVID/标题/外链、键盘、单播放器/重复选择、全屏/分集与七条无JS链接；实际HTTPS/CSP的电脑及Android UA/触摸模拟共14组加载、readyState4与播放推进通过，页面错误/失败请求为空。已原子发布 `rdbdad5513312c950`，仅首页/JS两文件87658压缩传输字节，179资源原字节复用，181项服务器大小/SHA和两变化资源/根首页HTTPS字节一致。配置/论文目录/反馈PID保持，测试scratch均已清。文档全检2354文件/448来源/170任务零错误，既有历史快照链接单列；实体设备/其他浏览器及完整时长未验，详见[官网验收](docs/testing/website-redesign.md#教程01至05接入2026-10-19)。

### 2026-10-19 · 更新小记加入生理参数合成演示视频

- 在官网 v3.0.4 更新小记的生理参数合成说明末尾加入井井提供的《春江花月夜》短视频，保留原 H.264/AAC 字节并提取封面。原生播放控件支持内联和全屏，默认不预载、不自动播放，切换版本暂停。发行正文和版本快照保持。
- 涉及 `scripts/build_website_expansion.py`、`temporary-site/index.html/site.css/site.js`、`temporary-site/assets/videos/`、`deployment/temporary-site/publish.py` 与 `scripts/verify_website.cjs`。发布清单支持 MP4 与 poster 资源前缀，定向验证覆盖视频位置、来源摘要、四宽度和播放行为。
- FFprobe、原视频/副本 SHA、生成幂等、发布包清单及前缀检查通过。独立 Chrome155 实际音视频播放、进度跳转、结束、版本切换暂停、四宽度和无 JS 通过，页面错误/失败请求为空；自有 scratch 已清，文档检查零错误及 Python/JS 语法、差异检查通过。本轮仅本地修改，公网未部署，其他浏览器/实体设备未验。

### 2026-10-19 · 新版打包后残留整理

- 2026-10-19在3.0.4成功打包后复查，删除12处已核实残留、33494文件、8736983519逻辑字节。包括5份旧打包输入、5份已完成任务的前端构建副本、1份隔离验收浏览器配置，以及冻结版目录选择测试意外生成的专属缓存。当前用户portable-cache配置不存在，测试缓存仅含带归属标记的运行文件、启动回执和锁，归属记录、时间、启动回执、无联接及无活动进程引用均核对通过，删除前保留两份缓存元数据。
- 12处目标删除后均不存在；9267份当前成品/构建输入/日志/清单/截图SHA保持，当前3.0.4三件套大小和SHA与最终公开验收身份一致。两个清理时段的可用空间增量合计C盘1827663872字节（1.70 GiB）、D盘4895186944字节（4.56 GiB）；逻辑长度与实测增量分开，硬链接和后台写入会影响差值。环境、模型、研究数据、正式说明书素材、最新构建缓存和源码工作台资源保留。
- 更新清理验收、当前目录盘点、WORKSPACE-MAINTENANCE台账与本机维护入口；固定绝对路径/归属、Git边界、完整SHA、联接与活动进程核对后用PowerShell LiteralPath执行。服务器只读复查未发现新的大型非缓存传输残留，环境/模型/研究数据、服务及回退未改动。文档检查2338文件/447来源/168任务零错误，历史快照失效链接单列，定向diff检查通过，未重跑产品科学/GUI/设备或跨平台验收，未构建、发布、push。

### 2026-10-18 · 官网手机端教程播放

- 修复 B 站官方外链播放器在手机上跳转后被官网 CSP 屏蔽的问题。部署脚本保留已有策略并追加官方手机播放器的具体路径，新增Android UA/触摸模拟及电脑 UA 的播放器专项验证。
- 涉及 `deployment/temporary-site/publish.py`、`scripts/verify_website.cjs`、官网验收、当前状态和任务台账。四种策略边界/幂等、Python/JS语法、候选与公网Chrome155两段教程的加载/实际播放/切换通过。已按本轮授权仅更新服务器CSP，Nginx检查及reload通过，182项活动资源/首页/论文目录摘要及反馈PID保持；两域名HTTPS回读、文档检查及定向diff通过，浏览器scratch已清。实体手机、Safari及完整时长播放未验，未重打EXE或推送Git。

### 2026-10-18 · 浏览器研究文件本机保存

- 浏览器导入材料、本机计算结果、任务历史、标注与录音恢复记录改为按账号/项目保存本机，默认临时分组在服务器工作区换号后继续可用。TextGrid使用既有客户端解析，ZIP在本机打包，服务器计算仅按需上传引用输入，输出首次读取后缓存本机，设置继续随账号保存。更新导入/管理/容量/关闭说明，保留原算法及服务器资源策略。
- 涉及local-assets/local-asset-transport、research/独立模块端口、BrowserJobs/录音、ResearchUpload/ProjectStorage/ServerPage/WebCapacityStatus/AppShell及定向测试；架构、ADR索引/决策、验收/状态/台账。35项定向、类型/契约/UI数据/构建、两轮控制构建各50块与各自现网一致、候选及公网Chrome155完整本机/刷新/跨模块/设置/默认分组重登/服务器回退通过。两种实际科学执行输入/ROI/频率严格相同，谱差按原数值契约核验；最终完整前端509/511，另两项同期M10来源归属与喉部撤销/重做失败未扩改，架构另有18项同期声道资源差异，最终文档全检另报2处同期M10待建报告链接。
- 已授权原子上线browser-local-files-eeb12cc6e9344f61acf6de32fb360ef7，17文件821705传输字节，17资源HTTPS及1624前端/2008发布、765运行库完整摘要通过。后端/科学准入/官网/配置/论文目录、API进程及服务保持，无重启；回退保留。首轮发布常驻进程预检分类错误在切换前拒绝，修正后通过，遗留本次上传包已校验并清理。QA工作区退出及账号停用，scratch清理另记录；实体iPad/Safari、其他浏览器配额/长期保留及最终EXE未验。见[验收](docs/testing/web-local-files.md)。

- 收尾补齐旧服务器项目身份的浏览器任务历史接续：只接受当前账号和当前项目，写入稳定本机分组，较新状态优先，缺失项目和其他身份拒绝。35项定向、候选/公网13项流程通过。最终补丁browser-local-files-35b14cf229d24569880ae6b780be4164上线，14文件759257传输字节、1637前端/2021发布与14项HTTPS、765运行库及原服务保持，无重启，两轮回退保留。两轮22559份可重建scratch已清，12个专属QA身份停用，精确增量、必要证据和线上回退保留。

### 2026-10-18 · 网页登录说明精简为两段定稿

- 按井井给定原文将登录/注册共用左侧说明改为两段，移除旧费用承担、模块举例与桌面版推荐段，保留原字体和布局。仅修改frontend/src/account/ServerPage.vue及既有状态/台账/验收。
- typecheck和隔离build通过，Chrome155源码/最小候选/公网登录注册浅深色五宽度各14组逐字/字体/布局/OFL/零写请求通过，最终截图已查看。按明确授权原子上线account-copy-ac65ae4c742144a48a29cd8cdeb9d4c7，仅14文件728445压缩字节，14资源公网SHA、1608前端/1992发布清单及765运行库、后端/科学回执/首页/配置/PID保持，无重启。候选沿活动图绑定源码编译说明，其他代码仅生成scope ID/资源引用变化，全部旧资产保留。首轮公网旧注册关闭前提失败已修正为真实选项前后一致/零写请求，未改开关；文档零错误/定向diff通过，scratch已清，其他浏览器/实体手机及EXE未验。

### 2026-10-18 · 官网五路试听、青木初始化与语谱图浮窗

- 按最新要求保留前三路，新增预测参数/0.99动量/青木初始化的第四路，第五路读取第四路同PCM接80带NAFNet与BigVGAN。六例新增12段和30张实际输出语谱图，原73段及模型保持。五按钮去掉下方小字，悬停/聚焦显示同例五图并强调对应图；说明默认展开、重点加粗/荧光标记。
- 修改五路生成/锁定、基础保护/构建分派、页面生成器、官网CSS/JS与发布资产收集、定向验证、官网规则/README及既有计划/验收/状态/台账。GPU RTX5090生成、旧音频摘要、科学完整性/漂移拒绝、生成幂等/JS语法通过；首次路径选错的检查点在生成前被摘要门禁拒绝，随后使用冻结a60a3587副本。Windows Chrome155源码/冻结/公网30段HTTP SHA与完整播放、30按钮五图/对应高亮、无小字/默认展开、八档导航/五宽度/键盘/互斥/无JS通过。rbca3d6f3f94fcbd3已原子上线，180资源完整摘要、两下载HEAD及配置/目录/反馈PID/统计timer保持；各浏览器与183文件冻结scratch已清。文档检查仍报同期来源计数447/446不一致，未改该登记；其他浏览器/实体设备及EXE未验。

### 2026-10-18 · 官网统一时间轴与首页标题排版

- 四张图始终按真实时间戳共用均匀线性时间轴，首次记录前留白、不补零，日期/滑轨/绘图区对齐。仅全部记录中单序列超过2048点时按256个等时长桶保留首尾/峰谷及真实缺口，其他时段完整绘制，原始记录查询保持；大序列最大值逐项归约，大计数纵轴采用万/亿缩写。
- 首页标题约放大6%，四个入口及黄条下移，矮屏控制间距；网页版6px循环和3px悬停上浮、离屏暂停及减少动画有效。修改site.js/site.css、首页生成器/产物和verify_website.cjs；新增preview_website_titles.py及本地概念稿。井井选定质朴童趣手写稿I，原PNG字节不变，语音学下方加入贯穿三字、起伏且粗细变化的黄色手绘波浪线。新增build_website_title.py、原图/配方和来源摘要，接入原资产生成器，更新字体素材核查；下方按钮保持。3.0.3安装版版本/497102829字节/完整SHA与包报告一致。
- 独立Chrome155七宽度首页/真实统计/下载浮窗、轴与空值/刷新/键盘、四宽度动效及三宽度像素/手写图验证通过。160001条不等间隔数据全历史绘510点，24小时/7天/30天完整绘240/1680/7200点，峰值/缺口/原始查询保持。生成器幂等、音频基线与JS语法通过；最新文档全检2268文件/447来源/159任务零错误，历史快照断链单列，未修改其他任务的登记。实体设备和其他浏览器未验。
- 获井井明确上线授权后，统计/动效发布r5aaf8028a426a3a7，仅3文件/106339传输字节，134资产复用，服务器137文件SHA和3变化文件/根首页HTTPS完整字节一致。标题最终发布rc57cf2fda18a63c6，只替换hero-lettering.svg及首页资源前缀，178资产原字节复用，完整180文件服务器SHA/变化文件与根首页HTTPS通过。候选及公网各七宽度核对原PNG身份、整行波浪线、无溢出与四按钮几何/样式一致。当前线上其他正文、CSS/JS、试听及统计原字节保留，Nginx配置/论文目录/反馈PID保持；自有候选/浏览器scratch清理回执deleted，回退与证据保留，未推送或重打EXE。

### 2026-10-18 · 浏览器声道能力与驱动气压曲线

- 按新授权接入已编译VTL Wasm，开放持续发声、桌面12秒关键帧与65默认截面；新增与F0不同颜色的驱动气压曲线，0–1600 Pa沿用原声源范围。用户已批准含气压曲线或自定义声源微扰写6版，旧1–5版继续可读。新增独立jitter/shimmer强度与可保存种子，保留模型默认，微扰在声源内部执行。参考Pink Trombone架构，采用PCM优先队列、较短本地音频提前量、声源独立更新、纯截面本地查看与相同姿态几何复用，停止短操作保留已初始化引擎。涉及共用轨迹/文档/状态机/存储、可复现源补丁与构建、Worker/端口、M10界面及定向验证和来源登记。
- 已部署public-c5-browser-vocal-recovery，1979发布文件/765运行库/九类科学准入及HTTPS权限检查通过。真实服务器Chrome持续发声与20次源参数修改零欠载，账号保存修复422，双曲线/6版/同种子/129及257截面/12秒播放和完整MP4导出通过；取消0.6ms后编辑恢复。运行包不可用时保留自定义微扰并明确恢复旧声源，实际服务器0.5秒回退通过。47项Python、14项前端和类型/契约/UI来源/JS语法/架构通过，另31项资源/深中文路径/控制检查含重叠项；几何复用前后科学数据及PCM一致，固定12秒参照14.9→11.1秒，实际HTTPS浏览器准备12秒为14.4秒。冻结1289文件与线上对应字节一致。6个临时账号停用，本机4388文件/1405407384逻辑字节scratch与过时构建已清，保留冻结资源/源码/参照/报告/回退。实体iPad/Safari、弱设备、长期占用及最终EXE未验，详见[本轮验收](docs/testing/web-vocal-browser-controls.md)。

### 2026-10-18 · iPad 设置、音标输入与声道缩放

- 修复生理参数合成打开后遮住设置及其他标签。手机/平板点击音标只插入文本并保留选区，直接点击文本框才唤起键盘，电脑连续键入保持。
- 头部支持双指缩放模型，其他区域允许缩放网页，保留单指调音与取消释放。涉及VocalTractPage、IpaPlusPage/SymbolButton、desktop-viewport、scene/model-pinch/v3样式及三项手势测试，更新资源登记、模块README、验收、状态和台账。
- 58项定向、类型/契约/UI数据/架构和隔离构建通过；候选Chrome/WebKit四组设置、输入历史/焦点及浅深检查通过。真实Chrome服务器两组候选/上线后模型缩放、焦点与页面切换通过，18资产原子发布r5、1929/762/九类准入及服务检查通过，旧运行时/官网/注册保持；实体iPad键盘和原生网页缩放未验。9个QA账号停用，服务器两传输别名及本机333份编译scratch清理并留回执。未构建EXE或发布GitHub，原WASM编译交付保持。

### 2026-10-18 · 生理参数合成 WebAssembly 浏览器计算

- VTL 2.4 API 与现有 m10/r18 几何补丁已编译为浏览器 Wasm，在独立Worker/Pyodide复用原Engine/Runtime、声源/轨迹/监测/文档和浏览器音频端口。新增build_m10_wasm.py、browser_vocal.py、browser-vocal.ts、vocal.worker.ts及来源/运行锁；平台只在初次本地装载失败时回退服务器。取消立即销毁Worker并恢复已确认编辑，增量快照和播放代次避免大构形库重复搬运与旧音频竞态。原生库/科研公式/正式speaker不改，原服务器MP4转码保持。
- 最终独立Chrome155的18组功能和真实原生对照通过，包含编辑/三声源/关键帧/F0/JSON/播放/监测/刷新/主题/MP4/取消恢复；科学计算无服务器请求。373862个几何/时间轴数值最大差1.13e-12；传递函数显示0.001dB微差已获井井明确接受，严格原始差异仍记录。正式10%随机抖动保持，零抖动诊断PCM16差0LSB，未宣称正式浊声PCM逐样本相同。资源缺失的实际服务器回退/24000采样播放、24项Python与9项前端定向、类型/契约/UI数据/构建、文档2260文件/446来源/157任务与架构检查通过，历史快照断链单列。
- 本机Core Ultra9 275HX/Chrome155冷启动5.67秒，0.5秒发声235–260ms（原生228–302ms）、5秒动作5.97秒，取消0.5ms，计算Worker线性内存约275MiB，所测主线程定时器最大间隔22.8ms。同步维护实施计划、ADR、架构、模块README、验收报告、project-status与WEB-M10-WASM台账。各验证scratch已回收，按归属/路径/联接/进程核对清理本任务过时前端和已消费对照输入1270文件/481815647逻辑字节，最终候选、原生oracle组件、构建输入及证据保留。未部署/推送/重打EXE，其他浏览器、实体移动设备、长期占用及公网冷启动待独立验证。

### 2026-10-17 · GitHub 源码同步与首页更新

- 按明确文件清单审阅当前 v3 源码、契约、资源、测试、部署模板和可公开文档，已同步至 `origin/main`，源码提交 `ebf22c65`。环境、安装包、数据库、原始研究材料、模型权重与1059项受限说明书素材不进入清单，保留本机原件；新增字体核对实际SHA及完整OFL，官网图标核对生成来源与SHA。
- README同步3.0.3版本、Windows下载文件名与发行链接，增加官网macOS Apple Silicon r6测试版、macOS14+要求及首次安装入口，补充离线参数预测、动量GL和网页版私测/源码资源说明。保留20张Windows界面配图、模块介绍与开发入口，同步两份GitHub验收记录、当前状态和对应台账。公开Mac发布文档移除内部文案范围讨论，原文片段留在忽略的本机证据，原测试结果保持；清理发行验收文档末尾空行。
- Windows现有环境下479项前端及215项Python定向检查通过，18项条件测试跳过；EGG四项首轮因m14缺少Matplotlib失败，改用项目规定m03科学环境全部通过，原失败日志保留。类型、契约、UI数据、构建、文档与架构检查通过，构建保留既有大chunk提示。独立Chrome本地1200/390宽度、21图解码、60个本地引用、18模块及导航/无溢出通过；官网实际版本元数据与Mac下载HEAD核对通过。483项远端Git对象及README实际API字节一致，实际GitHub1200/390宽度21图/四导航/锚点与无溢出通过。原始第三方许可行尾空格保留，其余暂存diff检查通过；旧检查脚本固定图片尺寸的夹具已按当前PNG头部及Git身份修正，初次失败保留。完整科研/Qt/设备/跨平台及最终成品未在本轮重验。

### 2026-10-17 · 大文件复查并清理冗余副本

- 本次按大目录/大文件盘点删除本机62项目标、31268文件、12914521444逻辑字节，可用空间实测增加12980211712字节（12.09 GiB）。包括7轮旧打包的14份前端输入、3份3.0.1旧独立前端、4份旧网页构建、20份旧官网构建、3个已消费传输包，以及6组已停止反馈测试的EXE/临时数据共18项；其日志、所有权记录、截图与清单保留。3110份最新成品/包装输入/保留证据SHA不变。服务器删除4个3.0.1过时安装包备份，共1987172000字节，可用空间增加1987186688字节（1.85 GiB）；保留29份当前Windows/macOS下载、频道、私测运行时元数据与最近3.0.3回退包，SHA保持。服务状态及PID保持，首页/网页版200、未登录401、内部运维404通过。
- 环境、模型、研究数据和正式素材未清理。当前包/构建输入、MFA与神经组件及其来源包、WASM/Praat工具链、当前/上一份回退、科研环境和混合用途验收目录保留。20份官网本地预览首页按既有publish.py的发布URL映射后，大小及完整SHA与历史发布清单匹配，其余资源直接逐文件核对，没有改写源首页。失败的审计脚本写入命令在执行删除前纠正，删除按最终固定清单执行；文件/联接/进程边界检查未放宽。
- 更新CHANGELOG.md、docs/testing/test-temporaries-cleanup.md、project-status.md、task-ledger.json及本机维护入口。最终全工程盘点约50.08 GB逻辑长度，零读取错误，剩余容量另按DriveInfo/statvfs实读；完整审计/删除/保护回执统一为output/maintenance/large-audit-*。不改变v2、源码业务、环境、模型、研究数据、配置/凭据或数据库，不重启服务、构建/发布或push。文件/服务/HTTP核验通过，文档检查2244文件/446来源/153任务零错误，历史快照断链单列，定向diff检查通过；科研/GUI/设备/长期验收未重跑。

### 2026-10-17 · 网页声道重复发声与手机平板桌面布局

- 生理参数合成右侧卡片背景、边框/圆角及留白与其他模块一致。修复浏览器音频新一段等待resume时仍携带旧完成状态及姿态修改早于服务器确认的竞态，缓冲阶段明确显示正在准备声音。模型、PCM、编码与正式科研路径保持。
- 手机/平板的服务器研究工作台默认至少1440像素桌面画布，支持双指缩放，退出恢复登录页的设备宽度。结合UA和触摸/指针识别iPad桌面UA，电脑及账号设置保持。新增desktop-viewport.ts和四项设备判断测试，修改AppShell、vocal.ts、vocal-web.test.ts、M10 app.js/v3.css，维护显示方案、模块README、验收、当前状态和台账。
- 39项定向、类型/隔离构建通过；真实服务器账号/PG声道连续五次各0.5秒完整WebAudio排播，无冲突提示，人工听感待用户设备复测。线上Chrome/WebKit手机/平板四组通过七模块入口、六种网格无重叠与退出viewport恢复；模拟不代替实体设备。17项前端资产原子发布，1914文件/762运行库/九类准入/HTTPS/服务/权限/CSP通过，回退及旧哈希资产保留，无服务重启/迁移/EXE重建或GitHub发布。文档2249文件/446来源/155任务零错误；5个自有QA账号均停用，服务器两份传输别名按路径/SHA清理，当前部署与回退保留。本机268份编译中间文件按路径/联接/引用核对清理，证据和当前补丁包保留；线上样式浅深及背景开关四组通过。QA错误与未验边界见验收。

### 2026-10-17 · 修复iPad唇形实时预览只显示首帧

- capture.ts与新增live-frame-clock.ts改按实际新帧计数识别帧，直播PTS恒零/停滞时为实时候选推理和防抖使用明确标记的观察时间估计，正常PTS不改，原始时间记录保留。新增m05-live-clock.test.ts，维护模块README、web-private-repair、project-status及WEB-M05-LIVE-CLOCK台账。模型、离线科学路径和编码保持。
- 23项唇形前端定向、类型及隔离构建通过。真实服务器原模型零PTS复现从1帧恢复为5秒147次推理；正常PTS亦通过，线上页面合成流及账号夹具的触摸视窗、浅深网格更新/停止释放通过，未称实体iPad已验。原子更新13项前端资产，1900项清单及13项实际HTTPS字节通过，运行时/公开入口保持，无服务重启，旧资源及回退保留。文档2246文件/446来源/154任务零错误，1900项发布/762运行库和九类科学准入复核通过。自有两编译中间目录1386文件已按路径/联接/引用检查清理，脚本、结果与回退保留。实体iPad等待井井刷新确认。QA输入路径、CSP内数据URL、正弦首尾断言的失败保留并按真实条件修正。

### 2026-10-17 · 网页版补验与恢复小规模公测

- 真实服务器HTTPS及nephelium实际PG/存储下，上传、浏览器/后台LPC、下载SHA、刷新、多标签、Range、退出重登及设置保留通过。实体Mac Safari通过ToDesk完成音系归纳/三份文档下载、LPC原生回退/JSON下载及刷新恢复。合成输入与账号密码由用户自行处理，未读取其他工作区研究文件。Windows Edge/WebKit科学流程可用，但严格警告检查未全通过；单核冷启动及10/25/50/100同会话轮询的失败边界如实记录。
- 井井接受25轮询客户端开始繁忙并明确要求上线后，官网恢复公开测试入口，注册与找回开放。维护scripts/build_website_expansion.py、scripts/verify_website.cjs并重新生成temporary-site/index.html。线上仅换首页入口、136项资产字节保持，私有配置只切换enable_registration，备份后仅重启API；应用c3-r2、科研算法、凭据和库schema保持，未重新启用停用QA账号。回退材料保留。
- 实际公开1440/390宽度、无JS、登录/注册/找回表单通过；1888项发布/762项运行库、九类科学准入/HTTPS字节、服务、401/404与CSP检查通过。既有WEBSITE_PLATFORM_ONLY官网专项通过；误用不存在环境变量触发的全套检查在旧.github-button选择器超时，保留失败，不计全套通过。候选入口两次空白超时随后未复现；注册密码标签选择器按真实DOM修正，未放宽产品断言或科研容差。
- 文档检查2244文件/446来源/153任务零错误，历史快照断链单列；生成器幂等、六组官网音频锁定和脚本语法通过，公开Windows两类下载及Mac包HEAD均200且大小保持。维护web-private-repair.md、project-status.md、部署手册、浏览器计算计划及WEB-LIVE-ACCEPTANCE台账。高负载一次503、API延迟目标、空视野警告、偶发入口超时、实体弱设备/Safari浏览器冷启动及长期独立多账号仍待继续，不将小规模公测描述为全部验收通过。Mac自有CSV/WAV合成输入按SHA核对后已清理，下载结果与验收回执保留。未重打EXE或发布GitHub Release。

### 2026-10-17 · 清理停用内测版本、临时上传包和测试浏览器配置

- 本次明确授权后，删除本地49项目标、25557文件、9152329417逻辑字节，含截图所指9份浏览器配置、此前另7份已结束浏览器配置、5份已拦截测试副本、重复前端构建和已完成传输包。所有目标不存在，D盘可用空间实测增加9212768256字节（8.58 GiB），1778份保留报告/截图/脚本/当前对照前端SHA不变。服务器删除13份失去引用的内测发布树和26个临时上传包，共39项、26985文件、9035673938逻辑字节，可用空间增加8632639488字节（8.04 GiB）；全部目标不存在。
- 保留当前web-private-20261017-c3、直接回退c2、web-integration-20261016共享Python/科学环境和vocal-candidate-20261016-f251d214f69a原生组件。保护依据为活动发布记录、当前/回退runtime与科学回执、当前systemd/代理配置及所有进程cmdline/cwd/exe/maps/open-fd引用；4167份当前/回退发布文件、科学环境/模型及配置SHA通过。3个证据传输包先保存内容，连同退役树manifest共32份证据写入私有reports并校验，之后才删外层归档。Nginx、反馈、API及PG状态/MainPID保持，首页/网页版200、未登录401及内部运维404符合预期。没有结束用户进程、重启服务、改配置/凭据/数据库、改科研算法或删除研究库/资产。
- 更新CHANGELOG.md、docs/testing/test-temporaries-cleanup.md、web-private-repair.md、project-status.md和task-ledger.json，关闭4份历史拒删回执并保留原记录。一次性审计/清理脚本和完整计划/回执统一为本机忽略的output/maintenance/private-cleanup-*。本机PowerShell按固定清单Remove-Item -LiteralPath执行，远端仅清精确旧发布根与普通传输文件，不跟随联接；9个截图配置全部不存在。manifest大小字段适配预检失败在删除前修复并保留诊断；文件/服务/HTTP通过，文档检查2244文件/446来源/152任务零错误，历史快照断链单列；定向diff检查通过。产品科学/GUI/设备/长期验收未重跑。

### 2026-10-17 · 官网 macOS 下载统计

- 接入 Mac ZIP 匿名计数，下载总数包含 Windows 与 macOS，下载历史增加独立 Mac 曲线和滑条读数。旧 Windows 记录保持原值，Mac 未记录区间留空；旧普通日志只回填可确认的 GET 200，排除测试和爬虫，缺少 Range 头的 206 不补计，回填防重复。
- 涉及 `deployment/temporary-site/collect_stats.py`、统计 Nginx map、定向测试与升级脚本，官网生成器、site.js/site.css/index.html、浏览器验收、官网说明、台账与当前状态。7项采集回归、JS语法、生成幂等、源码及冻结独立Chrome155七宽度通过；实际Linux Nginx隔离验证及日志预演通过。已发布r969968f235407e69，Windows274/Mac2/合计276，源码/冻结/公网Chrome155七宽度统计及原下载/安装浮窗/无JS通过，137资产服务器完整SHA与3变化文件/首页HTTPS一致，定时刷新确认，论文目录/反馈PID及其他Nginx配置保持。旧下载验收总数公式未同步导致首次失败，保留原记录，修正为Windows+Mac后通过。7份自有scratch均清，报告/截图与私有回退保留。
- 不改变应用安装包；其他浏览器、实体手机和Mac/Safari未验。


### 2026-10-17 · 清理退役构建、过时安装包和官网旧版本

- 2026-10-17按本次明确授权继续清理冗余版本：本机5处退役构建的17个数据子目录、失败stage的egg/m05及2个明确被替代的MFA旧ZIP，共21项/22313文件/7064231636逻辑字节，D盘可用空间增加7102394368字节（6.61 GiB）。23份构建日志/生命周期/根诊断保留，8588个当前包、成功v2运行时、正式MFA组件和诊断文件SHA保持。服务器删除3.0.2旧EXE/安装器/更新ZIP及47份过时官网快照，共50项/4010文件/2527675318逻辑字节，可用空间增加2423615488字节（2.26 GiB）。官网保留当前r4840ddd775cdf7c2与上一份r208f040f9772b085，按当前入口/代理配置及保留快照的引用闭包保护。289个当前Windows/macOS下载、频道、官网/代理与回退文件SHA保持；Nginx/反馈/API/PG的状态和PID保持，首页/网页版/3.0.3三下载HEAD均200，鉴权401和内部管理404符合预期。
- 修改CHANGELOG.md、docs/testing/test-temporaries-cleanup.md、package-trimming.md、project-status.md及task-ledger.json，本机output/maintenance的计划/清理脚本/逐项回执和最新构建cleanup-report.json。标准清理预览的未完成项先核日志及进程，再精确清理可再生子目录，诊断原位保留。所有71项目标删除后不存在；未动当前成品、共享环境/模型、研究数据、v2或GitHub历史Release，未重启服务、改代理/凭据/数据库或重新发布应用。文件与HTTP核验通过，文档检查2244文件/446来源/152任务零错误，历史快照失效链接单列，定向diff检查通过。产品GUI/设备与跨平台未重验。

### 2026-10-17 · Mac 本机开发材料整理

- 按井井要求清理本机 Mac 交付目录内已被替代的应用包、下载片段、差分重建缓存、旧检查点与重复源码/验收副本。最新 r6、r5 回退包、8 份开发恢复归档、头像偏好和必要记录列为保护对象；独有旧脚本与诊断先按 SHA 去重归档，原始用户图片及 Windows/Web 环境不动。
- 涉及外置交付目录 maintenance 清单/归档/回执，以及本条、项目状态、MACOS-LOCAL-CLEANUP 台账和验收说明。实际删除176个目标/5562份文件、3,193,506,352逻辑字节，D盘可用空间实测增加3,204,882,432字节；37项保护摘要保持，8份恢复归档重建3462份源码及502份当前变更视图核对通过。292份独有材料合并为38.31MB归档并回读通过，无占用或遗留删除项。文档2244文件/446来源/152任务零错误、定向差异检查通过，未变历史快照断链单列。本轮只做文件/恢复来源验证，不重跑产品科研或设备验收。

### 2026-10-17 · macOS r6 服务器下载

- 修复安装浮窗被黄色功能带/页头覆盖及825px窄窗口向左越界，只在说明打开时提升外层层级并按视口夹紧水平位置。site.css/site.js与verify_website.cjs新增整张卡片命中、三组真实交叠检查；本地与实际公网Chrome155七宽度、三组向下真实交叠的整张卡片命中及原下载/交互/无JS检查通过；r4840ddd775cdf7c2仅3文件105101B、134资产复用，服务器137 SHA与3项HTTPS及首页一致。生成幂等、语法/文档/diff通过，自有scratch已清，未重做Mac/Safari。公网30秒资源加载超时另记录，按实际字体32.65秒传输将本轮导航等待设120秒后重验，断言保持。

- 按井井追加要求将安装说明改为Mac按钮悬停浮窗，去除独立安装链接；同一内容兼容焦点/Escape、触摸及无JS，补视口定位与跨间隙缓冲。涉及生成器、site.css/site.js、downloads元数据及网站验证；已随r208f040f9772b085公开，4文件/105382B变化、133资产复用；服务器137文件SHA及公网4变化文件/首页回读一致。Chrome155七宽度边界、鼠标移入链接/焦点/Escape/触摸/无JS及下载统计通过，截图已查看。旧安装URL即时转到官网同一浮窗，三份说明/校验元数据CAS更新及HTTPS通过，原件回退保留，ZIP身份不变。首个Escape候选失败未发布，修正后完整重验；JS仅插入标记区块，既有处理器无重复。
- 按井井要求发布已有r6测试包，未重建Mac或改动Windows成品/GitHub。476461931字节/完整SHA与同字节Mac回执一致，6771项ZIP CRC/应用版本/单app根/无个人偏好通过。
- 井井已确认安装说明拟稿，仅写适用机型、三步安装、公证与首次打开方式、文件大小及SHA，原Mac开发记录和测试保持。首次上传按文案审阅要求停止并保留片段，现已续传。
- 官网生成器、verify_website.cjs、downloads元数据、CSS和生成首页接入Apple芯片/macOS14+测试版与安装说明，Windows大小/SHA同步已发布新成品。候选只改线上下载组、统计图图例及对应CSS/元数据3文件，复用134资产，不改Nginx/服务或无关线上内容。
- 本地Chrome155七宽度下载/统计/无JS与安装页四宽度/批准正文/链接/无JS通过，截图已查看。现已上传开放下载，服务器4文件完整SHA/ZIP HEAD/Range及小文件HTTPS通过。官网r9e0237ca1f770ed6仅3文件/92922B增量、134资产复用，137服务器文件SHA/3项公网变化文件及首页回读一致；实际公网Chrome155七宽度下载/统计/无JS和安装页四宽度/批准正文/链接/无JS通过，截图已查看。4个上传片段及自有scratch已清，正式成品/回退保留，Nginx/论文目录/反馈PID保持；本轮不扩大既有Mac运行或设备验收。两个网页已提交侧栏并附公网截图。验收docs/testing/macos-public-download.md，状态与MACOS-SERVER-DOWNLOAD台账同步。

### 2026-10-17 · 同值浏览器计算迁移

- 追加轮深浅主题的实际HTTPS完整页面流程通过，公共运行资源条件请求304验证缓存复用。清理本地6份/服务器2份合成音频原始响应及重复日志，逻辑文件字节23,819,930/11,990,792，输入摘要/数值结果/脚本/截图保留。9份自有测试浏览器配置目录清理被自动审批以blocked by policy拒绝，命令未执行，保留并记录回执，未重试。
- 追加完成音系归纳全流程、LPC完整分析和元音生成/≤3秒Klatt合成的浏览器优先路径，原读取器/规则/文档渲染/数值/随机种子/PCM转换保持，受管保存、校验、取消和LPC历史恢复接原端口。新读取器去掉不需要的Pandas预加载，修复真实页面单独使用合成时的间接Pandas导入，新增独立首次启动检查；首次音系科学资源实测17,948,991字节，约18 MB，按需使用同版本浏览器缓存。
- c3-r2已私测激活，当前1888项发布文件/762项运行库SHA与九类Linux回退/交互/半秒VTL、HTTPS字节和访问限制通过，仅nephelium有效，c2回退保留。31组实际HTTPS科学对照通过，归纳结果与文档内容/格式一致，PCM精确一致，LPC最大数值差9.31e-12；PNG有小范围栅格差并已查看，不称逐像素一致。完整前端音系导出/合成/LPC恢复及既有EGG/表/录音/GL回归通过，479项前端、204项后端/安全/契约、168项当前核心与音系/LPC基准、类型/数据/构建/架构通过。历史v2合成基准14项失败在修改前导入复现同一结果，旧配置缺少AH曲线等，未改断言或计通过。新增依赖/同SHA字体/许可、平台适配及测试、core延迟导入、构建脚本和架构/计划/验收/状态/台账同步；真实用户项目/物理设备/其他浏览器/长期容量未新增验收。
- 按井井授权将公共/录音语谱图、参数表读取、EGG交互、图片参数预测、录音编辑/增益/降噪/导出及有界Griffin–Lim重建接入浏览器。复用原core/读取器及Parselmouth 0.4.7中的Praat 6.1.38 WASM，用户允许微小浮点差异，旧原生回归不放宽。交互和重建分开串行Worker，取消/超时/退出、资产身份及服务器回退保持；结果和恢复记录走原受管存储。运行资源只用于网页，不增加桌面包体。
- 修复Vue响应式参数跨Worker的DataCloneError，以及登录前等待约21.9 MB图标素材的问题。先显示页面并异步加载当前图标，完整图标仅激活图标设置后加载，桌面启动行为保持。两核私测服务器的科学任务统一限制在CPU 1和合计一核配额，生理合成启动原生线程前同样绑定CPU 1，API提高调度权重并保留调度余量。
- c2已在服务器私测激活。1792项发布文件、762项运行库摘要、九类Linux科学能力/交互/半秒生理合成、实际HTTPS字节及服务/账号复核通过，官网入口/注册/找回关闭，仅nephelium有效。实际HTTPS Worker与Linux基准36组、41组WAV/PNG解码及真实前端配合合成账号/存储夹具的EGG/参数表/录音/预测/重建/刷新恢复通过，未读取用户会话。PNG全相等，PCM最大一个PCM16量化单位。77秒EGG热Worker更新约21–27ms。468项前端、168项后端、类型/契约/UI数据/构建/来源/架构/文档检查通过。
- 压力测试保留失败边界：早期未隔离负载下首次资源下载曾超时；隔离后两并发计算明确同在CPU 1，0.84核样本通过，另两次0.71核未达到QA脚本的0.8核饱和下限，不计满载通过。真实用户项目端到端、弱设备、Safari/Edge/macOS及长期多用户容量未验，未重打EXE。音系归纳的表格解析/归纳/文档生成及其他未迁移操作仍走服务器，不能称全部模块已下放。涉及browser适配/构建、frontend platform与图标/重建页面、vocal_child、部署模板、运行库/来源登记、架构/ADR/计划/验收/状态/台账，详见docs/testing/web-private-repair.md。
- 比较完成后清理本地6份/服务器2份合成音频原始响应与重复传输日志，逻辑文件字节96,166,117/46,377,630，输入摘要/数值结果/脚本/截图保留。5份自有测试浏览器配置目录清理被自动审批以blocked by policy拒绝，命令未执行，保留并记录cleanup-profiles.json，未重试。

### 2026-10-17 · 共用预览缓存、录音更新与任务查询优化

- 共用语谱图、录音预览、参数表及语谱图预测接入同一32 MB/24项/60秒的成功结果缓存。按用户/文件摘要/参数与Linux运行时profile区分，命中仍检查运行库文件身份，HTTP前后检查账号/资产访问；Windows共用路径一并生效。首次/新输入仍走原受限进程，不改科学算法或输出。
- 浏览器录音将慢语谱图移出串行状态请求，只保留一个在途窗口；180ms更新波形/电平，换录音/通道、停止与关闭丢弃旧结果。波形和最近完成谱分别使用真实时间标记，保持采样及选区语义。
- M06/M07/M08/M14任务查询改为排队1200ms、运行500ms、取消中350ms，Abort立即唤醒并请求取消；同一账号/项目的完整jobs与单任务查询最多500ms合并，创建/取消前后失效，退出销毁缓存。声道Runtime缓存未变化的输出监测，前端静音后停止反复拉取并在结束播放时补最后一帧，500ms轻心跳保持。
- 涉及backend API/四类预览/新preview_cache及测试、core vocal_tract/session.py、frontend task-poll及四模块端口/research/录音/声道监测、资源摘要、Linux专项脚本；实施计划、验收、状态及台账同步。155项后端/安全/契约、457项前端及类型/契约/UI数据/构建、架构通过。Linux perf1四组旧完整响应SHA一致，命中约75/77/118/106ms，换owner或声道重算；Windows源码三路径命中约0.05–0.15ms，非最终EXE界面。perf1九类Linux科学/交互/VTL回归、1642项发布与759项运行库及实际HTTPS检查通过，已私测激活且仅nephelium有效。实际服务器前端合成UI中声道监测六组和录音四组通过，慢谱时停止47ms、两条时间轴截图已查看。真实设备/其他浏览器/新一轮满载压力与最终EXE不在本次验收范围，首次新输入加载成本仍在。两份本轮浏览器测试配置目录清理被自动审批以blocked by policy拒绝，保留并记录回执。

### 2026-10-17 · 其他网页版模块性能排查

- 按井井询问只读检查共用语谱图、录音预览、语谱图参数预测、参数表、任务查询及声道监测。实际fixed9服务器相同合成输入重复请求分别约1.79/2.44/2.99/1.21秒；前两项预热后的相同核心响应约8–17毫秒，SHA一致，确认进程启动/库加载/编排开销值得优先优化，未把纯核心时间当成未来网页耗时。
- 确认M06/M07/M08/M14任务等待查询间隔120–150ms、LPC/重建各取完整项目jobs再筛选、声道监测对未变化输出仍重复分析；列出缓存、请求合并、只算最新窗口和按任务状态调整查询的建议。部分入口与EXE共用，本轮没有这些EXE路径或全部18模块的完整性能基准。
- 本次仅新增忽略目录中的合成测量脚本/报告及docs/testing/web-private-repair.md、状态/台账记录，不改算法、代码、现存库、账号或生产服务，活动fixed9前后保持。实际服务器十次入口/核心测量及四组重复结果逐字节一致，追加预热核心三次测量及语谱图完整响应SHA相等；没有磁盘WAV/SQLite夹具需要清理。文档2210文件/445来源/146任务零错误，历史快照断链单列；定向差异检查通过。

### 2026-10-17 · 网页服务器状态按需刷新与 EGG 缩放优化

- 服务器状态弹层打开时每秒刷新任务、CPU与内存，关闭时每秒只取计算/等待数量；在线人数和容量保持30秒。后端合并一秒内的聚合查询，关闭弹层不采样主机负载，前端处理迟到响应、卸载与计时器回收。
- Linux EGG不再每次缩放回传完整音频，自动dB在单次受限请求中完成；同一会话复用有上限的匿名内存源文件和预处理/视图缓存，换声道及科学参数变化仍按原规则失效，关闭/超时释放内存。运行库摘要增加同UID私有缓存，仍核对当前文件身份及profile预期SHA，元数据变化即重算；不变更算法、单位、精度或计算槽/资源限制。
- 核查实际3.0.3 EXE内嵌代码，Windows已保留进程与缓存，另发现旧环境core安装元数据与绑定源码版本不一致会误拒绝EGG初始化。修正源码/冻结快照的版本来源，只有实际加载同一快照的相邻core才使用应用版本，安装wheel与科学库版本检查保持。当前Windows源码77.249秒合成输入连续缩放约15–16毫秒，属于科学子进程结果，不等于最终EXE界面延迟；未重打成品。
- 涉及backend状态/工作区/资产API、EGG会话/内存及Linux入口/摘要缓存、Windows运行时绑定、frontend状态及EGG端口、生成契约、定向测试和两个Linux验收脚本；状态/台账与docs/testing/web-private-repair.md同步。160项后端/安全/契约、10项科学缓存与状态测试、450项前端、类型/契约/UI数据/构建通过。真实服务器77.249秒输入缩放由7.81–8.24秒降至3.80–4.14秒，热更新不再返回18,169,044字节的完整音频；启动科学库的剩余延迟仍存在。最终fixed9九类Linux科学/交互/VTL重验、1641项发布及758项运行库摘要、实际HTTPS能力/首页/私测限制通过并已激活。独立Chrome实际服务器前端配合显式合成账号/API，六组刷新频率/迟到响应/切页取消检查通过，最终截图已查看；未读取用户登录会话。补登记既有站酷快乐体和OFL两项资源，架构/文档检查通过，入口保持仅nephelium。
- 核对当前profile、源树引用及进程后清理服务器五个未激活中间候选及六个传输包，逻辑文件字节合计4,735,470,846，当前fixed9与fixed3回退保留且摘要不变。自动审批拒绝本地五个临时目录的递归清理，原因为blocked by policy，未提供更具体说明，保留目录并记录cleanup-local.json。未推送、打包、改库或恢复公开测试。

### 2026-10-17 · 登录与注册页左侧加入网页版使用说明

- 原样采用井井定稿的三段说明，说明费用由开发者承担、服务器并发/重计算限制、较轻模块及桌面版建议，保留两处加粗、括号和波浪号。左侧原简介/装饰插画换为说明，保留主标题与官网入口，登录和注册共用；手机完整排在表单前。
- 使用官网既有站酷快乐体原始字体，复制相同字节至frontend/src/assets并随frontend/public/licenses附完整OFL，扩展third_party/source-registry.json已有登记。不改科研工作台字体、账号/邮件/API与注册开关。
- 涉及ServerPage.vue、account-web.css、字体/许可/来源、docs/testing/web-launch-foundation.md、状态与台账。typecheck、ui-data:check、独立build、账号相关11项测试通过；独立可见Chrome155登录/注册浅深色与1440/1024/800/390/320共14组截图、全文/两处strong、实际字体加载、位置/无横溢出、完整许可和无写请求通过。初轮回环夹具未映射/app/相对静态路径而404，按真实部署前缀修正后重验，未改断言；失败报告保留且两轮scratch均清理。
- 字体覆盖定稿全部非空字符；字体/许可逐字节一致。文档2206文件/445来源/144任务零错误，历史快照断链单列，定向diff通过。
- 截图及报告在output/validation/web-launch/account-note-68141cd45f1c4916b6f5257a6f935a19，候选构建与复现脚本在account-note-20261017保留用于审阅。本地实现后按本轮上线授权部署，详见下条。

- 按井井本轮明确授权已公开部署。冻结构建与线上基线逐文件核对，规范化构建引用后仅ServerPage的JS/CSS内容改变，另加原始字体及完整OFL。只上传16文件1837003压缩字节，原子切换1265项前端资源，完整发布清单1636项一致。755项科学运行库、后端文件及科研回执原字节保持，官网首页、Nginx配置、论文目录和服务PID保持，无需重启服务。公网Chrome155实际登录/字体和独立浏览器GET选项预览注册表单，浅深色五宽度14组全文/加粗/字体/位置/无横溢出/OFL/零写请求通过，16项更新资源HTTP字节及SHA回读一致。注册/找回仍关闭，未读取用户会话、提交账号或发送邮件。最终截图已查看，scratch已清理；未推送或重打EXE，实体手机及其他浏览器未验。发布回执output/validation/web-launch/account-note-20261017/deployment.json，公网报告output/validation/web-launch/account-note-public-d5c2a12a63964de9b033e509c6236b07/report.json；修改记录、状态与台账同步。

### 2026-10-17 · 网页桌面版称呼统一

- 网页版统一使用桌面版称呼，生理参数合成首次提示、MFA的DESKTOP标记/备用下载/旧macOS未提供说明、录音/发声类型/分段分析备用提示及4章说明书均已检查修订。
- 涉及7处前端源组件/提示、manual/chapters的m05/m09/m10/m16及生成阅读资源；同步状态、台账和网页私测验收。类型检查、前端构建、说明书21章/1059资产严格校验及资源生成、架构检查通过。服务器原子替换1263项前端资源，清单仍1634项，755项科学运行时及九类验证回执不变，无需重启服务。实际HTTPS的MFA和生理提示、4章说明书核对通过，UI账号/API用明示合成替身，未读取用户会话。官网入口关闭，注册/找回关闭、仅nephelium有效及136项其他官网资产保持已复核。
- 初次线上文案检查发现删词后残留空格并修正，测试选择器因侧栏与首页同名按钮而调整为首个已知目标，随后完整专项通过。此次仅文案修改，不作为macOS成品/功能验收，未修改后台算法、账号、数据库或公开入口，未推送或打包。 清理本次旧前端构建与已停止浏览器配置，保留frontend-r2/脚本/报告/最终截图；服务器移除已核对摘要的中间前端副本1263件、468197534字节，原修改前回退保留。

### 2026-10-17 · 官网按系统区分下载入口与统计

- 首页两个Windows下载按钮收至左侧，短竖线右侧新增灰色禁用的macOS按钮及即将上线提示；保留3.0.3下载链接、文件大小与版本。网页版禁用入口文案改为灰测中，即将开放。
- 下载发起图以Windows标识现有两种Windows包的合计曲线和所选数值，macOS灰色标明尚未上线，不生成历史采样。移除图下免安装版/安装版次数，采集器、原计数和历史数据不变。
- 涉及scripts/build_website_expansion.py、scripts/verify_website.cjs、temporary-site/index.html/site.css/site.js/README.md及官网验收、状态、台账。生成幂等、JS语法、独立Chrome155七宽度1920至320、两Windows附件路由、平台分隔/文字边界/禁用按钮、桌面及手机统计、无JS和不等间隔时间轴/键盘/刷新/空历史定向检查通过。首轮测量误包含浮层提示，修正为按钮文字和图标实测；后续窄屏发现macOS文案过长，精简后通过，失败报告保留且scratch已清理。最终图例对齐及七宽度复验通过，页面错误/失败请求为空；文档2206文件/445来源/142任务零错误，历史快照断链单列。原本地检查后按本轮明确授权上线，公网结果见下条。

- 已按井井本轮上线授权发布re51d6c9a7c14facb，仅上传首页/CSS/JS三文件103594压缩字节，134项资产复用原字节。冻结候选及公网Chrome155七宽度、两Windows下载HEAD/附件路由、macOS与网页版禁用、平台图例/真实统计、滑块及无JS通过，页面错误/失败请求为空。137项公网资源大小/SHA与首页SHA回读一致，论文目录、Nginx配置及反馈服务PID保持，未重启服务。最终桌面/手机截图已查看，scratch回执deleted。未改正式/app/、统计采集器或安装包，未推送；实体手机及其他浏览器未验。发布后文档检查2206文件/445来源/143任务零错误，历史快照断链单列，定向diff通过。证据位于忽略的output/validation/website/platform-publication-b9d2ccf926084b21950e6b6cb409c693，公网浏览器报告output/validation/website/verify-1792219578779-55164；验收、状态、台账和官网README同步。

### 2026-10-17 · 说明书与音标表挂起诊断及资源读取修复

- 按井井要求对3.0.3反馈先做本机诊断。补测录音说明目录、三套音标表、100次标签切换、21章各两轮、首次最大化/还原及深色24px/背景/玻璃组合。当前源码11项与正式EXE七场景完成，成品345次窗口消息探测零超时，没有复现用户持续挂起；最大脚本计时间隔319.8毫秒，保留短长任务记录。
- 诊断确认原77次资源处理均在GUI线程，人工6秒等待造成约6秒GUI停顿和26次窗口消息超时。随后按井井明确授权修复 `desktop/src/ptb_desktop/web_assets.py`：资源校验/读取/MIME在四线程池处理，GUI线程创建原有缓冲区并回复，请求/宿主销毁后取消或丢弃结果。保留文件字节、双HTML通道、路径隔离与错误语义，网页版不经过此适配器。
- 新增 `desktop/tests/test_web_assets.py` 和 `scripts/verify_asset_reads_qt.py`，维护桌面架构、性能报告、状态和台账。48项定向与原Qt11项通过；实际Workbench/FeedbackManager中6秒读取期间GUI最大间隔56.704毫秒、64次窗口探测零超时，三套音标表169.09毫秒切完且读取仍未结束。另一条慢读尚未结束时关闭窗口约0.37秒，管理器继续响应，迟到结果安全丢弃，可见图片解码/截图通过。
- 证据保存在忽略的 `output/validation/ui-hang-20261017/`、`ui-hang/`、`desktop-assets/` 和 `manual-performance/`，夹具失败及中间结果保留，临时数据均有deleted回执。脚本语法、差异/UTF-8/JSON、架构零错误及文档2205文件/142任务零错误通过，历史快照断链另列。用户原始根因仍未定位，挂起日志未新增，未重打成品或发布，未改服务器或驱动/系统配置；用户机器、其他显卡和长期运行未验。

### 2026-10-17 · 网页版平台适配与私测修复

- 复查18模块执行路径，补齐语谱图参数预测/重建、声学参数合成、变速变调、发声类型合成、音系归纳的Linux固定入口和真实科学准入。修复EGG交互仍走Windows进程的问题，保留账号/会话隔离、换声道/选区和Praat/REAPER；参数表使用固定Linux预览，参数显示按源音频与最近成功任务自动关联SQLite/XLSX，不依赖通用结果文件名或最近100条任务列表，展示读取不额外保留5分钟计算期限。未改科研算法、单位、时间网格或模型权重，MFA与唇形离线分析原有桌面限制保持。
- 唇形只为/app/增加WASM编译许可，继续禁止JavaScript字符串执行；问题反馈由账号Cookie/CSRF认证并由服务器读取已验证邮箱，受限回环桥复用正式反馈会话，浏览器不接收反馈凭据、不再次注册或收验证码。保留桌面原邮箱验证，内部桥公网404。反馈弹层紧凑化、MFA下载/说明按钮等高，复用现有主题字体。
- 生理参数合成网页首次打开提示服务器性能限制与先固定姿态再试听，确认随账号保存；测试发声固定0.5秒，24000个48kHz样本，播放期间姿态锁保持。桌面1秒试听及实时发声不变。专用OpenCV与DOCX/XLS依赖仅装入项目运行目录，官方元数据/轮子SHA和原许可保留；同步来源/覆盖目录及资源当前摘要，不改模型数据。
- 涉及backend API/worker及定向测试、frontend平台/参数显示/语谱图/声道/共用反馈和提示组件、vocal-tract/app.js；部署片段、来源与覆盖/资源清单、生成契约、5份Linux专项验证，以及架构、模块README、状态/台账与docs/testing/web-private-repair.md。80+37+2项后端、138项安全/契约、450项前端、类型/契约/UI数据/构建与架构检查通过；2项Linux专用检查在Windows按原条件跳过，Linux实际预览单独验证。最终fixed3九类Linux科学/交互/VTL全部重验并绑定当前profile通过，追加缓存/固定入口18项、架构60项及架构/文档零错误。1634项清单、755项运行库和HTTPS能力/首页/声道脚本一致，已私测激活。
- 保持官网入口和注册关闭、仅nephelium有效。CSP和正式反馈桥代码已在私有范围部署，首次反馈服务重启超过45秒等待而恢复原文件，随后按受管服务异步重启及精确旧PID退出后验证健康；未发真实反馈或邮件。实际公网Chrome登录页/注册关闭、真实唇形模型及空白测试帧通过。真实用户文件、摄像头/EGG硬件、听感、真实邮件收件和其他浏览器待共同测试，未推送或重打EXE。

- 追加服务器并发检查定位能力查询重复读取755项运行库摘要，单次12.129秒，三次并发均超过25秒。native/linux_runtime.py保留每次文件身份/元数据检查和当前profile预期值比较，身份/大小/mtime/ctime/模式改变即重算，进程内锁合并首次读取，流式摘要、缓存4096项上限。新增摘要缓存3项及固定入口共18项通过；真实Linux同大小恢复mtime的改动仍由ctime检测，12次并发热校验合计0.351秒。 真实2核服务器CPU峰值100%，负载阶段普通接口p50 0.276秒、最长2.866秒，58次持续HTTPS监测零错误（连续监测最长2.008秒）。四路实际预测共用生产计算槽，全部完成，最长45.848秒含34.970秒排队；空闲约6.034秒，满载首个约13.333秒。排队取消、0.4秒计算超时、64 MiB限额子进程真实OOM后，后续预测6.097秒成功，负载进程与队列均已回收。最低整机可用内存2403.1 MiB，未模拟耗尽整机内存，不据此承诺最大在线人数或长期容量。
- 首次压力脚本在旧版能力查询基线超时即停止，额外CPU负载尚未启动；首次修复后满载功能检查通过，但测试脚本把已自动结束的限时负载单元视作停止失败。两次失败均保留原记录，修正精确单元状态/cgroup检查后完整压力复跑通过，未放宽产品断言。
- 仅清理新候选中97个不在当前清单、且与旧r4物理副本摘要相同的过时JS/CSS，共32354177字节，旧回退未动；最终静态库存与清单一致。本机9个已停止的旧前端验证副本/独立浏览器配置目录和baseline-native.wav共3277452803字节已清，路径逐项限定本任务目录且拒绝联接，保留frontend-final2、脚本、科学基线、报告及最终截图，回执cleanup-owned.json。未清理用户资料或正式素材。

- 另清理4个已与保留源逐字节核对的服务器临时上传脚本，正式部署源和验证报告保留，回执upload-cleanup-fixed3.json。

### 2026-10-17 · 网页版暂停公开测试，保留本人访问

- 按井井要求立即撤下官网公开入口，生成源与验证改为禁用按钮。服务器专用实例关闭注册及找回入口，仅nephelium保持active，停用本任务QA账号；保留既有登录、密码和所有研究数据。基于最新官网3.0.3发布克隆，只更换首页，136项其他资产字节一致。实际HTTPS入口、注册503、未登录401、仅一个活跃账号与两条既有会话通过，应用发布、下载和其他服务未替换。
- 此前已定位语谱图Linux固定入口/依赖与M06/M08平台准入，补齐共用安全错误文案、专用OpenCV来源及科学验证脚本；本地定向后端16项、前端447项及类型/构建，冻结Linux七项科学验证通过。候选尚未上线。随后EGG交互与参数预览本地修改尚未纳入同一冻结验证，唇形WASM CSP、参数表来源关联、反馈及MFA页面布局未完成，保留失败证据。遵从最新要求，睡醒后继续修复。
- 涉及backend API/worker Linux入口与计算准入、frontend平台及语谱图界面、定向验证脚本/来源记录，官网生成器/首页/验证及本条状态、台账和docs/testing/web-launch-foundation.md。任务传输/回执位于忽略的output/validation/web-m09-public-20261017。未推送、重打EXE或将候选部署；本轮关闭入口未运行完整产品和设备回归。

### 2026-10-17 · 官网同步3.0.3发行信息

- 修复发行文件/更新频道已为3.0.3、官网仍显示并链接3.0.2。按服务器实际EXE大小/SHA更新temporary-site/assets/downloads.json，新增assets/releases/v3.0.3.json并逐字采用已确认文案，标准生成器幂等生成首页，四版小记保留。
- scripts/verify_website.cjs的无JS断言改读当前版本，并增加公网与稳定更新频道的版本、安装器身份和更新正文交叉核对。源码README、官网验收、状态及台账同步。发布候选只替换发行字段，保留本地同期未上线CSS/JS和线上其它内容，未改EXE/正式网页版/配置。
- rf077ec7d8e36d930已上线，仅上传3文件/71,108压缩字节，134项活动资源原字节复用。服务器两成品全SHA、冻结/公网Chrome四宽度、入口/附件名/HEAD/体积、四版本全文与键盘、无JS及稳定频道一致性通过，错误/失败请求为空，公网截图已查看。前两轮夹具输入缺图及非标准HTML摘要失配均在上线前拦截，补齐验证输入并使用标准构建器原产物，失败保留且scratch清理。实体手机/其它浏览器未验，未重打包或推送同期源码。


### 2026-10-17 · 网页旧测试构建及上传包清理

- 按2026-10-17本次明确授权，已删除5份旧前端构建和7个本地传输包，共6322文件、2729539189逻辑字节；D盘可用空间实测增加2743341056字节（2.55 GiB）。服务器7个已完成传输的压缩包删除后均不存在，可用空间增加153661440字节（146.54 MiB）。保留本地frontend-r7、全部冻结清单/日志/截图/脚本，当前后端发布根、运行时、科学回执、回退材料和用户数据未清理。本地1267个保留文件SHA不变，远端1628项发布文件摘要、活动发布/运行时/回执SHA均保持；Nginx、反馈、网页API与PG的状态和MainPID保持，官网/app为200、未登录auth/me为401、内部管理为404。
- 更新docs/testing/web-launch-foundation.md、project-status.md和task-ledger.json；逐项审阅、传输与一次性清理/核验脚本和回执在本机忽略的output/validation/web-public-20261017。使用PowerShell固定计划的Remove-Item -LiteralPath删除本地对象，远端只对7个逐一SHA审阅的普通文件执行unlink。未删远端部署目录、改配置/凭据/数据库或重启服务，未执行产品功能/设备回归或重打EXE；文档检查2190文件/443来源/138任务零错误，历史快照断链单列；定向diff检查通过。

### 2026-10-17 · 网页版公开测试部署

- 按井井明确授权，将共用Vue/API/core部署至正式域名/app/，官网入口启用并标明公开测试。新专用PostgreSQL/存储显式应用001–006、008–011，持久user服务仅回环/Unix socket监听，保留原私有实例及运行时依赖。HTTPS源、Secure Cookie、Host/Origin与CSRF保持，正式反馈桥接扩容审批，官网只更换入口HTML/CSS，其余134项资源原字节保持。
- 修复公网实际发现的登录名HTML /v正则、声道CSP importmap、worker存储锁短时争用、分块音频初始欠载/电平显示，以及录音设备描述导致设置拒收、语谱请求阻塞停止指令。录音先立即停止设备，再按顺序完成保存。按实际通过报告补齐录音科学准入，保留全部失败证据，不改科学算法、PCM或容差。
- 涉及backend共用server.py/executor.py与定向测试；frontend账号表单、platform/vocal.ts、browser-recording.ts、录音defaults/RecordingPage与回归；部署模板/单元、资源/来源清单；官网生成器/HTML/CSS/验证；公网验收入口和计划、架构、状态、台账、报告。四项声道资源更新当前摘要并登记录音Worklet和展示元数据，原迁移身份不改。
- 446项前端、类型/契约/UI数据/独立构建通过；23项基础后端与5项HTTPS/CSP/worker检查通过。最终Linux运行时绑定578项摘要，三类科学及录音六组通过；真实公网主流程8组、声道15组零欠载、正式反馈扩容1.5 GB/7天回显、官网宽窄入口与两下载HEAD通过。完整公网录音14组通过，最终1628文件/578运行时摘要与四项科学回执绑定一致，四服务active；八个QA账号已停用且研究内容/占用为0。实体录音设备、真实邮件收件、Edge/Safari/macOS、满额和长期容量未验，不承诺并发人数。旧构建/压缩包清理被自动审批拒绝，暂时保留；未推送Git或发布主程序EXE。

### 2026-10-17 · 复核并清理此前被拦截的测试文件与旧训练缓存

- 按井井本次明确授权重查历史拒删清单，清理40项工具箱测试对象及9个旧训练缓存，共176,909文件、122,471,111,902逻辑字节。D/F盘可用空间分别增加9,886,416,896/104,430,481,408字节，合计106.47 GiB；硬链接及分配单元使逻辑长度与磁盘变化不同。
- 包含9个小测试文件、已作废误截图、被替代的网站验收副本、已停止的M18/反馈QA及隔离PG夹具。9条测试联接先非递归移除，逐条确认目标保持，再清对应测试副本。两处旧空缓存现已重新有内容且正式实例运行，保留；4处历史目标已经不存在。权重、清单、日志、指标及当前成品保留，当前数据集124,854条缓存引用零缺失。
- 修改本机忽略的output/maintenance清单、删除回执/汇总/验证及一次性审计脚本，原位更新docs/testing/test-temporaries-cleanup.md、project-status.md、task-ledger.json与另一研究工程的清理审计/状态/CHANGELOG。删除后49项不存在，受保护数据的大小/mtime及选定权重/清单/指标/成品SHA验证通过。文档检查2184文件/442来源/136任务零错误，定向diff通过。首次联接前缀差异预检在删除前中止，核实Windows路径前缀后完成；未结束用户进程、未重打EXE或执行产品功能回归，未提交或上传。


### 2026-10-17 · 网页设置随账号保存在服务器

- 将18模块与工作台外观设置从浏览器主存储改为服务器账号记录，登录先恢复，换浏览器、设备或清除站点数据后仍可读取。退出及临时工作区到期只回收上传、生成和编辑内容，保留设置。已有服务器记录优先，旧账号专属设置仅向尚无记录的模块导入。
- 新增独立账号设置表迁移011、鉴权/CSRF/大小与字段边界、修订冲突合并；页面只保存实际修改，网络失败提示和重试，退出前等待服务器确认。补齐M10父页设置桥接、录音初始化及工作台主题/字体/显示/栏宽接入，修复fetch绑定与空补存阻塞后续保存。
- 同步网页入门正文和6张正式配图、前后端/总架构、账号规格与ADR、网页计划、状态/台账及[设置验收](docs/testing/web-settings-retention.md)。涉及新增preferences API/迁移/平台传输、web-settings与ServerPage/AppShell/RecordingPage/VocalTractPage、M10 app.js和资源摘要、生成契约、定向/真实PG与独立浏览器验证脚本。
- 442项前端、154项后端/协议/安全、类型/契约/UI数据与隔离构建通过。真实全新PostgreSQL验证APP+18模块保存、退出/到期清内容留设置，Chrome/Edge及第三个空配置验证恢复、账号隔离、连续并发修改和断网重试。严格说明书21章/1059素材零错误/警告，实际阅读器新正文/搜索/6图通过，测试scratch已清。现有库未迁移、实例未更新，未公开部署；实体第二设备、跨平台、逐控件/设备及M10完整原生往返未验。
- 全仓架构检查仍报4项既有声道资源摘要失配及2项未登记，具体路径见验收；本任务资源摘要已定向更新，不将定向通过扩大为全仓通过。

### 2026-10-17 · 网页入口轻微漂浮与本地预览恢复

- 官网“进入网页版”按钮以6秒一周期、最多4px轻微上下漂浮，离屏/后台暂停，减少动态效果时静态显示。沿用现有大小和内测禁用状态。
- 修复本地开发预览依赖缓存失配导致的白屏：新增可选独立缓存路径及 `scripts/Start-Web-Local-Preview.ps1`，当前源码界面和网页版图文说明书可正常打开。缓存位于本机忽略目录，启动器不结束占用端口的其他进程。
- 涉及 `temporary-site/site.css`、官网README、`scripts/verify_website.cjs`、`frontend/vite.config.ts`、本地启动器、开发说明、[官网验收](docs/testing/website-redesign.md)、状态和台账。独立Chrome155动效、暂停/减少动画、四宽度及无JS通过，实际位移采样1.2624px；typecheck/build通过。Chrome实际恢复18工具/21章与前置图文；独立动效测试scratch已清，供井井检查的预览服务和标签保留运行。未公开部署、未重打包EXE，其他浏览器与长期并发未验。


### 2026-10-16 · 网页版入门说明与共用手册

- 网页版说明书最前面增加账号、文件与临时空间、容量及浏览器设置说明，按追加要求插入6张浅色2560×1600、150%有效屏幕缩放的实际界面截图。其余正文、原素材和模块帮助继续复用同一份正式工程，全部18个模块章节保留。桌面目录与搜索隐藏网页专用章，原有章节顺序保持。
- 涉及 `manual/chapters/web-introduction.json`、`manual/project.json`、`manual/assets/software-only/web-introduction/` 与 README，前端宿主说明书入口、帮助映射与 README，定向测试、`scripts/verify_web_manual.py`、[验收](docs/testing/web-manual.md)、状态和台账。最终严格说明书21章/1059素材校验、17项前端定向、类型/契约/UI来源和构建通过。独立Chrome155实际首章/搜索/全部模块与共享章/重复帮助/6图解码6组检查通过，6张正式图和阅读器浅深截图已核查。原20章正文SHA保持、生成阅读JSON与6图在source/public/dist一致，测试scratch已清。初轮新增测试误用作者空锚点格式、首次采图关闭按钮定位均已修正。本轮不包含生产部署、实际Qt和最终EXE构建。

### 2026-10-16 · 官网统计时间轴与四色图表

- 修复滑条按记录条数等距、曲线按真实时间排布导致的位置错位；滑条改用采样时间并吸附最近真实记录，所选圆点/输出/辅助读屏说明同步。键盘按相邻真实记录移动，刷新保留历史选择或跟随最新，单点/无记录正常处理。线上快照下载从22:06维持243次，实际曲线尾部保持水平，没有修改计数或历史。
- 四张卡片分别采用紫、珊瑚橙、鼠尾草绿、暖黄，曲线/选择点/滑条同色。涉及temporary-site/site.js/site.css/index.html、scripts/verify_website.cjs、官网README、状态/台账/本验收文档。旧轴专项失败已复现，修复后不等间隔/243平台/键盘/刷新/空单点和三宽度通过；最终冻结四图四色/七宽度/时段/Star下降/失败保留/无JS及轴专项通过，候选r0d81c4bf11f66d66为136资源、仅首页缓存键/统计JS/四色CSS变化。首次空历史测试夹具读取空数组失败已修正，失败现场保留且独有scratch已清理；一次CSS写入OSError未改文件，核对原字节后应用定向补丁成功。已原子发布r0d81c4bf11f66d66，136资源完整大小SHA、两下载HEAD、配置/目录/反馈PID/统计timer/nginx保持通过；公网统计七宽度/四色、实际22:25记录243次的点/时间映射、时段/键盘/错误恢复/无JS通过，errors/requests为空。JS语法、文档及差异检查通过；Windows Chrome155，其他浏览器/实体手机本轮未验。

### 2026-10-16 · 网页论文精读与桌面共用文档服务

- 论文精读复用桌面原页面和PDF阅读器接通网页端口，支持推荐/往期/栏目说明、个人PDF导入和收藏夹、移动/回收恢复、原译文/解读、笔记/荧光笔、冲突恢复及原件/标准批注PDF导出。桌面目录许可/下载校验、Qt渲染和pypdf导出原样抽取至共享ptb_documents，原模块保留兼容入口。
- 网页状态与PDF沿用既有账号、项目、配额与临时工作区资产，无数据库迁移；流式进度、空间预留、有界子进程、取消及崩溃临时目录回收接入。浏览器文件选择/下载与论文回收站对应原生操作，桌面200MB上限和离线库保留，网页沿用100MB上传及工作区期限。
- 涉及共享文档包、桌面兼容入口/两项故障注入路径、API及入口/请求边界、Linux固定入口、前端平台/共用论文页/阅读器/AppShell、源码绑定及依赖声明、来源许可、测试脚本、架构/模块说明/计划状态台账和验收。65项桌面/源码入口、431项前端全套、14项独立PG/Qt/HTTP/Chrome/真实推荐与生命周期、87项协议测试、类型/生成漂移、独立build及wheel隔离导入通过。实际原译文/解读、论文与说明删除恢复、浅深和标准批注导出回读通过；全局架构现有声道/说明书资源摘要及登记差异单列，未将其写为通过。
- 井井补充服务器登录条件后接续既有Linux私有实例，在项目内安装同版Qt/PDF依赖并解包官方Ubuntu GL加载库，固定papers命令仅为本次文档子进程设置库目录，无系统级安装或数据库迁移。127件源码/静态文件与冻结清单一致，564项运行时摘要及重新执行的LPC/EGG/参数估计科学/故障验收通过，新增2项命令范围/无效路径测试通过。Linux真实HTTP与独立Chrome六组阅读/批注/导出/刷新/回收流程、浅深截图和浏览器下载PDF回读通过，无pageerror。到期夹具首次违反数据库时间约束、清理夹具首次未转义SQL字面百分号的失败保留，分别修正合成时间/夹具语法后通过，未改产品或放宽数据库约束。
- 五合成账号退出停用后资产/已用/预留均归零，论文临时目录为零；核对摘要后清理本次PDF、会话、wheel/deb上传副本，保留活动运行时、许可、清单、脚本、日志、截图及回滚字节。nginx/公开反馈服务PID及19项配置摘要保持；官网首页在验收期间发生同期变化，本任务未写入或回滚该路径，不声明全站逐字节保持。台账verified限定源码和私有Linux/Chrome；其他浏览器/跨平台、负载、公开部署及最终EXE本轮未验。

### 2026-10-16 · 网页各模块设置默认保留

- 18模块接入按账号和模块自动保留设置，同一浏览器下刷新、退出重登和新工作区恢复上次参数/显示/导出选择。设置身份不含临时项目，上传与生成内容继续原退出/30分钟清理。明确字段排除文件引用、结果、逐帧曲线、笔画、实验材料/回答和PDF批注。
- 补齐数字输入number/string恢复、录音初始化不覆盖已选设备、M10构型/声源/显示/音频偏好、M18自动获取/检查间隔重放及PDF显示偏好。设置存储失败显示重试提示；LPC和参数显示自动保存后同步参数标记。声道适配器构造函数改为等价显式字段，兼容原Node测试入口。
- 涉及frontend各模块页面、AppShell/ServerPage、state/web-settings.ts、platform/papers-server.ts与vocal.ts、vocal-tract/app.js、定向/独立浏览器测试，以及架构/账号规格/网页计划/台账/状态/验收。初轮全套七项Node语法失败及参数恢复保存标志时序均已修正，最终430项前端、类型/契约/UI数据/隔离构建、Chrome四组生命周期与页面保存标志通过；文档2161文件零错误，测试副本已登记摘要并清理，报告/截图/日志保留。当前只保留在同一浏览器，跨设备同步、逐模块完整控件和生产部署未验，未公开发布。

### 2026-10-16 · 网页生理参数合成与33截面

- 共用桌面声道界面与VTL状态机，接通账号/登录会话/项目隔离的有界服务器原生进程、浏览器PCM与同步动作、构形/常用、关键帧/F0、JSON导入导出及H.264/AAC MP4下载。修复iframe刷新访问body及构形更新时视频按钮不响应，已生成PCM扩大传输批次减少网络欠载。
- 网页默认33截面、可选65；129/257置灰并引导桌面版。按井井最终要求，网页版持续发声置灰并显示性能提示，仅当前构形发声1秒，从生成到播放结束锁定姿势；关键帧播放/视频保留，单次最多5秒。服务器拒绝其他试听时长、持续发声、发声期间改姿势和超限序列。桌面保持连续发声、原采样菜单与12秒序列，未替换桌面原生DLL。
- 涉及core vocal_tract/session/envelope/engine/document、backend vocal路由/进程/PCM/视频、desktop兼容适配、frontend vocal平台/共用iframe/背景、原生33截面桥、Linux候选入口/验证脚本、资源清单、架构/模块/计划/台账/验收。历史67项Python主回归、最终7项网页后端和16项前端、类型/契约/UI数据/独立构建、core wheel和WSL ABI通过。独立私有Linux真实VTL/PG/HTTP的1秒/5秒/取消/隔离/退出与Chrome锁姿势/JSON/MP4/刷新/主题通过，试听和短动画欠载0；文档/架构结果见[专项报告](docs/testing/web-vocal-report.md)。
- 私有候选独立18779回环、CPU50%/896MiB/24小时上限，候选内安装PyAV，未迁移现存库、改全局依赖或公开部署。清理本任务可重建测试输出、未采用优化实验和重复wheel，保留活动候选/依赖/报告/截图及清理回执。实体设备、Edge/macOS、最终EXE和长期大并发另验。

### 2026-10-16 · 动量加速 GL、四路试听与本地桌面候选

- 井井随后取消切回256次，明确恢复参数预测并展示四路32次：原始GL、动量GL、预测窗宽/dB的动量GL、同一预测动量PCM接NAFNet/BigVGAN。前两路10ms/60dB沿用，后两路stream-v5预测、整数ms取整；相位/seed/帧移保持，禁用Aoki。新增12WAV，61旧文件原字节保留；每图四按钮无波形，前文/流程/参数提示/对照说明同步，92%行内代码对齐保持。涉及四路导出/锁定/保护与验证脚本、页面生成器/CSS/规则README、来源和四路锁、发布器静态清单、计划/台账/状态/验收。RTX5090推理、预测值与历史模型核对、同PCM/模型/32次漂移拒绝、生成幂等通过。源码Chrome24段完整播放/四按钮无波形/五布局/无JS及最终冻结CODE三宽度92%基线0通过；最终冻结及公网NEXT24段完整播放/SHA/四按钮无波形/八导航五布局/互斥键盘字体/无JS通过，rfe3d62f0a65cb82c已上线，136资源完整大小SHA、两下载HEAD与服务/配置/目录保持通过。文档及差异检查通过；桌面/EXE保持，其他浏览器和实体手机未验。首次漂移测试仍mock旧三路读取入口导致漏拦测试，修正为四路实际读取入口后通过，未改产品断言。

- 井井后续明确要求将网页三路对照由256改为32次。新增六组18段32i文件并重新锁定，43段旧音频保持原字节；窗长/dB/随机起点/时频网格/模型不变，第三路读取同一新动量PCM接第6000步修复模型和BigVGAN。当前对照与设置文案同步32，显式迁移仅允许一次，默认仍拒绝重算/覆盖。行内代码数字偏高由inline-block滚动溢出改变基线导致，去掉下一步code不需要的横向滚动，三宽度基线偏差从−5.15625px恢复0；按井井随后反馈将行内代码字号从正文82%提高到92%，保持基线对齐、等宽底色及不换行。涉及两生成/锁定脚本、音频元数据/18段/两锁、页面生成器/CSS/官网规则README、验证脚本及计划状态台账验收。GPU生成、43旧音频保持/32次科学参数和覆盖拒绝、三宽度DPR3基线探针通过；最终冻结NEXT18段播放/32次参数、CODE三宽度92%字号与基线0通过，已发布r7fe41882f19f5f84，123资源及两下载/服务/配置保持通过；公网CODE及NEXT正常JS模式18段完整播放/五布局/字体通过；公网无JS全页冷加载仍超过30秒（29个待请求），另一次跳转超时原因未确认，原失败保留，补充只读诊断，未放宽断言。文档/差异检查通过，公网无JS完整加载未通过。旧验证副本清理被系统自动审批拒绝（仅返回blocked by policy，未启动/删除0），已保留目录。

- 按井井最终定稿，官网下一步正文逐字替换为三段版本，展开条件化NAFNet训练和预训练BigVGAN说明，保留原措辞、括号与hhh；0.99沿用行内代码样式。仅首页正文变化，104项其他资源保持，音频/样式/下载与EXE不变。三段逐字/生成幂等、独立Chrome八档导航与五档内容/无JS/18段播放通过；rad6fb1720de5ff49已上线，105资源摘要/大小及公网正文逐字核对通过。公网浏览器结果见官网验收。

- 桌面新任务明确使用0.99动量加速GL，界面算法名称及解释、模块说明和正式说明书补齐加速原理与Aoki初始化的区别。保留历史legacy任务的原始GL语义。复用既有REF-FAST-GRIFFINLIM登记，同步应用/官网公开引用，未新增动量调节控件。
- 官网六图改为原始GL、动量GL、同一动量GL接80带NAFNet修复与BigVGAN三路。固定10ms Hann/60dB、随机相位、256次和1.5ms帧移，关闭Aoki与参数预测；沿用第6000步修复权重a60a3587…，新增12段，不改原有31段。第三路读取第二路实际PCM，元数据绑定输入音频摘要；三路播放衰减至等RMS。
- 重写下一步正文，分别介绍相位恢复、青木相位起点、动量迭代及修复/声码器；增加Perraudin等2013论文卡片。删除首页预计发布日期，FAQ与描述同步去掉旧日期；数值采用不换行行内代码。新增三路锁定/生成器/反向校验，常规构建、音频导入与发布拒绝漂移或覆盖。
- 涉及core/spec2wav/adaptive.py、worker/m09_pipeline_child.py、M09前端/README、manual/chapters/m09.json、第三方来源与生成投影、官网生成/锁定/导入/发布/验证脚本、官网页面/CSS/规则及音频来源清单、计划/台账/状态/验收。
- Windows RTX5090完成生成，原始31段逐字节保持、18段锁定与错误输入/模型步数/Aoki/预测漂移拒绝通过。49项M09定向测试、406项前端测试、类型检查、UI来源同步和严格说明书生成通过；冻结Chrome三路18段完整播放/HTTP摘要/互斥/八档导航五档内容/无JS、首屏DPR3七档与版本下载通过。初次pytest误读根工程覆盖率配置，改用backend配置及统一源码绑定后49项通过。r0618fc40d775c978已上线，105资源全量摘要与四项公网专项通过。实际EXE展开字节/包内科学运行时验证随机与脉冲两种初始化均使用0.99动量、legacy保持；用户反馈后重新核对公网六对WAV均不同，256次幅值谱误差仅降低约1%～6.2%，记录与听感含义分开说明；按后续反馈将动量论文卡片改为已实测HTTP200的作者公开PDF，保留DOI，应用已有相同作者链接不变；网站仅首页再次冻结。作者全文链接修正已随re75d238c3d229817上线，105资源及公网NEXT复核通过。本机最终EXE工程外分发/11计算、安装卸载/长路径/缓存/两种换版、默认GPU可见168帧检查通过；12个验收目标清理完成，保留报告/截图/当前成品；文档校验零错误，来源与音频检查通过。本地候选不公开上传。

### 2026-10-16 · 网页共用录音界面、能力遮罩与 Linux 生理合成候选

- 接续完整迁移要求，新增录音服务器Praat显示、同源实时预览与有界任务，复用既有EDL/谱减/数字增益及131072帧/1024帧halo；原始/处理版本、撤销/重做/原始恢复、直接来源差分试听及FLOAT/PCM24/PCM16批量ZIP与JSON/CSV清单接入既有任务/配额/期限链。工程通过现有assets保存不可变快照并CAS防覆盖，无schema变更；录音显式使用100 MB读取预算，其他解析器默认预算保持，共享ZIP封装从M14抽出复用。
- 增加完整桌面project.json/f32文件夹导入与ZIP备份、全部历史/父版本与任务选用保存、131072帧恢复片段。完整WAV及快照提交后才清恢复副本，保存回执丢失时先幂等确认前次快照，再提交新状态。修复上传元数据size映射、读取快照时遇到旧清单替换的有界重读、恢复后选中条目和预览同步；发现恢复片段时不先下载旧录音锁住入口；补双通道相关性检测与已上传/待上传真实状态。临时数据仍按退出清空、失联30分钟清理。
- 井井指出深色页面白按钮后，实测定位到文字立即换色而背景仍在0.12秒过渡。新增theme-transitions.ts/css，在主题或色系切换的两帧内暂停过渡，随后恢复原悬停效果；不改配色及按钮偏好。独立Chrome四次浅深往返的即时按钮底色与panel变量一致，截图等待稳定状态。
- 当前11项后端、65项桌面/核心定向回归、432项前端及vue-tsc/构建/契约/UI数据检查通过。中途全量检查遇到同期VTL的Node参数属性语法问题，承接任务修复后用原标准入口重验432项全部通过，未以替代开关绕过。Linux录音六组有界科学检查及原LPC/EGG/参数估计含故障/资源回收重验通过，仅专用venv补既有锁定SoundFile0.13.1，未改系统Python/生产。
- 已更新私有API及119件静态产物，正式官网/Nginx/反馈配置摘要与主PID前后保持。Chrome连接真实Linux已验录音/Praat/EGG保留、增益解析值、剪辑/撤销/重做/粘贴、降噪/差分、PCM24清单、刷新全部历史、桌面读取完整备份及文件夹导入；中断恢复、真实取消和CAS/摘要/项目边界复验见网页验收。实体设备、长采集、Edge/macOS和最终EXE未验，不作为完整发行结论。最新分工仅继续M16，M10/M18由井井交给其他任务，保留其现有工作并停止修改。

- 录音复用EXE的RecordingPage，新增浏览器AudioWorklet端口，实现设备采集、任务/自由录音、波形与选区试听、FLOAT WAV下载及停止后受管上传。失败保留本页采样以便重试；页面关闭释放设备与采集租约。单段/本页合计100 MB，明确浏览器可能重采样与本页历史的保存边界。
- 首轮未接通的编辑/降噪曾保留原控件并加主题遮罩，本轮录音接通后移除该限制。MFA及当时尚未接入的论文精读/生理合成保留真实设置。M10展示元数据来自原引擎，不伪造科研图形/音频。桌面端继续使用原端口，未重建或替换EXE。
- 新增Linux VTL候选构建与数值smoke脚本，复用既有源补丁，在服务器独立目录与资源配额下构建三份原生库；a/i/u声道面积/长度与返回共振峰列表和Windows一致，音频RMS相对差约0.06%～0.25%。按井井要求允许合理浮点差异，差异来源及完整科学等价仍待核验，HTTP/用户隔离/配额与音视频导出尚未接通。
- 涉及frontend/platform、recording/MFA/vocal-tract模块、AppShell、WebModuleSeal、public录音处理器和声道展示元数据，scripts/build_m10_geometry.py、build_m10_linux.py、verify_m10_native_candidate.py、generate_vocal_presentation.py、verify_web_recording.cjs及相关说明/计划/状态/台账。406项前端、类型、生成契约/数据、独立构建通过；本地候选与最终私有服务器页面各9组Chrome合成设备/真实Linux上传重试及浅深窄屏检查通过。160静态文件摘要核对，正式官网/Nginx/反馈配置摘要和主PID保持。实体录音设备、Edge/Safari、Qt/最终EXE及M10完整网页流程未验，工作台继续私有内测。

### 2026-10-16 · 官网基础 GL 对照锁定与青木方法说明

- 核对线上六段处理前WAV、公开来源参数及10月15日生成记录，六段摘要一致，实际为随机相位而非脉冲初始化；旧参数保留momentum=0.99加速。按井井最新要求，用同输入、标定、10ms Hann/60dB、256次、固定种子重算为momentum=0的基础GL。RTX5090 Laptop GPU完成六段生成，其余25段WAV字节保持，未训练或更换处理后模型。
- 新增temporary-site/AGENTS.md和basic-gl-baseline.json，锁定六段及输入图摘要、参数和禁止项，后续网页/模型/文案更新不得自动优化、重算或替换。构建、导入与发布器接入强校验，改变相位/动量/帧移/种子、覆盖音频和自动重新生成的反向检查均拒绝。
- 下一步文案补充青木（Naofumi Aoki）的频率求和/时间投影、峰值脉冲激励和相位初始化，再接Mel修复/BigVGAN；处理前说明明确禁用脉冲与动量。依据原论文186页第3节及187页图1–2，保留原DOI。旧导航验证残留18px要求，改为核对已上线的响应式字号公式与文字边界，没有修改用户已确认字号。
- 涉及scripts/website_audio_baseline.py、verify_website_audio_baseline.py、build_website_expansion.py、build_website_spectrogram_audio.py、verify_website.cjs、deployment/temporary-site/publish.py、官网规则/README/六段音频/来源/对比/锁定清单及状态/台账/验收。来源核对、六段生成/完整性/其余音频保持、锁定及拒绝覆盖检查通过；本地Chrome155八档导航、六图十二段完整播放/摘要、五档布局与无JS通过，无页面错误及失败请求。rb07973adb4ab0b99已发布，92资源全量SHA/大小及公网NEXT/RIBBON/Release通过，见官网报告。

### 2026-10-16 · 官网首屏功能带与行内数值样式

- 黄色功能带主体由140px缩至104px，缩小波浪边和上下留白，首屏标题及插画按屏幕高度收紧。保留声学分析、语音合成、语音标注、感知实验，新增论文阅读和国际音标；六图标使用内置imagegen参照主页材质生成的紫色、珊瑚色、奶油色和黄色立体小物件。按用户反馈将首版位置再下移约40px，保留104px主体；弃用两版不合风格的SVG。
- 更新小记行内代码增加浅紫底、细边框与等宽字体，数值保持完整不换行，长代码在自身范围内滚动；Release原文及数字不改动。
- 涉及scripts/build_website_expansion.py、scripts/verify_website.cjs、temporary-site/index.html及site.css、新增feature-icons-3d-v1.png和来源记录、状态、台账和官网验收。Windows独立Chrome155七档布局与无JS检查通过，1024×768至1920×1080四档桌面均完整显示功能带，390/320px无横向溢出，数值代码样式通过，页面错误及失败请求为空。源图1536×1024，每格512px，原PNG无编辑，HTTP字节/SHA一致，无CSS滤镜/旋转；增加DPR3截图，避免DPR1预览放大后锯齿。生成幂等、更新小记原文/摘要/版本切换与四档排版、JS语法和差异检查通过，文档校验零错误。随rb07973adb4ab0b99上线并通过公网七档首屏DPR3与版本检查；其他浏览器与实体设备未验。

### 2026-10-16 · 官网四项统计上线与首页入口排版

- 按本轮明确授权单独发布页面浏览、下载发起、网页版使用次数和GitHub Star总数及四张历史图，支持时段切换与采样滑块。升级匿名计数采集器，保留既有累计数并从真实服务器日志恢复历史，前三项每分钟、Star每5分钟采样，缺失历史不补造。
- 首页网页版入口采用双下载按钮上方的整行大号浅紫按钮，标注内测中·暂未开放，原生disabled且无链接。双下载等宽对齐；顶栏缩字号/间距，1024px及以上桌面保持单行，窄屏自然换行。工作台继续回环内测，未开放公网路由。
- 涉及scripts/build_website_expansion.py、verify_website.cjs、temporary-site页面/CSS/统计JS及README，deployment/temporary-site采集器/安装器/Nginx统计map，状态/计划/台账/验收。按线上当前版本冻结89件素材，排除同期尚未发布的反馈来源上报改动，发布包之外的本地改动不带入。
- 5项采集器测试和独立Chrome七宽度布局、四图/时段/滑块/异常保留/无JS检查通过，桌面导航同排及大按钮禁用/对齐通过。首次四项统计已上线并通过89资源SHA/大小、两下载HEAD、反馈健康/PID、论文目录及站点配置不变检查。最终r196722d9534d7cb4的89资源和公网七宽度/单行导航/大入口/四图交互复核通过，无页面错误或失败请求；计数timer持续刷新，375点为末次采样；文档校验零错误、Python/Node语法与定向diff检查通过，见[官网验收](docs/testing/website-redesign.md#公开四项统计曲线2026-10-16)。

### 2026-10-16 · 网页模块上传、文件管理配色与申请默认额度

- 参数估计、参数显示、EGG、LPC、声学参数合成、发声类型合成、变速变调、语谱图转音频和TextGrid标注增加模块内上传。共享ResearchUpload与ResearchFiles.upload复用既有账号上传/分块/确认接口，显示进度并保留同次选择的续传标识，上传后刷新当前项目；桌面目录授权与预览add不变。
- 文件与空间窗口移除账号登录页的配色覆盖，跟随工作台主题，整理容量、上传与文件列表；右上角入口增加文件夹图标、实色强调和尺寸。容量尚未读取时显示加载状态，不再闪现旧保留期限。扩容申请总额度默认1000 MB。生理参数合成提示改为网页版尚未接入，未启用未经验证的Linux引擎。
- 涉及frontend平台/共享组件/九个模块、ServerPage/ProjectStorage/WebCapacityStatus、AppShell/tokens、VocalTractPage及frontend架构；新增research-upload.test.ts、verify_web_module_uploads.cjs，既有隔离审批脚本显式填写申请额度，更新状态/台账/验收。
- 404项前端测试、类型检查及独立网页构建通过；文档2108文件/127任务零错误，Node语法及差异空白检查通过，既有历史断链单独列出。独立可见Chrome经SSH到真实Linux内测实例验证九模块上传、1000 MB默认值、能力提示和浅深/390px布局，加载完成后核对9件文件与容量，无pageerror或横向溢出。只更新隔离实例静态UI并校验摘要，保留旧资源，未重启API/worker、操作人工账号或替换本地EXE。测试素材内存生成，合成QA退出触发清理。
- M10服务端引擎/用户状态隔离及逐操作科学准入、其他浏览器本轮新增上传复验、最终EXE和公开上线仍未完成。既有30分钟/退出清理和默认账号1GB规则不变。详见[验收](docs/testing/web-launch-foundation.md#2026-10-16-模块内上传与文件管理外观)。

### 2026-10-16 · 网页与扩容监控私有隔离联通

- 启动专用Linux新库和回环API/worker、独立TLS反馈桥，通过压缩SSH隧道提供本机/app/及隔离管理窗口。预览入口支持私有配置及/app/，测试管理身份/证书/数据独立，原官网/反馈服务和主程序EXE保持。
- 网页管理连接失败显示专门提示，列表未加载不显示暂无申请，状态不可用时隐藏额度表单；Windows/Android源码文案同步。固定内测窗口标题，避免收件箱自动刷新覆盖隔离标识。
- 涉及backend/src/ptb_api/server.py、deployment/feedback/server.py、desktop反馈客户端/测试、frontend/src/feedback-admin/WebOperations.vue、Android FeedbackApi.java、tools/feedback-manager/launch_isolated.py、scripts/prepare_web_isolated.py、Start-Web-Isolated-Test.ps1、verify_web_isolated.cjs及verify_web_isolated_bridge.py，以及上线计划/状态/台账和web-launch-foundation验收。
- Linux三类科学/故障、真实HTTP流程和100工作区清理通过；10档80/80成功，p95=2.084秒超门停止增压。Chrome/Edge各6组真实SSH→Linux流程、原生反馈传输审批/留言/实时指标通过，源码Qt普通窗口响应；17桌面、41后台定向、类型检查及独立构建通过。未压缩首次载入慢，SSH压缩后Edge冷载入约2.5秒。测试脚本stdin显式UTF-8；最终用户测试账号恢复1GB，用量与预留归零。
- 无公网部署/推送/现存库迁移/主程序或管理包重建。SMTP认证通过，真实投递、公开容量/HTTPS、其他原生模块与实体平台仍待验。带调试端口的窗口启动被自动审批拒绝，采用普通窗口与真实接口验证，未声称Qt整套点击通过。文档校验2106文件/127任务零错误，语法/diff检查通过。内测单元24小时自动停止，活动测试库及配置保留；已完成的两件合成WAV共299996字节按归属清理并留回执，服务器本轮5件科学验证WAV共155522字节按确切路径/UID清理并留回执，科学报告/准入保留。日志副本仅列清单、不删。详见[内测验收](docs/testing/web-launch-foundation.md#2026-10-16-私有隔离内测入口)。

### 2026-10-16 · 反馈回收站与未读提醒

- 后续兼容修正：用户点击正式服务尚未提供的删除接口得到404，1.1.2却显示泛化服务不可用。1.1.3改为健康接口明确声明conversationTrash及30天策略，客户端先检测能力；旧服务停用删除/恢复/回收站入口并提示更新反馈服务，刷新可发现升级。原生404/405区分缺接口与会话不存在，不将普通故障误作权限/登录失效。新增5项原生映射检查和前端能力测试，56项Python、402项前端/typecheck/契约/UI-data/build通过；最终1.1.3 EXE新旧服务器切换、按钮禁用且无删除请求、原回收站全流程通过，APK构建/lint和两包冻结资源审计通过。单文件候选去除未上线网页版运维依赖，31项候选检查及服务器Linux隔离库复核通过。井井随后明确授权更新，已备份并原子替换正式feedback.py、重启原服务，公网确认回收站/30天能力启用、管理鉴权正常，原5会话/16消息/2图片及schema、身份/会话凭据、配对/邮件偏好摘要均保持。扩容与服务器页面的正式status/requests仍404，配置没有webOperations，当前真实监控仅接在独立Linux内测桥，正式网页版未上线，不能接入隔离数据充当正式数据。

- 收件箱新增删除会话、回收站查看、30天内恢复，到期服务器永久清除消息/图片/来源事件/相关投递记录。会话新留言自动恢复，普通列表/未读/每日提醒排除回收站；确认期间到达新消息拒绝旧删除，重复操作不延长保留期。
- 修复Windows标题栏残留历史新留言数量：依据当前服务器未读状态更新，已读后清除，历史SSE重连不再沿用旧计数。同步托盘工具提示并合并批量事件查询。
- 涉及backend反馈/测试/契约、desktop反馈客户端/桥/管理宿主/测试、frontend收件箱/聊天/草稿/契约、Android桥与构建/验收/说明、计划/台账/状态/验收文档。schema保持，沿用现有维护任务；两包使用独立web-1.1.2输入，保留此前来源与版本显示。
- 已完成51项Python定向及401项前端测试/typecheck/UI-data/契约/build；补强到期后旧管理员回复拒绝后27项后端检查通过。1.1.2最终Windows EXE的删除取消/回收站预览/恢复/30天到期清除/新留言归零/历史提醒不复现验证通过，APK release/lint通过（0错误、2项既有警告），两包10项web资源与冻结输入逐字节一致。正式服务只读5会话/0未读，空列表追溯为另一任务的隔离窗口；已另开正式身份EXE并核实实际页面5会话/0未读，未改真实会话。内部scratch已清理，工程外QA副本保留未重复尝试前轮被策略拒绝的同类删除。正式反馈单文件部署与只读完整性核验已完成，文档2108文件/127任务零错误、UTF-8/JSON/脚本语法及diff检查通过，未在真实会话执行试删除或发信；最初换行SHA校验中止及长连接停止超时后恢复旧服务的过程留诊断，修正后部署成功，服务器备份保留。Android/HyperOS实机、长期运行及正式扩容监控桥未验。详见[验收](docs/testing/feedback-manager-report.md#回收站与未读标题1122026-10-16)。


### 2026-10-16 · 反馈收件箱显示来源与软件版本

- 会话列表、会话头部及每条用户留言显示网页版，或主程序版本与安装版／免安装版；记录随留言保存，升级后不覆盖历史，缺失信息显示未记录。Windows／Android共用界面，收件箱本地构建1.1.1（Android versionCode 4）。
- 涉及backend反馈服务/定向测试、desktop反馈客户端/桥/host与测试、frontend反馈类型/界面/测试、官网site.js及网页夹具、tools/feedback-manager构建/验收/使用说明，以及计划、台账、当前状态和验收文档。元数据沿用现有events JSON，同消息事务保存；HTTP头上报兼容旧服务，不迁移schema，不新增依赖。
- 验证：38项Python反馈/桌面检查通过，前端测试、typecheck、contracts、UI-data与build通过；独立Chrome真实网页提交/丢回执重试/来源保存/窄屏通过；最终可见默认GPU Windows EXE的来源标签、回复/图片/草稿/主题/配对/即时事件/托盘/四尺寸通过。Android assembleRelease与lintRelease通过（0错误、2项既有WebView警告），两包私密文件/凭据/许可/头像审计通过，EXE/APK内部web资源逐文件一致；文档校验、UTF-8无BOM、Python语法、台账唯一ID与差异格式检查通过。网页验证修正了历史单版本假设，键盘断言按实际前一页签核验后完整通过。测试scratch已按归属清理，报告和截图保留；本次工程外EXE副本删除被自动审批策略拒绝，保留并记录blocked。
- 未完成范围：来源接收已随本日反馈回收站单文件升级部署正式服务，官网来源头尚未部署，主程序最终EXE未重建，Android/HyperOS实机及长期后台未验。旧版主程序没有上报版本，旧记录无法自动补齐。详见[验收](docs/testing/feedback-manager-report.md#来源与版本显示1112026-10-16)。


### 2026-10-16 · 网页上线准备、反馈管理端与公开统计

- 补充scripts/inventory_web_stats_copies.py只读清单生成器，固定六件统计测试副本，列绝对路径/用途/字节/SHA256/保留项并检查联接，输出output/maintenance/web-stats-copy-review.json及.md供外部AI核验。本机执行核到6件281171字节、5件保护证据，未删除；生产/app/和新管理status只读核查均404。新运维页的泛化错误及未加载空列表提示记录为待修正，不把当前页面视为生产接通。

- 网页增加8/24普通、4/16恢复通道的有界HTTP准入，适配同域名/app/及验证/找回邮件路径；Nginx模板保留官网与反馈，公网禁用内部管理接口。
- WebOperations/feedback_web_ops复用容量事务与管理员设备认证，管理EXE/APK1.1.0支持扩容改批/留言、常规额度及CPU/内存/磁盘/在线/队列监控。修复多根组件v-show无效造成的监控/反馈堆叠，压缩头部和指标卡片，回复框保留、草稿不丢。修改backend、P15/feedback部署模板、frontend反馈管理及desktop/Android桥接、构建与验证脚本，科学核心不变。
- 官网生成器、site.js/css、匿名统计采集器及Nginx计数规则增加四个计数/四图。370个历史点由服务器匿名日志恢复，Star和网页使用不补造历史，稀疏样本保留原采样时间。
- 38网页边界、29管理员/反馈、9桌面、13真实回环/工作区、5统计、400前端及类型/契约检查通过；本机10档80/80、25档9%429停止。最终Windows可见默认GPU的回复/图片/草稿/配对/托盘/审批及1280×720至390×600布局通过，新APK release/lint及两包内容审计通过。官网四图独立Chrome四宽度/刷新/缺失/无JS通过。详细证据见docs/testing/web-launch-foundation.md和website-redesign.md，台账、状态、计划与架构同步。
- 统计验证原始日志副本清理被自动审批拒绝，未删除/重试，回执与临时副本保留；管理成品QA进程已退出，工程外专用副本暂留。
- 未更新生产官网/反馈/Nginx/私有配置/现存库，未推送或重建科研主EXE；最新Linux准入/监控、真实SMTP/HTTPS、生产管理桥接及Android/HyperOS/macOS待验。

### 2026-10-16 · 论文语谱图重建与随文播放规划

- 按用户要求新增详细实施规划，覆盖授权样本与标注、可恢复手动流程、小模型检测、PDF文字/OCR坐标读取、几何精裁、批量取消/重试及离线分发六阶段，列出代码位置、验收目标、命令与参考工作量。
- 新增提议ADR，说明阅读器音频覆盖层、独立持久工程、现有科学任务复用、字段证据与人工覆盖、修订失效和CPU基础能力的取舍。区分图上时间与音频时长、四角与曲页网格、用户成果与临时缓存，保留既有科学默认值。
- 涉及 `docs/plans/2026-10-16-paper-spectrogram-audio.md`、`docs/decisions/ADR-paper-spectrogram-audio.md`、ADR索引、文档导航、当前状态、任务台账及本记录。功能与六阶段均planned，仅交付规划，不实施业务代码、训练、迁移、构建或发布；同期任务改动保留。
- 验证：当前源码与研究记录只读核对完成；Windows既有m14环境运行`scripts/validate_docs.py`零错误，7份本次文档UTF-8无BOM、台账JSON、链接与定向差异检查通过，历史归档断链仍单列。仅文档检查，功能、模型、Qt、最终EXE与跨平台未验。

### 2026-10-16 · 网页直达工作台、文件空间与服务器状态

- 登录和刷新直接进入默认项目工作台，服务端在既有事务中取得或创建项目，改名保持身份、多页面并发不重复创建。保留可选“文件与空间”入口，下载/删除/容量前置，补充上传与项目分组折叠，文件和任务分开显示；紧凑弹窗适配一屏与窄窗口，打开/关闭保持工作台。退出与最后心跳后30分钟清理规则不变。
- 登录后展示运行/排队任务、后台配置槽数及可取得的CPU/内存汇总，繁忙时提示等待。队列同快照统计、服务端5秒缓存、页面30秒刷新；未知指标明确显示暂不可用，不把槽数或突发容量结果解释成最大在线人数。
- 真实流程发现并修复LPC提交返回后、刷新任务列表期间取消遗漏：保留本次返回的任务ID供取消使用，重试同步处理，科研配置与算法不变。涉及ServerPage/ProjectStorage/ProjectJobs/WebCapacityStatus/AppShell、LpcSpectrumPage、workspaces/web_status/main、生成契约、定向后端/浏览器脚本及架构、需求、计划、台账和验收文档。
- 400项前端、typecheck/独立build、契约/UI数据检查通过，独立Chrome/Edge各12组浅深/宽窄入口和弹窗检查通过，状态/容量/默认项目9项通过。修复后真实Chrome/Edge各8组计算/恢复/退出流程和托管入口共3项通过，科学结果回读及退出数据/额度清空通过，scratch清理deleted；文档2091文件/122任务零错误，详见docs/testing/web-launch-foundation.md。本次新监控没有部署Linux或公网；macOS、Qt和最终EXE未验，现有EXE与桌面dist未覆盖，未推送GitHub。

### 2026-10-16 · 网页账号界面、可调容量与隔离Linux验证

- 网页显示按账号去重的在线人数、已用/任务预留/剩余额度，默认1 GB，可由管理员调整全站默认或单账号。单输入文件暂限100 MB，具体操作沿用更小限制；扩容不提高单任务上限。
- 申请支持当日、7天、30天，审批可改额度/期限并留言；到期恢复个人常规额度或当前全站默认，已接受的预留可完成，超额拦住新写入，退出/断线30分钟规则保持。个人不足20%及全站空间接近预留底线时提示下载和清理。新增010迁移、web_capacity服务、私有管理CLI和WebCapacityStatus，共用存储与生成契约。
- 登录/项目页改为官网相近的奶油白、淡紫与黄色风格，文件管理前置、改名折叠。account-web.css限定账号页；AppShell网页关闭草稿和ProjectStorage删除确认使用ModalDialog的440px紧凑布局，容量弹窗640px并适配窄屏，桌面默认样式保持。相关界面/生命周期检查更新tests/e2e/web-launch.cjs和verify_web_launch_ui.py。
- 按用户授权安装专用PostgreSQL16（8件新包、0升级）、创建ptb-staging与Unix socket新库，三类Linux科学/故障回收及HTTP注册-上传-计算-下载-退出通过。verify_web_linux.py复用既有科学与硬限制；verify_p11_task_flow.py原生故障用例改为明确native_required及现行错误码，不改变算法默认行为。流测试补发浏览器已有的portable字体快照。10用户突发0%错误/p95 1.464秒，25档21.5%错误/p95 5.010秒，停止50/100增压；100工作区清理p95 0.083秒。Nginx及既有反馈主PID保持，官网/反馈健康正常。
- 按明确清理要求删除服务器6件3.0.0/3.0.1旧成品和3件孤立上传残片，最新3.0.2三件成品及当前组件保留，摘要前后保持。实际可用空间增加4,474,179,584字节，清理后约40.18 GB可用，后续环境安装仍会占用。详细回执保存在专用验证记录。
- 最新限时扩容真实PG5项、工作区/队列8项、桌面/存储兼容28项、真实Chrome/Edge整链路及申请改批留言2项通过；400项前端、类型/构建、独立Chrome/Edge各11组浅深/宽窄页面检查通过。测试API/worker/PG已停止，合成数据库/资产/科学WAV及两端已用传输归档已清理（本机归档700,156,476字节），环境与报告保留，详见docs/testing/web-launch-foundation.md。管理EXE/APK审批/监控、生产HTTPS/真实邮件/macOS及25档失败后的准入仍待完成。没有公开网页部署、现存库迁移、主程序EXE重建或新GitHub推送。


### 2026-10-16 · 网页服务器计算整链路与容量边界

- Windows独立Chrome/Edge通过真实注册验证、上传、LPC/EGG/参数估计、原生计算子进程、结果回读/下载、幂等重放、排队取消、断线重连、刷新和退出清理；继续共用AppShell与科学核心。邮箱仍为本机捕获，未发送真实邮件。
- 托管工作区增加每账号8个、全站128个未结束任务保护，包含批次预留子任务，满额返回429/Retry-After及可执行提示。只读工作区鉴权不再持有文件写锁，实际读写/发布仍复查有效期。server预览新增显式worker生命周期和REAPER配置，网页单槽；桌面默认、科学算法及既有EXE保持。
- 本机突发阶梯最终10档80请求全成功/p95 1.738秒；25档16%失败/p95 2.358秒触发停止，50/100未执行。100合成工作区依次关闭清理p95 0.267秒。结果不能作为2核Linux服务器容量承诺。
- 涉及`backend/src/ptb_api/server.py`、`workspaces.py`、`main.py`，worker store/files/LPC/EGG/batches，`frontend/src/platform/research.ts`，三个真实PG/计算/容量测试与浏览器脚本，以及架构、上线计划、验收、当前状态、台账。本轮只读核查用户指定Ubuntu服务器，现有官网/反馈保持，Linux隔离实例的系统依赖、用户、目录和新库提案已准备，尚未实施。
- Windows Chrome155/Edge155各7组真实流程、PG队列竞争/批次预留/满额、容量停止门、前端400项/typecheck/build/生成契约/UI数据通过；最终后端234项通过（2条现有警告），实际托管预览入口1项、容量停止门1项另通过；源码入口CheckOnly通过，文档2084文件/119任务零错误、36处既有归档失效链接保持，diff无空白错误，本轮scratch清理回执均deleted。独立构建未覆盖`frontend/dist`。最终Linux/HTTPS/真实SMTP/macOS/整机容量/Qt/最终EXE未验，没有部署生产、迁移现存库或新增GitHub推送。详见[验收](docs/testing/web-launch-foundation.md)。

### 2026-10-16 · 网页注册与临时工作区首批实施

- 开放注册、邮箱验证与找回密码接入既有账号/CSRF/Argon2id；一次性验证令牌只存摘要，邮箱/IP限流、统一回应、重发失效与密码重置撤销旧会话。008/009增量脚本仅在用户批准的新建隔离PostgreSQL中执行。
- 新增显式启用的临时工作区：每30秒心跳、服务端最后心跳后1800秒到期；退出关闭并取消任务/批次，清理文件与研究历史。刷新/关页不触发删除，同会话标签共享、另一设备隔离。上传、下载和任务发布均检查归属/有效期，物理删除失败保留占用并重试，API预览随资源失效释放。
- 继续使用现有Vue工作台。网页MFA显示Windows桌面下载指引并在后端拒绝推理；M15数据库/锁与M17草稿按网页账号/项目隔离，桌面原键保持。邮箱链接支持同页跳转并清除地址栏令牌。P15宿主加入注册与工作区开关，沿用现有科学核心和资源准入，浏览器科学计算与外接节点仍为后续。
- 涉及backend注册/会话/存储/worker与008/009、frontend账号/AppShell/感知实验、OpenAPI生成契约、P15宿主、定向Python/Chrome测试，以及架构、上线计划、规格、当前状态和台账。完整验收见[首批报告](docs/testing/web-launch-foundation.md)。
- 230项后端/协议/权限/本地模式、真实隔离PG、400项前端/typecheck/契约/build及独立可见Chrome九组检查通过，文档2081文件零错误。新测试scratch已清理；此前旧入口的4组已停止隔离库收尾删除被自动审批拒绝，返回blocked by policy而无更具体原因，保留目录/日志，实际删除0字节。真实SMTP、最终Linux科学任务、容量/故障分位数、macOS/Edge、Qt和最终EXE未验；没有生产部署、现存库迁移、真实发信、重建EXE或新增GitHub推送。网页构建另存验证目录，桌面dist保持。


### 2026-10-16 · 官网完整引用与语谱图教程第一集

- 方法与引用保留四张现有卡片直接展示，下方按后续要求拆为学术引用、软件与代码库引用两个独立折叠列表，沿用桌面公开引用数据，包含55条学术来源、351条软件与代码来源，两组各自搜索和模块筛选，互不影响。支持搜索、按模块筛选、复制引用及无JavaScript阅读，保留引用、链接、署名、许可和改写说明；删除用户指定的论文写作与许可提示句。
- 语谱图转音频教程按钮启用，第一集连接用户指定的 `BV1RuJm6gEWE`，第二集暂列待更新。介绍与第一集共用小电视，切换时替换播放器并同步外链；重复选择不重载，保留全屏和无JS视频入口。按最新要求保持导航及原教程按钮字号。
- 涉及 `scripts/build_website_expansion.py`、`scripts/verify_website.cjs`、`temporary-site/index.html`、`temporary-site/site.css`、`temporary-site/site.js`、网站README、官网验收、当前状态和任务台账。验证目录名增加进程ID，避免同时启动时共用浏览器配置。
- Windows独立Chrome155：406条正文/链接/署名逐项匹配、默认折叠/键盘/搜索/模块/空结果/剪贴板/四宽度/无JS通过；八档导航、五档教程、第一集/待更新第二集、双向切换、单播放器/全屏通过。B站第一集实际起播至1.95秒，readyState=4。HTML生成幂等、JS语法、UI来源数据及定向差异检查通过，文档检查2078文件零错误，10文件UTF-8无BOM及台账JSON有效，浏览器scratch已清理。完整视频、其他浏览器与实体手机未验。井井随后明确授权上线，发布r8402429e5829aa4c成功，公网引用与教程定向检查及实际起播通过；89项HTTPS资源完整大小/SHA一致、两下载HEAD正常，论文目录及Nginx配置字节保持、反馈服务正常。分类拆分已按用户授权直接发布rb2b3aaafb66dd89a，最终公网验证两组归属、独立筛选/复制、键盘/四宽度/无JS通过，89项HTTPS资源大小/SHA一致，两下载HEAD正常，论文目录与反馈服务保持。未重建EXE或推送GitHub。

### 2026-10-16 · GitHub 源码同步与网页版上线需求

- 按用户授权审阅并同步当前 v3 源码至 `origin/main`，使用用户当前代理；包含积累的模块、桌面、官网生成与测试脚本及文档。补齐精确忽略规则，模型权重、官网人像/截图/引用谱图、本机启动器和原有受限素材保留本机。
- 网页版需求更新为开放自助注册、邮箱验证/找回、服务器临时工作区，主动退出立即启动清理、直接关页/断网/崩溃统一最后心跳后30分钟恢复期。补齐退出/刷新/多标签/跨设备/迟到任务与物理清理边界，MFA前后端关闭线上推理并引导实际支持平台的桌面应用。
- 按后续确认原位重写网页版上线计划：首期由服务器科学计算，复用现有Vue工作台和科学核心，18模块按Linux/资源证据安排，先接LPC、EGG、参数估计候选。既有客户端功能保持，新增浏览器科学计算移至上线后优化；Windows/Linux外接电脑仅预留接口，不作为首期依赖。退出及30分钟清理规则保持原文，补服务器独立任务链、网页文件/设备适配、单机排队/预算及故障验收。
- 涉及 `.gitignore`、仓库内容说明及源码同步报告，`docs/requirements.md`、账号规格、网页版计划/ADR、旧计划与部署手册的替代说明、验证策略、当前状态、台账和导航。新增注册、MFA网页限制、服务器计算、网页适配与容量任务，浏览器计算和可选节点移出首期依赖；新增功能均planned。没有实施业务策略、迁移现存库、部署服务、创建Release或上传安装包。
- 上传前检查：前端 397 项测试、类型/契约/UI 数据通过；候选 88 个 Python 与 27 个 JSON 语法通过，凭据模式扫描无命中。前端构建与114项Python定向检查通过（唇形3项用m05环境复验）；文档零错误。架构检查保留5项既有声道静态资源摘要不匹配，完整科学/Qt/EXE/跨平台未重验。官网生成脚本仅清理末尾空行，原始OFL许可行尾空格按原件保留；源码提交37b4d484已推送main，远端回读一致。网页版需求文档与台账的UTF-8、链接、JSON及差异检查通过；新增行为仍未实施。
- 服务器计算方案的后续文档修订：`validate_docs.py`检查2067文件、441来源、119任务，零错误；历史归档36处失效链接维持原记录。退出/1800秒相关需求、会话与清理规格及原策略台账完整比对一致，首期依赖、UTF-8无BOM、JSON和`git diff --check`通过。本轮没有重跑产品测试，未新增服务器、浏览器或跨平台运行证据。

### 2026-10-15 · 语谱图内置预测、参数编辑与 CPU/GPU 推理

- 参数模型改为内置 float32 NumPy 推理，权重303856字节，基础GL与完整流程均可离线预测。先填写时长和频率范围，再点击预测按钮；窗长及dB始终可修改，重建保留手动值。修正手动编辑后回退旧GL时间/dB映射的问题。频率轴仍由用户指定，模型只预测窗长与动态范围。
- 算法显示为 Mel 谱 → NAFNet → BigVGAN。Aoki初始化独立为两种算法共用的自动/开启/关闭选项；自动以15ms为分界。整数毫秒窗长、四分之一帧移、GL默认32/上限256、输出RMS0.08/峰值0.95；重建频谱采用输入频率范围及相同像素尺寸，默认输出采样率为频率终点×2。涂鸦画笔按校正图像素设置直径1–200px，支持直接输入，缩放保持实际粗细，旧笔迹快照保留原语义。
- GPU复用用户已有Python，原生选择→依赖/真实CUDA运算/模型兼容性检查→选择GPU；只保存检查通过的解释器身份。CPU组件按需下载并提示耗时。应用源码负责GL及模型适配，已装组件提供环境与权重，避免旧组件覆盖本次参数与初始化设置；参数预测与GL仍在CPU运行。
- 此前本机CPU组件ZIP303736862字节、展开856300543字节的安装证据保留，本次未重新构建。当前修复权重保持第2000步，官网第6000步另属研究结果；正确标定下内置预测与官网数值一致。完整组件公网尚未发布，分发范围仍待核实。按最新要求仅改本地应用模块，不改版本、不打包、不公开上传。
- 涉及core参数/重建/绘图、M09契约与worker、CPU/GPU运行时和桌面桥、模块页面/平台适配、定向测试、来源/说明书/架构/ADR及状态记录，完整清单见M09-NEURAL-PIPELINE台账。
- 按后续要求补齐开源与学术致谢、模块引用及说明书参考资料：Aoki完整书目、加速GL、NAFNet及BigVGAN论文和BibTeX，并单列本项目参数/修复模型及NVIDIA预训练声码器。更新来源覆盖和生成数据，引用格式、来源归属与当前CPU/GPU使用说明同步；没有把论文方法许可套用于本项目权重。3项来源测试、严格说明书验证/生成通过，应用重启与引用UI验证见专项记录。
- 89项Python、28组原Torch对照、浅深Chrome交互、真实CPU/GPU推理与可见默认GPU Qt流程通过，包括离线预测、手动覆盖、256次、原生Python选择/检查及同尺寸导出。类型/契约/UI数据/前端构建、说明书严格校验/生成通过，自有Qt测试scratch已清理。见[专项报告](docs/testing/m09-neural-pipeline.md)。全项目架构检查仍有5项既有声道资源摘要问题，本轮不修改其登记；最终EXE、跨平台和公网完整组件下载未验。

### 2026-10-15 · 论文翻页片头与语谱图重建流程视频

- 新增官网风格的本地视频制作脚本 `scripts/build_creative_video.py`：使用用户提供论文的真实页面制作28秒翻页片头，94秒算法段解释GL、Aoki短时窗脉冲初始化、Mel转换、NAFNet修复及BigVGAN。输出1080p／30fps双视频、字幕、分镜与来源摘要；交付目录另含离线观看页和配音稿。
- 按井井反馈修正翻页透视：纸页向镜头旋转，外缘按透视投影放大，书脊保持固定，扩展绘制边界避免裁切。两段视频仅底部叙述字幕改为楷体，标题、品牌、标签及论文原页字体保持。
- 沿用官网字体、品牌与配色，合成配乐及翻页音效，无旁白。已核对论文原文、线上CSS和当前研究工程连接关系；最终MP4执行完整解码、帧数／时长／编码、音频峰值、动态帧差与场景文字边界检查。详见[视频验证](docs/testing/creative-video-report.md)。未作完整主观视听及跨设备播放验收，未修改模型、应用或官网，未公开上传。


### 2026-10-15 · 官网使用教程与小电视

- 顶栏与阅读目录新增使用教程，小实验前增加同风格的小电视和正在施工中提示。介绍为黄色可用按钮，18个模块名称完整显示并灰色禁用；点击介绍加载用户指定的B站视频，支持全屏及跳转B站。
- 按预览反馈移除更多功能整块提示、选一节文字/箭头及目录底部慢慢逛提示；增加更高层级分隔，按二次预览反馈由波浪星星改为断续淡紫笔迹、浅黄笔刷衬底和手绘声波，教程按钮改为不规则手绘边线、自然宽度和轻微倾斜。多视频分集目录目前仅为建议，尚未实现。
- 新增 `temporary-site/divider-preview.html` 三方案对照页：手绘声波、撕纸边和胶带接缝。井井确认三种全部采用，九个板块按内容搭配；SVG统一维护于构建脚本。主页/对照页生成幂等，三种样式在1440/390/320下的布局、目录及无JS检查通过；对照页不进入生产静态资产。
- 移除正文使用说明与源码及对应目录项，将GitHub入口置于页脚并保留顶栏；大板块分隔剩九处。首页音标漂浮幅度增加、悬停抬升/轻转/明暗反馈，章节与卡片错落进入和适量悬停；离屏/后台暂停装饰动画，减少动态效果与无JS保持可读。部署器保留既有CSP并仅补B站官方播放器frame-src。用户已授权并完成官网发布。
- 涉及 `scripts/build_website_expansion.py`、`scripts/verify_website.cjs`、`deployment/temporary-site/publish.py`、`temporary-site/index.html`、`temporary-site/site.css`、`temporary-site/site.js`、网站README及状态/台账/官网验收记录。
- Windows独立Chrome154：八档导航、五档教程布局、18模块与README一致且禁用、黄色介绍、键盘入口、单次延迟加载iframe、实际全屏进入/退出、无JS外链通过；B站真实视频readyState=4，播放时间推进至1.90秒。九处分隔层级/顺序、三处提示移除及自然宽度按钮检查通过。JS语法、生成幂等、文档、差异与UTF-8检查通过。已发布r4698051b31a01f4e。89项公网完整大小/SHA、两下载HEAD、最终公网教程起播/全屏、八档导航、五档教程/四档动效与页脚、减少动态效果/无JS通过；论文目录保持、反馈服务正常。完整视频、其他浏览器与实体手机未验，主应用/GitHub未改。

### 2026-10-15 · 六图最佳修复模型与整数窗长（官网已发布）

- scripts/build_website_spectrogram_audio.py 增加六图研究导入，更新六段处理后及来源、波形；build_website_expansion.py 显示预测窗长和实际整数窗长。旧处理前保持。
- verify_website.cjs 增加实际取整检查；六图专项verify-1792056304506完整播放、摘要、布局通过，导入/生成幂等。整站旧无JS截图数量断言28与26不符，保留未修。
- 按井井授权已发布 r5f2b493b78bd750e，10项变化、80项原字节保持；配置未改写或重载。公网Chrome154专项 verify-1792057243525 六图12段完整播放、SHA和宽窄布局通过；旧首页已备份，论文目录及反馈服务保持。未改主应用。

### 2026-10-15 · 官网六组前后对比与10ms默认GL

- 按井井最新要求，全部处理前统一10ms Hann/60dB（−60～0dB）的随机相位GL，替代此前20ms中间版，保留256次迭代及固定种子。重新生成六段，新增Lu modal/pressed和知乎例图的对比卡，Lu两例给出载瓦语论文完整引用与DOI。
- 新增三段处理后逐字节复用截图对应的stream-v5预测参数80带NAFNet/BigVGAN输出，原三段处理后及其他19段原字节保持。下一步共六图12段试听，全页31WAV/34播放器，按对衰减播放音量。研究算法仅维护于SpectrogramReconstruction，网站导入器保留逐图预测模型/图像/音频SHA，图源登记同步，不训练或改权重。
- 涉及网站HTML/CSS、构建/导入/浏览器脚本、九段变化或新增WAV、三图与来源/对比清单、第三方来源登记、README/状态/台账/本报告。GPU默认GL/长度/有限/非静音/无削波/脉冲峰数0/原音频身份、环境/迁移通过。本地Chrome154六图12段HTTP SHA与完整播放、八档导航/五档布局/随机说明/音量/无JS通过。最终命名及完整引用版rbe930860a22563bb已发布，本地与公网12段完整播放/名称引用/默认相位/音量/宽窄布局均通过，90项HTTPS完整大小/SHA一致。相对任务开始7改变/9新增/74保持，JS/服务器配置/论文目录/反馈服务保持，配置未重载。导入幂等/三例入口保护/来源UI数据/文档检查通过，见[官网验收](docs/testing/website-redesign.md#六组对比与10ms默认gl2026-10-15)。

### 2026-10-15 · 官网“下一步…”与三图前后试听

- 将“接下来……”改为“下一步…”，导航及正文顺序统一为小实验、方法与引用、常见问题、更新小记、下一步、问题反馈、联系我们。桌面导航字号20px收至18px，收紧按钮间距，1251px以上单行，窄屏保留15–16px。
- 按井井最终要求将流程补为语谱图 → 小模型自动预测窗长/动态范围 → GL → 条件化NAFNet Mel修复 → BigVGAN合成。保留Aoki（2023）论文与DOI，四步卡片及各图预测值同步。固定stream-v4参数模型真实CUDA推理，按完整预测值重生成三段处理后音频，实际GL窗长为348/74/85样本，匹配保留的原10ms/60dB GL对照RMS。图片、三个处理前WAV及其他19段音频原字节保持。局部状态、全页互斥、无JS原生控制沿用。
- 涉及官网HTML/CSS/JS、两个构建脚本、音频来源/对比清单、六段WAV、来源登记、验证脚本、README及状态/台账/官网报告；研究项目原生成入口增加可选参数模型/图例/前端/参考响度，算法继续维护在该项目。CUDA推理预测与截图原记录精确一致，有限/非静音/无削波/长度及RMS、环境/迁移检查通过。井井审查确认后部署r8e4142c002c06805，冻结候选及最终公网Chrome154八档导航/五档介绍/六段HTTP摘要与完整播放通过，81项公网大小/SHA256一致。仅8项静态文件变化、4项新增、69项原字节保持，其他HTML区域一致；旧首页私有备份并原子切换，服务器配置未改写或重载，论文目录/反馈服务保持。deployment/temporary-site/publish.py发布清单补入comparison.json。未推送GitHub、更新权重或启动训练，见[官网验收](docs/testing/website-redesign.md#下一步与三图前后试听2026-10-15)。

### 2026-10-15 · 官网语谱图试听改用训练后 80 带结果

- Smith、levantan、observo 三个按钮逐字节复用五图试听页的 GL → 训练后 80 带修复 → BigVGAN 结果，保留已试听响度及 24 kHz 输出，不重新训练或合成。同步来源、模型摘要、波形与实际处理说明，播放链接带内容摘要，普通旧 GL 生成入口保护已确认导出。
- 涉及 `scripts/build_website_spectrogram_audio.py`、`scripts/build_website_expansion.py`、`scripts/verify_website.cjs`、首页、三段 WAV、两份 provenance、网站 README 及官网报告/当前状态/任务台账。按井井本次明确授权发布，只改变线上三段音频、两份来源及首页对应卡片，其余71项资源保持；本地“接下来……”仍未发布，服务器配置未写入或重载。
- Windows Chrome154 本地、发布候选及最终公网均验证三段完整播放、音频摘要/时长/缓存版本/说明和1280/390布局；77项公网资源大小/SHA256一致，论文目录与反馈服务保持。导入及HTML生成幂等、JS语法、定向差异和文档检查通过。实体手机、其他浏览器和主应用/EXE未验。详见官网验收对应小节，证据位于 `output/validation/website/spectrum-80-20261015/`。

### 2026-10-14 · 官网“接下来……”本地预览

- 在“小实验”后增加“接下来……”导航及阅读目录入口，介绍区位于小实验和常见问题之间。沿用本地完整 ZCOOL KuaiLe 快乐体，展示井井指定的 KeSpeech、LibriSpeech / LibriTTS 训练计划与 U²-Net → 条件化 NAFNet → BigVGAN 流程，说明论文例子及旧文献声音重建的目标。loss 曲线、例子截图与试听等待真实训练成果。
- 涉及 `scripts/build_website_expansion.py`、`temporary-site/index.html`、`temporary-site/site.css`、`temporary-site/README.md`、`scripts/verify_website.cjs` 及官网验收、当前状态、任务台账。保持其他页面内容与媒体素材，只做本地界面供审查，未部署、推送或重建应用。
- Windows Chrome154八档导航及五档介绍区、字体/锚点/目录/响应式/无JS/减少动效通过，截图已核查；重复构建幂等、文档2041文件/110任务零错误、JS语法及定向差异检查通过，详见[官网验收](docs/testing/website-redesign.md#接下来本地预览2026-10-14)。模型训练、音频质量、最终 EXE 和实体手机不属于本次界面验收。

- 2026-10-14 语谱图双前端扩量研究：按用户授权选取本地语音进行约20分钟、说话人互斥的80／100带适配器训练；下载并核验官方BigVGAN v2 24k权重，支持实验图片2–22.05kHz随机上限、线性／对数频率轴及逐例滤波支持度。新增 `scripts/train_m09_corpus_pilot.py`、`scripts/m09_photo_simulation.py`，扩展 `scripts/m09_image_mel.py`、`scripts/m09_mel_network.py`。照片模拟保留几何真值，尚不训练自动识别。正式训练前已交付数据与耗时大纲。准备阶段修复重采样ceil与时长round导致的一帧错位，失败scratch按归属清理；轴标定／帧边界／v2严格加载检查通过，两套各3000步完成，实际训练192.5／234.4秒，测试log-Mel MAE分别1.9835→0.6238、2.0657→0.8068（不同前端不直接横比）。交付12组72路24kHz试听、loss曲线、频率／窗长和照片增强拼图；互斥说话人／2612独立文件摘要、媒体完整性和精确样本数检查通过，临时数组清理回执deleted。PESQ依赖安装因PyPI TLS连接失败而未计算；听感、语音学保真与照片域模型待评估。追加独立种子的纸面污点与黑白脉冲噪点，保存两类噪点mask；后续源窗采样扩展为50%常用5/10/15/20/25/30/40/50ms、50%连续3–50ms，保留小数。新增preview-expanded入口与augmentation-preview-v2照片／窗长拼图，旧配方和权重保留。10000次窗长抽样、14组Hann/Praat长短窗80/100带配对、噪声复现与几何不变检查通过；新增噪声和长窗未用于声学模型重训。随后获准启动独立几何网格小试验，扩展有框/淡框/无框、随机图区、标尺布局、外围框及正负曲页；新增train_m09_geometry_pilot.py和prepare_m09_figure_holdouts.py、几何研究ADR。冻结网页三图及Lu等2025论文两图为独立验证，排除用户误传的calibrated/reconstructed两图，尚未生成这五例新试听。独立几何模型216266参数、873471字节，1500步25.9秒完成，验证选700步；96例合成测试网格误差39.655→21.392px，无折叠，但存在定位裁偏/标尺混入及验证平台期，精度未达到自动音频重建要求。照片/误差曲线已检查，scratch清理deleted；五例外部图未参与训练/选优，末两例按用户最新2022×917无光标截图更新，旧来源摘要留溯源。文档检查2054文件/435来源零错误；未验证真实照片自动定位或新音频。按井井追加要求，将同一实验方案扩为几何/图片到Mel两条独立多架构训练计划，包含U²-Net、CNN、Transformer、状态空间候选，1/10/50–100小时分阶段数据、几何合成配额、组件可选路由、分块训练及长图带上下文推理、选优/误差/试听与GPU测速预算。核对当前64帧训练裁片、整段推理和几何整图缩放；只读抽查KeSpeech首条WAV16kHz及本机RTX5090Laptop24GB、当前CPU版Torch。新计划未开始训练、未安装GPU环境、未实现分块推理。根据用户纠正，核对现有Conda pytorch_5090：torch2.10.0.dev20250930+cu128可调用5090，GPU矩阵前后向有限值通过；方案改为直接复用，不另建环境。主训练脚本仍待增加device参数，未把环境激活等同于GPU训练完成。具体范围见声码器评估报告及台账，KeSpeech留E盘后续按需读取。同日按用户指定，将13个研究Python脚本及详细训练/几何方案迁入桌面个人项目 SpectrogramReconstruction，仅用于训练研究；引用既有权重/语料/历史输出，配置E盘新运行路径并复用既有Conda，不建立venv。旧方案保留跳转，来源使用位置、台账和当前状态同步；迁移验证见评估报告。主应用／组件／发布未改变。

### 2026-10-14 · 语谱图可选 BigVGAN 与更多试听

- 按井井授权新增小样本图片→Mel自训原型：`scripts/m09_mel_network.py` 条件残差U-Net、`scripts/train_m09_image_mel.py` 配对/训练/选模型/固定BigVGAN试听、`docs/plans/2026-10-14-m09-image-mel-prototype.md` 方案。六条现有公开源录音按整文件分为四训练/一英语验证/一粤语测试，Hann与Praat Gaussian各5/10/25ms，共36配对；不读取私人语料，不改主应用。CPU实际训练1200步，验证选800步，119345参数/494254字节；标准前端Mel误差在验证集2.021→0.616，指定粤语1秒5ms为1.962→0.735，仅表征Mel差异，不作听感/大规模泛化结论。交付四组粤语共16路音频与原图/Mel/输出图；补正原图灰度显示，未重训。运行内有限值、分割、样本数等约束通过，用户此前免检指令下未做额外UI/测试/文档检查。同步来源使用位置、评估报告、台账与当前状态，较大语料训练待后续材料。
- 按井井指定仅追加粤语1秒/5ms条件对照一条：图片321×401按明确1秒标定自动生成80×87模型Mel，增加可选Hann平方时间功率汇聚及反射边界，原48组适配默认和结果保留。涉及 `scripts/m09_image_mel.py`、`scripts/evaluate_m09_single_mel.py` 与声码器评估报告/台账/当前状态。CPU合成成功，生成过程约束通过，输出16000样本；依用户免检要求未执行独立测试、UI或文档检查。换窗仍属近似，试听效果待反馈，未修改主应用。
- 比较 Vocos、HiFi-GAN v3 与 BigVGAN base。按井井试听选择接入 BigVGAN，保留现有重建为默认；图片重建/涂鸦可主动选择再合成，音频藏信息保持原始相位。再合成保持原结果采样率与样本数，来源 JSON 记录模型、增益和处理方法。
- 模型与 CPU 运行时独立下载，最终 ZIP 296404057 字节、安装 848216175 字节，不加入主包。复用 MFA 组件下载/校验/自检/原子登记，新增本机身份保护接口、桌面独立下载操作、状态/进度/重试与可选控件；默认任务不导入 Torch，旧快照哈希保持。父任务控制模型进程和取消，模型预算 3 GB。已按本次授权仅上传固定声码器组件，服务器与实际公网下载完整 SHA256 一致；用户本机已安装自检通过。
- 新增六组 4.6–7.2 秒公开例音的原声/现有重建/BigVGAN 及六段响度匹配 A/B，补充普通话、粤语、日语、韩语和两段英语。按追加要求直接并列输入与两种输出的18张带坐标语谱图，可点击大图，共用参考峰值与-30～0色阶；从现存试听PCM分析，音频和输入字节保持，支持仅重绘入口。Chrome18图解码/18音频等时长/1440、800、390显示与无溢出通过，截图已核查，自有scratch清理完成。已知录音生成语谱图的条件单列，例音只作本机试听，不加入服务器、官网、组件或 GitHub。
- 后续实验默认输入0–5000Hz。增加六种既有例音的长段/活跃1秒及Hann5/10/25ms共36组，另有真实Praat Gaussian5/10ms、PSD/预加重/压缩图片的12组，共48组。全部96次GL/再合成任务非静音/有限/等长；原三列144图/144逻辑试听和筛选/宽窄Chrome通过。新增scripts/evaluate_m09_paper_conditions.py、评估环境Parselmouth0.4.7锁与隐藏来源登记，纯谱指标只用于结构比较。用户认为较长窗听感更好、GL和再合成接近，继续保留GL默认。
- 按用户追加要求，scripts/m09_image_mel.py与evaluate_m09_direct_mel.py直接从同48张图估计模型Mel，图片能量Parseval定幅、显式功率/幅度灰度及预加重反算、5kHz以上补零，完全绕过GL生成Mel。48段直接路线及实际Mel数组已交付，试听页第四列与Mel详情补齐，四路展示副本统一响度，原输入/生成音频保留。计算内约束已通过；按井井最新“无需检查”跳过第四列浏览器/文档/差异复核，原三列证据不冒充四列验收。产品仍为原再合成路线，未重打包或发布。范围、结果与免测同步报告/台账/当前状态。
- 涉及 spec2wav 请求/任务/子进程与错误、vocoder_child/catalog/components、本机组件 API、共用 mfa/components、桌面 host/local_service/task_bridge、前端 Spec2WavPage 与 research/desktop 端口、生成契约/来源、评估/构建/真实任务脚本与定向测试、依赖锁/来源覆盖、模块 README/说明书工程、后端架构/协议说明/计划/来源映射及[验收报告](docs/testing/m09-neural-vocoder-evaluation.md)、当前状态和台账。scripts/build_v3_local_preview.py 显式排除组件 runner/Torch/TorchAudio，防止未来开发环境安装后扩大主包。保留同期未提交差异。
- Windows 当前源码：34 后端、397 前端、4 项现有打包缓存回归、构建 CLI、类型/契约/UI 数据/前端构建、strict 说明书校验与 software 构建通过；独立 Chrome 浅深/缺失/下载失败重试/默认保留/显式模型/宽窄通过。真实最终组件迁移自检、三图六路有界任务与取消、六组18路输出长度及非静音通过。文档2042文件/431来源/110任务零错误，定向差异检查通过。架构检查保留同期 M10 五项资源 hash 差异。自有 scratch 清理完成，初版组件缓存与失败试听副本的额外删除被自动审批拦截，保留。Qt 真实下载、最终 EXE、实体设备和其他平台未验，未重打或发布主应用、未推送源码。

### 2026-10-13 · 官网3.0.2版本、更新小记与下载同步

- 官网顶端版本与免安装／安装版下载链接统一为3.0.2，文件大小提示及downloads.json同步实际字节和摘要。默认更新小记原样采用已确认的release/notes/3.0.2.md，保留3.0.1和3.0.0的鼠标／键盘切换。
- 涉及temporary-site/index.html、assets/downloads.json、assets/releases/v3.0.2.json、README.md、scripts/verify_website.cjs及官网验收、当前状态与台账。沿用既有静态发布器，本次仅页面及两份JSON发生变化，其他74项资源字节保持，无配置改写或服务重载。
- 先按用户要求暂停，待新版上传完成后获明确恢复授权。服务器两EXE完整SHA256核对及两个公网HEAD通过，确认稿与发布清单notes一致；发布r6a934e4e286065db，77项资源及首页HTTPS大小／摘要一致，论文目录与反馈服务保持。
- Windows独立Chrome154本地及最终公网通过1600/800/390/320宽度、顶端版本、双下载链接／文件名／大小、三个版本切换、Markdown正文／源摘要及无JavaScript显示，页面错误和失败请求均为空；定向截图已目视检查。证据output/validation/website/verify-1791905405111/report.json、output/validation/website/verify-1791905709626/report.json与output/validation/website/version-302-20261013。下载按钮转移用拦截夹具检查文件名，公网HEAD与服务器完整哈希另外核验，不重复下载半GB安装包。文档校验2031文件／427来源／110任务，errors为空；定向git diff --check通过。实体手机和其他浏览器未验，本次未重建应用或推送源码。


### 2026-10-13 · 官网背景四图与更多功能顺序

- 换张背景改用用户最新四张原图，按2、1、3、4从前到后错落堆叠，逐张可查看原图。更多功能六点与两行文字整体移到背景之后、小实验之前。
- 涉及 `scripts/build_website_expansion.py`、`scripts/verify_website.cjs`、`temporary-site/index.html`、`temporary-site/site.css`、`temporary-site/assets/screens/custom-background-*.png`、`temporary-site/assets/downloads.json`、`temporary-site/README.md`、`docs/testing/website-redesign.md`、`docs/project-status.md`、`docs/plans/task-ledger.json`。下载预检识别服务器同版换包后只读重核两EXE摘要，同步官网元数据。保留此前Hi, this is Steve Jobs.文字修订并一起部署。
- 本地verify-1791873092916与公网verify-1791873435957通过1600/800/390/320宽度、四图叠层/原图查看、更多功能位置、无JS顺序及无横向溢出。r9cd63448bcea7d8e已上线，76资源HTTPS大小/SHA一致，22WAV保持，论文/反馈保持，nginx不变。构建重复生成最终一致，文档验证2011文件/427来源/104任务无错误，定向差异检查通过；首次迁移空行及公网图片等待不足已复核修正，不生成长图。Safari/Firefox、实体手机和EXE未验。


### 2026-10-13 · 官网语谱图试听文字

- 第一张语谱图的试听说明补上用户确认的 `Hi, this is Steve Jobs.`，同步生成脚本、图例清单和本地网页。未重建音频或改图。
- 核对 Chappell（2021）原文：第225页将 observo 的实际发音记为 `[ok.séɹ.βos]`，图7.3位于第226页；第227–228页以 las olas 的 `[la.ʔó.las]` 说明喉塞音，图7.4图注为 Levantan las olas。两处网页词形保持。
- 涉及 `scripts/build_website_spectrogram_audio.py`、`temporary-site/assets/spectrogram-examples/provenance.json`、`temporary-site/index.html` 及状态/台账/验收记录。HTML生成幂等、31个WAV/PNG摘要不变、独立Chrome桌面1280/窄屏390显示与无横向溢出检查通过。文档检查结果见官网验收记录；本次未部署。

## 3.1.3 · 2026-11-03

- 本机安装收尾：旧3.1.1静默卸载、新3.1.3静默安装成功；程序摘要/元数据/注册表与正式成品一致，1503个用户数据文件共823746290字节恢复后摘要核验通过，未打开应用。同步发行验收、当前状态及任务台账，私有备份保留本机。

### 最终冻结与发布

- 公网三语57组布局、实际音频/无JS与12组下载/频道/API/GitHub核验通过。官网冷加载首轮因既有大图网络传输超时，补记请求诊断、规范根URL并分开网络完整加载与UI时限；文件全摘要一致，最终全部导航低于30秒。GitHub源码与v3.1.3标签同步，三项远端检查通过。官方脚本清理6处旧成品/构建，10处未完成历史目录保留。

- 已发布 Windows 3.1.3、网页版、三语官网和英日独立说明书下载，GitHub 源码及版本同步完成。最终构建173747-ea5da0，三文件均小于500,000,000字节，具体摘要见发行验收。井井修改后的说明全文保持批准字节，GitHub与自动更新使用同文案。
- 最终 EXE 的16阶段检查、19模块×3语、英日整本说明书导入及离线重开通过；首次完整说明书重开曾出现一张图片加载超时，保留失败。未改应用字节、未放宽断言，完整复验通过，同一英文M01章节再经三次独立进程重开逐图及媒体解码通过。该首次超时未稳定复现，不能声称根因已修复。
- 同步README、版本文件、三语官网维护源/翻译/生成页/下载摘要、测试诊断与台账/状态/验收。Windows16阶段、前端876项、最终Web4项、Linux科学9类/只读连接池16次、官网与文档检查通过。Mac未打包，签名未启用；本机旧版更换已按追加授权在发布完成后静默执行。


### 2026-11-03 · 3.1.3 更新说明审阅与发布前复验

- 按井井指定的韶子写作风格编写 `release/notes/3.1.3.md`，涵盖当前未发布的三语界面/离线说明书与代码审查修复。突出 Intensity 约 -5.0309 dB 的变化、无效校正、任务/缓存和网页并发；未将尚未启用的签名或未打包的 Mac 写为已交付。
- 补充真实本机 API 监管 worker 崩溃后重启与继续执行的回归，当前源码合并复验200项通过，新增监管测试修正Windows虚拟环境进程树识别后1项通过。完整前端875项、typecheck、契约/三语一致性通过，真实更新弹窗7组后台显示检查通过。证据与待验项维护于 `docs/testing/code-review-20261102.md`，台账为 RELEASE-3.1.3-REVIEW。
- 发布前真实换账号复验发现旧会话迟到响应可打断下一次登录，已对研究适配器、任务/文件面板增加退出后的失效通知保护，并绑定账户代次。新增迟到错误响应回归；更新弹窗测试隔离外部公告，后台浏览器验证使用明确headless模式，保持原断言。首候选仅保留诊断，重新构建后再验最终字节。
- 11月3日井井修改文案后明确授权上线，批准内容摘要已保存。开始构建3.1.3最终成品与上线前验收，发布状态仍为进行中，未以旧包替代本次成品。

### 2026-11-02—03 · 外部代码审查复核与修复（源码及A5实库回归已验证）

- 修复低采样率频谱越界、历史任务占满容量、排队耗尽预算、worker异常恢复与监管、毒批次快照、进程收尾、元数据墓碑和逐块重写。远程重试保留首次执行截止时间。共享源码覆盖 Windows/macOS/Web，保留同期三语改动。
- 经井井确认，Intensity 使用 20 μPa 参考值，同一非零均方输入降低约 5.0309 dB，数字静音及无效 Iseli 校正返回缺失值，新增计算版本且旧结果仍可读。新增默认关闭的无引用导入副本清理，保护活动任务、待处理批次、存活结果及完整依赖链，不清理来源目录。
- 文件操作移出 GUI 同步通道，预览请求体/上传写入减少阻塞，Web传输隔离准入，修复账号定向锁定、Windows配置ACL检查、标注残锁、EGG跨用户会话驱逐、声道会话锁内等待、空超时提示与隐藏页面轮询。Ed25519验签和离线签名工具按批准方案实现，正式公钥为空，签名保护尚未启用。
- 涉及 backend/src 与 tests、desktop/src 与 tests/pyproject、phonetic_core/src 与 tests、frontend平台/设置/反馈/三语、contracts生成物、release签名工具/README、third_party登记及架构/科研ADR/台账。实际回归：核心定向116项、签名/更新70项、远程与声道53项、边界33项、实际M01/封存2项、EGG冻结基准27项通过（部分重叠），前端21项、类型检查、本地构建与生成一致性通过。完整证据和先前失败原因见[复核记录](docs/testing/code-review-20261102.md)。
- 11月3日按明确授权完成A5：普通I/O共享实例锁并按账户/资产协调，维护/跨资源发布保留独占；认证、工作区、任务和存储复用最多8连接，归还清除事务/session状态，退出排空不另开池绕过上限，逐块鉴权保留。新增postgres_pool.py、storage_concurrency.py、test_storage_concurrency.py和存储ADR，修改storage/account_store/workspaces/main、worker/store/files及配额旧测试。修复成功登录计数清零违反实库约束，改为清除对应临时桶。36项不同PostgreSQL实库用例与26项定向回归通过，8账户上传/80读取复用8连接，跨进程与真实会话撤销验证通过；新测试集群/数据正常清理。
- HNR/CPP与OneDrive未有充分对照证据，未改算法/安全边界。Mac实机、生产PostgreSQL容量和最终安装包未验。未打包、部署、push或迁移现存库。一个含测试联接的scratch清理被工具策略拒绝，按要求保留，未绕过。

### 2026-10-30 · 应用与离线说明书三语（本地交付已验证）

- Windows和网页增加主页/设置中英日切换，默认简体中文，保存本机与账号语言并隔离不同账号。按模块维护字典、编译与原文/译文摘要检查，缺译或原文变更会被标记；错误保留可重译描述，原始文件名、科研数据、引文与第三方名称保持。日文字体映射与固定IPA字体兼容，来源说明71项和原生提示647项接统一词典。Mac同步共享源码，未打包运行。
- 英日说明书各22章/6230文本单元，680张界面图与6张科学导出经实际对应语言重拍/重导出并登记。默认只附中文，外语完整ZIP可本地导入，下载清单当前未公开；支持离线阅读、索引匹配恢复、新译文版本更新和损坏共享媒体补存。缓存按内容摘要和安装版本复用并有界释放，视频翻译按约定暂缓。
- 实际试用修复EGG任务字体快照误入账号参数导致422与刷新失败、桌面Blob图片被过滤、双包索引大于旧64KB后不可读、PDF退出全屏丢失最大化、转写图长标题重叠及多处错误状态切语。索引读写统一有界预算并在提交前检查UTF-8字节，保留旧包和已有参数。默认中文重复图片2组在冻结时编码/存储复用，语言包与科学预览按身份缓存，科学默认值、输入、计算与输出语义保持。
- 涉及frontend的i18n/界面/平台/状态/模块和测试，desktop原生提示/宿主/更新/手册服务与测试，backend偏好与声道错误信封，manual正文/语言包/素材及脚本、资源来源和计划/验收文档。完整前端874项、类型/翻译/资源/架构检查，新增原生双包17项，最终1340实际Web账户/完整手册/Chrome和Edge科学五项，Windows最终EXE16阶段、三语57模块及两语完整21章/正常重开、地图12背景组合均通过。三件成品各小于500000000字节。启动交替对照也通过（旧/新首次就绪中位约41.84/41.77秒，隐藏窗口/软件渲染、OS缓存未清），暖3轮与跨构建复用正常；最终SHA/ZIP载荷/冻结源码与613文件前端回读一致。自有测试运行缓存已清，既有脚本清理12处旧成品/构建/暂存，未识别或不完整目录按规则保留；另3处旧前端输入目录删除被自动审批以`blocked by policy`拒绝，已留回执且未绕过。本地交付完成，未公开发布，外语下载清单仍未激活；实际命令、身份和平台边界见`docs/testing/app-i18n.md`。

---

## 更早版本归档

- 3.1.2（2026-10-26）及更早版本、早期官网维护与历史候选记录见 [docs/archive/CHANGELOG-pre-3.1.3.md](docs/archive/CHANGELOG-pre-3.1.3.md)。
