# PhoneticToolbox 3.2.0 发布验收与上线记录（Windows x64）

- **发布版本**：`3.2.0`（Windows x64，稳定版上线；应用网页版 `/app/` 维持 `3.1.3` 待后续单独升级）
- **冻结构建快照**：`dist/PhoneticToolbox-320-20261206-205444-e3463d/`
- **源码快照 SHA-256**：`8b229e3502d9e7eb97a43956862b324f847dbc32b4d483549d7921eaefb25641`

## 1. 交付产物与校验值

| 产物 | 字节数 | 上限检查（≤ 500,000,000 B） | SHA-256 |
| --- | --- | --- | --- |
| `PhoneticToolbox-windows-x64.exe`（免安装版） | `491,735,732`（491.74 MB） | 通过 | `72385cff07f60d1cbf3a852d619aa0b990a9960687ae9aa69493a62a1b5fedf2` |
| `PhoneticToolbox-3.2.0-windows-x64-setup.exe`（安装版） | `491,477,978`（491.48 MB） | 通过 | `295464031524b47477cf828717135f68fae7bf65bbd809b11425db1f163f2344` |
| `PhoneticToolbox-3.2.0-windows-x64-portable.zip`（更新包） | `491,736,298`（491.74 MB） | 通过 | `e2cc754fa18f5804bd44e117c4a4eb41a8b9d7af5e62bb922bb96ae6116b895f` |

## 2. 本机打包与隔离验收摘要

- **应用全量门禁**：`scripts/run_quality_gate.py --scope app --mode full` **11/11 通过**；`pytest tests/test_frontend_freeze_manual_languages.py` 4/4 通过。
- **打包前静态与体积验收**：`package_local.py` 与 `package_compact.py` 体积及 ZIP CRC 检验通过；打包快照内将 M17 261 条原音转码为 MP3（`-q:a 2`）、语谱图编码为无损 WebP 并压缩大图说明书为 WebP q=85。
- **工程外隔离启动与任务验收**：`release/verify_compact_launch.py` 于 `D:\PTB-Compact-QA-20261006\verify-320-20261206-2110\launch-report.json` 通过（`success: true`，`exitCode: 0`，耗时 `138.359 s`，`developerEnvironmentRemoved: true`，`leftoverBootDirectories: []`），覆盖 11 项托管科学任务、19 个模块与说明书、科学探针、MediaPipe、M10/M16/M17/M13/M15。
- **Qt WebEngine 媒体与界面复核**：M17 通过 `ptbapp://` 实测 MP3 播放（`canPlayMp3: probably`，`readyState: 4`）与无损 WebP 掩码（`481×140`）正常；M10 1600×920 浅深主题实拍确认右侧按钮组齐平且无溢出。

## 3. 公网服务器与三语官网上线回执

- **安装包与自动更新清单**：通过 `deployment/publish_release.py` 发布至 `www.phonetictoolbox.com`（回执 `output/validation/release-320-20261206/publish-plan.receipt.json`）。以下 7 个公开 URL 均实测 `HTTP 200` 且体积/结构一致：
  - `/releases/windows-x64/3.2.0/PhoneticToolbox-windows-x64.exe`
  - `/releases/windows-x64/3.2.0/PhoneticToolbox-3.2.0-windows-x64-setup.exe`
  - `/releases/windows-x64/3.2.0/PhoneticToolbox-3.2.0-windows-x64-portable.zip`
  - `/releases/windows-x64/3.2.0/ptb-release.json`、`SHA256SUMS`
  - `/releases/windows-x64/stable/latest.json`、`preview/latest.json`（均含 `version: "3.2.0"` 与 `zh-CN`/`en`/`ja` 三语 `notesByLocale`）
- **统计收集器与 VoxFigura 数据**：`deployment/temporary-site/collect_stats.py` 单元测试 **20/20 通过**，已发布至 `8.134.196.183`（回执 `output/validation/website/download-stats-2b4a51341aff4a229f74f9b0a47a81a3/deployment.json`，`collector_sha256: 742ee69dc16e4a0abf02133110bef7dbfed0c8475aa91938b25319336505ee64`），并完成 VoxFigura 53 条精确 `starred_at` 历史时间戳回填与 `12/05 07:14` 统一口径下载曲线对齐；公网 `site-stats.json` 与 `voxfigura-stats-history.json`（2,879 点，四指标在全部区间无负跳变、近 48 小时无超过 1800 秒断点）实测正常。
- **三语官网 3.2.0 上线**：官网经 `scripts/build_website_i18n.py --check`、`scripts/check_website_architecture.py`（0 违规，0 死 CSS，`site.js` 44,953 B）与全量官网门禁 `4/4` 后，由 `deployment/temporary-site/publish.py` 原子发布（`release: r64aaeefaf6b07368`，`index_sha256: 550210ffd350a8d1a028e91bbed4a729779036ff031bb47c8e9bb6bd283c385f`，回执 `output/validation/website/website-a186e8968f5e48d180c80e0305487fb0`）。公网 `WEBSITE_ORIGIN=https://www.phonetictoolbox.com/ node scripts/verify_website_languages.cjs` 全面通过，无头 Chromium 实测中文首页 3.2.0 下载链接、稳定版徽章与近 24 小时/近 7 天/全部记录四卡片 9 条统计曲线截图均正常。

## 4. 明确豁免与未验证边界

- **PACKAGING_RULES.md 第 6 节部分豁免（井井于 2026-12-06 明确确认豁免并直接上线）**：本次 3.2.0 未执行中文及超长路径安装/卸载、从 3.1.3 换版覆盖升级、独立显卡机器可见渲染及新旧启动耗时对照。
- **其他未在本版验证范围**：`/app/` 在线版仍为 `3.1.3`（待后续单独部署升级）；macOS、Linux、物理采音摄像头与移动设备端未在本次 3.2.0 复验。
