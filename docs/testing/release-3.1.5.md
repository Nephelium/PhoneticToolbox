# 3.1.5 内容准备与验证

## 2026-11-30 自 3.1.3 起的三语更新说明

[中文正文](../../release/notes/3.1.5.md)、[英文](../../release/notes/3.1.5.en.md)和[日文](../../release/notes/3.1.5.ja.md)是按 11 月 30 日工作树编写的当前审阅稿。三份均为七节工具箱变动、22 条说明，另有一个空的 VoxFigura 标题，供作者单独撰写介绍。发布前还需按最终成品复核收录内容，由作者确认最终文案。11 月 19 日的免安装试用包早于这次修订。

| 核对对象 | 本次依据 |
| --- | --- |
| 版本起点与中间变化 | Git 标签 `v3.1.3`、[3.1.3 正文](../../release/notes/3.1.3.md)、[3.1.4 本地测试版说明](../../release/notes/3.1.4.md)、[变更日志](../../CHANGELOG.md)及其后已实现的工作树差异。涵盖从 3.1.3 直接升级所见的累积变化。 |
| 音标试听、合成与科研口径 | 读取当前音标目录、原音索引和每条录音的可视化文件，核得 655 个入口、290 个可播放入口、261 条原音、198 条有声道动画。声道构型来源、合成范围、谱倾斜单位与旧快照行为见[近期复核](code-review-20261130.md)，科研数值修复见[回归验证](../../tests/architecture/test_scientific_invariants.py)。 |
| 操作与适用范围 | 对照录音、格式转换、语谱图重建、知觉实验、标注、转写、地图及助手的当前入口。桌面 TextGrid 写入目标按当前保存实现核对，重点注明空后缀覆盖。独立模型下载、桌面入口和同期官网改版分别说明。 |
| 三语与显示验证 | 逐节核对三语结构、关键数值与单位，并校验 VoxFigura 节正文为空。更新接口与 Markdown 单元测试 14 项通过。独立 Windows Chrome 逐语测试各 15 项，通过 45 项。每种语言用实际文案覆盖 1920×1080、1440×900、1280×800（150% 缩放）及 560×760 各浅深两种主题，检查标题、条目、滚动首尾、横向溢出及操作按钮。 |

弹窗复用 `frontend/tests/updates-browser.mjs --notes-file <当前语种文件>` 的本地模拟更新渠道，本次运行在既有视口列表追加了 1920×1080。三个回执均核对文件 SHA-256，依次为中文 `check-10afac92-67bf-435c-93bc-4b1ce3eef739`、英文 `check-f8b4d32a-9d00-49e5-820f-c2f6052439d5`、日文 `check-d9de8c1e-0e96-4310-b7f7-652e4cc29907`，位于 `output/validation/updates-ui/`。本次仅改动文档，未构建发行包或改动线上文案。

## 2026-11-17 内容准备（历史稿）

2026-11-17，当前源码按井井要求命名为 3.1.5，API 版本与 LocalTest 阶段保持原值。[中文更新文案](../../release/notes/3.1.5.md)汇总 3.1.3 之后的实际变化，适量参考井韶子写作技能。井井修改中文并要求继续后，已据此完整翻译[英文](../../release/notes/3.1.5.en.md)和[日文](../../release/notes/3.1.5.ja.md)。

按中文稿中的作者备注补入 Chimera 项目链接，删除该备注，规范项目名大小写。核对来源登记 `REF-M10-TENSORTRACT3` 及实际反演实现后，将开头限定为类似 TensorTract3 演示的音频反演功能，避免误称直接集成其模型，三语一致。两个项目链接已实际打开核实。其余保留井井新写的开头和结尾，未恢复旧稿。

按井井对英文自称可读性的反馈，英文开头采用作者第一人称 I，结尾为 let me know，避免读者无法判断 Shaozi 的身份。该项为目标语言的表达适配，中文保留韶子自称。

补充生理参数合成、论文精读正式说明书及对应模块 README，维护章节目录、搜索索引和说明书所对应的软件版本。已有媒体保留，本轮未制作或登记歌曲媒体。现有 3.1.4 安装包及其验收仍属于原成品，本次没有生成 3.1.5 EXE，也没有更新公开频道、官网或 Git 远端。

### 11 月 17 日已执行检查

平台：Windows，本工程 `.venv/m14`、已有 Node/npm 和独立 Chrome 测试配置。

| 检查 | 命令或入口 | 结果与边界 |
| --- | --- | --- |
| 版本同步 | `scripts/sync_versions.py`，随后加 `--check` | 漂移为空，应用、核心、前端及本地包元数据均为 3.1.5 |
| 说明书结构 | `scripts/manual/validate.py --project manual --strict` | 零错误、零警告；不代表全书操作已重新实测 |
| 软件阅读资源 | `scripts/manual/build.py --project manual --output frontend/public/manual --distribution software` | 生成成功，未回写正文或更改素材 |
| 章节读取与渲染 | 使用实际 `content.ts` 和 `ManualDocument.vue` 解析并服务端渲染当前生成的 M10、M18 | 两章分别 36、21 个标题，可检索新增内容，无不支持节点；未新增浏览器版式或 Qt 操作验收 |
| 更新说明与更新接口 | `node --test tests/release-notes.test.ts tests/updates.test.ts` | 14 项通过 |
| 修改后的三语更新弹窗 | 分别以 `release/notes/3.1.5.md`、`3.1.5.en.md`、`3.1.5.ja.md` 运行 `node tests/updates-browser.mjs --notes-file <文件>` | 每份 13 项、合计 39 项通过；每份当前文案覆盖浅深主题各 3 组窗口/缩放，共 18 组。标题、条目、链接、滚动首尾及操作按钮可读，无实际下载或更新；其余检查沿用原 3.1.3 语言切换模拟数据，不冒充 3.1.5 发布渠道验证 |
| 三语完整性 | `output/validation/release-3.1.5-content/release-notes-translations.json` | 各 6 节、23 条、25 处加粗、两处来源链接及小数数值一致，逐条语义核对；未嵌入歌曲或作者备注 |
| 前端 | `npm run typecheck`、`npm run build:workbench` | 通过；构建保留既有大分块提示，未调高阈值或修改应用逻辑 |
| 本地化覆盖盘点 | `scripts/manual/localization.py --project manual --report ...` | 英日说明书正文各 6340 单元、6213 已译，均未完整；正文未补译，与本次已完成的更新说明翻译分开 |
| 文件检查 | 定向 `git diff --check`、UTF-8 无 BOM、JSON 解析 | 通过；保留中文作者修改，新增完整英日文案 |

机器可读结果位于 `output/validation/release-3.1.5-content/`。章节 SSR 首轮完成渲染后因共享 BroadcastChannel 保持进程，已通过本任务 exec 会话停止。随后沿用现有 `manual-reader-render.test.ts` 的 SSR 环境设置复核，正常退出。原中文初稿更新弹窗报告保留在 `output/validation/updates-ui/check-c66e488f-22eb-4feb-940b-8ad0fcd4ef0e/report.json`。

11 月 17 日旧稿的三语弹窗报告分别为 `output/validation/updates-ui/check-8c6f8311-f333-4273-b523-15fc6018629b/report.json`（中文）、`check-627fe311-5fef-445b-a80f-1508cafd1a6f/report.json`（英文自称调整后，13 项通过）、`check-d60834be-aaf7-4360-ab03-f7bd7f7f7b3d/report.json`（日文），后两路径沿用同一 `updates-ui/` 根目录。英文调整前报告 `check-a03cbef3-b5d6-403e-b96f-ee645fb20d77/report.json` 保留为历史。各运行的独立配置与 scratch 均由现有脚本清理，保留回执和截图。已目视核对英文浅色宽窗和日文深色窄窗。

### 11 月 17 日当时的待办（历史）

- 三语更新文案已完整翻译并核对。实际发布前仍须核对本次冻结范围和最终文案，本轮未发布。
- 当时计划等待井井生成最终《人是猫》。应用更新说明需要接入演示媒体，当前更新正文渲染器只处理 Markdown，播放器尚未实现。官网更新正文不嵌入歌曲，替换 `temporary-site/content/home.zh-CN.html` 中 `vocal-tract-demo` 的旧视频及配套说明，届时同步英文、日文与生成页面。
- 内容准备阶段的验证覆盖源码和更新文案。最终 EXE 的独立检查见下节。正式发布前按届时冻结范围核对成品与文案。

## 2026-11-19 Windows x64 免安装试用包

按井井要求快速打包并清理过时安装包。使用现有 `.venv/m14` 执行 `scripts/package_local.py --version 3.1.5 --defer-cleanup`。前两次构建分别为 507,155,775 和 501,482,378 字节，超过 500,000,000 字节上限。两次失败回执分别留在 `output/packaging/PhoneticToolbox-315-20261118-235820-91c422/report.json` 和 `output/packaging/PhoneticToolbox-315-20261119-000746-94394e/report.json`。

内置图标按随包目录指定的裁切区域取用。`k.png`、图标表的印刷标签及退役图案保留在原始工程。紧凑包保留现用图案的原坐标与 3 像素插值边缘，生成无损 WebP，桌面静态资源入口仍识别前端的原图片 URL。原素材合计 23,759,779 字节，冻结图标表合计 9,722,610 字节，压缩入 EXE 前减少 14,037,169 字节。31 个原生图标实际渲染逐像素一致，11 个旧地址的 MIME 类型和回读字节与对应的 WebP 一致。裁切范围、输入和输出摘要见 `output/build-PhoneticToolbox-315-20261119-001415-e8e951/icon-package-selection.json`，持续规则见[图标素材打包条款](../../release/PACKAGING_RULES.md#31-已核实的运行时裁剪边界)。

- 成品 `dist/PhoneticToolbox-315-20261119-001415-e8e951/PhoneticToolbox-windows-x64.exe`，495,822,607 字节，SHA-256 `4927e9833d4da1a795c3e98c0ab2228d4bb1e0eff7a7a636c408360067645758`。
- 冻结源码清单 SHA-256 `a1910b0d6afa6039ccc64bfbc0f481f13a2dbef64c779f3740e2cb8ca91a8a15`。说明书严格检查和阅读资源构建、前端类型、939 项前端测试、界面数据检查、Vite 构建、`release/finalize_compact.py`、`scripts/audit_release_contents.py` 均通过。分发清单确认排除 M11 的 MFA 环境、声学模型和发音词典。科学和宿主归档沿用相同内容，Qt 身份核对通过。运行文件逻辑展开量为 2,057,980,210 字节，其中宿主与科学归档共享 73 个文件、235,559,072 字节。构建日志与静态审计在 `output/packaging/PhoneticToolbox-315-20261119-001415-e8e951/`。
- 最终 EXE 同字节复制到工程外，在仅有 Windows 的 PATH、独立配置和空运行缓存下执行 `node scripts/measure_frozen_startup.mjs <工程外EXE> <独立输出> 1`。预置测试缓存路径，Qt 离屏软件渲染，实际准备科学、宿主和应用三组组件。首页就绪约 60.5 秒，汉字转国际音标模块响应真实输入，退出码 0，启动临时目录为空。证据 `output/validation/release-315/portable-smoke-a6276435/report.json`。这是单轮启动检查。
- `release/cleanup_old_builds.ps1 -KeepBuild <本次成品目录>` 先以 `-PlanOnly` 核对后执行，删除两份旧免安装成品及其两份构建目录，以及较早的一份 3.1.4 安装版与配套更新 ZIP。保留最新的 `output/release-staging/installer-20261117-onset/` 和未完成构建诊断。回执 `dist/PhoneticToolbox-315-20261119-001415-e8e951/cleanup-report.json`。
- 按快速试用范围执行单轮启动与受影响的图标检查。最终 EXE 全模块验收、默认 GPU 可见矩阵、首次缓存选择对话框、启动对照、安装与升级、独立设备和跨平台验证留待正式发行。此批交付为本地 `LocalTest` 免安装成品。
