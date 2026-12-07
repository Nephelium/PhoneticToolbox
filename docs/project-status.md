# 当前实现与后续任务

> M01、M10 与工作台首页于 2026-12-01 核对。M06、M15、M16、M17 核对日期为 2026-11-30。其余条目沿用各自验收日期。本页维护当前状态、核心证据与活跃任务。历史见[旧状态快照](archive/project-status-history-20261119.md)、[更新记录](../CHANGELOG.md)和[早期更新归档](archive/CHANGELOG-pre-3.1.3.md)，任务见[台账](plans/task-ledger.json)。

## 当前版本与成品快照（3.1.3 – 3.2.0）

- **3.2.0 已公开正式版（Windows x64、三语官网与 GitHub Release，2026-12-06；2026-12-07 将 VoxFigura 外链切换为官网直达）**：基于冻结快照 `dist/PhoneticToolbox-320-20261206-205444-e3463d`（源码 SHA-256 `8b229e3502...`）构建并上线免安装 EXE（`491,735,732` B）、安装版 EXE（`491,477,978` B）与更新 ZIP（`491,736,298` B）全部低于 500 MB 上限；已完成本机应用门禁 11/11、隔离启动验收 `verify_compact_launch.py`（`138.359 s` 退出码 0）、Qt WebEngine M17 MP3/WebP 实测，以及 VoxFigura 四卡 9 曲线与 53 条真实 Star 历史回填。2026-12-07 按井井最新要求将公告（`cdd25244...`）、三语 `3.2.0` 更新说明、官网 `r106eea7ece5e0d6f` 弹窗与更新小记、`stable`/`preview` 自动更新清单与 GitHub `v3.2.0` 正文中的知乎黑客松链接统一替换为 `https://www.phonetictoolbox.com/voxfigura/`（全量门禁 15/15 及公网三语验证通过；不可变归档路径 `3.2.0/ptb-release.json` 依 `publish_release.py` 规则保持不变），并保留 `voxfigura-1-0-0-launched` 与 `ptb-voxfigura-popup-seen-v1` 确保已弹窗用户不再重复弹窗。按井井授权豁免 `PACKAGING_RULES.md` 第 6 节长路径安装卸载/换版/GPU 对照；在线版 `/app/` 维持 `3.1.3` 待后续单独升级。见 [3.2.0 发布记录](testing/release-3.2.0.md) · [中文更新说明](../release/notes/3.2.0.md) · [版本记录](../CHANGELOG.md)
- **3.2.0 打包与修复亮点（2026-12-06）**：应用/核心/前端统一升级至 `3.2.0`；确认 M17 同步 VoxFigura `2026-12-05` 调优的 145 条声道轨迹，并在打包快照内将 261 条原音编为 MP3（`-q:a 2`）及无损 WebP 语谱图；M10 「前往 VoxFigura ↗」移入右侧控制顶栏与「帮助」「方法与引用」齐平；修复 M16 新建正式工程无任务时「保存 / 批量导出」隐藏问题。
- **3.1.5 历史检查与阶段记录（2026-12-05）**：保留 `release/notes/3.1.5{,.en,.ja}.md` 与 `docs/testing/release-3.1.5.md` 作为阶段验收档案，原 3.1.5 汇总改动已并入 3.2.0。 · [三语验收](testing/release-3.1.5.md)
- **3.1.3 已公开正式版（2026-11-03）**：Windows 3.1.3、网页版、三语官网与英日离线说明书下载包均已同步上线并完成三语与 GitHub `v3.1.3` 同步；同期外部代码审查修复（含 Intensity 20 μPa 参考值、并发连接池、账号代次保护）已合入。见 [3.1.3 审查复核](testing/code-review-20261102.md) 与 [三语验收](testing/app-i18n.md)。
- **代码审查与工程治理（2026-11-18 – 19，已完成源码级闭环）**：基于 [工作台与科研代码审查](testing/code-review-20261118.md) 及官网二次深审，完成 Wave 0 工作区清理（释放仓内 67.85 GiB 与 `%TEMP%` 99.60 MB，迁入 `resources/research/reaper.exe`，升级根 `pyproject.toml` 至 `3.1.5`，归档 325 份历史脚本与旧记录）、Wave 1 [最高级别工程规范](development/ENGINEERING_CONSTITUTION.md) 及双端自动化门禁建立（`modules.json` 单一源、`check_architecture.py`、`check_website_architecture.py`、`run_quality_gate.py`）、Wave 2 工作台与官网全量修复重整（科学 S1–S13、后端桌面 R1–R14/C10、前端 U1–U7/C1–C9、官网三端 UI/性能/无障碍与 `publish.build()` 干跑验证）以及 Wave 3 基线压零收紧，全量统一门禁 15/15 与独立只读复核通过。Qt 交互 UI 与基于当前源码重打 3.1.5 发行包待后续执行。

## 3.1.3 – 3.1.5 源码重点演进

- **M10 生理参数合成**保留 JD2/W02 二维和三维构形、IPA 套装、器官与声源调节、单构形试听。JD2 的 28 个元音与 5 个边近音采用参考 VoxFigura 校准的默认构型。动态序列、编曲、多轨与录音反演转至 VoxFigura。
- **M09 / M18 语谱图重建与论文精读**：共用最新 RGB ConvNeXt V2 Atto（3584 步，按需下载）参数预测与「幅度修复 → Aoki GL → Mel → NAFNet → BigVGAN」完整级联；论文精读接入 5783 步本地定位模型、视觉 API 高清四角核对、独立播放/参数入口与批注导出。见 [共享模型与级联](testing/shared-model-runtime.md)、[RGB 参数预测](testing/m09-rgb-parameters.md)、[论文定位器](testing/m18-local-locator.md)。
- **三语工作台、桌面助手与公共交互**：支持中/英/日三语界面与英日离线说明书导入；桌面图文助手支持连续发送、原位重试、工作台截图与自定义悬浮图标/聊天壁纸；侧栏与公共控件遵循无外圈轮廓规则。见 [三语验收](testing/app-i18n.md)、[助手与 M01 顶栏](testing/m01-assistant-ui.md)。
- **网页版、官网与反馈工具**：网页版（`/app/`）面向小规模公测开放，浏览器优先承担 M14/M04/M06 短任务与 M15/M17/M13 客户端流程，长任务与原生操作走同源 API + Linux 科学执行器；三语官网已于 2026-11-20 完成第三轮精修并原子上线 `ra4bee50e05ec536d`（长文两端对齐、#next-ipa 大视频下置、移除五路按钮改悬停、卡片与全站微动效、紧凑反馈表、#faq 整体折叠至文末；Hero 装入桌面真声《你们是几位.wav》`R2` `920×860` 高窄带谐波语谱图、`B6` 珍珠琉璃白卡 M10 内法线舌带与温和 `[u]` 唇形的 W02 静音二维声道、官网 `vowel-{a,i,u}.wav` 实测 SVG 波形并移除橙/黄装饰笔触，本地官网 4/4 全门禁、架构基线、动效、音频基线、公网 HTTPS 字节回读与线上三语只读检验全部通过；仅 Git 推送范围与跨浏览器/实体手机待确认）。独立反馈收件箱（1.1.3 Windows/Android）保留于 `output/feedback-manager/1.1.3`。见 [网页版验收](testing/web-private-repair.md)、[官网验收](testing/website-redesign.md)、[反馈工具验收](testing/feedback-manager-report.md)。

## 19 模块当前实现与核心证据

| 模块 | 当前主能力 | 核心证据与待补边界 |
| --- | --- | --- |
| M01 参数估计 | 批量/勾选声学参数估计、TextGrid 切分、REAPER/Praat F0、XLSX/SQLite 导出 | [R4](testing/2026-10-04-m01-r4-report.md)、[助手与顶栏](testing/m01-assistant-ui.md)。斜率按实际 DFT 频点拟合，全零分析窗按[缺失值决定](decisions/ADR-M01-zero-spectrum.md)处理。 |
| M02 参数显示 | 参数表读取、轨迹/选区、连续标注合并与 PNG/SVG 导出 | [连续标注验收](testing/m02-annotations-report.md)；待补最终 EXE/跨平台复验 |
| M03 EGG 分析 | 四图与微观联动、Praat/REAPER 共用 F0 上下限、逆滤波、30 分钟长文件与大 CSV | [R8](testing/2026-10-10-m03-r8-report.md)；方法缓存已有独立分支，交互往返切换仍待复验 |
| M04 LPC 谱图 | 分析声道选择、FFT 参考叠加、范围控制与 PNG 导出 | [声道与参考频谱](testing/m04-channel-reference.md) |
| M05 唇形提取 | 多视频离线批量分析、同步回放、偏移与 1080p/网格 MP4/GIF 导出 | [批量与导出](testing/m05-offline-batch-report.md)；实机同步另验 |
| M06 声学参数合成 | Klatt 合成、参数提取与连续统；已校正事件时序与谐波谱倾斜（dB/kHz） | [六项修复](testing/m06-r6-review-fixes.md) |
| M07 发声类型合成 | 源信号/F0/发声连续统、逐段播放高亮与导图 | [R3](testing/2026-10-05-m07-r3-report.md)、[尺寸稳定](testing/m07-resize-stability.md) |
| M08 变速变调 | 音高/时长变换、历史对比与批量导出 | [R2](testing/2026-10-05-m08-r2-report.md) |
| M09 语谱图转音频 | 四点校正、反相/涂鸦、原音语谱编辑、RGB 参数预测与完整级联重建 | [神经管线](testing/m09-neural-pipeline.md)、[RGB 参数](testing/m09-rgb-parameters.md)、[共享级联](testing/shared-model-runtime.md)；待修禁用态焦点外框 |
| M10 生理参数合成 | JD2/W02 四模型、构形套装、单构形调节与试听 | [剪辑验收](testing/m10-duet-editor.md)、[声学校准](testing/m10-vowel-calibration.md)、[MV 验收](testing/m10-cat-mv.md) |
| M11 MFA 自动标注 | 外部 MFA 3.3.8 组件接入、词典/模型检查与 TextGrid 对齐（主包不捆绑 MFA） | [独立组件交付](testing/2026-10-11-m11-component-delivery.md) |
| M12 TextGrid 标注 | 三层区间/点层编辑、吸附/关联、浮动音标键盘与词表保存 | [三层与键盘](testing/m12-three-tiers-keyboard.md) |
| M13 汉字转国际音标 | 内置/自定义字表、调值映射、儿化多音、草稿与 PNG 排版导出 | [自定义字表](testing/m13-custom-tables.md)、[PNG 背景](testing/m13-png-background.md) |
| M14 音系归纳 | 四步导入、声韵调编辑、Word 式双栏预览与 DOCX/XLSX/JSON 导出 | [R2 排版与性能](testing/m14-layout-and-preview-report.md) |
| M15 感知实验 | 纯客户端运行器、全程键盘、计时、问卷、RT/准确率分析与导出 | [键盘与分析](testing/2026-10-19-m15-keyboard-analysis.md) |
| M16 录音 | 免建工程自由录音与最后一条 WAV 保存，同设备多道采集、剪辑与工程导出 | [R4 与修复](testing/2026-10-04-m16-r4-report.md) |
| M17 国际音标表Plus | 655 个输入入口，VoxFigura 原始录音离线播放、波形、语谱图与录音反演声道构型 | [悬停与清化圈](testing/m17-hover-and-all-view-report.md) |
| M18 语音学论文精读 | 推荐/个人分库、三类 PDF 阅读、批注、5783 步定位与语谱图批量合成 | [本地定位器与级联](testing/m18-local-locator.md)、[栏目管理](testing/m18-notice-report.md) |
| M19 语言地图 | 方言点分布/相似性/语言现象、多图全屏、背景图透明叠加与 SVG/PNG 导出 | [M19 验收](testing/m19-geolinguistics.md)、[3.1.2 背景修复](testing/release-3.1.2.md) |

## 后续重点任务清单

| 优先级 | 主题 | 目标与边界 |
| --- | --- | --- |
| P0 / 已在源码完成 | 2026-11-18/19 工作台与官网全量修复 | 已完成核心 S1–S13、后端桌面 R1–R14/C10、前端 U1–U7/C1–C9、官网 P1–P2/A1–A8/W1–W12/B1–B3/C1–C4 修复及 Wave 3 基线压零，15/15 全量门禁通过；Qt 交互界面与打包待后续复验。见 [审查清单](testing/code-review-20261118.md) |
| P1 / 后续升级 | 在线网页版 `/app/` 升级与第 6 节补充对照 | 3.2.0 Windows 桌面与官网已正式上线；后续将在线版 `/app/` 从 3.1.3 单独升级至 3.2.0，并按 [严格打包规则](../release/PACKAGING_RULES.md) 第 6 节补测长路径安装卸载、换版交接及独立显卡实机渲染。 |
| P1 / 进行中 | M10 声源预设统一、抖动重接与二维/三维外观重做 | 预设改读 VTL speaker 形状、基频抖动改接 flutter、振幅抖动改进（`M10-VTL-SOURCE-20261120`）；二维矢状面与三维模型只改显示和交互，声道参数不动（`M10-MODEL-VISUAL-20261120`）。声源部分已在源码实现：预设取 speaker 形状，基频抖动驱动 flutter（默认 25 %），Schoentgen jitter 停用，shimmer 补丁未改；浏览器 Wasm 运行包未重建（blocked），e2e/Qt/浏览器界面未验。井井已决定反演模板库暂不重建、已存旧 `voiced` 默认数值静默改为 `modal`（已实施），shimmer 补丁暂不改，网页服务器回退保留 0.5 秒试听限制。后续任务：清音起点改用 speaker `voiceless-*` 并重做擦音校准（暂保留原校准数值）。网页版实时合成已核实：本机 Wasm 路径自 3.0.4 起已可实时合成，只有回退服务器计算时保留 0.5 秒试听限制，提示文案已改为说明原因；服务器回退子进程启动崩溃已修复。外观、舌部拖拽联动与独立嵌入入口（`embed.mjs`）已在源码实现并经独立 Chrome 同机位截图、拖拽撤销实测与人工核图确认，临时目录与 18791/18792 后台服务已清理，Qt 宿主、最终 EXE 与 E2E/Qt 脚本未验，待井井确认后续细节。见 [ADR](decisions/ADR-M10-vtl-source-presets.md)、[计划](plans/2026-11-20-m10-source-and-model-visuals.md)、[外观验收](testing/m10-model-visual-20261120.md) |
| P2 / 工程治理 | 源码与遗留解耦清理 | 已完成 V2 对比基线冻结与旧 `phonetic_toolbox/`、`Phonetic_Export/`、`scripts/archive/`、M10 退役多轨反演与 M09/M17 遗留模块清理；持续维护 [产物生命周期](development/artifact-lifecycle.md) 与 [最高工程规范](development/ENGINEERING_CONSTITUTION.md)。 |
| P2 / 跨平台与实机 | 干净 Windows / macOS / 实机与 PostgreSQL 验收 | 在无开发环境 Windows、macOS 实机、真实 PostgreSQL 与实体麦克风/摄像头/移动设备上补齐端到端、签名与长期负载验证。 |

## 目录体积与整理边界（2026-11-19 Wave 0 清理后）

2026-11-19 已按授权执行 Wave 0 清理（详细删除清单、字节统计与受保护白名单校验回执见本机 `output/maintenance/cleanup-20261119.json`），释放过时测试验证、旧构建编排、失败成品、废弃虚拟环境及 `%TEMP%` 残骸约 **68 GiB**（原 `scripts/archive/` 已于 2026-12-05 全面清理）。当前严格保留的核心本机目录与保护红线：

- **活跃 Python 环境（`.venv/` 7 个）**：`m14`（主工作台）、`m09-ui`（被 `m14` 的 `.pth` 借用且供 e2e 使用）、`runtimes`（Python 3.11.14 宿主）、`m03-compatible`、`m05`、`postgresql-17.11-3`、`nspp-cuda`（指向 C 盘的 NTFS Junction，绝不可跟随删除）。
- **最新有效成品与构建缓存**：`dist/PhoneticToolbox-320-20261206-205444-e3463d`、`output/build-PhoneticToolbox-320-20261206-205444-e3463d`、`output/packaging/PhoneticToolbox-320-20261206-205444-e3463d`、`output/release-staging/installer-20261206-210754`、`output/feedback-manager/1.1.3`、`output/cache/{lossless-xz,manual-media,ipa-media}`、`output/release-tools/inno-7.1.0`。
- **开发态数据库、推理组件与固定测试基线**：`output/validation/p06/local-state.sqlite3`、`output/validation/m01/workbench-local.json` 及对应缓存、`output/validation/m03-runtime/release-20261005-preview1`、`output/validation/code-review-20261118/`、pytest 引用的 9 处基线子目录、`output/components/{paper-cascade-local,nspp-local,browser-science-*-20261116}`、`output/m11c-028b881d/{versions,resources,checks/b0bfba7a...,registry.json,current.json}`。
- **用户资料与正式素材**：`local-data/`、`manual/`、`papers/`、近期研究演示目录（`output/{demo,paper-reading,imagegen,creative-video-20261015,design,nspp-six-listening,geolinguistics-build-tools,pdf,neural-development,planning}`）及根目录快捷启动器。新增测试临时文件继续遵循 [产物生命周期](development/artifact-lifecycle.md) 与 [批量清理入口](../scripts/cleanup_test_temporaries.ps1)。
