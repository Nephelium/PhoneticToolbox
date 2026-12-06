# 国际音标表 Plus（M17）

国际音标表 Plus（模块 ID：`M17`）是 PhoneticToolbox v3.2.0 的全功能音标查询、Unicode 转写编辑与参考音图演示模块，完整覆盖 IPA、extIPA 与 VoQS 三大标音体系，并在离线环境下提供真实录音试听与动态声道构型联动演示。

## 功能特点

- **三大标音体系共 655 个入口**：目录版本 `m17/1.2.0-20261003` 共包含 `655` 个稳定入口，其中 IPA `381` 项、extIPA `209` 项、VoQS `65` 项（含 `56` 个原表音质符号及 `9` 个程度、范围与例句入口）。
- **IPA 与 extIPA 结构化排布**：IPA 辅音采用 `15` 个构音部位 × `13` 个构音方式（口腔构音 12 列与喉部构音 3 列分区）矩阵，另有元音 `28` 项、其他符号与连音线 `5` 项、附加符号 `80` 项、超音段 `14` 项、声调与词重调 `34` 项及组合扩展输入 `137` 项。extIPA（ICPLA 2025）按构音部位与方式重排并加大了小符号点击区，同时保留表项阴影语义并区分 2025 新表项、补充组合与 2002 旧版记号。
- **点击试听原音与正中矢状面声道动画**：工具栏开启「点击播放」后，点击带有示例的音标即可离线试听 VoxFigura 原始录音。全库共为 `290` 个符号入口关联了 `261` 条不同的原始录音，其中 `198` 条带有随时间轴联动的二维正中矢状面声道构型动画，其余 `63` 条提供波形与语谱图联动预览。
- **实时音段跳播与无干扰转写**：在播放弹窗中点击波形、语谱图或音段标签即可跳播至对应位置，多示例符号可切换不同参考录音。声道动画由 VoxFigura 基于录音反演生成，试听和跳转期间下方编辑框内已有转写内容完整保留。
- **字体塑形、字素保护与异常字符检测**：内置专属 `PTB IPA Plus` 字体（基于 Doulos SIL 7.000 派生并增补组合字形），在编辑区按字素边界处理组合附加号、连线（`bridge`）与成对包裹记号（`paired-span`），实时显示选区 Unicode 码位并提示异常或不可见字符。

## 输入输出与格式限制

| 项目 | 规格与限制 |
| --- | --- |
| 文本输入方式 | 支持点击符号表输入、键盘直接键入（支持输入法组字提交后再合并历史）以及剪贴板粘贴。 |
| 搜索与过滤 | 在当前所选体系内按显示字符、插入文本、中英文名称、别名与 Unicode 码位实时模糊匹配。 |
| 纯文本输出 | 支持全文复制到系统剪贴板，以及导出 UTF-8 纯文本文件（默认文件名 `国际音标-YYYY-MM-DD.txt`），不内嵌字体或多媒体资源。 |
| 自动保存草稿 | 编辑停顿约 `450 ms` 后自动写入本机 IndexedDB（数据库 `phonetic-toolbox-m17`，存储表 `drafts`，默认键 `ipa-plus.v1.M17`），采用修订号（`revision`）检查并发写入冲突，发现冲突时支持分支保存而不覆盖已有草稿。 |
| 撤销与重做上限 | 编辑器统一管理键入、粘贴与点选插入，历史栈最多保留 `120` 步（累计约 800 万 UTF-16 单元），仅淘汰最早步骤，不截断当前正文。 |
| 媒体路径安全边界 | 内置媒体与作者自定义内容配置仅接受包内相对路径，禁止外部 URL、绝对路径与路径穿越。 |

## 核心参数与科学口径

- **界面默认状态**：初次进入时编辑框为空，默认选中 IPA 体系、显示全部分区、悬停介绍开启、「点击播放」默认关闭，编辑区音标字号默认 `26 px`（可选 `18` 至 `54 px` 整数，表内符号默认 `20 px`），编辑区高度默认 `120 px`（可拖动分隔条或键盘微调在 `96` 至 `360 px` 之间调整）。历史遗留 `28 px` 默认字号会在首次读取时平滑迁移至 `26 px`。
- **四种插入模式**：常规符号直接插入光标处或替换当前选区，独立附加号只写入组合字符（虚线圆仅作占位显示），连线模式（`bridge`）要求当前选区恰好包含两个字素（基字符与已附带的附加号合算一个字素），成对包裹模式（`paired-span`）在选区前后同时插入起止标记（空选区时光标停在内部）。
- **试听与声道动画口径**：参考原音的波形、语谱图（0 至最大频率，-90 至 0 dBFS）和声道轮廓共用同一播放游标。正中矢状面声道构型为反演模型对发音动作的估计结果，用于语音教学与直观参照，不替代实测 MRI 或电磁发音仪数据。VoQS 音质标签用于听感与文献转写分类，不对应统一的声学绝对阈值或病理诊断。
- **版权与学术来源**：IPA 体系依据国际语音学会 2026 重印表（内容修订 2015 / 2005），中文术语参照中国语言学会语音学分会 2007 中文版与江荻 2008 译本。extIPA 依据 ICPLA 2025 表。VoQS 依据 Ball、Esling 与 Dickson（2016/2018）修订表，中文译名依据王天恒（2020）Zenodo CC BY 4.0 译本。`PTB IPA Plus` 与 `Doulos SIL` 及 Noto 分隔符字体均遵循 SIL Open Font License 1.1，可在左下角关于窗口的内置字体版权页签查看原文。

## 基本操作流程

1. 在顶部选择体系（IPA、extIPA 或 VoQS），可通过上方分区栏切换全部视图或具体小节，或在搜索框输入中文名、英文名、别名或码位快速筛选。
2. 确认「点击播放」处于关闭状态时，点击表内任意音标即可插入下方编辑区，右键点击或按 `Alt + Enter` 可打开详尽详情弹窗（含发音说明、例词、输入字符、别名与来源信息）。
3. 需要听辨示范发音与观察声道动作时，勾选顶部「点击播放」，再点击任意音标即可打开试听面板（多示例音标可在下拉框切换示例，点击波形、语谱图或音段按钮可跳转定位）。
4. 取消勾选「点击播放」后继续在编辑区完成转写，编辑内容会自动保存至本地草稿，完成后可点击复制或导出 TXT 纯文本。

## 桌面端与网页端差异

| 功能维度 | 桌面端 | 网页端 |
| --- | --- | --- |
| 运行方式与离线资源 | 与网页端共用同一前端目录与离线参考原音库，无需后端计算任务。 | 同为纯前端执行，参考录音与视觉数据直接由应用静态资源提供。 |
| 复制与文件导出 | 全文复制复用公共 Qt 原生剪贴板通道，导出 TXT 通过桌面保存桥接。 | 使用浏览器标准剪贴板接口与文件下载机制。 |
| 移动与触屏适配 | 主要面向桌面视口。 | 在手机与平板浏览器上点击音标仅更新正文与选区，不自动抢占焦点弹出软键盘，点击编辑区才唤起键盘。 |

## 源码结构与延伸阅读

- **前端核心文件**：[IpaPlusPage.vue](IpaPlusPage.vue)（生命周期、搜索、工具栏与编辑器编排）、[ChartView.vue](ChartView.vue) 与 [SymbolButton.vue](SymbolButton.vue)（三大体系图表与按钮交互）、[editor.ts](editor.ts) 与 [unicode.ts](unicode.ts)（字素边界保护与历史栈）、[storage.ts](storage.ts)（IndexedDB 草稿持久化与冲突保护）、[SymbolDetails.vue](SymbolDetails.vue) 与 [hover-position.ts](hover-position.ts)（详情浮窗与避让定位）、[ReferencePlayback.vue](ReferencePlayback.vue) / [ReferenceFigures.vue](ReferenceFigures.vue) / [reference-media.ts](reference-media.ts)（VoxFigura 原音试听与声道动画联动），以及 [catalog.ts](catalog.ts)、[content.ts](content.ts)、[types.ts](types.ts) 与 [fonts.css](fonts.css)。
- **数据与字体资产**：[catalog.json](data/catalog.json)（655 个入口定义）、[sources.json](data/sources.json)（公开来源映射）、[voqs-zh-names.json](data/voqs-zh-names.json)（VoQS 中文名称）、[symbol-content.json](data/symbol-content.json)（扩展释义与媒体覆盖配置）及 [PTBIPAPlus-Regular.ttf](../../assets/ipa-plus/PTBIPAPlus-Regular.ttf)。
- **延伸文档与规范**：统一开发入口为 [Start-Research-Workbench.ps1](../../../../scripts/Start-Research-Workbench.ps1)，模块注册见 [registry.ts](../../app/registry.ts)，用户操作手册见 [m17.json](../../../../manual/chapters/m17.json) 与 [ipa-plus.md](../../../../docs/manual/ipa-plus.md)，参考媒体构建约定见 [ADR-M17-voxfigura-reference-media.md](../../../../docs/decisions/ADR-M17-voxfigura-reference-media.md)，独立内容维护工具说明见 [ipa-content-authoring.md](../../../../docs/manual/ipa-content-authoring.md)，来源书目汇总见 [source-registry.json](../../../../third_party/source-registry.json)。
