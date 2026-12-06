# 感知实验 · M15

M15（感知实验）位于 PhoneticToolbox 统一工作台的 **标注与实验** 分组，在客户端完成实验设计、素材预检、被试运行、本机断点恢复、结果导出与逐被试成绩分析。模块不依赖后台计算任务或远程实验数据库，素材、问卷与作答记录均保存于本机。完整操作说明参见[手册章节](../../../../manual/chapters/m15.json)。

## 功能特点

- **四种经典感知范式**：支持 `X`（单刺激呈现）、`AX`（A→X）、`ABX`（A→B→X）与 `AXB`（A→X→B）。其中 `X` 支持音频、图片与 UTF-8 纯文本，`AX`、`ABX`、`AXB` 仅接受音频刺激。
- **刺激重复次数与多遍播放分离控制**：
  - **刺激重复次数**：可统一设置每条刺激出现的试次次数（1–100 次），也可逐刺激覆盖不同次数。支持按轮次排列（`rounds`）、连续紧邻（`consecutive`）与基于 32 位种子打散（`random`，可勾选尽量避免相同刺激相邻）。
  - **试次内播放遍数**：每个声音试次可设置全局默认播放遍数（1–20 遍，默认 1 遍）与遍间间隔（0–3,600,000 ms，默认 500 ms），并在序列页逐试次覆盖。`AX`、`ABX`、`AXB` 按整组顺序完整重复，全部遍数播完后才开放作答并开始计反应时。图片与文本刺激固定呈现 1 次。结果表记录 `Play_Count` 及每遍的调度时间戳。
- **E-Prime 表格双向交换**：支持导入与导出 E-Studio List 刺激表，以及导出 E-DataAid 风格的制表符结果表，并可在同目录外依据 SHA-256 校验和与相对路径精确匹配同名素材。
- **可复现的区间洗牌与分段按键**：基于 `mulberry32-v1` 算法与显式 32 位种子执行全局或闭区间洗牌，完整保存随机化记录。支持全局反应键与按试次区间覆盖的分段反应键（支持英文字母、数字与空格），按键开放前自动屏蔽长按、组合键、输入法组合态及残留按键事件。
- **独立实验音量与作答提示语**：参数页可独立设置实验播放音量（0–100%，默认 100%），同时控制正式刺激与提示音，不随界面全局试听自动增益变化。支持配置并开关作答页提示语。
- **本地断点恢复与多被试统计**：采用 IndexedDB、乐观锁 revision CAS 与 Web Locks 保护会话状态，意外中断刷新后可从最后已提交试次边界恢复。内置分析页自动汇总各会话的反应时描述统计与正确率，并支持按当前标准答案重评分。

## 输入输出与格式限制

### 素材与项目预算

| 类别 | 约束与边界 |
| --- | --- |
| 音频素材 | 支持常见音频及视频音轨导入，以 A、B、X 角色组分别归类追踪。总文件数 ≤ 2,000 份，单文件 ≤ 64 MiB，原始总量 ≤ 512 MiB |
| 图片与文本素材 | 仅用于 `X` 范式，UTF-8 `.txt` 单文件 ≤ 1 MiB。图片支持常见栅格图与安全过滤后的 SVG，单图像素 ≤ 16,000,000 |
| 解码缓存预算 | 单试次与全量缓存阈值均受 128 MiB 限制，超出时预检自动切换为试次间分块解码模式 |
| 试次与时间参数 | 试次数量 1–10,000 条。ISI、试次间隔与多遍重复间隔允许 0–3,600,000 ms |
| 项目文件（JSON） | `ptb-m15-project/1` 格式，体积 ≤ 16 MiB，保存实验配置、问卷、试次顺序与素材校验索引，不包含素材文件二进制本体 |
| 表格导入（XLSX / E-Prime） | E-Studio List 导入支持 `.txt`、`.tsv`、`.csv`、`.xlsx`（自动识别 UTF-8 与 UTF-16LE/BE）。XLSX 读取第 1 个工作表，体积 ≤ 16 MiB，数据行 ≤ 10,000，列数 ≤ 31，ZIP 条目 ≤ 2,000，解压总量 ≤ 64 MiB |

### 表格交换与结果导出

- **E-Studio List 刺激表**：导入解析 `Weight`（权重 0 跳过，允许 1–100）、`CorrectResp` / `Correct_Key`（空格支持 `{SPACE}`、`Space` 或中文空格）、`Instruction`、`PlayCount` 与可选 `SHA256_*` 列。导出含 UTF-8 BOM 的制表符 `.txt`，包含 `Weight`、`Nested`、`Procedure`、各角色文件路径、`CorrectResp`、`Instruction`、`PlayCount` 与 `SHA256_*`。暂不支持直接读写 E-Prime 专有二进制 `.es2`、`.es3`、`.edat2`、`.edat3` 文件。
- **结果导出格式**：支持完整 JSON（`ptb-m15-results/1`，含项目快照、问卷答案、实际试次顺序、每条 attempt 详情与时钟诊断）、分析友好型 XLSX 与 CSV（每行一条 attempt，含 `Playback_Volume`、`Play_Count`、`Correct_Key`、`Is_Correct`），以及 E-DataAid 风格制表符 `.txt` 结果表（含 `PlayCount`、`Stimulus.CRESP`、`Stimulus.RESP`、`Stimulus.ACC`、`Stimulus.RT`、`Stimulus.OnsetTime` 等列）。
- **成绩分析导出**：XLSX 包含 `Participants`（逐被试汇总）与 `Scoring`（逐试次评分明细）两个工作表，CSV 导出 `Participants` 汇总表。

## 核心参数与科学口径

- **默认项目参数**：新建项目默认为 `X` 范式、试次间隔 1000 ms、ISI 500 ms、重复间隔 500 ms、全局播放遍数 1、全局重复次数 1（按轮次排列）、自动推进开启、自动播放开启、提示音开启、实验音量 100%、文件名与全局试次间展示语关闭、作答页提示语关闭。
- **反应时（RT）计时定义**：采用 `performance.now` 计算作答窗口开放时刻到有效按键被处理时刻的差值（`response-open-to-handler-performance-ms/v1`）。音频试次在最后一遍调度结束后开放作答，图片与文本刺激在读取、解码并经过两次渲染帧回调后开放作答。结果同时记录 `AudioContext` 时钟映射、`planned` 各遍调度时刻与 `observedEnded` 回调时刻，软件计时不包含物理声卡输出或键盘轮询硬件延迟。
- **试次状态与分析口径**：中断或无效 attempt 分别标记为 `interrupted` 或 `invalid`，`Is_Valid_Key=TRUE` 仅代表该试次正常完成作答（`completed`），不等同于作答正确。分析页对每个试次取最后一条完成作答，仅纳入有限非负 RT（保留 0 值），四分位数采用 R type 7 算法，标准差采用样本标准差（n - 1），不自动剔除离群值。准确率分母仅计入已设定标准答案且完成作答的试次。
- **音频解码与电平保真**：正式实验按原始音频解码播放，不进行自动裁剪、归一化或声道改写，保持刺激间原始电平关系，并在结果中保留原 WAV 采样率与实际解码采样率。

## 基本操作流程

1. 选择实验范式（`X`、`AX`、`ABX` 或 `AXB`），按角色分组导入本地音频、图片或文本素材并按需预览。
2. 在参数与序列面板配置刺激重复次数与排列方式、每试次播放遍数与遍间间隔、ISI、试次间隔、实验音量、全局或分段反应键、标准答案、被试问卷以及随机洗牌种子，保存本机项目或导出项目配置 JSON。
3. 正式测试前关闭其他占音或重型应用，在运行准备区执行全量素材预检与试音，确认音量与硬件环境。
4. 被试填写问卷后进入指导语界面，阅读后按空格或回车开始正式试次，在作答提示开放后使用指定按键作答。需要中断时按 Esc 暂停或点击提前结束。
5. 实验自然完成时自动请求保存 XLSX 结果，可继续导出 JSON、CSV 或 E-DataAid 制表符结果。若本地写入失败，页面保持锁定并保留内存结果，可先导出文件再重试保存。
6. 切换至 **分析** 页查看当前项目全部本机会话的反应时分布与正确率，需要统一核对标准答案时可切换按当前设计重评分并导出汇总表。

## 桌面端与网页端差异

- **非 WAV 媒体解码**：桌面端导入 MP3、FLAC、M4A、MP4、MOV 等非 WAV 音视频素材时，会自动调用内置转换桥接将其解码为标准 WAV 后再存入本地素材库。网页端则通过浏览器内置 Web Audio 能力解码，支持范围受限于当前浏览器编解码器。
- **存储隔离作用域**：网页登录工作台按账号与项目隔离 IndexedDB 数据库名称（`ptb-m15-local-v1:web:<scope>`），避免不同项目记录混用。桌面端与未登录浏览器预览分别使用独立本机配置目录与站点存储。同一会话均通过 Web Locks 禁止在两个标签页或窗口内同时运行。
- **离线运行能力**：桌面端资源内置，完成导入即可完全离线执行实验。网页端在页面与素材已加载至本机 IndexedDB 后可断网完成当前实验流程，但浏览器关闭后不支持离线冷启动。

## 源码结构与延伸阅读

| 文件 | 职责说明 |
| --- | --- |
| [PerceptionPage.vue](PerceptionPage.vue) | 实验设计、素材分组导入、运行调度协调与中断恢复入口 |
| [SequencePanel.vue](SequencePanel.vue) | 试次序列编辑、重复次数与遍数覆盖、洗牌与 E-Studio 表格导入导出 |
| [AnalysisPanel.vue](AnalysisPanel.vue)、[analysis.ts](analysis.ts) | 本机会话描述统计、按快照或当前设计重评分、汇总与明细导出 |
| [ResultExport.vue](ResultExport.vue) | 结果保存确认门禁与多格式导出入口 |
| [model.ts](model.ts) | 范式定义、重复布局、非相邻避让与 `mulberry32-v1` 洗牌、校验与会话模型 |
| [runner.ts](runner.ts) | 实验阶段状态机、多遍整组调度、按键过滤、attempt 持久化与锁释放 |
| [media.ts](media.ts)、[drop.ts](drop.ts) | 素材哈希与头部预检、像素/内存预算控制、目录拖拽导入 |
| [storage.ts](storage.ts) | IndexedDB 读写、revision CAS 乐观锁与 Web Locks 并发保护 |
| [formats.ts](formats.ts)、[eprime.ts](eprime.ts) | 项目 JSON、序列表格、E-Prime 列表与结果表格转换、安全文本过滤 |
| [interruption-display.ts](interruption-display.ts) | 实验中断原因本地化映射 |
| [vendor/README.md](vendor/README.md) | 随附 SheetJS CE 依赖来源、哈希与许可说明 |

延伸阅读：
- 开发入口：[Start-Research-Workbench.ps1](../../../../scripts/Start-Research-Workbench.ps1)
- 模块注册：[registry.ts](../../app/registry.ts)
- 媒体格式支持：[media-formats.ts](../../platform/media-formats.ts)、[media-import.ts](../../platform/media-import.ts)
- 架构与来源说明：[ADR-M15-client.md](../../../../docs/decisions/ADR-M15-client.md)、[M15-source-map.md](../../../../docs/modules/evidence/M15-source-map.md)、[source-registry.json](../../../../third_party/source-registry.json)
