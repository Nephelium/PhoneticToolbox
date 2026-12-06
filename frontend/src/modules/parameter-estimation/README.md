# 参数估计 · M01

本模块提供批量声学参数、唇形联动参数与联合喉头仪（EGG）参数提取，并支持基于 TextGrid 标注层级的音频与参数同步切分。模块持久 ID 为 `M01`，注册于 [模块注册表](../../app/registry.ts)，用户操作说明见 [说明书 M01 章节](../../../../manual/chapters/m01.json)。

## 功能特点

- **110 项可选声学与唇形参数**：在经典 80 项基频（Praat `pF0`、REAPER `rF0`）、共振峰与带宽（`pF1–pF4`、`pB1–pB4`）、谐波幅值与未修正/修正谱倾斜差（`H1`、`H2`、`H4`、`A1–A3`、`2K`、`5K` 等）、倒谱峰值突出度（`CPP`）、总强度（`Intensity`）、分频带谐噪比（`HNR05/15/25/35`）、次谐波比（`SHR`）、频谱斜率（`Slope`）、微扰指标（`Jitter` / `Shimmer`）及 4 项唇形参数（`LipArea`、`LipWidth`、`LipOpen`、`LipCirc`）基础上，v3.2.0 新增 **SwiftF0**（`sF0`）及 29 项基于 `sF0` 的派生参数。支持搜索筛选、选择性按需计算与草稿保存。
- **全格式媒体导入与 DPDFNet 批前降噪**：除 WAV 外，可直接导入 MP3、FLAC、M4A、MP4、MOV 等常见音视频自动读取音轨。桌面端可在提交参数分析前对勾选文件执行 **DPDFNet 批量降噪**，生成可切换试听与后续计算的降噪副本，同时完整保留原录音与未处理的 EGG 通道。
- **TextGrid 与唇形目录自动/手动关联**：支持音频目录递归扫描、TextGrid 与唇形独立目录指定或跟随音频目录，按相对路径与主文件名自动匹配，亦支持逐文件手动覆盖或一键批量重新关联唇形。中央预览区同步展示波形、Praat 语谱图与 TextGrid 层级，点击标注区间可直接定位试听选区。
- **有界长音频分块与联合 EGG 分析**：桌面端支持最长 30 分钟（1800 秒）的多声道长音频流式计算，采用 20 秒输出块配合自适应上下文与全段静音能量参考。开启联合 EGG 后可在同一分析任务中同步计算声学参数与 EGG 周期参数（`CQ`、`SQ`、`gF0`、`eF0`），并可选计算基于 `gF0` 的声学派生列。
- **无覆盖自动保存与同源切分**：桌面端提交批次后自动将结果写入源音频所在目录或独立结果目录，生成 `.xlsx` 与 `.ptb.sqlite`（`m01-bundle/2`）及来源元数据 `.ptb.json`。支持按 TextGrid 指定层级批量导出切分后的音频切片与对应时段的子参数表。

## 输入输出与格式限制

### 输入文件与目录规则

| 输入类型 | 支持格式与关联规则 |
| --- | --- |
| 音频/媒体 | WAV（8–192 kHz、1–8 声道）及 MP3、FLAC、M4A、MP4、MOV 等媒体导入，支持桌面顶层或递归子目录扫描 |
| TextGrid | 默认按主文件名同名自动关联，可独立指定目录或逐文件手动改选 |
| 唇形数据 | 优先关联同名 `.lip.json`，桌面端受限支持读取历史 V2 数值 `.pkl` 及时间戳伴随文件，网页端使用安全 `.lip.json` |
| 历史参数表 | 用于切分时的历史单表支持 `.xlsx`、`.ptb.sqlite`、`.ptb.sqlite3`（需手动关联并标记为未校验父源） |

### 运行预算与输出格式

| 环境或场景 | 容量、时长与输出限制 |
| --- | --- |
| 桌面端有界分析 | 最长 1800 秒（30 分钟）、单 WAV 最大 2 GB、8–192 kHz、1–8 声道、最多 2,000,000 输出帧 |
| 桌面端结果产物 | `result.ptb.sqlite`（上限 4 GB、每表最多 200 万行、总单元格上限 1.8 亿）、`result.xlsx`（超 100 万行自动分续表）与 `result.ptb.json` |
| 网页端与传统短路径 | 最多 2,000,000 采样点、最长 240 秒，单文件上传上限 100 MB，结果上限 64 MB 与 200,000 单元格 |
| 波形预览限制 | 浏览器直接解码与轻量预览音频范围为 8–96 kHz，仅用于界面试听与显示，不改变科研计算输入 |

- **防覆盖命名规则**：同目录中若已存在同名且字节与校验一致的结果则直接复用。若内容不同，则按 `原名 (2).xlsx` 与 `原名 (2).ptb.sqlite` 同组递增编号保存，不覆盖已有文件。
- **TextGrid 切分语义**：音频列表中存在勾选项时切分勾选文件，无勾选项时切分当前选中文件。参数切分默认匹配任务存储中源 WAV SHA-256 一致的最近完整结果，仅截取原始分析帧并将 `Time_s` 减去片段实际首样本时间，同时保留 `Source_Time_s`。新多表结构同步切分 `params` 与 `egg_cycles`（周期按 GCI 起点归属，跨结尾周期保留原终点）。

## 核心参数与科学口径

### 14 项基础分析设置

所有默认设置与约束在 [acousticrequest.json](../../../../contracts/schemas/acousticrequest.json) 中统一定义：

| 参数键 | 界面名称 | 默认值与范围 | 说明 |
| --- | --- | --- | --- |
| `frameshift_ms` | 帧移 | 5.0 ms（0.1–1000） | 输出主表均匀时间网格步长 |
| `energy_window_ms` | 能量窗 | 40.0 ms（1–1000） | 用于计算 `Intensity` 与静音能量参考 |
| `windowsize_ms` | 分析窗 | 40.0 ms（1–1000） | 用于微扰链等窗口下限基准 |
| `silence_threshold` | 静音能量阈值 | 0.03（0–1） | 相对于全段最大能量的静音判定比例 |
| `smooth_win_size` | 参数平滑窗 | 10 帧（1–100） | 在有效连续段内执行的滑动均值窗口（不跨 NaN 缺口） |
| `lip_smooth_win_size` | 唇形平滑窗 | 0 帧（0–100） | 0 表示不额外平滑导入的唇形参数 |
| `only_voiced` | 仅有声帧 | 开启（`true`） | 按参与分析的 Praat、REAPER 与已选 SwiftF0 有效正基频取并集过滤 |
| `n_periods` | 谱分析周期数 | 3（1–100） | 控制谐波、CPP 与 HNR 的随基频自适应窗长 |
| `num_formants` | 共振峰数量 | 5（3–10） | 传入 Praat Burg 的共振峰候选数（表内固定输出 F1–F4 / B1–B4） |
| `max_formant` | 最大共振峰 | 6000 Hz（≤ 10000） | Burg 共振峰追踪上限频率，同时作为动态基准按 `max_formant / 6000.0` 比例缩放 F1–F4 分槽阈值 |
| `min_f0` / `max_f0` | 最小 / 最大 F0 | 30 / 800 Hz（10–1000 / 50–2000） | 共同作用于 Praat、REAPER 与 WM 链等基频检测及派生指标 |
| `reaper_hilbert` | REAPER Hilbert 变换 | 开启（`true`） | 启用原生 REAPER 相位校正 |
| `reaper_no_highpass` | 禁用 REAPER 高通 | 关闭（`false`） | 是否跳过 REAPER 内置高通滤波 |

### 算法窗口、单位与口径边界

- **算法独立窗长**：不同参数采用各自规定的窗长，不全部受 `windowsize_ms` 控制。WM Jitter/Shimmer 采用 `max(160 ms, windowsize_ms)`，Praat Burg 共振峰固定 25 ms 窗，谐波幅值、CPP 与 HNR 使用 `n_periods` 周期窗，SHR 固定 40 ms 窗，频谱斜率 `Slope` 固定 5 周期窗。遇到全零分析窗时，谐波、谱差与 `Slope` 记为缺失（NaN）。
- **物理单位与标度**：数字谱幅与 `Intensity` 均为数字相对 dB 或均方强度标度，不能直接视作校准声压级。`HNR05/15/25/35` 基于共轭对称实倒谱在互不重叠的谐波带内求取，避免直流/Nyquist 不对称与跨带混叠；`Jitter` 与 `Shimmer` 单位为百分数并统一以 `k * frameshift_ms` 窗心对齐到主参数时间网格（消除半帧偏移），`SHR` 为截断至 1 的次谐波与基波幅值比，`SpectralSlope_*` 按实际 FFT 频点在 `dB vs log10(Hz)` 上做线性回归，单位为 `dB/十倍频程`（与 M06 按谐波峰值回归的 `dB/kHz` 口径不同）。
- **SwiftF0（`sF0`）**：支持 46.875–2093.75 Hz 搜索范围，原生帧距 16 ms，在工作表中插值对齐到当前 `frameshift_ms` 网格（不在无声帧外推或桥接缺口），模型置信度与原生时间信息记录在结果元数据中。在 20 秒分块边界处自动按 `16 ms` 与当前帧移的公倍数对齐块起点，避免跨块相位偏移。
- **联合 EGG 分析**：默认关闭（此时音频全部声道混合为单声道计算）。开启后默认声道 2 为音频、声道 1 为 EGG，支持全局或逐文件互换角色（单声道文件自动跳过 EGG 仅输出声学参数）。周期指标可选择「插值进主表并保留原始周期表」（默认插值后平滑 20 ms、最大插值间隔 50 ms，越界或长缺口不插值）或「同文件独立保存原始周期表」。其中 `CQ = 接触时长 / 周期时长`（保留 `0.05 < CQ < 0.95`），`SQ = (去接触时长 - 接触建立时长) / 接触时长`，`gF0` 位于相邻 GCI 中点。亦支持开启由 `gF0` 驱动的声学派生参数列，新版同时记录滤波后 EGG 上的 Praat 自相关基频 `eF0`。
- **分块计算说明**：有界长音频计算在全局帧索引与全段静音参考下进行，局部基频路径与滤波端点依赖 20 秒上下文窗口，结果元数据中完整记录版本标识 `acoustic-bounded/3` 与算法来源。

## 基本操作流程

1. **导入或打开音频**：桌面端点击「打开音频文件夹」（可选「包含子文件夹」及独立的 TextGrid / 唇形文件夹），或直接拖入音视频文件自动转换读取。网页端在顶部上传或选择项目资源。
2. **核对关联与降噪（可选）**：在左侧勾选待分析文件，点击单个文件名可预览波形、语谱与 TextGrid，并在中间调整关联文件或点击「批量关联唇形」。若录音存在稳态或非稳态底噪，可勾选文件后点击右栏「批量降噪（DPDFNet）」，完成后开启「使用降噪版」切换预览与输入源。
3. **配置参数与设置**：点击左侧「选择输出参数」挑选所需声学、SwiftF0 或唇形列，点击「编辑 14 项设置」调整帧移、窗长、F0 范围与 REAPER 选项，桌面端可在「分析声道与联合 EGG」区配置双声道角色与周期输出方式。需要保留配置时点击右上角「保存草稿」。
4. **提交分析与查看结果**：点击右栏「分析整个列表」或「分析选中文件」，实时监控单文件进度条与批次状态，失败或中断项可单独重试。桌面端结果自动保存至目标目录，或点击「保存已完成结果」再次导出，网页端在右侧任务卡片点击下载 `.xlsx` 与 `.ptb.sqlite`。
5. **按标注切分（可选）**：确保已关联 TextGrid 并选定目标层级，按需勾选「同时切分参数结果」并选择同源完整结果或历史表，点击「按当前层导出音频切片」。

## 桌面端与网页端差异

| 对比维度 | 桌面端（Windows / macOS） | 网页端（浏览器） |
| --- | --- | --- |
| 文件接入 | 本地目录授权与递归扫描，支持直接读取大体积 WAV、V2 `.pkl` 唇形与本地自动保存 | 项目文件上传与受管资源列表，单文件上传上限 100 MB |
| 计算容量与长音频 | 有界分块流水线，支持最长 30 分钟 / 2 GB 音频、1–8 声道及最高 4 GB SQLite 结果 | 限 2,000,000 采样点 / 240 秒以内音频，结果上限 64 MB 与 200,000 单元格 |
| 联合 EGG 与 DPDFNet | 完整支持双声道联合 EGG 分析、逐文件声道覆盖与批前 DPDFNet 本地降噪 | 联合 EGG 控件、SwiftF0 远端及 DPDFNet 批前降噪目前仅在桌面端开放 |
| TextGrid 参数切分 | 完整支持音频切片与同源多表（主表+周期表）或历史单表参数同步切分 | 音频基础预览可用，完整参数同步切分需在桌面端执行 |
| 结果获取 | 自动写入本地授权文件夹，支持重开后重新选定目录再次保存 | 任务完成后在页面右侧点击下载 `.xlsx` 与 `.ptb.sqlite` 文件 |

## 源码结构与延伸阅读

### 源码结构

| 文件或目录 | 职责 |
| --- | --- |
| [ParameterEstimationPage.vue](ParameterEstimationPage.vue) | 工作台主页面、目录与文件关联、DPDFNet 批前降噪、提交与切分编排 |
| [state.ts](state.ts)、[store.ts](store.ts) | 契约默认值与校验规则、目录资源过滤、同名匹配与草稿持久化 |
| [JointEggSettings.vue](JointEggSettings.vue) | 桌面端分析声道选择、逐文件通道覆盖与联合 EGG 参数面板 |
| [BatchResults.vue](BatchResults.vue) | 单文件阶段进度显示、批次列表、取消、单文件重试与结果保存/下载 |
| [ParameterDrawer.vue](../../components/ParameterDrawer.vue)、[SettingsDrawer.vue](../../components/SettingsDrawer.vue) | 110 项输出参数与 14 项基础设置编辑抽屉 |
| [acoustic.py](../../../../packages/phonetic_core/src/phonetic_core/services/acoustic.py)、[acoustic_stream.py](../../../../packages/phonetic_core/src/phonetic_core/services/acoustic_stream.py) | 共享科学编排、选择性依赖解析、有界分块布局与联合 EGG 周期归属 |
| [catalog.py](../../../../packages/phonetic_core/src/phonetic_core/catalog.py)、[neural.py](../../../../packages/phonetic_core/src/phonetic_core/acoustic/neural.py) | 稳定参数键名映射与 SwiftF0 / DPDFNet 推理核心 |
| [acoustic_executor.py](../../../../backend/src/ptb_worker/acoustic_executor.py)、[acoustic_stream_executor.py](../../../../backend/src/ptb_worker/acoustic_stream_executor.py)、[acoustic_stream_child.py](../../../../backend/src/ptb_worker/acoustic_stream_child.py) | 本地与服务端任务隔离执行、流式进度与产物打包 |

### 本地开发与延伸阅读

- **统一源码启动入口**：仓库根目录运行 [Start-Research-Workbench.ps1](../../../../scripts/Start-Research-Workbench.ps1)。
- **协议与决策记录**：[M01 请求契约](../../../../contracts/schemas/acousticrequest.json)、[M01 联合分析 ADR](../../../../docs/decisions/ADR-M01-R4.md)。
- **方法与来源登记**：[M01 来源映射](../../../../docs/modules/evidence/M01-source-map.md)、[统一来源登记](../../../../third_party/source-registry.json)。
- **相关模块**：[M02 参数显示](../parameter-display/README.md)、[M03 EGG 信号分析](../egg-analysis/README.md)、[M05 唇形提取](../lip-extraction/README.md)。
