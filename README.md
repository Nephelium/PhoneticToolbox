<h1 align="center">PhoneticToolbox 3.2.0</h1>

<p align="center"><strong>语音学工具箱</strong><br>把录音、声学与生理分析、标注、合成、感知实验与文献地图放进同一个工作台。</p>

<p align="center">
<a href="https://www.phonetictoolbox.com/"><img src="docs/assets/readme/website-button.svg" alt="访问软件官网 ↗" width="300" height="58"></a>
</p>

<p align="center"><a href="#下载与开始使用">下载与开始使用</a> · <a href="#全部模块">全部模块</a> · <a href="#文档与开发">开发文档</a> · <a href="#来源许可与历史版本">来源与许可</a></p>

**Windows x64 正式版 · macOS Apple Silicon 测试版 · 19 个研究模块与音视频格式转换工具 · 中英日三语界面**

PhoneticToolbox 是韶子为语言学、实验语音学研究与教学制作的一只语音学工具箱，希望把准备语料、分析声学与生理信号、制作刺激以及整理成果放进同一套界面里，减少在不同软件之间搬运文件和切换窗口的消耗。

在 v3 工作台中，19 个研究模块与独立的音视频格式转换工具共用侧栏、多标签页、工作区设置与内置说明书。您可以从录音、视频或既有语料出发，完成降噪、参数提取、多轨对齐与人工标注，再继续进行声学或生理合成、音系归纳、感知实验、论文精读与语言地理比较。本页对应 **3.2.0 源码**，详细新增特性与数值口径变更见 [3.2.0 更新说明](release/notes/3.2.0.md)，公开发布的成品信息以[官网](https://www.phonetictoolbox.com/)为准。

![PhoneticToolbox 3.1.5 工作台首页，Everforest 浅色配色](docs/assets/readme/home-v3.1.5.png)

## 下载与开始使用

### 选择 Windows 版本

可以在[官方网站](https://www.phonetictoolbox.com/)获取已发布的 Windows 版本。日常使用推荐安装版；若希望放进自定义目录随拷随用，可以选择免安装版，两类构建包含完全一致的研究工具。下表列出 3.2.0 的发布文件名。

| 版本 | 文件名 | 使用方式 |
| --- | --- | --- |
| 免安装版 | `PhoneticToolbox-windows-x64.exe` | 双击即可选择缓存目录并启动，无需安装向导 |
| 安装版 | `PhoneticToolbox-3.2.0-windows-x64-setup.exe` | 按当前用户安装，默认不要求管理员权限，创建应用入口 |

Windows 版本要求 **Windows 10 1809 及以上或 Windows 11、64 位 x64 系统**，可在 Windows **设置 → 系统 → 关于 → 系统类型**中核对。安装版默认安装至 `%LOCALAPPDATA%\Programs\PhoneticToolbox`，主包体积控制在 500 MB 以内；**MFA 运行环境与模型、DPDFNet 降噪权重及神经声码器等扩展组件按需独立下载，不包含在主包内。**

历史版本与安装包也可从 [GitHub Releases](https://github.com/Nephelium/PhoneticToolbox/releases) 获取，3.1.5 桌面与官网验收情况见[3.1.5 发行检查](docs/testing/release-3.1.5.md)。

### macOS 测试版

[官方网站](https://www.phonetictoolbox.com/#macos-download)提供 **3.1.1 Apple Silicon（M 系列芯片）测试版**，下载包为 `PhoneticToolbox-3.1.1-macos14-arm64-preview.zip`，最低目标系统为 macOS 14，解压后将 `PhoneticToolbox.app` 拖入「应用程序」目录即可运行。测试包尚未经过 Apple 公证，首次打开请参照官网说明操作。若在部分机型上遇到语言地图底图闪烁或异常，可在外观设置中暂时关闭背景图。

### 快速上手

1. 打开工作台，从首页卡片或左侧分类导航选择目标模块，常用模块会保留在顶部标签页中。
2. 通过文件夹选择、拖拽或导入按钮载入音频、视频、TextGrid、参数表、调查字表或 PDF。多数研究模块现已支持直接导入 MP3、FLAC、M4A、MP4、MOV 等常见媒体格式。
3. 在参数栏核对声道分工、时间范围、基频与分析窗设置，启动计算或实时试听。
4. 通过各模块右侧或底部保存入口导出成果，并在后续模块中衔接使用。
5. 点击模块工具栏**帮助**即可直达内置说明书对应章节，左下角**使用说明**可打开全书。

## 用一个工作台连接研究环节

| 研究环节 | 典型入口 | 常见交付产物 |
| --- | --- | --- |
| 采集、降噪与声学分析 | 自由录音或导入双声道 WAV/EGG，执行 DPDFNet/谱降噪与 80 项声学参数批量提取，多轨对照与局部 LPC 检查 | 音频、XLSX / `.ptb.sqlite` 参数表、分析图 |
| 标注、对齐与音系整理 | 使用 MFA 对已有转写做强制对齐，在 TextGrid 标注中人工校对与唇形同步，从调查字表归纳声韵调体系 | TextGrid、音系框架表、同音字表（DOCX / XLSX） |
| 语音合成与声学操控 | 基于 Klatt 轨迹合成、JD2/W02 声道构型试听、发声连续统、变速变调与语谱图图像重建 | 合成音频、参数工程、连续统与频谱重建结果 |
| 教学、感知与文献研究 | 使用国际音标表 Plus 点击试听原音、汉字转音标、设计含重复与多遍播放及 E-Prime 互通的感知实验、阅读与扫描论文语谱图 | 音标卡片、实验结果（E-DataAid/XLSX）、论文批注 |
| 语言地理与格式准备 | 浏览各地音系与特征地图并双图/四图对比，导出统计表或矢量图；批量转码音视频、提取音轨或生成可视化视频 | 对照表、SVG / PNG 地图、标准 WAV/MP4/WebM |

## 全部模块

下表列出全部研究模块与辅助工具的独立技术说明。每个模块 README 均依据对应源码整理，覆盖功能边界、输入输出格式、科研默认参数及桌面端/网页端差异。

| 方向 | 模块与独立说明 | 主要用途 |
| --- | --- | --- |
| 分析与采集 | [录音](frontend/src/modules/recording/README.md) | 自由录音与任务清单录音、双声道预览、DPDFNet/谱降噪及可恢复剪辑 |
| 分析与采集 | [唇形提取](frontend/src/modules/lip-extraction/README.md) | 音视频采集、关键点追踪、录制降噪与时间偏移校准 |
| 分析与采集 | [参数估计](frontend/src/modules/parameter-estimation/README.md) | 80 项声学指标（含 SwiftF0）、联合 EGG 与唇形批量提取、按 TextGrid 切分 |
| 分析与采集 | [参数显示](frontend/src/modules/parameter-display/README.md) | 多轨参数同步浏览、多图窗时间选区联动与图像导出 |
| 分析与采集 | [EGG 信号分析](frontend/src/modules/egg-analysis/README.md) | 音频/EGG 双通道联动、Praat/GCI 基频、接触商 CQ/SQ、声门事件与逆滤波 |
| 分析与采集 | [LPC 谱图](frontend/src/modules/lpc-spectrum/README.md) | 波形、TextGrid 与局部 LPC 频谱包络及共振峰联动对比 |
| 合成与操控 | [声学参数合成](frontend/src/modules/speech-synthesis/README.md) | Klatt 串联/并联参数提取、轨迹编辑与谐波斜率可控合成 |
| 合成与操控 | [生理参数合成](frontend/src/modules/vocal-tract/README.md) | JD2/W02 声道 2D/3D 构型建模、flutter 微扰与实时声学监测 |
| 合成与操控 | [发声类型合成](frontend/src/modules/phonation-synthesis/README.md) | 嗓音质量与发声类型连续统插值合成 |
| 合成与操控 | [变速变调](frontend/src/modules/pitch-manipulation/README.md) | 语速、基频曲线（Praat / SwiftF0）交互编辑与批量生成 |
| 合成与操控 | [语谱图转音频](frontend/src/modules/spectrogram-to-audio/README.md) | 语谱图 RGB 窗长/动态范围预测、绘谱编辑与 GL/NSPP/BigVGAN 声学重建 |
| 标注与实验 | [国际音标表Plus](frontend/src/modules/ipa-plus/README.md) | 655 项 IPA/extIPA/VoQS 检索、290 项原音与声道构型联动试听、输入草稿 |
| 标注与实验 | [汉字转国际音标](frontend/src/modules/mandarin-ipa/README.md) | 普通话汉字读音转换、逐字多音/儿化选择、字音排版导出与快速复制 |
| 标注与实验 | [MFA 自动标注](frontend/src/modules/mfa/README.md) | 基于独立 MFA 3.3.8-r1 环境的离线强制对齐（WAV + LAB/TXT/TextGrid） |
| 标注与实验 | [TextGrid 标注](frontend/src/modules/annotation/README.md) | 多层区间与点层编辑、自动保存目标定制与唇形动作同步校准 |
| 标注与实验 | [音系归纳](frontend/src/modules/phonology-induction/README.md) | 方言调查字表导入、声韵调交互归纳、双向同音字表及音系表导出 |
| 标注与实验 | [感知实验](frontend/src/modules/perception/README.md) | 多范式实验设计、刺激重复与多遍播放、E-Prime 刺激表/结果双向互通 |
| 文献与学习 | [语音学论文精读](frontend/src/modules/paper-reading/README.md) | PDF 文献库、双语译读对照、批注，以及论文语谱图自动定位与重建试听 |
| 文献与学习 | [语言地图](frontend/src/modules/geolinguistics/README.md) | 省市县方言分布、语言现象地图、双图/四图对照、自建调查点与 SVG/PNG 导出 |
| 实用工具 | [音视频格式转换](frontend/src/modules/media-converter/README.md) | 批量音频转码、视频音轨提取与转码、波形/语谱图/封面可视化视频生成 |

配图展示实际 Windows 桌面工作台界面；除新版首页、语言地图及深色自定义背景图外，各模块功能图保持统一的 **Absolutely 浅色配色** 以便横向对比。完整采集来源与校验摘要见[配图说明](docs/assets/readme/README.md)。

### 分析与采集

#### 录音

支持免建工程的**自由录音**与基于表格清单的**任务录音**。开始自由录音时自动收起设备检验面板；支持查看音频与 EGG 双通道波形/语谱图、按可见峰值缩放、裁剪编辑以及离线 **DPDFNet / 谱降噪**。

![录音工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-recording.png)

#### 唇形提取

选择摄像头、麦克风与采集帧率，在采集与离线视频中追踪唇部关键点与面积/开度曲线，支持录制后音频降噪与音视频时间偏移手动校准。

![唇形提取工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-lip-extraction.png)

#### 参数估计

支持波形与 Praat 语谱图同步浏览、关联 TextGrid 与唇形轨迹、单行收敛工具栏与批量提交。覆盖 80 项声学参数（含 **SwiftF0** 与派生指标）、20 秒分块长音频有界分析、联合双声道 **EGG** 指标及 DPDFNet 批量降噪副本生成。

![参数估计工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-acoustic-analysis.png)

#### 参数显示

多图窗并排比较提取完成的参数曲线，支持跨轨迹联动时间选区、参考线叠加与高分辨率图像导出。

![参数显示工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-parameter-display.png)

#### EGG 信号分析

同时展示音频波形、滤波/原始 EGG、声门接触商 CQ、SQ 与 GCI/GOI 事件点。支持滤波后 EGG 的 Praat 自相关基频（eF0）、稳定元音逆滤波估计以及 CSV 与三联图导出。

![EGG 信号分析工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-egg-analysis.png)

#### LPC 谱图

从波形或关联的 TextGrid 区间定位局部稳定段，计算并对比不同阶数的 LPC 包络、原始窄带谱与共振峰候选。

![LPC 谱图工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-lpc-analysis.png)

### 合成与操控

#### 声学参数合成

从真实语音提取或手动绘制 Klatt 串联/并联控制轨迹，修正了频域滤波整体延迟与尾音截断，并提供以谐波峰值计算、单位为 dB/kHz 的可控谱倾斜合成。

![声学参数合成工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-speech-synthesis.png)

#### 生理参数合成

聚焦单个发声构型调控：支持 JD2（男声）与 W02（女声）解剖模型、二维正中矢状面与三维实时联动、音标构型起点调用，以及使用 VTL flutter（默认 25%）的实时合成与声学监测。

![生理参数合成工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-vocal-tract.png)

#### 发声类型合成

选取源音与目标音对比基频及发声参数，沿插值比例连续调节并批量合成不同发声质量状态的刺激样本。

![发声类型合成工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-phonation-synthesis.png)

#### 变速变调

在 Praat 或 SwiftF0 基频轨上直接手绘或导入数值序列调整基频，独立调节语速与移调比例，支持单句精细对比或批量笛卡尔组合生成。

![变速变调工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-pitch-manipulation.png)

#### 语谱图转音频

支持导入论文/实验语谱图或直接在画布上绘制频谱修改：内建 RGB 图像窗长与动态范围自动预测模型，以及 0.99 动量 Griffin–Lim（默认 32 次迭代）、NSPP、幅度/Mel 修复、青木 GL 与 BigVGAN 级联重建。

![语谱图转音频工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-spectrogram-to-audio.png)

### 标注与实验

#### 国际音标表Plus

整合完整 IPA、extIPA 与 VoQS 符号体系（共 655 项）。打开「点击播放」后可直接试听 **290 项原音示例**（含 261 条原始录音与 198 条实时联动声道轮廓动画），并在编辑器中安全插入或复制组合音标。

![国际音标表Plus工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-ipa-chart.png)

#### 汉字转国际音标

将中文文本转换为国际音标与字音对照排版，支持逐字多音字与儿化形式点选、多种声调标记格式切换、图片导出以及「复制结果」功能。

![汉字转国际音标工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-mandarin-ipa.png)

#### MFA 自动标注

集成桌面端 **MFA 3.3.8-r1** 离线强制对齐工作流，一键下载或导入官方标准模型与词典，把成批 WAV 与对应 LAB/TXT/TextGrid 转写对齐并写入独立结果目录，保留原始文件不变。

![MFA 自动标注工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-mfa-alignment.png)

#### TextGrid 标注

对照波形、语谱图与关联唇形轨迹完成区间与点层精细标注。支持 1.2 秒停顿自动保存（默认添加 `_自动保存` 后缀防止误覆盖，清空后缀前会明确提示）。

![TextGrid 标注工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-textgrid-annotation.png)

#### 音系归纳

导入方言或田野调查字表后，交互式归并调类、声母与韵母结构，即刻检索字头或 IPA 并导出两种排版的同音字表（DOCX）与二维声韵调配合表（XLSX）。

![音系归纳工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-phonology-induction.png)

#### 感知实验

覆盖识别、AX、ABX、AXB 等经典范式：支持统一或逐条设定出现次数（1–100）与相邻避重排布、单试次内多遍播放（1–20 遍及遍间隔），以及与 **E-Studio List / E-DataAid** 兼容的制表符双向表格交换。

![感知实验工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-perception-experiment.png)

### 文献与学习

#### 语音学论文精读

提供 PDF 文献管理、原文阅读、中文译读与解读对照、高亮批注，以及新版内置的**论文语谱图自动定位与逐幅重建试听**（支持本地视觉模型或自定义视觉 API、四角透视与曲页校正、分文献 token 用量统计）。

![语音学论文精读工作台，Absolutely 浅色配色](docs/assets/readme/absolutely-paper-reading.png)

#### 语言地图

支持省、市、县多级方言地理分布浏览、双图与四图同步对照、两地记录对比、自建调查点管理，以及高精度 SVG / PNG 地图与数据表格导出。完整地图数据包下载后全本机离线运行。

![语言地图单图特征分布视图，Notion 浅色配色](docs/assets/readme/m19-language-map.png)

![语言地图双图并排对比视图，Notion 浅色配色](docs/assets/readme/m19-map-compare.png)

### 实用工具与工作台外观

#### 音视频格式转换

桌面与网页通用的媒体准备入口：支持多格式音频转码与采样率/声道调整、从视频中无损提取音轨、视频尺寸与码率转换，以及配合波形、语谱图或自定义封面生成可视化语音视频。详细说明见[音视频格式转换 README](frontend/src/modules/media-converter/README.md)。

#### 工作台设置与个性化外观

支持浅色/深色/跟随系统、丰富的学术与编程主题配色、页面缩放与图文/音标字体定制、按钮材质（纯色 / 毛玻璃）及全局自定义壁纸背景，内建本地存储监控与一键安全清理旧缓存。

![工作台外观设置，Absolutely 浅色配色](docs/assets/readme/absolutely-settings.png)

![自定义背景图与深色主题下的首页效果](docs/assets/readme/custom-background-home-dark.png)

## 帮助、反馈与数据安全

- **内置中文说明书**：点击右下角或左下角**使用说明**可阅读完整图文教程，图片支持点击放大，随文音视频与交互示例可直接播放验证。
- **应用内反馈与多语言**：支持中、英、日实时切换与右上角语言速切。遇到问题可通过关于页或悬浮帮助提交带截图的反馈，验证联系邮箱后回复将同步回工作台。
- **本机缓存与研究数据隔离**：免安装版首次启动选择 `PhoneticToolbox-cache` 目录集中存放运行缓存；用户原始录音与导出产物始终由用户自己的目录保存，更新或卸载默认保留研究材料与已下载的 MFA 组件。

## 文档与开发

| 关注主题 | 推荐入口 |
| --- | --- |
| 了解源码分层与架构边界 | [总架构说明](ARCHITECTURE.md)、[文档导航](docs/README.md) |
| 配置 Python/Node 环境并启动源码 | [开发说明](docs/development.md)、[统一源码入口](docs/development/source-entry.md)、[依赖清单](requirements/README.md) |
| 阅读与维护官方说明书 | [说明书工程](manual/README.md)、[独立说明书编辑器](tools/manual-studio/README.md) |
| 构建与校验 Windows 安装包 | [发行工程](release/README.md)、[严格打包规则](release/PACKAGING_RULES.md) |
| 查看当前版本状态与测试策略 | [项目当前状态](docs/project-status.md)、[验证策略](docs/testing/verification-plan.md) |

应用前端基于 Vue 3 + TypeScript + Vite，桌面宿主采用 PyQt6 / Qt WebEngine；科学算法与格式读写集中在 `packages/phonetic_core`，本机作业调度与网页服务计算位于 `backend`。

在根目录使用统一脚本检查环境并启动源码工作台：

```powershell
.\scripts\Start-Research-Workbench.ps1 -CheckOnly
.\scripts\Start-Research-Workbench.ps1
```

前端检查与全量质量门禁命令如下：

```powershell
# 前端检查
npm --prefix frontend run contracts:check
npm --prefix frontend run ui-data:check
npm --prefix frontend run i18n:check
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build

# 全仓库统一门禁
.\.venv\m14\Scripts\python.exe -B -X utf8 scripts/run_quality_gate.py --scope all --mode full
```

## 来源、许可与历史版本

项目中引用的声学/生理算法、开源代码、字库、神经网络权重、词典与地图资料均独立建档登记，可在应用内「方法与引用」「关于」及仓库 [第三方来源与许可](third_party/README.md) 中查阅。

公开仓库仅包含可公开的源码、必要资源与说明书可公开部分；用户私有录音、未公开语料、授权下载的第三方模型权重与标有仅随发行包分发的素材均不随公开仓库提交。

默认分支 `main` 承载 v3；旧版 v2 源码保留在独立的 [v2 分支](https://github.com/Nephelium/PhoneticToolbox/tree/v2)，历史归档版本见 [GitHub Releases](https://github.com/Nephelium/PhoneticToolbox/releases) 与 [v2.1.4 标签](https://github.com/Nephelium/PhoneticToolbox/tree/v2.1.4)。
