# 语谱图转音频（M09）

语谱图转音频（模块 ID：`M09`）是 PhoneticToolbox v3.2.0 的语音合成与频谱编辑模块，支持从语谱图图像近似重建声音、在透视校正后的语谱图上涂鸦合成，以及在真实音频的短时傅里叶变换（STFT）幅度谱上局部绘制并保留原始相位输出。

## 功能特点

- **三种独立工作模式**：支持图片重建、图片涂鸦重建与音频藏信息三种模式，前两种从灰度或彩色语谱图反演相位并生成声音，第三种直接在原音频幅度谱上局部涂抹，未覆盖区域与原始相位保持不变。
- **RGB 窗长与动态范围自动预测**：填写时间长度、起止频率及频率轴后，可使用内置 ConvNeXt V2 Atto RGB 回归模型预测原图窗长与动态范围，推理过程基于主机内置 NumPy / SciPy / Pillow 完成，无需配置 PyTorch。
- **图像几何校正与反相预处理**：支持整图直接读取或按左上、右上、右下、左下四点执行透视校正，支持黑底白纹语谱图一键反相。
- **两条重建路径**：默认提供动量加速 Griffin-Lim（动量系数 0.99）与 Aoki 短时窗脉冲相位初始化，另可选完整神经网络级联（幅度修复 → Aoki 脉冲初始化与 64 次 GL → 80 带 Mel 谱 → NAFNet 修复 → BigVGAN 声码器再合成）。
- **共享推理运行时与 GPU / CPU 支持**：兼容的 PyTorch 神经网络组件（如 BigVGAN 与幅度修复级联）与论文精读（M18）共用已验证推理环境，支持在桌面端选择已有 Python 环境并检测 CUDA GPU 或 CPU 推理能力。
- **独立画布与实时试听对照**：画布支持黑白画笔（黑增白减）、直径与不透明度调节、缩放平移及撤销重做，任务完成后可对照目标谱图、输出重分析谱图与波形，并在底部播放栏试听。

## 输入输出与格式限制

| 项目 | 规格与限制 |
| --- | --- |
| 图像输入（图片重建 / 图片涂鸦） | 支持 PNG、JPEG、BMP，单文件上限 16 MB，原图解码上限 25,000,000 像素。 |
| 图像工作网格保护 | 若目标重建区域超过 1,000,000 像素工作预算，系统按 2×2 块平均逐级减半降采样，并在结果元数据记录采样前后尺寸。 |
| 图像标定范围 | 时长须在 0.001 至 30 秒之间，起始频率 `0 <= freq_start < freq_end <= 48000` Hz，选择对数频率轴时起始频率须大于 0。 |
| 音频输入（音频藏信息） | 支持导入 WAV、MP3、FLAC、M4A、MP4、MOV 等常见音视频媒体（自动读取或解码音轨），文件上限 64 MB，采样率 8 至 96 kHz，1 至 2 声道，时长不超过 30 秒。 |
| 画笔与笔迹预算 | 最多 256 笔、总计 8192 个采样点、单笔最多 4096 点。画笔直径 1 至 200 px，不透明度 0% 至 100%。 |
| 内部计算保护 | FFT 长度上限 16384，时频网格单元数乘以 GL 迭代次数上限 256,000,000。 |
| 产物四件套 | 每个成功任务生成 `reconstructed.wav`、`calibrated.png`、`reconstructed.png` 与 `reconstruction.ptb.json`。图片路径输出 PCM16 WAV，音频藏信息输出 FLOAT WAV（保留原采样率、样本数与声道数）。 |

> 注意：由语谱图图片重建的声音仅依据幅值图近似估计相位，属于试听与演示性质的重建结果，不能唯一恢复原录音。音频藏信息模式仅替换笔迹覆盖单元的幅度，不承诺隐写安全性或有损压缩后的保真度。

## 核心参数与科学口径

### 1. RGB 窗长与动态范围预测

- 模型基于项目训练的 RGB ConvNeXt V2 Atto（权重 `parameters-convnext-rgb-20261113.npz`，第 3584 步，4,319,306 个参数，压缩包约 16.07 MB）。
- 模型以 384 × 256 像素 RGB 图像与 4 维物理标定特征（时长对数、频率上限比值对数、起始频率、是否对数轴）预测窗长（ms）与动态范围（dB）。
- 首次点击预测按钮时下载权重并核对固定 SHA-256 摘要，随后完全离线运行。预测结果填入输入框后仍可手工修改，修改后对应字段会标记为人工已知值并在级联条件中保留。

### 2. Griffin-Lim 与 Aoki 相位初始化

- **默认参数**：新任务采用动量系数 `0.99` 的加速 Griffin-Lim（Perraudin 等，2013），默认迭代 `32` 次（可选 `1` 至 `256` 次），默认窗长 `10` ms（可选 `1` 至 `160` ms，整数毫秒取整，帧移固定为四分之一窗长），默认白点 `-30` dB、黑点 `0` dB（可选范围 `-160` 至 `20` dB），默认输出采样率自动设为 `freq_end * 2`（也可指定 `8000` 至 `96000` Hz 标准采样率），默认随机种子 `0`。
- **幅度映射**：按 `20log10` 幅度标度从灰度读取相对 dB 值（无独立二值化阈值）。频率轴支持线性（`linear`）与对数（`log`），非零起始频率在扩展后的全频带网格上插值并将低频补零。
- **Aoki 短时窗初始化**：支持自动（默认，窗长小于 `15` ms 时自动启用基于频谱时间投影峰值的脉冲激励初始化，否则使用随机相位）、强制脉冲初始化与随机相位三种选项。

### 3. 完整神经网络级联（`amplitude_pipeline`）

- 执行流程：`幅度修复（Amplitude Repair） → Aoki 脉冲初始化与 64 次动量 GL → 80 带 Mel 谱 → NAFNet Mel 修复 → BigVGAN（22.05 kHz 预训练声码器）再合成`。
- 内部固定采用 `16 kHz`、`1024` 点 FFT、`20 ms` 窗长（320 样本）与 `5 ms` 帧移（80 样本）网格，GL 固定为 64 次与脉冲初始化，填写的窗长与 dB 范围作为网络条件输入。
- 适用范围：时长 `0.05` 至 `30` 秒，最高频率不超过 `8000` Hz。输出波形按自动增益规范化至目标 RMS `0.08`、峰值上限 `0.95`，并重采样至所选输出采样率。

### 4. 音频藏信息模式

- STFT 精度可选 FFT 点数 `512`、`1024`（默认）或 `2048`，Hann 窗长等于 FFT 点数，帧移为 `FFT / 4`（75% 重叠），界面固定按峰值以下 `60` dB 以 `20log10` 标度绘制。
- 默认画布高度 `320 px`（可调 `180` 至 `800 px`），默认显示上限 `5000 Hz`（可调至 Nyquist 频率），调整画布高度或显示频率上限时按原时间与频率坐标重新投影已有笔迹，不重采样原音频。
- 双声道音频默认编辑左声道，可切换左右声道，未编辑声道保持原样。若编辑声道峰值超过 1.0，导出时整体缩放至 0.99 并记录增益。

## 基本操作流程

### 图片重建与图片涂鸦重建

1. 在顶部切换至图片重建或图片涂鸦重建模式，通过文件夹选择、文件导入、拖拽或桌面截屏加载语谱图。
2. 如图片为黑底白纹，先点击图片反相按钮，需要裁切或矫正倾斜时依次点击左上、右上、右下、左下四个角点。
3. 在左侧输入真实时长、起止频率与频率轴类型，可点击预测窗长与 dB 范围自动填充参数，再按需手动微调迭代次数、输出采样率或重建算法。
4. 若选择完整级联且本地尚未准备模型与推理环境，在左侧查看下载与磁盘空间计划并点击下载组件（如本机已有兼容 PyTorch GPU 环境，可先在下方选择并检查）。
5. 图片涂鸦模式须先点击应用校正并绘图，用黑白画笔涂抹后（可用 `Ctrl + 滚轮` 缩放、`Shift + 拖动` 平移、`Ctrl + Z` / `Ctrl + Shift + Z` 撤销重做）再提交。
6. 点击开始重建，在右侧任务列表中查看进度并选中已完成任务，对比左右两侧输入与输出谱图，通过底部播放栏试听并保存四件套产物。

### 音频藏信息

1. 切换至音频藏信息模式，打开音频文件夹或直接拖入音视频文件，载入后自动生成可编辑语谱图。
2. 按需切换编辑声道、FFT 点数、最大显示频率与画布高度，使用黑笔增强或白笔减弱局部频谱能量。
3. 点击生成藏信息音频，完成后在任务列表选中结果，对比目标谱图与实际输出谱图，并保存或下载生成的 FLOAT WAV 及元数据。

## 桌面端与网页端差异

| 功能维度 | 桌面端 | 网页端 |
| --- | --- | --- |
| 源素材入口 | 支持选择本地图片/音频文件夹、拖放文件与原生屏幕四角选区截图。 | 支持上传或导入图片与媒体文件至项目空间，无屏幕截图入口。 |
| 可用重建算法 | 支持基础动量 GL 与完整神经网络级联（含离线下载组件、本地环境检测与 CUDA GPU 加速）。 | 使用服务器端基础动量 GL 重建（含 RGB 参数预测），不提供完整级联选择与本地 Python 环境绑定。 |
| 产物保存方式 | 一键选择本地目录保存四件套产物，若目录中存在内容不同的同名文件则拒绝覆盖。 | 任务完成后通过浏览器逐份下载四个产物文件。 |
| 偏好持久化 | 保存左侧算法、校准参数与音频画布显示偏好至本地配置。 | 参数与音频画布高度/频率上限偏好随登录账号保存。 |

## 源码结构与延伸阅读

- **前端核心文件**：[Spec2WavPage.vue](Spec2WavPage.vue)（模式切换、标定与任务面板）、[SpectralCanvas.vue](SpectralCanvas.vue)（缩放平移画布与笔迹编辑）、[spec2wav-helpers.ts](spec2wav-helpers.ts)（默认值、校验与算法切换逻辑）、[pixel-stroke.ts](pixel-stroke.ts)（像素级画笔栅格化）与 [image-header.ts](image-header.ts)（图像尺寸预检）。
- **科学核心与后端**：[reconstruction.py](../../../../packages/phonetic_core/src/phonetic_core/spec2wav/reconstruction.py)（经典重建路径）、[adaptive.py](../../../../packages/phonetic_core/src/phonetic_core/spec2wav/adaptive.py)（动量 GL 与 Aoki 脉冲初始化）、[parameters.py](../../../../packages/phonetic_core/src/phonetic_core/spec2wav/parameters.py)（NumPy 参数回归推理）、[editing.py](../../../../packages/phonetic_core/src/phonetic_core/spec2wav/editing.py)（透视校正与音频保留相位编辑）、[spec2wav_models.py](../../../../backend/src/ptb_api/spec2wav_models.py)（接口契约）、[spec2wav_child.py](../../../../backend/src/ptb_worker/spec2wav_child.py)（隔离任务执行）、[m09_parameters.py](../../../../backend/src/ptb_worker/m09_parameters.py)、[paper_cascade.py](../../../../backend/src/ptb_worker/paper_cascade.py)、[vocoder_components.py](../../../../backend/src/ptb_worker/vocoder_components.py) 与 [model_runtime.py](../../../../backend/src/ptb_worker/model_runtime.py)。
- **桌面端扩展**：[m09_capture.py](../../../../desktop/src/ptb_desktop/m09_capture.py)（原生桌面四角截图选区）。
- **延伸文档与规范**：统一开发启动入口为 [Start-Research-Workbench.ps1](../../../../scripts/Start-Research-Workbench.ps1)，模块注册信息见 [registry.ts](../../app/registry.ts)，用户手册正文见 [m09.json](../../../../manual/chapters/m09.json) 与 [spectrogram-to-audio.md](../../../../docs/manual/spectrogram-to-audio.md)，设计与来源依据见 [ADR-M09-R1.md](../../../../docs/decisions/ADR-M09-R1.md)、[ADR-M09-neural-pipeline.md](../../../../docs/decisions/ADR-M09-neural-pipeline.md)、[ADR-M09-audio-drawing-grid.md](../../../../docs/decisions/ADR-M09-audio-drawing-grid.md)、[M09-source-map.md](../../../../docs/modules/evidence/M09-source-map.md) 及 [source-registry.json](../../../../third_party/source-registry.json)。
