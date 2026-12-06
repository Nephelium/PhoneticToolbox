# ADR：声源预设统一到 VTL speaker 形状，基频抖动改接 flutter

日期：2026-11-20。状态：井井在本次对话中明确授权；预设与基频抖动均已在源码实现并通过源码级验证，浏览器 Wasm 运行包未重建（本机无构建目录与 Emscripten），井井决定 shimmer 补丁暂不改写、清音起点先保留原校准数值（改用 `voiceless-*` 列入后续任务），进度见计划的“分工与进度”一节。任务条目为台账 `M10-VTL-SOURCE-20261120`，实施步骤见[计划](../plans/2026-11-20-m10-source-and-model-visuals.md)。二维、三维外观改动不属于本决定，另记于 `M10-MODEL-VISUAL-20261120`。

本决定替代[声源气压曲线与可复现微扰](ADR-M10-pressure-perturbation.md)中关于 jitter 的部分，并修订其中 shimmer 的实现。气压曲线、随机种子和文档版本的既有约定继续有效。

## 现状

`source_models.py` 的 `voiced` 是本项目自定的硬编码值：声门半宽 0.2 mm、后部缝隙 3 mm²，不带 `pulse_shape`，落到模型中性值 0。JD2 的浊声一直使用这组值。W02 另走一条路径，由 `engine.py` 读取 speaker 文件的 `modal` 形状生成 `modal_source`。两个说话人的“常态浊声”来源不同，JD2 的值也不是 speaker 文件里的 `modal`（0.403 / 0.3995 mm、2 mm²、`pulse_shape` 0.5）。

`engine.glottis()` 把 `flutter` 固定写 0，并把同一个 `opening_mm` 同时写入 `x_bottom` 和 `x_top`。界面的“基频抖动 · jitter”通过补丁接口 `vtlSetSourcePerturbation` 调节 VTL 的 Schoentgen 随机相位强度。写 0 的原因在代码中没有注明，其来历未追查。

## 决定

### 预设来源

所有说话人的声源预设都从当前 speaker 文件中选中的声门模型（`Geometric glottis 2025`）的 `shapes` 读取，JD2 与 W02 走同一条读取路径。`source_models.py` 不再保存任何预设数值，只保留用户单位换算和取值范围。自定义 `voiced`、`voiceless`、`whisper` 三个预设移除。

随包 speaker 文件实际提供的形状如下，界面选项按当前说话人列出，不补造缺少的形状。

| 说话人 | 可用形状 |
| --- | --- |
| JD2 | `modal`、`pressed`、`breathy`、`h`、`stop`、`voiced-fricative`、`voiced-plosive`、`voiceless-fricative`、`voiceless-plosive` |
| W02 | `modal`、`h`、`stop`、`voiced-fricative`、`voiced-plosive`、`voiceless-fricative`、`voiceless-plosive` |
| M01 | 上列七项加 `pressed`；是否有界面入口在实施时核对 |

W02 没有 `pressed` 和 `breathy`，这两项在女性模型下不出现。耳语没有对应的 speaker 形状，随预设一并移除（井井 2026-11-20 确认）。

### 参数与取值范围

预设携带形状中的 `x_bottom`、`x_top`、`chink_area`、`lag`、`rel_amp`、`pulse_shape` 六项。形状里的 `flutter` 不进预设，改由下文的基频抖动设置统一控制，默认值取当前说话人 `modal` 形状的 `flutter`（JD2、W02 均为 25 %），切换预设不会改变抖动。上下缘位移分开保存，不再合并成一个开度。取值范围改用 VTL 原生范围：位移 −0.05–0.3 cm，缝隙面积 −0.25–0.25 cm²，相对振幅 −1–1，相位差 0–3.1415 rad，脉冲形状 −1–1，flutter 0–100 %。`stop`、`voiceless-plosive` 等形状含负值，现有的 0 下限会把它们截断，因此必须放宽。界面显示单位（mm、mm²）是否保留在实施时按现有控件决定，换算系数不变。

形状中的 `f0` 和 `pressure` 不进入预设，继续由基频曲线和驱动气压控制。依据是形状里的气压值互不一致（`breathy` 为 16000 dPa，`pressed` 为 3450 dPa，多个形状为 0），与 VTL 用独立层控制 F0 和肺压的做法相符。这一点已对照构建所用源码（`resources/vocal_tract/sources/VTL2.4-API-source.zip`，SHA-256 与 `scripts/build_m10_source.py` 所钉一致）核实：`GesturalScore.cpp` 第 5112–5131 行把声门形状换算成目标时从第 2 个控制量开始（`FIRST_SHAPE_PARAM = 2`，注释写明 0 是 F0、1 是肺压），F0 和肺压分别只由 F0 手势与肺压手势给出（第 5151–5183 行）。同一循环一直取到最后一个控制量，所以形状里的 `flutter` 是随形状生效的。

### 旧数据

已保存的工程、关键帧和个人构型里的声源是逐帧的显式数值。读取旧文件时保留这些数值原样合成。旧模式名 `voiced`、`voiceless`、`whisper` 继续可读，界面以“旧版数值”状态显示，不作为可选预设出现。新建的帧和随包起点改用 speaker 形状。

修订（井井 2026-11-20 决定，不提供切换入口，静默切换）：模式为 `voiced`、只存五项控制且张开、后部间隙、振动三项恰为旧默认值（0.2 mm、3 mm²、1）的声源，读取时改为当前说话人的 `modal` 形状，保留其气压与试听增益。判断与转换由 `source.is_legacy_voiced` / `validate_source` 完成，前端 `presets.js` 依据元数据 `legacy_voiced_values` 做同样的处理。改过任何一项或另存上缘的 `voiced` 数值视为用户编辑，仍原样保留。读取不回写文件，库中的数据在用户下次保存时才变为 `modal`；这类帧的音色随之改变。旧 `voiceless`、`whisper` 数值不在此列。反演模板库暂不重建（同日决定），反演仍固定使用旧数值。

### 基频抖动

“基频抖动”控件改为驱动 VTL 的 `flutter` 控制量，范围 0–100 %。VTL 的实现在同一份源码的 `GeometricGlottis2025.cpp` 第 672–677 行，注明依 Klatt & Klatt (1990)：`F0 += (flutter/50)·(F0/100)·(sin 2π·12.7t + sin 2π·7.1t + sin 2π·4.7t)`。它是确定性的慢速音高漂移，不需要随机种子。三个正弦之和不超过 3，所以 25 % 时偏移上限为 ±1.5 % F0，约 26 音分，100 % 时为 ±6 %。紧接其后的第 681–695 行是 Schoentgen (2001) 随机相位 jitter，强度取静态参数 `JITTER`，原生默认 10 %；即原版 VTL 默认同时开着 flutter 25 % 和 jitter 10 %。

实测（`tests/support/measure_m10_source_perturbation.py`，持续 /a/、F0 120 Hz、2 s、去掉前 0.3 s，逐周期峰值时刻换算 F0）：JD2 在 25 / 50 / 100 % 时最大偏移 ±24.3 / ±50.0 / ±100.7 音分，W02 为 ±24.2 / ±51.1 / ±100.1 音分，公式预测 ±26.2 / ±48.3 / ±100.9 音分，逐周期 F0 均方根误差 0.16–0.47 Hz；0 % 时残余 ±0.6（JD2）/ ±2.4（W02）音分，是峰值定位误差。经设置路径（默认值与显式 50 %）合成的结果与直接写原生向量逐项相同。数据见 `output/validation/m10-vtl-source-20261120/perturbation-after.json`。

`engine.glottis()` 不再把 `flutter` 写 0。Schoentgen 随机相位 jitter 在所有合成路径中强度置 0，原 jitter 控件、区段特征和文档字段不再驱动它。旧文档里的 jitter 值可读，不参与合成，界面提示已停用。

默认值取形状自带的 25 %，与预设统一到 VTL 的方向一致。**这会让实际 F0 在手绘曲线、钢琴定音和简谱音高上下浮动，上限约 26 音分**；需要精确音高时把控件调到 0。井井 2026-11-20 确认默认取 25 %，用滑块调整。

### 振幅抖动

shimmer 保留。现有补丁每个声门周期抽一个 ±20 % 以内的目标，用半余弦在整个周期内过渡，乘到声带位移振幅上。读代码时的三个疑点（碰撞压平、开相内持续变化、满量程偏小）已用合成输出测量：逐周期峰峰值的局部 shimmer（Praat local 定义）与强度成线性关系。

| 强度 | 0 | 5 | 10 | 20 | 50 | 100 |
| --- | --- | --- | --- | --- | --- | --- |
| JD2 局部 shimmer % | 0.43 | 0.86 | 1.49 | 2.81 | 6.91 | 13.54 |
| W02 局部 shimmer % | 0.47 | 0.64 | 1.04 | 1.93 | 4.66 | 9.34 |

0 时的 0.43–0.47 % 是测量底噪。目标因子本身的局部 shimmer 理论值为 (2/3)·0.2·s ≈ 0.133·s %，JD2 与之约 1:1，W02 约为 0.7 倍；跨周期过渡没有可测损失，满量程约 13.5 %，覆盖常见病理范围。

决定：本次不改补丁，存储语义仍为 0–100 强度，界面提示写明“强度 100 约对应声源目标 13 % 局部 shimmer，输出实测随说话人不同”。不改补丁就不需重编 Windows / macOS / Wasm 原生库，也没有新的来源登记。是否改成“每周期在闭合相切换、按局部 shimmer 百分比定标”另作待决事项提交井井；若改，按[来源规则](../../third_party/AGENTS.md)登记，并重建三端原生库与浏览器运行包。

### 实施细节

- `perturbation.py`：方法号 `m10/source-2`，`m10/source-1` 列为可读旧方法；设置字段 `flutter`（可省略，省略即取说话人默认）、`jitter`（只读保留）、`shimmer`、`seed`；`DEFAULT_PERTURBATION` 的 jitter 为 0；`perturbation_value()` 统一给出生效值。
- `engine.py`：`default_flutter` 从 `modal` 形状读取；`glottis()` 写入当前 flutter；构造时即调用 `configure_perturbation(None)`，原生 Schoentgen 强度在所有路径恒为 0，shimmer 与种子照旧；`pitch_level_gain` 的参考向量 flutter 写 0；元数据增加 `default_flutter`。
- 全局调整、区段特征、协同发音和超音段：`flutter` 与 `shimmer`、`jitter` 同属声源控制，取值 0–100；只有 shimmer 需要原生补丁接口。
- 反演重合成、句子反演及其子进程显式使用 flutter 0、shimmer 0，保持反演行为不变。训练工程的 `configure_perturbation({"jitter":0,"shimmer":0,"seed":1})` 原生调用参数不变，但未显式给 flutter 时 `glottis()` 会写入 25 %；训练工程使用自己的 glottis 向量时不受影响。
- 偏好字段 `frame.perturbation` 接受 `flutter`；界面滑块改驱动 flutter，默认显示说话人值；旧文件 jitter > 0 时在声源面板提示“已保留但停用”。

## 影响与边界

JD2 的内置起点、文字合成、演唱和反演重合成的音色会变，属于本次授权的默认值变更。W02 的 `modal` 现在已取自 speaker 文件，它的变化来自 flutter 和 jitter。声道形态参数、面积函数和声管求解不在本决定范围内：固定显式声源、flutter 0 的前后对比（`tests/support/measure_m10_source_baseline.py --compare`）中 24 个姿态的几何、面积、无扰动音频摘要全部一致，144 项差异全部属于带种子的 jitter 组，原因是 Schoentgen jitter 停用。

反演模板库、元音校准和男性辅音实测是用旧 `voiced` 生成或测量的。第 2 步评估哪些需要重建，哪些把生成时的声源数值固化在构建脚本里；评估前不声称这些旧证据适用于新预设。

训练工程 `F:\TensorTract3_Train\src\tt3` 已只读核对：训练数据的常态浊声以 JD2 `modal` 为中心，`lag` 和 `pulse_shape` 与 `modal` 相同，flutter、jitter、shimmer 都是 0，上下缘同值。逐项数值和行号见计划的“摸底结果”。训练工程直接导入主仓的 `Engine`，`configure_perturbation`、`gmin` / `gmax`、`reset_tube`、`block_tube` 必须保持可用。

## 验证

- 每个 speaker 解析出的预设与 XML 数值逐项相等；源码中不再有预设数值字面量；JD2 与 W02 调用同一读取函数。
- 界面选项与当前 speaker 的形状列表一致，三语文案同步。
- 各旧版本文档读入后，用显式声源数值合成的结果与改动前的基线摘要一致（jitter 停用带来的差异单独说明）。
- flutter 为 0 时输出 F0 与控制值一致；非零时测得的 F0 偏移与公式相符；旧 jitter 入口不再被调用。
- shimmer 的测量扰动与设定值相符，方法和数据写入验收报告。
- 统一门禁 `run_quality_gate.py --scope app` 通过。

听感自然度、其他平台和最终 EXE 不在本决定的验证范围内。
