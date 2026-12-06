# ADR-20261205：五项科研算法语义与口径修订

- 状态：已批准并实施（2026-12-05，由井井确认批准）
- 关联审查报告：`full-project-audit-20261205.md`（第 5 节）

## 背景

2026-12-05 全仓代码审查在科学核心中定位到五处涉及科研定义或数值口径的问题。遵循工程约束，审查阶段先冻结并在本次取得井井明确授权后统一修订、记录决策并补充回归测试。

## 决策内容

### 1. M14 音系归纳声母分类顺序（`transcription/phonology/rules.py`）

- **问题**：原 `_classify_initial` 将 `舌尖中` 匹配放在 `卷舌`、`龈后`、`龈腭` 之前，使含字符 `t`、`d`、`s`、`z` 的复合符号（如 `tɕ`、`dʑ`、`tʂ`、`tʃ`、`dʒ`）提前被归入 `舌尖中`，后续 `"tɕ"` / `"dʑ"` 分支不可达；带连音弧 `t͡ɕ` / `t͜ɕ` 先被判作 `塞音`。
- **决定**：先剥离合音连音弧（`\u0361`、`\u035c`）再识别塞擦音；将 `龈腭`、`卷舌`、`龈后` 部位匹配移到 `舌尖中` 之前。

### 2. M01 HNR 倒谱共轭对称与谐波带边界（`acoustic/hnr.py`）

- **问题**：原实倒谱镜像索引在偶数长度下偏移 1 位（使逆变换后 `fft(ay).imag` 非零，最大可达约 3）；相邻整数倍频点 `k * Hdelta` 同时落在两个带宽区间内并被双重扣除噪底。
- **决定**：改用严格共轭对称实倒谱赋值（`ay[N - half :] = ay[1 : half + 1][::-1]`，保持 Nyquist 自共轭）；记录已扣减的右边界 `prev_end`，各谐波区间保持互斥。

### 3. M03 EGG `slope` GOI 与旧版 F0 强制保留下界（`egg/events.py`、`egg/_legacy.py`）

- **问题**：`goi_method == "slope"` 原取导数绝对值 `np.abs(deriv_all)` 最大点，高基频（>200 Hz）漏谷在 5 ms 回退区间易误抓下一周期陡升的 GCI，造成 `CQ = 1.0`；`_legacy._calculate_gci_f0` 的 `vals < 100.0` 无下界过滤停顿长周期极低假基频。
- **决定**：`slope` 法在峰值右侧下降区间选择负向最陡斜率 `argmin(deriv_all)`（要求导数为负）；`_calculate_gci_f0` 按配置的 `min_f0`（默认 30 Hz）截断，即 `(vals >= min_f0) & (vals < 100.0)`。

### 4. M01 Praat 共振峰槽位尺度与扰动网格对齐（`acoustic/formants_praat.py`、`acoustic/jitter_shimmer.py`）

- **问题**：`compute_praat_formants` 无论用户传入何种 `max_formant` 均使用写死的成人阈值（200–1200 / <3200 / <4600 / <6000 Hz）；`compute_jitter_shimmer` 使用 `(k + 0.5) * hop`，相对 M01 主时间网格半帧偏移。
- **决定**：分槽阈值按 `scale = max_formant / 6000.0` 比例缩放（默认值 6000 Hz 下与原数值一致，儿童/高调样本可随 `max_formant` 自适应）；扰动窗心统一为 `k * frameshift_ms / 1000.0`。

### 5. M06 Klatt 谐波倍频跳变与决定性周期级 Shimmer（`synthesis/klatt/engine.py`、`spectral_filter.py`、`klatt_config.py`）

- **问题**：`engine.synthesize` 原在 `SHR >= 0.2` 处阶跃将有效基频乘 2；`apply_shimmer` 使用未设种子的逐样本均匀随机噪声调幅；`PARAM_DEFAULTS["Shimmer"]` 上界 0.1 与 `%` 单位不一致。
- **决定**：取消 `SHR >= 0.2` 的突变倍频处理；`apply_shimmer` 改用固定随机种子（默认 `seed=0`）的周期同步包络调幅，并保持向后兼容可选参数；`klatt_config.py` 中 `Shimmer` 上限修订为 `20.0`（%）。

## 影响与兼容

- 本批修订仅改变重算输出；既有磁盘任务结果、SQLite/XLSX 快照与 `.ptb.json` 元数据仍按原有记录字段原样读取，不重写历史文件。
- 对外数据协议与 API schema 字段名、单位键均保持兼容，版本记录同步更新于 [版本与协议](../../contracts/versions.md)。
