# 2026-11-18 工作台代码与科研方法审查

审查对象为 Windows 工作树中当时的 3.1.5 源码，基线提交为 `e7d78bbb`，包含其上的未提交改动。**优先修 M03 切回 GCI 后沿用 Praat 曲线，以及 M01 频谱斜率使用错误的 FFT 频点。** 两者都能得到看上去合理的数字，常规打开页面或检查文件格式很难发现。下列清单记录现状和修复验收条件。此次实际修改限于架构、规范及审查记录。

## 已复现的科研与计算问题

| 编号及优先级 | 触发条件、结果和影响 | 代码归属与修复验收 |
| --- | --- | --- |
| S1 · P1 · M03 基频方法串用 | 在同一预览会话依次选择 GCI → EGG Praat → GCI。相同选区先得到 22 个 GCI 点，再得到 30 个 Praat 点，切回 GCI 后仍返回这 30 个 Praat 点，时间和值均沿用。影响交互预览中曲线的方法身份。 | [会话失效条件](../../backend/src/ptb_worker/egg_interactive_child.py)，`Session.update` 第 71–99 行及 [Praat 轨迹写入](../../backend/src/ptb_worker/egg_f0.py)。分开存放事件基频和声门电图 Praat 结果，或按方法重建。短录音、分块录音各做 A→B→A，与新会话直接运行 A 的时间、数值及缺失掩码逐项比对。此次复现的是短录音交互路径。 |
| S2 · P1 · M01 频谱斜率的 FFT 横轴错误 | 取实信号 FFT 的前半段，已排除 Nyquist，却用包含 Nyquist 的等分横轴给它标频率。在 16 kHz、200 样本窗中，第 62 号频点应为 4960 Hz，程序标成 5010.10 Hz，将其排除于 5 kHz 拟合上限外。构造信号得到 **−0.1063**，同一幅度和筛选规则用真实频点得到 **+1.5439 dB/十倍频程**。 | [spectral_slope.py](../../packages/phonetic_core/src/phonetic_core/acoustic/spectral_slope.py)，`compute_spectral_slope` 第 28–31 行。让频率数组与实际取用的 DFT 系数逐项对应。覆盖奇偶长度及带边强分量，核对各 F0 来源的 Slope 列，更新计算版本和旧结果说明。 |
| S3 · P2 · M01 原生 EGG Praat 轨迹重复 | 21 秒双通道输入跨过 20 秒块边界。主参数表正确分为 0–19.995 s、20–20.995 s。两块元数据的原生 Praat 时间分别覆盖 0.025–20.975 s、19.025–20.975 s，按 0.1 微秒取整有 **196 个相同时间点**。将原生观测拼成整条轨迹会重复计数。 | [分块导出](../../packages/phonetic_core/src/phonetic_core/services/acoustic_stream.py)，第 208、226–230 行；[清单汇总](../../backend/src/ptb_worker/acoustic_stream_child.py)按整个事件去重。导出按全局样本区间裁去上下文，或明确标出每块的有效区间和用途。用跨边界测试分别核对主表和原生清单。SwiftF0 有相似代码，本次未用神经模型复现。 |
| S4 · P2 · M05 无信息输入仍给出同步建议 | 4 秒全零音频配变化的唇开度，返回 **−2.000 s**，正好是搜索下界。全常数唇开度也得到该下界；全部缺失则回到 0。相关性在这些条件下无法确定偏移。适配器把这些数值标为可用；需要用户采纳才会应用。 | [偏移估计](../../packages/phonetic_core/src/phonetic_core/lip/alignment.py)及[建议接口](../../backend/src/ptb_worker/m05_alignment.py)。在候选重叠段检查两轨方差、有效时长和可辨识的峰值，无法估计时返回不可用及原因。保留可识别的正、负和真零偏移作为对照。 |
| S5 · P2 · M01 只选强度也会因提取基频失败 | 16 kHz、20 ms、200 Hz 正弦波，只选 Intensity，关闭 REAPER 和仅有声筛选。分块入口抛出 `analysis_praat_pitch_failed`。该输入可算矩形窗强度；60 ms 与 250 ms 对照经同一入口分别返回 12 和 50 个有限值。短音段或单独测强度时会丢掉整份结果。 | [analyze_audio](../../packages/phonetic_core/src/phonetic_core/services/acoustic.py)，第 90–125 行附近先运行 Burg 和 Praat F0。按所选列及有效筛选条件确定实际依赖。验收纯强度、需要基频的派生列和仅有声筛选三种请求，分别核对行数与失败策略。 |
| S6 · P2 · M01 奇数长度能量窗少取一个样本 | 22.05 kHz、20 ms 窗应有 441 点。内部帧左右各取 220 点，右端排除，共 440 点。当唯一单位脉冲位于第 441 点时，强度返回 NaN，RMS 返回 0。441 点矩形窗的参照值为 67.5350 dB、RMS 为 1/21。该 dB 值采用实现的 20 µPa 参考和单位幅值约定。 | [energy.py](../../packages/phonetic_core/src/phonetic_core/acoustic/energy.py)，第 41–45、74–78 行。先定义完整采样窗两端再裁文件边界；分别测首、中、末帧和奇偶窗。M01 的强度、静音参考及 M06 调用同一强度实现，需核对连带变化。 |
| S7 · P2 · M10 普通反演的测得 F0 与回放控制不一致 | 约 380.95 Hz 合成正弦，前端普通反演在中间 40 帧均保存 380.9524 Hz。将这个值送进普通轨迹渲染，传给声门的控制值为 **350 Hz**。这会让研究者看到的轨迹和用于重合成的驱动值不同。 | 原前端估计 `frontend/src/modules/vocal-tract/inversion.ts`、原回放接线 `frontend/src/modules/vocal-tract/InversionDialog.vue` 与原声门控制 `packages/phonetic_core/src/phonetic_core/vocal_tract/inversion_audio.py` 第 36 行（相关反演与序列功能已迁至 VoxFigura 并自本地工作台移除）。按模型能力处理超界值，并让工程和界面能区分观测与实际驱动。验证 350 Hz 两侧及重开工程。此项用记录控制参数的替身核对渲染入口，未测原生输出音高或听感；整句 SwiftF0 反演另有范围。 |
| S8 · P2 · M03 短录音的 Praat 失败使整个预览丢失 | 同一 20 ms 双通道文件，只开音频 Praat F0。下限 30 Hz 时返回预览，75 Hz 时报 `pitch_failed`。两者都缺少足够的分析上下文，频率下限却决定了波形等其余内容能否显示。 | [egg/f0.py](../../packages/phonetic_core/src/phonetic_core/egg/f0.py)第 30 行仅对一段下限范围做短输入处理。对实际算法的无完整帧情形返回空 F0，让可计算图层正常显示；保留错误配置和真正后端故障的区分。 |

P1 表示会悄悄改变科研值或方法身份，建议优先修复。S1 经预览协议的两个合法方法值复现；[当前页面默认配置](../../frontend/src/modules/egg-analysis/state.ts)使用 `praat/2`，本轮未找到直接切换两种算法的页面控件，也未在 Qt 中点击复现。普通用户在界面勾选或取消显示 EGG 曲线是另一种操作。P2 各项的影响限于上表指定的入口与数据。若要判断旧工程是否受影响，需核对当时的程序版本、参数、操作序列及实际使用的结果列。

### 可重复的数值检查

- **S1、S8** 在 `.venv/m03-compatible` 中将合成的双通道 float32 WAV 写入内存，经 `Session(raw).update(config)` 实际生成预览。S1 使用 16 kHz、1 秒、两路 120 Hz 正弦，相位差 0.3 rad，选区 [0.1, 0.4) s，仅打开 EGG F0。第一轮 GCI 首点为 0.10415625 s、120.30075 Hz，Praat 及切回后的首点均为 0.10000 s、120.00158 Hz。S8 使用 320 采样点，两路分别为 120、200 Hz。
- **S2** 令 `t=np.arange(1600)/16000`，`y=np.random.default_rng(42).normal(0,.1,1600)+np.sin(2*np.pi*4960*t)`。F0 固定 400 Hz，每帧 5 ms，取索引 10 的 5 周期 Hamming 窗 `y[700:900]`。沿用原 50 dB 动态范围、75–5000 Hz 和相同的幅度数组，只将频点换为 `k*16000/200`。拟合保留 61 个频点，当前实现保留 60 个。
- **S3、S5、S6** 通过 `iter_parameters` 和 `compute_energy/compute_rms` 分别检查分块发布与窗口计算。S3 用 16 kHz、21 秒，EGG 为 100 Hz、幅度 0.6，音频为 200 Hz、幅度 0.2，选择周期存储和 `praat/2`。S5 的幅度为 0.5，矩形窗参照为 84.9485 dB。S6 的零数组长 3000，帧距 50 ms，检查索引 1 的帧，只在索引 1322 放单位脉冲。
- **S4、S7** 使用合成轨迹。S4 取 8 kHz 零音轨、`t=np.arange(120)/30`、唇开度 `sin(t)`，用常数和全 NaN 作对照。S7 令 `inferTrack` 处理 16 kHz、1 秒、频率 8000/21 Hz 的正弦、单候选构型，随后在 Python 的 `_render_track` 入口记录传给 `engine.glottis` 的 Hz。

## 主页与交互

| 编号 | 观察与影响 | 修复或优化验收 |
| --- | --- | --- |
| U1 · 已复现 · M09 按钮外框 | 从真实 AppShell 首页进入语谱图转音频，未选图时，预测按钮被禁用，外层提示 `span` 可聚焦。浅色和深色下，该层均得到 `outline: 2px solid`、`outline-offset: 2px`。公共按钮规则只覆盖内层原生控件。 [页面模板和局部样式](../../frontend/src/modules/spectrogram-to-audio/Spec2WavPage.vue)第 147、166 行 | 保留键盘用户读取不可用原因的入口，改用公共底色或提示文字焦点状态。用 Tab 验证禁用和可用两种情形，检查实际焦点层和按钮。 |
| U2 · 已复现 · 侧栏残留隐藏筛选 | 主页新会话有 19 个侧栏工具。输入 M09 后剩 1 个，折叠后搜索框不可见，图标栏仍只有这 1 个入口。展开并清空后才能恢复全部图标。 [AppShell](../../frontend/src/app/AppShell.vue) 的 `visible`、`.sidebar-toggle`、`.nav-group` | 折叠时显示全部图标，展开后可恢复原查询；或在折叠栏提供可见的筛选状态和清除入口。验证有匹配、零匹配、展开往返。 |
| U3 · 文案优化 · 首页版本 | 当前主页渲染固定文字 `PHONETIC TOOLBOX 3.0`，项目版本来自 [version.json](../../frontend/src/version.json)。同一版本信息有两套来源。 | 若这里表示软件版本，绑定应用版本；若只表示产品系列，使用不带小版本号的品牌文字。 |

独立 Chrome 157、1280×800 的本机截图保存在 `output/validation/code-review-20261118/home.png` 和 `m09-focus.png`。使用项目 `frontend/tests/p04-resize.html` 挂载实际 AppShell、本地合成研究上下文和源码样式。外部请求被阻断。M09 的外框出现在包裹层，统一清除所有控件焦点样式会损害键盘使用。主页和控件的样式所有者、参照页面及验收动作已写回[界面规范](../design/UI_SPEC.md#主页与控件复用)。

## 需要井井裁定的科研口径

- **M01 唇形缺帧。** `interpolate_lip` 先移除缺失源点，再在线性插值时跨越整个空段。令 0–10 秒各有一行，仅首尾开度为 0 和 1，中间九行缺失；得到 0.1、0.2……0.9 九个有限值。在掉脸或遮挡的场景中，导出曲线会像连续观测。建议明确可跨的缺失时长、是否输出有效掩码及旧表的解释。这涉及历史兼容。 [唇形对齐](../../packages/phonetic_core/src/phonetic_core/acoustic/lip.py)
- **M01 SHR 的方法名与标时。** 正式说明书已经写明当前值为 0.5F0 和 F0 邻域两处峰值的幅值比，截断到 1。这与 Sun 方法对多阶谐波及次谐波的求和有区别。代码另外将 40 ms 窗的中心放在标记时刻后 20 ms，而该帧的 F0 取标记时刻。快速起声或转调时两者取样位置不同。建议在方法导出中写明简化定义和窗口约定；若改为居中或另加上游方法，设置独立版本，用具有已知开始时刻的调制信号对照。此次没有计算与上游算法的语料级差异。 [现有实现](../../packages/phonetic_core/src/phonetic_core/acoustic/shr.py) · [Sun 原文](https://ieeexplore.ieee.org/document/5743722/) · [Sun 对求和方法的说明](https://www.isca-archive.org/icslp_2000/sun00d_icslp.html)
- **M15 反应时与分析单位。** 当前按会话各出一行，每试次取最后一次完成的作答。有限非负 RT 用于描述统计，正确率分母为可评分的完成试次。核对了样本标准差、R type 7 分位数以及缺失分母。计时使用响应窗开启到按键处理的客户端时间，事件时间另存；这些测试没有测量声卡启动、键盘硬件延迟。一个被试的多次试次不能从这里直接当作多个独立被试。 [汇总实现](../../frontend/src/modules/perception/analysis.ts) · [计时实现](../../frontend/src/modules/perception/runner.ts) · [R 分位数定义](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/quantile.html)

## 可优化的执行路径

| 位置 | 现有开销或维护风险 | 建议与衡量方式 |
| --- | --- | --- |
| M03 拖动微观游标 | 启用 SwiftF0 或 EGG Praat 后，`Session.update` 的条件每次都可成立；`populate` 重新计算所选轨迹并清空主图缓存，`preview_files` 原有的微观游标复用失效。 | 先修 S1，再按输入、通道、有效方法、滤波和区间缓存；记录只移动微观游标时的后端调用次数、延时和结果字节。此轮未做耗时基准。 [会话](../../backend/src/ptb_worker/egg_interactive_child.py) · [主图缓存](../../backend/src/ptb_worker/egg_preview.py) |
| M01 EGG Praat 批处理 | 周期提取和参数块会各自对带上下文的 EGG 运行 Praat。两层的时间网格与裁边用途不同，直接合并会有数值风险。 | 先记录同段调用次数与 CPU 时间；若复用已有轨迹，同时逐点验证周期中点和参数网格两种导出的边界和缺失。 [分块实现](../../packages/phonetic_core/src/phonetic_core/services/acoustic_stream.py) |
| 主页和模块生命周期 | 注册表已有全部 ID，`AppShell` 又在页面布局、通用回退、播放条和保存关闭分支维护多份模块名单。总架构原先也漏列 M19，本次已补正。 | 先把“已注册模块各有一个真实页面和对应关闭行为”写成一致性检查。逐步迁移可声明的能力；保存失败、录音中断和实验暂停继续走各自的业务处理。 [注册表](../../frontend/src/app/registry.ts) · [工作台宿主](../../frontend/src/app/AppShell.vue) |

## 冗余代码候选，等待审核

| 候选范围 | 成立依据 | 删除前的最小验证 |
| --- | --- | --- |
| [acoustic/__init__.py](../../packages/phonetic_core/src/phonetic_core/acoustic/__init__.py) 第 12 行的第二次导入 | 第 5 行已经从同一模块导入同名的 `compute_spectral_features_batch`。 | 保留首次公开导出，验证包级导入与频谱测试。 |
| [vocal_tract/session.py](../../packages/phonetic_core/src/phonetic_core/vocal_tract/session.py) 第二处 `import uuid` | 在同一模块第 5、28 行导入同一个模块。 | 留一处，验证会话创建和 ID 生成。 |
| [services/acoustic.py](../../packages/phonetic_core/src/phonetic_core/services/acoustic.py) 的 `wav_path` 与空 CPP 分支 | 固定字符串没有读者；检查 `CPP_pF0` 后分支体仅有 `pass`。CPP 的实际计算和带后缀的输出位于其他位置。 | 只去掉死赋值与空判断，用包含 CPP 的请求核对列名、掩码、数值。 |
| [recording/capture.py](../../desktop/src/ptb_desktop/recording/capture.py) 的 `stop_error` 局部变量 | 异常已经由 `self.fail(...)` 记录；初始化和再次赋值都没有读者。 | 保留异常处理、流关闭失败的重试和写盘等待，运行录音恢复测试。 |
| [acoustic/reaper_python.py](../../packages/phonetic_core/src/phonetic_core/acoustic/reaper_python.py) 中 `prev_*` 与空补帧分支 | `prev_f0`、`prev_corr` 只有写入；`prev_frame` 只用来进入一个 `pass` 分支。 | 限定在重采样函数，保留现有有声/无声输出与空帧行为；用冻结样本逐帧比对。 |
| [acoustic/shr.py](../../packages/phonetic_core/src/phonetic_core/acoustic/shr.py) 中 `logf` 至 `lowerbound` 的旧计算 | 生成的对数网格、移位数组和频率界限没有进入当前双峰值计算。 | 先明确上文 SHR 的维护方向，保留前方有效性检查与来源说明；用有限值、静音及 NaN 对照输出。公开参数 `shr_threshold` 的兼容性单独审阅。 |
| [WorkspaceView.vue](../../frontend/src/app/WorkspaceView.vue) 的通用预览入口 | 唯一产品挂载受排除名单控制，该名单覆盖当前注册的全部 19 个 ID。它仍是源码中未来模块的回退模板。 | 属功能级候选。先决定未来模块缺少页面时应提示还是允许通用预览，再核对动态加载、测试及构建；保存草稿和音频状态的共享实现仍有其他调用。 |

重复名称或低调用数不足以支持整目录删除。历史 v2 资源、TextGrid 兼容导出、独立科学环境、生成协议与原生资源仍各有不同用途。Ruff 0.15.6 对 `legacy_parameters.py` 报语法错误；项目 CPython 成功编译，旧参数输入专项 18 项通过，未把这条工具告警列为故障。

## 覆盖与验证

| 范围 | 本轮实际验证 | 证据边界 |
| --- | --- | --- |
| Python 源码与依赖层 | 项目 CPython 3.11 对 backend/src 232、desktop/src 87、phonetic_core/src 142、ptb_node/src 12 个 Python 文件执行内存 `compile(..., 'exec')`，共 473 个。另跑架构边界检查与 Ruff 定向扫描。 | 编译验证语法；动态导入、运行环境及科学正确性看下列专项。 |
| 核心与架构 | `test_acoustic_alignment`、`test_acoustic_review_20261102`、`test_acoustic_audio`、`test_segmentation`、`test_m09_editing`、`test_m06_r6`、`test_vocal_playback_range`、`test_vocal_singing`、`test_boundaries` 共 110 项通过。 | M01/M06/M09/M10 部分算法及结构。 |
| 科研对照 | `tests/parity` 的 `test_lpc_reference`、`test_lpc_boundaries`、`test_pitch_manipulation`、`test_phonology_induction`，以及 core 的 `test_acoustic_associations` 共 112 项通过。 | 包含 M04 与直接 DFT 对照、M08 旧输出、M14 归纳及 M01 时间关联；历史一致性与方法有效性分别判断。 |
| 后端及桌面 | `backend/tests/test_m01_legacy_inputs.py` 18 项；`test_mfa_retention`、`test_local_retention`、`test_m12_annotation`、`test_m16_recording`、`test_paper_annotations` 共 91 项通过，后组有两条测试客户端依赖弃用提示。 | 含 M11 留存、M12 标注、M16 录音工程和 M18 批注。未接实体录音设备，未评估 MFA 对齐准确率。 |
| 前端与实际页面 | `frontend` 下 `npm run typecheck` 通过，`npm test` **939 项通过，0 跳过**。用项目既有 Playwright、独立 Chrome 和新浏览器配置实测首页与 M09。 | 前端通过数包含先运行的 M15 等子集。M02/M07/M13/M17/M19 等有前端回归覆盖，未逐模块实测所有科研输出。 |

Python 测试用 `.venv/m14/Scripts/python.exe -B -m pytest -p no:cacheprovider -c tests/pytest.ini -q` 加上表文件，并用当前工作树的 core、backend 和 desktop 源码目录设置 `PYTHONPATH`。EGG 预览反例另用工程绑定的 `.venv/m03-compatible/python.exe`。此次未运行全量 Python 套件、Qt 宿主、安装包、线上服务、其他操作系统、真实语料总体评估或盲听。以上新反例和已有测试可以同时成立。

临时产物核对时，系统 %TEMP% 下本轮 pytest-1403、1404、1405 三个运行目录均已释放锁，未发现重解析点；后两者分别剩余 54、37 个合成测试 WAV。自动工具策略拒绝了这三处的递归清理请求，目录及 91 个 WAV 留待清理。本次审查的两张界面证据图单独保存在项目 output 中。
