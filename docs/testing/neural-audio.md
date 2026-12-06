# 神经音频本地测试版验收

任务 NEURAL-AUDIO-20261108，Windows x64，2026-11-08。实现范围为 SwiftF0 0.3.0、滤波 EGG 的 Praat AC、DPDFNet2-48k-HR。

## 数值与入口

- `scripts/verify_neural_audio.py` 使用既有 m09-vocos-eval 环境和未修改的官方推理包进行独立对照。16 kHz 输入的 SwiftF0 时间戳、F0、有声掩码和置信度逐帧一致，135 Hz 合成谐波信号的有效帧中位数为135.1323 Hz。全静音全部无声。48 kHz DPDFNet 最大样本差4.545e-7，16/44.1/48/96 kHz 返回原样本数且有限，未处理声道一致。DPDFNet 的数组适配使用NumPy FFT和SciPy resample_poly，重采样与官方librosa默认有所区别。
- `scripts/verify_neural_entries.py` 在 m03-compatible 科学环境验证 M01 sF0/派生列、M06 实际提取、M07 网格适配、M08 实际预览、M03 直接/交互式滤波 EGG Praat 与SwiftF0，及M01新eF0身份。M07完整LPC/残差分析额外验证得到150个脉冲、F0中位149.9055 Hz。M03完整导出检查新增原生SwiftF0/置信度CSV及原3张PNG。
- `scripts/verify_neural_recording.py` 经录音Service的真实process_start、独立后台进程、poll和工程版本提交处理48 kHz双声道注入录音。无需噪声样本，输出48000帧、原始版本和EGG声道逐样本一致。测试未打开实体设备。
- 源码Qt默认GPU路径通过M01批量副本、M03双曲线和三个合成/操控方法选项、M16双降噪方法。原输入摘要保持。截图与回执在`output/validation/neural-audio/qt-source/`。
- 已执行14项核心、79项模块/录音回归和103项契约/声学检查。最终冻结时前端879项检查全部通过，类型检查、说明书校验/构建、界面数据校验及前端构建通过，实际命令和退出码见包装回执。

## 排查记录

- 初始UI验收沿用了旧控件文案，按当前页面重定向后通过，产品断言保留。
- 开发机EGG环境需按项目入口设置进程内DLL路径，直接启动曾触发MKL延迟加载错误。验收脚本和新降噪子进程采用隔离PATH与既有源码绑定。
- EGG环境未安装SoundFile。新批量降噪子进程改用已有SciPy WAV解码/编码，float64与PCM32输入的未处理声道保留双精度。
- 原80项参数审计继续核对旧参数顺序、标签、单位和默认值，另核对新增30项。新sF0单位为Hz。
- 第一候选发现固定资源清单遗漏`resources/neural`，已修正构建入口，重新冻结。修复后的候选包真实执行SwiftF0及DPDFNet，许可与权重由同一内嵌目录读取。
- 一次成品验收未预置免安装缓存目录，触发原生首次启动选择窗口。已结束该次自有进程，后续通过现有`portable-cache-qa`种入专用缓存选择。普通用户首次启动仍执行正常位置选择流程。
- 一次验收进程退出后，其PID被Windows系统服务复用。验收外层改为同时核对PID和创建时间，不处理该系统服务。后续候选验收退出码为0，无剩余自有子进程。
- 一次冻结前检查因同期来源登记新增NSPP、覆盖清单尚未再生成而失败，按来源注册表重新生成覆盖及界面数据后879项全部通过，同期改动保留。
- 单声道输入即使联合EGG设置指定第二声道，也自动处理其唯一音频声道。独立子进程检查通过，返回原16000帧及处理声道0。录音模型处理读取完整所选版本，保留原始版本和非音频角色。
- 回读候选结果发现`derived`说明仍使用旧GCI文字。已将新版EGG的方法、派生列和两个时间轴说明在首个周期结果写出前统一设置，数值路径未变。源码入口同时核对新Praat标识与旧GCI标识，真实Qt结果数据库回读新方法和降噪来源，均通过。

## 候选成品与暂停范围

中间候选`PhoneticToolbox-314-20261108-201850-f591ec`，版本3.1.4 LocalTest，原EXE为499187594字节，SHA-256为`e5b2857b372220eeb47008f532b99f4782c4605778408cbc111b0783bb472c2b`。源码快照SHA-256为`832af5a4a9cb1f60d7bd160d8cdf3fe28114400ca9f2ea2f2d14bc6ec72b46f5`。此候选尚含上述旧元数据文字，未作为最终测试版交付。井井要求清理测试产物后，候选EXE和可重建副本已删除，只保留诊断及冻结清单。未上传发行渠道或推送源码。

- `scripts/package_local.py --version 3.1.4 --defer-cleanup`完成冻结、原生身份与MFA排除、来源许可和包体审计，证据`output/packaging/PhoneticToolbox-314-20261108-201850-f591ec/`。
- 同一候选EXE的`--verify-neural`通过Windows默认GPU Qt界面，覆盖M01真实桥降噪、保留EGG、实际计算降噪副本参数、M03关闭音频Praat时的滤波EGG Praat/SwiftF0双曲线、M06/M07/M08选择及M16双算法。证据`output/validation/neural-audio/final-neural/`，退出码0，无剩余自有子进程。
- 同一候选EXE的`--verify-distribution`通过科学环境探针、托管科学任务及回读、19模块帮助、声道原生组件、录音软件流程和音标等客户端流程。证据`output/validation/neural-audio/final-distribution/`，退出码0，无剩余自有子进程。此录音分发回归明确选择传统谱减，新模型的录音Service后台生命周期另见前述源代码检查。
- 同一候选的工程外执行、中文长路径安装卸载、缓存中断/并发/清理重开，以及真实免安装/安装换版通过。证据`output/validation/local-package-d85ff0a2/`。可见绘制阶段未取得Qt页面端点，验收整体保持失败；当时D盘空间已耗尽，不据此断言产品绘制失败，也不将其它通过项扩大为完整成品通过。启动对照未运行。
- 元数据修正后的构建`PhoneticToolbox-314-20261108-204054-0091e2`完成879项前端检查及冻结分析，在合并启动器时因`OSError: [Errno 28] No space left on device`失败，未产生有效EXE。日志和冻结源码清单保留，可重建的快照副本已清理，不继承上一候选的成品结论。
- 2026-11-08井井要求先不打包，以便继续其他测试。后续构建与验收均已停止，无待运行的本任务构建或验收进程。恢复打包等待井井后续指示。
- 本任务旧验收数据清理见`output/validation/neural-audio/cleanup-trials.json`和`cleanup-final.json`。失败候选的临时工程、安装器、更新副本及外部隔离缓存由既有`cleanup_local_package.py --reviewed-incomplete --apply`清理，112374文件、26079513932逻辑字节，报告和截图保留在原验收目录`evidence/`，清理后D盘约16.08 GB可用。196505600字节的不完整EXE单独核对摘要后移除，见对应构建目录`partial-exe-cleanup.json`。
- 初次删除失败构建`204054-0091e2`的中间目录时被自动审批拦截，仅返回`blocked by policy`，当时停止该项删除。随后井井明确要求把测试产物该删的全部清掉，本次在该授权下重新核对路径、联接和活动进程，工具执行通过，相关中间目录已删除。

## 2026-11-08 测试产物清理

- 范围仅为本任务五轮`build-PhoneticToolbox-314-20261108-*`的可重建快照、PyInstaller、冻结、宿主归档及启动器中间目录，三份未交付候选EXE、六轮私有`public/frontend-dist`、源码Qt隔离状态和遗留临时WAV、上游对照用的重复模型与包。目录由本轮打包报告和生命周期记录确认，失败原因先留证。每个最终绝对路径均位于核准工作树，逐项排除重解析点与活动进程引用后，用PowerShell原生删除。
- `output/maintenance/neural-task-cleanup.json`记录40个目标、37267文件、13629636357逻辑字节。该轮D盘实际可用空间从16037031936增加至29747683328字节，观测增量13710651392字节。另一个M18任务仍在活动，空间变化单列为磁盘观测值。
- `output/maintenance/neural-reference-cleanup.json`另清理6个目标、29文件、11281832逻辑字节，包括唯一残留`qt-source/scratch-q7pdpxqw/test.wav`。最终D盘约29.76 GB可用。本次共46个目标、37296文件、13640918189逻辑字节。
- 清理后46个目标全部不存在，本任务D盘验收/开发目录无遗留WAV、f32、ONNX、wheel、EXE或压缩运行副本。25份必要冻结清单/归档摘要/日志副本逐一SHA-256核对，正式3.1.3 EXE与其记录一致，内置SwiftF0权重与固定摘要一致，无Git跟踪文件删除。两个原有M18源码工作台进程仍在运行。验证回执为`output/maintenance/neural-cleanup-verification.json`。
- 规范源码、全部开发环境、M03运行时暂存、共用模型和当前正式3.1.3保留，未清理其它任务或用户研究资料。必要截图、数值结果、许可证、固定上游URL与生成配方保留。重跑上游对照时需重新准备其固定参考包，打包仍按井井要求暂停。

## 分发和剩余范围

SwiftF0权重随包。CPU运行库为固定的ONNX Runtime 1.24.4 Windows x64 CPython3.11官方wheel，约12.6 MB，DPDFNet权重约10.5 MB，首次需要时从官方源下载并按固定SHA-256核验。下载完成后可离线运行。采用此组件方式满足主包500,000,000字节限制。

DPDFNet尚未上传项目服务器。当前本地测试使用官方固定修订下载地址。MIT/Apache许可证、ORT第三方通知和资产摘要放在`resources/neural/`，来源目录同步登记。

源码功能及定向验证已完成。最终Windows测试包尚未交付，打包按井井要求暂停。自然录音听感、低上声和嘎裂声准确率等待井井试用。SwiftF0模型最低支持46.875 Hz，原生步长16 ms。实体采集、Mac及网页新模型路径未在本轮验收。
