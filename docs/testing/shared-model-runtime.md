# 共享模型环境、完整级联与大图重建验收

日期：2026-11-16。范围：Windows 当前源码工作台、独立 Chrome、现有 CPU/GPU Python 与本机模型缓存。设计取舍见 [ADR](../decisions/ADR-shared-model-runtime.md)，台账为 `SHARED-MODEL-RUNTIME-20261116`。本记录不代表已有 EXE、生产网页或其他平台已更新。

## 实现

| 项目 | 当前行为 |
| --- | --- |
| 模型环境 | 兼容 PyTorch 模型共用 `model_runtime` 登记的解释器。首次实际使用会将已核验的旧绑定登记为共享环境，不复制环境、不向用户环境安装包。MFA 保持独立。 |
| 参数预测 | M09/M18 共用 RGB ConvNeXt 第 3584 步权重及既有 NumPy/SciPy/Pillow。原有 ONNX 模型继续共用其运行库。新登记的 PyTorch 模型默认使用共享环境。 |
| 完整重建 | 两处共用幅度修复 8000 步 → 脉冲初始化/Aoki GL 64 次 → BASE80 Mel → NAFNet 1300 步 → BigVGAN。内部窗长 20 ms、帧移 5 ms，原图窗长和动态范围作为修复条件。手动值和预测值的已知标记分别保留。 |
| 历史任务 | 新方法标识为 `amplitude_pipeline`，保留历史 `neural_pipeline` 快照及重试语义。GL 的迭代数和相位选项在切回时恢复。 |
| 定位器 | 5783 步专用定位权重及相邻 `operating-point.json` 校准配置进入共享模型缓存，解释器接同一选择器。权重与配置各自固定摘要并互相核对，不改变原阈值或几何策略。 |
| 大图 | 超过工作网格时按宽、高各约减半做块平均，必要时重复。整图、四点、RGB、涂鸦及直接重建共用规则，元数据记录原始/校正/实际尺寸。小图数值不变，原文件和时间/频率标定保留。 |
| 界面 | GL 隐藏声码器下载、状态和通知。重建算法选择声码器后显示环境/模型下载计划。缺时长或频率范围时，禁用预测按钮的外层可接收鼠标悬停并解释填写要求。 |

原图解码上限 2500 万像素、16 MB 图片文件、时长、FFT、计算网格和受管进程边界仍生效。100 万像素只作为内部缩小工作的目标，不再作为拒绝图片重建的条件。

实现涉及核心 `spec2wav/image_sampling.py`、`editing.py`、`reconstruction.py`、`adaptive.py`，worker 的 `model_runtime`、`model_archive`、`neural_runtime`、`cascade_components`、`paper_cascade`、`spec2wav_child` 及既有任务执行/预览入口，桌面定位器及任务桥，M09 Vue 与三语错误文案、契约和来源登记。正式 M09 说明书、模块 README、组件架构及生成清单同步更新。

## 下载体积与失败原因

原组件将模型和 CPU Python/PyTorch 一起分发。固定旧压缩包为 296,404,057 字节，展开约 848,216,175 字节。磁盘预检还计入压缩包和 576,000,000 字节余量，合计 1,720,620,232 字节。这是首次安装可用磁盘要求，不能写成模型权重体积或内存占用。

已有共享环境时，从固定旧 ZIP 通过 HTTPS Range 只读取模型、必要定义及许可，每个成员核对固定大小和 SHA-256，不重复取环境。实际在线下载 59 次请求共 59,944,834 字节，模型压缩成员为 52,013,524 字节，其余为 ZIP 元数据及读取开销。第二次安装无网络请求且不改有效登记。

新增幅度/NAFNet 的模型包已在本机生成并安装，压缩 22,978,100 字节、展开 25,001,859 字节，不含 Python、训练语料或训练入口：

- 路径：`output/build-shared-cascade-20261116-r1/PhoneticToolbox-Spectrogram-Cascade-amplitude8000-nafnet1300-r1.zip`
- SHA-256：`133897c0f73359944ccf159a622cc21c6c8a9ab2d45556614687a09a1c928a56`
- 清单 SHA-256：`fc462a58992523ae65ea675b90be45f371ac8e968a1f3b0d8cfff2c8f9381947`
- [固定元数据](../../resources/neural/manifest.json)中 `published=false`，本轮未上传。其他用户仍不能在线取得这一新完整组件。

对方最初刚点击即失败，版本未知，也没有对方日志，因此不能确认对方机器的具体根因。原界面吞并了失败明细。本轮区分 HTTP 403/404/429/服务错误、网络、TLS、超时、权限、空间、路径与校验/试运行失败，原生桥和前端均保留经过限定的公开原因码，不显示任意诊断路径。已发布旧声码器 URL 的在线分段下载成功，不等于对方网络正常；旧完整修复包未发布的状态继续明确显示。

## 实际联调发现并修复

1. 组件状态查询新增导入 `paper_cascade` 后，顶层 NumPy 在 Windows API 后台线程加载科学 DLL 时卡住，组件查询及其他请求超时。隔离 API 的延迟栈已定位到 NumPy 初始化。现将 NumPy 放在推理函数内部导入，新增独立子进程断言状态查询不导入 NumPy/PyTorch，Qt 再验恢复。
2. 正式 Windows Job Object 的 3 GB 聚合上限触发完整级联 `RuntimeError: bad allocation`，同输入直接调用可成功。保留失败证据，完整新级联设定有界 4 GB，旧方法预算保留。受限成功运行峰值 3,043,074,048 字节、耗时约 12.30 秒，进程组已回收。该内存值与安装磁盘要求分别记录。
3. 未登记异常经过二次 `AcousticFailure` 包装会产生 `Unsafe acoustic error code`。现通过有界 `FormatError` 保留安全公开码，资源不足映射为 `analysis_resource_limit`，未知诊断只公开 `execution_failed`，新增错误边界回归。
4. 权重单独迁入缓存后，定位器缺少原来同目录的 `operating-point.json`，实跑报缺少 `threshold`。现将这份 14,584 字节校准配置与权重一同固定校验、缓存，并验证策略中的权重 SHA，不用默认阈值替代原校准。缓存实际定位复验通过，新增两项成功/损坏边界测试。

失败诊断与成功回执：

- API 栈：`output/validation/shared-model-runtime/service-diagnostic-f9a94657f4c440728fa3f28df8ddb572/api-stack.log`
- 3 GB 失败：`output/validation/shared-model-runtime/bounded-30e995634b6f45688836e1302c5e342f/report.json` 与 `native.log`
- 4 GB 成功：`output/validation/shared-model-runtime/bounded-55a4352b960f4d258c14f65305b332af/report.json`

## 验证结果

| 检查 | 实际结果与证据 |
| --- | --- |
| 后端/核心/桌面定向 | 原定向 154 项及新增定位器 2 项均通过，覆盖共享登记、CPU/GPU、下载/损坏/原子激活、离线复用、大图/四点/RGB/涂鸦、旧快照/边界/parity、MFA 交付及定位校准回归。仅两项既有 Starlette/httpx/anyio 弃用提示。 |
| 前端定向 | 31 项通过，覆盖 M09、结果配置、公开错误码/结构化错误、三语及来源覆盖。 |
| 在线模型分段下载 | `output/validation/shared-model-runtime/online-4476e9b811d7437d964d40d879fe981f/report.json`。实际约 60 MB，完整成员校验、模型试运行、离线再安装通过。 |
| CPU 完整级联 | Torch 2.8.0+cpu，M09/M18 同输入、同条件的 0.12 秒 16000 Hz/1920 样本 PCM 完全相同。`cpu-923fa6ae168c4f018d3ad879ece0d041/report.json`。 |
| 可搬移模型包 | 隔离缓存、现有 CPU 环境安装运行 22.98 MB 包，不依赖研究配置/训练模块，M09/M18 PCM 完全相同，无环境下载。`cpu-0ae9571c9e0e4e959f7224d299b1a6db/report.json`。 |
| GPU 及定位器 | Torch 2.10.0.dev20250930+cu128，RTX 5090 Laptop GPU。手动与预测条件下两入口 PCM 最大绝对差均为 0，0.12 秒/1920 样本；5783 定位器从共享缓存读取权重与校准配置，在同一个 Python 执行合成单页 PDF，正常返回零候选，全程无下载。最终 `gpu-76bfa5ad012d4f2f9f1258018fd267c3/report.json`。漏校准配置的失败记录为 `gpu-ae2e63a58cbf4fcda6617948151d4de1/report.json`。 |
| 前端数学对照 | 15 组数组/标量与冻结研究原定义逐值一致，测试不导入训练工具。`frontend-reference-ab438788401a4db7afee8eb3f0dca3ff/report.json`。 |
| 真实 Qt | 默认图形设置，实际 WebChannel/API/受管 worker。缺神经组件时预测、GL 重建和保存，GPU 预测值及手动 14 ms/-60 dB 两次完整级联均通过。每次 0.2 秒，图片、WAV、JSON 共四文件正确，保存不覆盖不同内容。`output/validation/m09-parameters/desktop-0711baf0ac2c485a8cdd68363f9b4e85/report.json`。 |
| Chrome 界面 | 独立 Chrome/profile、实际 Vue、受控任务端口。浅深主题、三语、1440/1280/800 宽、缺项悬停命中、下载失败或下载中切回 GL、首次环境/模型提示、64 次/脉冲锁定及 GL 恢复通过。完整级联不显示可调 GL 的帧移帮助，避免混淆原图参数与固定内部网格。最终 `output/validation/m09-vocoder-ui/chrome-1794826089858/report.json`。下载计划与 Qt 最终截图已目视检查。 |
| 工程检查 | 前端类型、契约/UI 数据/三语生成一致、工作台构建通过。958 模块，既有大于 500 kB 分块提示保留。三语 11666 消息、待复核 0。 |
| 说明书与架构 | 正式说明书 strict 校验及 software 构建通过，22 章、1128 素材，无错误/警告。架构检查通过。为现有 CMUdict 许可补齐资源注册生成规则，未改字典或许可正文。 |
| 浏览器科学源包 | 本机复用已核验的运行时，374 份当前共享源码重新打包，SHA-256 `bbf5958428e9f19a275d0de4c2da9c7d0df320925ed37be5a85e886d1c06c22d`，本轮没有新下载运行时或部署。 |

文档/UTF-8/JSON/Python语法/本地链接检查覆盖2945文件，当前错误0，36项未改历史断链单列保留；定向 `git diff --check` 通过。完整文档回执为 `output/validation/shared-model-runtime/document-check.json`。

表内简写的 CPU/GPU/reference 报告均位于 `output/validation/shared-model-runtime/`。后端通过统一源码绑定后执行 `pytest -c tests/pytest.ini`，范围为 `test_shared_model_runtime`、`test_model_components`、M09 runtime/vocoder/image_sampling/pipeline/parameters/r1/boundary/linux_dispatch、`test_paper_cascade`、spec2wav parity、核心 editing、桌面 m09_bridge、`test_m11_delivery`。前端通过 `node --test` 执行 M09、结果配置、错误、i18n/module-b/error-i18n/source-coverage/source-notes 八个测试文件。

本机定位缓存导入的权重为 21,860,975 字节，SHA-256 `5a77a793895aaaa035e524418e2c4d761259bf4b4b362913d11e354f131170d2`，校准配置 SHA-256 `3259d755caba75e1eaa0004f09956b6e1b8cc168ec6ca8003175c91eb0c8c3e0`。用户重新连接 F 盘后已核对两份原件并复制到应用共享缓存，更新定位器绑定，原始 F 盘文件保留。

所有本轮已结束的隔离测试输入、WAV、数据库和 profile 按 `scratch-manifest.json` 核对后由统一清理入口回收。Qt 下自动收尾曾返回 retained，待自有进程退出后重试清理，成功验收目录及三次失败诊断目录现在均有 `deleted` 回执；保留报告、日志和必要截图。正式组件及源模型不在清理范围。

## 尚未验证或发布

- 没有构建新的最终 EXE、更新旧安装包、上传新组件、推送、公开发布或部署网页。新完整级联包和定位权重清单仍为未发布。
- 当前实际级联测试使用短合成谱图，不能作为 30 秒/极大图长期容量、真实音质、论文泛化或其他硬件的结论。
- CPU/GPU 各环境内两入口相同，不宣称跨 CPU/GPU 逐位一致。
- 定位器本轮验收验证环境与缓存可执行，合成页零候选不代表检测精度。仍使用既有研究推理入口及PDF工具，未制作独立定位器发行组件，独立 CPU 定位器和PDF工具全平台分发仍未验收。
- 未重新执行 Pyodide 中的大图计算、macOS/Linux 完整神经链、实体声卡听辨。新增正式说明书正文为中文，英日正文待翻译，界面三语已同步。

## 后续上传与测试包

井井在本轮源码验收后明确授权上传新组件并重新打包。2026-11-16晚间完整级联ZIP、5783权重与配套校准配置已上传，服务器与实际HTTPS回读完整大小/SHA一致，模型清单现为published。应用版本和网页没有发布。本段更新只涉及后续授权，前文保留原轮次证据边界。API首次准备另外修复检查子进程继承后台管理stdin而超时的问题，并将级联试运行的NumPy生成/验证移至独立子进程，47项定向及实际API首次下载/CPU检查/离线复用通过。最终EXE及后续结果统一见[发行验收](release-3.1.4.md#共享模型组件与晚间测试包)。
