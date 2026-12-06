# 数据协议与版本 · API 1.1 / M01-D

## 共享模型环境与完整级联（2026-11-16）

M09请求版本仍为m09/1。新增algorithm=amplitude_pipeline表示幅度8000步→64次脉冲GL→Mel→NAFNet1300步→BigVGAN，默认64次和pulse，显式不匹配时拒绝。历史neural_pipeline与legacy快照保留原默认值和重试方法。新增可选window_known/dynamic_known区分手动与预测条件，仅新完整级联进入任务快照，未提供时保持旧快照字段集合。图片超出工作预算时自动减半，输出JSON记录尺寸，原文件摘要和标定不变。原组件下载端点接受可选kind=vocoder|amplitude_pipeline，省略仍为声码器；状态增加环境/模型下载计划，失败返回受控原因码。无数据库变更。

## 音频语谱图显示与笔迹坐标

`SpectralStroke`增加可选的`canvas_width`、`canvas_height`及`frequency_fraction`，记录绘图时的逻辑像素宽高和Nyquist频率内的显示比例。新音频编辑按覆盖面积将画布笔迹映射至原STFT网格，固定图窗及用户频率上限独立于原网格尺寸；图片涂鸦继续使用校正图像素。缺失字段仍使用原网格，空字段从任务快照省略以保持旧请求摘要及重试。版本维持`m09/1`，无数据库结构变更。M09账号设置白名单补充`audioFrequencyMax`及`audioCanvasHeight`。

## 图片重建反相设置

`Spec2WavConfig.invert_image` 为可选布尔字段，默认 `false`，用于图片重建与图片涂鸦重建。开启后，校正图片按 `255 - gray` 反相，再进入绘图和既有幅值映射；预览与最终重建使用同一处理入口。音频藏信息不接受该设置。请求结构版本维持 `m09/1`，旧请求缺失此字段时沿用原行为；未反相的任务快照省略该字段，以保持已有请求摘要与重试条件。输出参数 JSON 记录实际反相设置，既有任务快照不重写。

## P16 审查修复（2026-10-01）

API 仍为 1.1.0，M01 JSON `metadata.computation_revision` 新增 `acoustic/1 | acoustic/2`。缺失字段默认 `acoustic/1`，新核心输出 `acoustic/2`，区分采样窗定位及 Burg 数量修正；结构版本仍为 m01/1，旧结果可读。普通阶段异常现在产生固定 `analysis_<stage>_failed` 失败码，合法无声与 NaN 语义不变。REAPER 回退原因可记录 `native_failed`，实际原生结果仍须含二进制哈希。

`FigureFontSnapshot.fallback_policy` 新增 `strict | portable`，缺失时默认 strict 保持历史任务行为，新前端显式提交 portable。实际字体名称与哈希继续记录在原字体结果元数据中。既有任务快照不重写。上述字段由 Pydantic 生成 OpenAPI、JSON Schema 和 TypeScript。

能力响应结构保持不变，内容按主机资源档和可信部署允许表收窄；维护/排空模式不宣告可新建计算任务，存储仅报告下载。历史 D08 的 7 天规则由 P07-POLICY 的 1 GB/3 天规则替代，历史文件以实际截止时间为准。

M03-C增加`m03/1`：`EggRequest`仅接项目/资源ID、SHA-256与`EggTaskConfig`，通过`jobs/egg/create`创建通用`egg_analysis`任务。`EggManifest`仅允许完整CSV/三PNG/双WAV组合和来源JSON。`sample-aligned/1`明确原生时间outer join、实际Praat帧时间、批次GCI插值/CSV静音遮罩、采样对齐半开ROI和双FLOAT64 WAV语义。重试保持原配置，字体快照依赖P04-FONT尚未接入，完整接口/预算/差异见[M03-C记录](../docs/testing/m03-jobs-report.md)。未改既有002/005表结构。

应用发行版本的唯一维护入口为 [release/version.json](../release/version.json)，当前应用与核心版本为 3.2.0，前端版本为 3.2.0，API 为 1.1.0。运行时分别使用已安装包元数据、生成的 `backend/src/ptb_api/protocol_version.py` 和 `frontend/src/version.json`。根目录 `pyproject.toml` 已升级为 v3.2.0 工作区配置（`requires-python = ">=3.11"`），不再承担旧 v2 2.2.0 打包配置。模块元数据唯一结构化清单位于 [contracts/modules.json](modules.json)。

## 3.1.x 神经与交互协议增量摘要（2026-11）

- **M01 / M03 SwiftF0 与 `egg_f0_method`**：M01 与 M03 均已扩展可选 SwiftF0 神经网络基频路径（按独立组件清单绑定，默认保留传统路径不改旧快照哈希）；M03 交互与批任务新增 `egg_f0_method` 字段以区分 GCI 事件基频与声门电图 Praat 基频。
- **M16 DPDFNet 神经降噪**：录音处理通道扩展基于 ONNX Runtime 的 DPDFNet 降噪组件（通过共享模型清单校验身份并由子进程隔离执行），旧谱减路径与既有 `recording/1` 协议保持兼容。
- **M09 / M18 `amplitude_pipeline`**：见顶部“共享模型环境与完整级联”一节，统一幅度 8000 步 → 64 次脉冲 GL → Mel → NAFNet 1300 步 → BigVGAN 级联与 RGB 参数预测组件身份校验。

## 唯一生成链

1. 手写源：[后端模型](../backend/src/ptb_api/models.py)、[M01模型](../backend/src/ptb_api/acoustic_models.py)、[任务模型](../backend/src/ptb_api/job_models.py) 及 API 路由。
2. `python scripts/generate_contracts.py` 生成 [OpenAPI](openapi.json) 和 schemas 中的 Audio、Selection、Track、Viewport、AcousticRequest、AcousticResult、AcousticFileManifest、AcousticBatchSummary、ResultManifestEnvelope JSON Schema。
3. `npm --prefix frontend run contracts` 从固定 OpenAPI 快照生成 [TypeScript](generated/api.ts)。生成文件禁止手改；同名模型不另写一份前端 interface。
4. 两条命令分别加 `--check` 或改用 `contracts:check` 检查漂移；版本使用 `python scripts/sync_versions.py --check`。

## 科学语义

- sample_count 是每声道的帧数；采样帧为严格整数，最大 2^53−1，防止 JavaScript JSON 往返丢失整数精度。采样率明确为 Hz。
- Selection 使用原始采样率与半开区间 [start_sample,end_sample)，允许空选区和 EOF 单帧；Viewport 校验不能越界，不能改成播放整个文件。
- times_s 是非负、有限、严格递增的真实秒数组；与 values、validity、reason 等长。合法的 0 是真实数值，缺失不能填 0。
- validity 区分 valid / unvoiced / missing / failed。valid 必须有有限数值且 reason=null；其他状态值必须 null 且说明原因。NaN/Infinity 无法作为合法协议结果。
- unit 与 backend、analysis_config_hash、source_ids 必填。P02 不冻结 80 参数的单位映射或实际算法版本；P03/M01 按原源码和黄金样例核定，不能凭参数名猜单位。
- JSON Schema 与 TypeScript 提供结构约束；等长、单调、帧边界等跨字段约束由 Pydantic 执行，不能宣称浏览器类型检查已验证科研正确性。

P05 新增 auth challenge/login/me/logout 与 projects list/create/get/rename，模型源为 backend/src/ptb_api/account_models.py，科学模型不变。两个模式发布同一 OpenAPI；local 账号接口返回不可用，未配置服务器返回 503，不提供假账号。Viewport 仍是跨进程结构，任务与额度待 P06/P07。新增接口是 API 1 的扩展，未改变既有科学字段语义。

## 兼容规则

2026-09-27 P07-POLICY 增量：新 FileConfig.max_output_bytes 上限为 1,000,000,000；历史 ResultFile 保留 5,000,000,000 读取上限。全部受管文件 manifest 新发布显式 policy_version=2，旧缺字段读作 1；本地 expires_at=null 保持无服务器期限。现存数据库迁移是独立门，usage 继续返回实际库政策。M08/M14 路由、operation 和结果联合类型保留。旧客户端如严格拒绝新增响应字段，须配套升级；此处不宣称任意旧客户端都兼容。详见[政策收口](../docs/testing/p07-policy-closeout-report.md)。

新增可选字段可以兼容扩展；单位、键名或状态语义改变必须升级 API major。应用版本与算法版本分开，科学依赖迁移要有 P03 证据。生成快照、包锁和来源登记与变更同批提交。

2026-10-14 M09 可选增量：Spec2WavConfig.vocoder 为 none/bigvgan，默认 none；默认值从任务快照排除，保持旧请求哈希。bigvgan 显式进入快照与来源清单，audio_draw 拒绝启用。增加本机身份保护的组件状态和固定组件下载接口，服务模式返回 404。输出保留原采样率与样本数，JSON 追加模型/增益元数据及 griffin-lim+bigvgan 方法标记，无数据库迁移。

## M01-D 新协议及旧行为差异

2026-09-09至10实施，API 1.1新增共享模型，科学schema单独标记`m01/1`，算法版本`legacy-numeric/1`、适配版本`m01-adapter/1`。当前HTTP路径及旧任务模型保持不变，尚未开放acoustic_analysis操作。新结构不改P02 Track的validity语义；旧值中的NaN无法判定生理或失败原因，因此M01使用独立mask结构。详见[验收报告](../docs/testing/m01-contract-report.md)。

| 差异 | 新边界 | 原行为保留范围 |
| --- | --- | --- |
| D01 请求 | 只收项目/资源ID和hash；拒绝owner、路径、native_tool、未知字段 | 本地目录权限待E，不把旧裸路径透传服务端 |
| D02 设置 | 14项默认值/控件范围相同；max_formant严格正值、min_f0小于max_f0，拒绝非有限和不合类型 | 原有失败配置仍保存在历史基线；核心兼容测试不改期望 |
| D03 参数 | catalog仅80键，拒绝空选/重复/Energy别名/显示名；legacy_service显式空keys表示服务无筛选 | SOE_pF0/SOE_rF0作为legacy_service_extension保留，不增加80键 |
| D04 缺失 | 有限数包括0原值保留；NaN/+Inf/-Inf分别null加1/2/3，正常mask为0 | 原因只有legacy_nonfinite_unknown，不从NaN猜unvoiced/failed |
| D05 记录 | 真实解码帧数/声道/dtype/采样率、14设置及选择/策略hash、版本/来源/实际后端 | 固定16000元数据已在B单列修正；native必须有实际二进制hash，异常文本转安全code |
| D06 关联 | 同账号同项目ready资源，hash/类型/期限重查；同名多候选明确歧义 | 返回input_expired只是边界错误，运行任务自动取消需F接入租约/提交检查 |
| D07 完成 | 单文件恰有完整XLSX+SQLite；批次保存全列表子任务和计数，complete只表示全成功 | 批次关闭可含失败/取消/未开始，不能当完整单文件manifest |
| D08 保留 | 分析结果从成功起至多7天；切分不晚于输入截止；本地无服务器TTL | 当前为策略和可信快照校验，PG原子发布/到期物理回收仍需F集成 |

times_s沿用实际核心帧网格，验证为i×frameshift_ms/1000且处于真实音频范围内，不能由显示窗重算。每列携带目录显示名和A审计单位；Intensity不是测量SPL，唇形无输入单位信息时明确unknown。JSON Schema/TypeScript只保证结构；跨字段和科学一致性由后端验证和独立黄金结果对照负责。

## M01-F2 兼容增量

API仍为1.1.0；既有请求和结果均保留。增加`/jobs/batches/create`、`/jobs/batches/list`、`/jobs/batches/{id}`及cancel，复用原子任务get/retry；未配置持久批次返回503。新请求`BatchRequest.schema_version=m01-batch/1`只收资源ID/hash与配置，owner仍由会话/本机会话推导。1000项批次JSON边界为1 MB，其他账号/任务小请求上限不变。

`AcousticTaskManifest.kind=managed_acoustic_files`表示真实已公开资产；完整参数结果恰有XLSX、SQLite及用于同源参数派生的无损JSON。原`AcousticFileManifest`是D阶段科学清单，保持可读；新worker清单不冒充它。`BatchView`返回有序音频名及真实子任务计数；科学schema/单位/NaN规则未变。

`/jobs/local-inputs`和`/jobs/local-results/{id}`仅为桌面宿主提供有界二进制能力：本次bearer和Origin先于读取验证，普通网页登录不可调用。`/jobs/parents/latest`仅返回同账号项目、相同原音频hash、已完整发布且仍可访问的父结果引用。来源与授权边界见[ADR-027](../docs/decisions/ADR.md)。

## M03-D 交互显示增量

m03/1增加preview模式与micro_center/micro_width_ms，只作用于交互绘图，旧单文件/批次/逆滤波的完整文件集合不变。旧模式幂等哈希排除新增微观默认字段。egg-preview/1 JSON中缺失值为null，频谱栅格只做有界显示。egg-inverse-view/1记录原IF图的频率/dB与相对中心采样时间，WAV科学数值不改。两套显示结构由Pydantic生成OpenAPI/JSON Schema/TypeScript。

M03-E1：`egg.ptb.json`增加`input_name`和`export_names`保存建议，固定内部名称/manifest结构不变，旧结果无映射时回退旧名。单文件`keep_*_f0`作为绘图开关，CSV两类F0独立保留，修正D阶段混用的行为；批次列选择不变。

M03-E3：微观输入范围恢复为 5–5000 ms。`egg-preview/1.micro_sample_stride` 为可选、默认 1 的显示抽点说明；原结果仍可读取。新宽窗口按原 V2 二次幂规则抽取波形点，完整事件保留。事件列表上限扩为 10000，覆盖 5 秒窗口及原 1 ms 最小峰距；不改默认算法、CSV/WAV 或旧模式的幂等输入。新范围请求需要本次更新后的服务端，旧服务端可能返回范围校验错误。

2026-09-13 M04-C：新增m04/1 LPC请求、配置、1024点谱值、managed_lpc_files清单与lpc_analysis操作。沿用已有API/任务/存储协议，新增 `/api/v1/jobs/lpc/create` 和字体检查接口，未更改既有字段语义或执行DDL。

2026-10-18 M04：可选 `analysis_channel` 为0起算的声道索引，缺省或null继续逐样本多声道均值。缺省字段在请求幂等输入及任务快照中省略，保留旧请求哈希语义。新结果JSON可含 `reference_spectrum`，记录同一分析片段经0.97预加重和Hamming窗的一侧FFT幅度，采用窗和归一化。显示及当前PNG明确将FFT峰值对齐LPC，只比较形状，不改1024点LPC或原FFT数组。旧结果缺参考数组仍可读取，重新分析后可叠加。新增声道请求需要同步更新的客户端与worker，无数据库迁移。

## M03-R2 临时预览增量（2026-10-01）

新增 EggPreviewSession、EggInteractiveResult 及本机/已认证资源的打开、更新、关闭接口。沿用 EggTaskConfig（仅 preview 模式）和 egg-preview/1，不创建 JobView 或改变 m03/1 正式产物。JSON通过严格模型的JSON入口校验，坐标数组恢复元组语义。新前端和配套平台适配器同时更新，未配置新通道的环境不承诺实时计算。边界见 [ADR-M03-R2](../docs/decisions/ADR-M03-R2.md)。
# 2026-10-02 M06 科研修订

M06 任务请求和结果外层传输仍 m06/1；CSV `__PTB_CONFIG__` 及 JSON config 改为 m06/2，新增 AH 曲线、`f0_transform={preset:null|假声|嘎裂,offset_hz:number}`。结果元数据新增 `computation_revision=klatt/2`、diagnostics（内部率、数字源参考、固定输出增益、最终防溢出衰减）。这些为受控资源内部文档，不改变 API 请求或数据库 schema。旧 m06/1 科学配置及无新完整快照的旧 CSV 明确拒绝，避免不可靠的 AV200 换算。见 [ADR](../docs/decisions/ADR-M06-R2.md)。

## 2026-11-02 审查修正增量

经确认，新声学结果使用 `acoustic/3`、`reviewed-numeric/1`，有界结果使用 `acoustic-bounded/2`。Intensity 改为 20 μPa 参考值，同一正均方输入降低约 5.0309 dB，数字静音及无效 Iseli 带宽为缺失值。新单位为 `dB_re_20uPa_assuming_samples_in_Pa_not_measured_SPL`，旧单位/版本继续读取，历史文件不重写。详见[科研决定](../docs/decisions/ADR-acoustic-review-20261102.md)。

2026-12-01 起，全零分析窗的谐波振幅、相关谱差和谱斜率记为缺失，使用 `acoustic/4`、`reviewed-numeric/2` 与 `acoustic-bounded/3`。此前的版本标签与单位仍可读取。[零窗处理决定](../docs/decisions/ADR-M01-zero-spectrum.md)

本机保留策略增加 `clean_unused_inputs`，默认 false。启用后仅清理应用管理的无引用导入副本，保护活动任务、待处理批次、存活结果及依赖链。旧请求省略该字段仍保持关闭，无数据库 schema 变化。

2026-10-15 M09 自动重建：增加algorithm、frequency_axis、auto_parameters以及reconstruction_profile=legacy/calibrated、phase_initialization=auto/pulse/random、inference_device=auto/cpu/cuda。旧快照省略新增默认字段保持幂等哈希；旧neural缺省auto_parameters仍为true。新UI先显式预测再以false提交当前值，固定calibrated避免编辑值切换算法。新笔迹size_unit=px、size范围1–200；旧笔迹不带单位仍保留旧栅格化。GL上限256。输出率0在新UI表示ceil(2*fmax)，比较PNG按输入频带与shape生成。GPU Python仅通过原生文件选择授权，不接受HTTP或前端原始路径，不修改数据库schema。

## 2026-12-05 科研算法语义修订增量

经审查确认并批准，执行五项科研语义与数值口径修订，详见 [ADR-20261205](../docs/decisions/ADR-20261205-scientific-semantics-revisions.md)：M14 音系归纳先剥离连音弧再把龈腭/卷舌/龈后部位匹配置于舌尖中之前；M01 HNR 实倒谱改用严格共轭对称与互斥谐波带宽扣除；M03 EGG `slope` GOI 改取峰值右侧最陡下降负斜率，旧版 F0 强制保留区间增加 `min_f0` 下界；M01 Praat 共振峰分槽阈值随 `max_formant / 6000.0` 比例缩放，扰动窗心对齐 `k * frameshift_ms / 1000.0`；M06 Klatt 取消 `SHR >= 0.2` 倍频突变，`apply_shimmer` 改用固定默认 `seed=0` 的周期同步包络调幅，并将 `Shimmer` 上限更新为 `20.0` %。既有机盘任务结果与对外 API schema 保持兼容，不重写历史产物。
