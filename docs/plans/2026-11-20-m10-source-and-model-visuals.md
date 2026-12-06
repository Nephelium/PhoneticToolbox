# M10 声源预设统一、抖动重接与二维/三维模型外观重做

井井于 2026-11-20 提出并授权。本计划包含两类互相独立的改动，分别记账：

- **科研语义变更**（台账 `M10-VTL-SOURCE-20261120`）：声源预设统一到 VTL speaker 形状，基频抖动改接 flutter，振幅抖动改进。取舍见 [ADR](../decisions/ADR-M10-vtl-source-presets.md)。
- **外观与操作方式**（台账 `M10-MODEL-VISUAL-20261120`）：重做二维矢状面和三维模型的绘制、材质和交互。声道形态参数、参数名、范围、单位和到几何的映射一律不动。

## 摸底结果（2026-11-20）

工作树在 `main`（`e7d78bbb`），有大量同期任务的未提交改动，M10 相关文件多数已被修改或未跟踪。本任务只在这些文件上做增量修改，不还原、不整理他人改动。

训练脚本目录 `F:\TensorTract3_Train\src\tt3` 存在，可列出 14 个文件名（含 `constants.py`、`vtl_synth.py`、`synth_generator.py`、`state_bank.py`）。立项时读取被拒绝，同日访问范围放开后已只读核对，未改动训练工程：

- 训练用 JD2 和 `Geometric glottis 2025`。`constants.py` 第 91–94 行固定 `lag` 1.222044、`pulse_shape` 0.5、`flutter` 0.0，与 JD2 `modal` 形状的 `lag`、`pulse_shape` 相同；`m22_to_vtl19_glottis9` 令 `x_top` 等于 `x_bottom`。
- `synth_generator.py` 第 195–228 行（单位 cm、cm²、dPa）：浊声 `x_bottom` 0.04（随机 0.032–0.052）、`chink_area` 0.02（0.012–0.035）、`rel_amp` 1、气压 8000；静音 0.12 / 0.05 / 0 / 0；清塞音 0.24 / 0 / 0；清擦音 0.15 / 0 / 0；其他清音 0.10 / 0.04 / 0；送气 0.045 / 0.10 / 0。
- `vtl_synth.py` 第 48 行 jitter 和 shimmer 都是 0。
- 结论：训练数据的常态浊声以 JD2 `modal`（0.0403 cm、0.02 cm²）为中心，没有 flutter、jitter、shimmer，上下缘同值。新预设的 `modal` 与它一致，差别只在上下缘分开（0.0403 / 0.03995 cm）和第 3 步要打开的 flutter。
- 训练工程直接导入主仓的 `Engine`，用到 `configure_perturbation`、`gmin` / `gmax`、`reset_tube`、`block_tube`。**第 3 步改抖动时这几个接口必须保持可用**，停用 jitter 靠把强度置 0，不删接口。

## 实施顺序

1. 冻结基线：改代码前，对 JD2 和 W02 的一组固定构形（八个元音加 /l s n t/）记录声管面积函数和固定显式声源、固定种子下的合成音频摘要。只保留参数、种子和摘要，不保留 WAV。
2. 声源预设统一接入 VTL。
3. 抖动重接。
4. 二维矢状面。
5. 三维模型。
6. 统一门禁、定向验证、清理和记录。

## 一、声源预设

| 位置 | 作用 |
| --- | --- |
| `packages/phonetic_core/src/phonetic_core/vocal_tract/source_models.py` | 现有三个硬编码预设和取值范围 |
| `…/vocal_tract/source.py` | 校验、模式名、插值、`PULSE_CONTROLS` |
| `…/vocal_tract/engine.py` | 第 89–94 行仅 W02 读 `modal`；第 119 行内置辅音声源；第 197–212 行到原生九维的映射；第 496–499 行 info 输出 |
| `…/vocal_tract/session.py`、`animation.py`、`stop_timing.py`、`trajectory.py`、`inversion_audio.py`、`sentence_inversion.py` | 直接引用 `voiced` / `voiceless` 的调用点 |
| `…/vocal_tract/jd2_starters.py`、`frontend/public/vocal-tract/default-presets.json`、`factory/` | 随包起点里的声源值，先确认哪些是生成文件及其生成入口 |
| `frontend/public/vocal-tract/index.html`（`#sourceMode`）、`app.js`、`presets.js`、`keyframes.js` | 选项、`applyVoicedProfile`、`voicedProfile` 设置、提示文案 |
| `frontend/public/vocal-tract/locales/{zh-CN,en,ja}.mjs` | 三语文案 |
| `resources/vocal_tract/native/{JD2,W02,M01}.speaker` | 只读数据来源，不修改 |

验证：新增核心测试，逐项比对解析结果与 XML；更新 `phonetic_toolbox/tests/vocal_tract/test_source.py`、`packages/phonetic_core/tests/test_vocal_*.py`、`tests/architecture/test_scientific_invariants.py`、`frontend/tests/vocal-profile.test.ts` 等受影响断言，断言按新语义重写，不放宽容差；旧版文档回读后与基线摘要比对；独立 Chrome 检查两个说话人的选项列表和三语显示。

已核对：形状不控制 F0 和气压（`GesturalScore.cpp` 第 5112–5131 行，见 ADR）。待核对：M01 是否有界面入口；浏览器 Wasm 运行包是否打包了核心 Python 源码，若是则需按 `scripts/build_m10_wasm.py` 重建并更新 `resources/manifests/vocal-wasm-runtime.json`；反演模板库（`scripts/build_m10_inversion_banks.py`）、元音校准和男性辅音实测对旧 `voiced` 的依赖。

## 二、抖动

| 位置 | 作用 |
| --- | --- |
| `…/vocal_tract/engine.py` | 第 203 行 flutter 置 0；`configure_perturbation` / `restart_perturbation`；分析库固定调用 `(1,0,0,1,1)` |
| `…/vocal_tract/perturbation.py`、`document.py`、`session.py`、`animation.py`、`coarticulation.py`、`sequence_controls.py`、`suprasegmentals.py`、`inversion_audio.py`、`sentence_inversion.py` | 抖动设置的校验、文档字段、区段特征和反演重合成里的引用 |
| `resources/vocal_tract/sources/m10_source_perturbation.py` | 对 VTL 源码的补丁：seeded jitter 与逐周期 shimmer |
| `scripts/build_m10_source.py`、`scripts/build_m10_wasm.py` | 原生库与 Wasm 的构建入口 |
| `frontend/public/vocal-tract/index.html`（`#perturbationControls`）、`app.js`、`articulation.mjs`、`pitch.js`、`clip-pose.mjs`、`sequence-import.mjs` | 控件、区段特征定义、导入与恢复 |
| `backend/src/ptb_worker/browser_vocal.py` | 浏览器端 `source/perturbation` 路由 |

flutter 是 `GeometricGlottis2025` 现有的第 9 个控制量，改接预计不需要重编原生库。构建所用源码是 `resources/vocal_tract/sources/VTL2.4-API-source.zip`，flutter 公式已对照 `GeometricGlottis2025.cpp` 第 672–677 行核实，见 ADR。shimmer 若要改补丁，则需重编 Windows DLL 和 Wasm，并更新 `resources/vocal_tract/bundle-manifest.json`、`THIRD_PARTY_NOTICES.md` 与 `third_party/source-registry.json`；其他平台的原生库能否在本机重建待查，不能重建时记为未完成项。

验证：对持续元音提取逐周期 F0 和峰值，flutter 的偏移与公式比对，shimmer 的逐周期峰值扰动与设定值比对；flutter 为 0 且 shimmer 为 0 时输出与基线一致；同种子重复合成一致；旧 jitter 入口无调用（源码检索加测试）。测量脚本放测试目录或 scratch，不落 `scripts/` 根目录。

## 三、二维矢状面

| 位置 | 作用 |
| --- | --- |
| `frontend/public/vocal-tract/scene.js` | 二维、三维两个入口共用的 `VocalTractViewer`：矢状面的 SVG 绘制、控制点、标注、器官/气腔/叠加三种观察。`planar-viewer.js`、`planar-viewer.css` 实测没有被引用，本任务未改 |
| `geometry.mjs`（`sectionPaths`、`displayLips`、`referenceNose`、`connectedAirway`）、`anatomy.mjs`（`velumModel`、`registerNose`、`tongueEnvelope`） | 从原生网格切出截面和显示用过渡 |
| `assets/nasal-section.mjs`、`jd2-jaw.mjs`、`controls.mjs`、`model-pinch.mjs` | 鼻腔截线、切牙、控制点到参数的映射、双指缩放。`nasal-section.mjs` 由 `scripts/build_m10_planar_nose.mjs` 生成，要改走生成入口，不手改 |
| `v3.css`、`index.html`（`#sagittalButton`、`#headToggle`、`#teethToggle`、`#labelsToggle`、`#fullModelToggle`、`#focusView`、`#resetView`） | 样式与视图选项 |
| `packages/phonetic_core/src/phonetic_core/vocal_tract/planar.py`、`planar_reference.py` | 二维面积换算和冻结的参考数据，只读，不修改 |

可改的是线型、填充、层次、标注、过渡曲线的显示处理和拖拽手感。不可改的是控制点到参数的映射、参数限幅、面积计算和任何原生几何。

验证：改前改后在独立 Chrome 里对同一组构形截图（/a i u m ŋ/ 和圆唇、展唇、张口三档），浅深两种主题；`phonetic_toolbox/tests/vocal_tract/frontend.test.mjs` 的 13 项几何与拖拽测试、`frontend/tests/m10.test.ts`、`m10-r14.test.ts` 原样通过；`tests/e2e/vocal-planar.cjs` 通过；拖拽同一位移后回读参数与改前相同。

## 四、三维模型

| 位置 | 作用 |
| --- | --- |
| `frontend/public/vocal-tract/scene.js` | three.js 场景、材质（`MeshStandardMaterial`）、灯光、`OrbitControls`、控制点 |
| `geometry.mjs`（`oralMesh`、`displayLips`、`nasalOutlet`、`referenceNose`、`connectedAirway`）、`anatomy.mjs`、`airway-mesh.mjs` | 口腔、唇、鼻腔出口和气腔的显示网格 |
| `rigid-contact.mjs`（`dentalSolids`）、`surface-contact.mjs`、`floor-contact.mjs` | 牙齿实体与软组织贴合 |
| `assets/head.json`、`assets/nasal.json`、`stage-reference.mjs` | 人头轮廓和鼻腔参考网格及其配准 |
| `…/vocal_tract/engine.py`（`p0_mesh`）、`lips.py`、`resources/vocal_tract/sources/geometry_bridge.cpp` | 原生网格来源，只读，不修改 |

重点是鼻腔与小舌的过渡、鼻孔/嘴唇/牙齿与人头模型的对齐、嘴唇随唇部参数的形变，以及视角操作。对齐靠显示网格的配准和补面解决，不移动原生声道几何去迁就人头。

引用这些显示模块的还有同步视频（`video.js`）、剪辑片段编辑（`editor-clip.mjs`）、剪辑舞台（`frontend/src/modules/vocal-tract/duet-stage.ts`）和反演导出（`inversion-export.ts`），改动后一并回归。

验证：与二维相同的构形组，在侧视、斜前、正前三个固定视角做改前改后截图；唇部参数从最小扫到最大的序列截图；`frontend.test.mjs` 中鼻腔接缝、软腭、唇形三类测试和 `scripts/verify_m10_r11_geometry.mjs`、`verify_m10_r12_geometry.mjs`、`verify_m10_r11_display_contact.mjs` 通过；改前改后原生网格顶点和面积函数摘要一致。

## 分工与进度（2026-11-20）

井井 2026-11-20 调整分工。二维矢状面和三维模型（第三、四节，台账 `M10-MODEL-VISUAL-20261120`）由原对话继续做。声源预设收尾、抖动重接和统一门禁（第一、二节，台账 `M10-VTL-SOURCE-20261120`）交给另一个对话。两边在同一个工作树里同时改，没有分支隔离，按下表分文件。

| 归属 | 文件 |
| --- | --- |
| 代码对话 | `packages/phonetic_core/src/phonetic_core/vocal_tract/` 下除 `planar.py`、`planar_reference.py`、`lips.py` 之外的源码；`backend/`；`resources/vocal_tract/sources/`；`frontend/public/vocal-tract/` 的 `presets.js`、`keyframes.js`、`articulation.mjs`、`pitch.js`、`clip-pose.mjs`、`sequence-import.mjs`、`presentation-metadata.json`、`factory/`；构建与登记脚本；各测试目录 |
| 模型对话 | `frontend/public/vocal-tract/` 的 `planar-viewer.js`、`planar-viewer.css`、`scene.js`、`geometry.mjs`、`anatomy.mjs`、`airway-mesh.mjs`、`rigid-contact.mjs`、`surface-contact.mjs`、`floor-contact.mjs`、`controls.mjs`、`model-pinch.mjs`、`stage-reference.mjs`、`jd2-jaw.mjs`、`v3.css`、`assets/`；`scripts/build_m10_planar_nose.mjs`；`frontend/src/modules/vocal-tract/duet-stage.ts` |
| 共用 | `frontend/public/vocal-tract/app.js`、`index.html`、三语 `vocal-tract-frame.json`、`CHANGELOG.md`、`docs/plans/task-ledger.json`、本计划 |

共用文件只改自己那一块：代码对话改声源和抖动控件，模型对话改视图和观察选项。每次写入前重新读取文件，用小范围替换，不整文件重写。CHANGELOG 和台账各维护自己的条目。资源清单（`register_m10_resources.py`）和统一门禁由后完成的一方最后重跑；门禁失败若落在对方的文件上，记录后告诉井井，不替对方修。

### 模型部分已完成的内容

井井在实施中追加了三项：拖舌头时体积大致守恒并带联动、Ctrl+Z 撤销一次拖拽、给出两个模型的嵌入用法。范围仍限于显示和拖拽映射，写入的仍是限幅内的 VTL 参数。

- 二维矢状面：`draw2D` 重画。软组织用由表面向内渐淡的着色，硬腭、软腭、舌、唇、会厌各有层次；控制点改为圆环，当前器官的点放大，其余缩小；标注避让控制点。
- 三维模型：头颈改用 `head-model.mjs` 生成的细分网格，口周与唇网格缝合；剖面用模板缓冲封盖，舌、牙、唇、软组织各有切面颜色和轮廓线；鼻腔在器官观察中作为内衬，与软腭、咽壁同色系衔接；控制点改为始终朝向镜头的圆环贴图；可以直接按住舌、唇、软腭本体拖动，头部和空白处旋转。
- 配准：头壳到 VTL 坐标的变换集中在 `anatomy.mjs` 的 `registerHead`，鼻孔、唇、切牙和下颌前缘按这一处对齐；`face-model.mjs` 让侧面的唇和下颌轮廓随 JA、LP、LD 变化。原生声道几何没有移动。
- 拖拽联动（`controls.mjs` 的 `TONGUE_FOLLOW`）：拖舌尖时舌叶跟 60 %、舌体跟 35 %；拖舌体时舌尖跟 60 %、舌叶跟 80 %；拖舌叶时舌尖跟 30 %、舌体跟 20 %。跟随量沿舌体到舌尖的轴向计算，各自仍受参数限幅；按住 Alt 只移动单个控制点。
- 撤销：应用原有的 Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z 已按“按下、拖动、松开为一步”工作，本次只做了实测，没有改动。
- 嵌入：`embed.mjs`、`embed.css`，[用法说明](../development/m10-vocal-tract-view-embed.md)和[示例](../examples/m10-vocal-tract-view/index.html)。

验证结果与未验项见[验收报告](../testing/m10-model-visual-20261120.md)。

### 第 2 步已完成的部分

改动全部在工作树里，没有提交。

- 核心：`source_models.py` 不再保存任何预设数值，只留取值范围、默认形状名 `modal`、数值模式 `transition` / `custom` 和旧名映射（`voiced`→`modal`、`voiceless`→`voiceless-fricative`、`whisper`→`h`）。`engine.py` 从 speaker 文件读出 `glottal_shapes` 和 `source_presets`（驱动气压统一 800 Pa），`metadata()` 把预设、默认形状、旧名映射和取值范围交给前端。`source.py` 的 `validate_source(source, presets)`、`interpolate_source(a, b, t, presets)`，以及 `session.py`、`trajectory.py`、`stop_timing.py`、`animation.py`、`sequence_controls.py`、`suprasegmentals.py`、`generated_stops.py`、`preset_adaptation.py` 都改为接收当前说话人的预设。
- 旧数据：五项数值齐全的声源原样保留，旧模式名仍可读，界面显示“旧版数值”并提示可改选形状。例外（井井 2026-11-20 决定）：五项数值恰为旧 `voiced` 默认值的声源静默改为 `modal`，见 ADR。只写了模式名的引用按映射补全。“清声与耳语不能包含周期振动”的检查只对数值齐全的旧文档生效。没有声源的帧取 `modal`，`validate_frames` 不往这类帧里写声源。
- 塞音清声段改用 `voiceless-plosive`，静音帧改用 `voiceless-fricative`。
- 随包数据：`default-presets.json` 的 t / l / n 和 `mandarin-pinyin.json` 的 52 条浊声改存 `{"mode":"modal"}` 引用，由引擎按说话人解析；25 条逐音校准的数值保留，模式标 `custom`。`mandarin-pinyin.json` 的 SHA-256 由 `a9c00959…`（55707 字节）变为 `f5b410e4c7cceef1ea1bb5839f9332663c1f615e202a7550759984352a506210`（50404 字节）。起点脚本、`jd2_starters.py` 和 8 个出厂包按生成入口重新生成，W02 拼音包里 52 条浊声原来带的是 JD2 式旧值，现在是 W02 的 `modal`。
- 前端：`presets.js` 新增 `resolveSource`、`sourceKind`、`sourceAdjusted`、`shapeLabel`；声源模式下拉按 `source_presets` 逐项生成，没有 `voiced`；三语文案删 9 键、增 14 键；`presentation-metadata.json` 只更新了声源相关的键，其余陈旧差异没动。
- 反演：`inversion_audio.py` 的 `FIT_SOURCES` 把旧数值固定下来并标 `custom`，模板库没有重建。
- flutter 在这一步仍写 0，留给第 3 步。

### 第 2 步的验证现状

2026-11-20 在 Windows 11、`.venv\m14` 下运行，均为源码级证据。

| 检查 | 结果 |
| --- | --- |
| `tests/parity/test_vocal*.py` | 270 通过，3 失败（见下，与声源无关） |
| `packages/phonetic_core/tests -k vocal` | 126 通过，2 失败（见下，与声源无关） |
| 新增 `packages/phonetic_core/tests/test_vocal_source_presets.py` | 全部通过，期望值由测试自己解析 speaker XML 得到 |
| `frontend` 下 `vue-tsc --noEmit` | 通过 |
| `frontend` 下 `node --test tests/*.test.ts` | 956 通过，0 失败，含新增的 `vocal-source-presets.test.ts` |
| `node scripts/generate-i18n.mjs --check` | 通过 |
| `register_m10_resources.py --check`、`build_m10_factory_packs.py --check`、`build_m10_starters.py --check` | 通过 |
| `tests/support/measure_m10_source_baseline.py` 与 `baseline-before.json` 比对 | 24 个姿态 0 差异（固定显式声源下面积函数和音频摘要未变） |

第 2 步时未运行的统一门禁、backend / desktop 测试已在第 3 步之后补跑，结果见验收报告。`tests/e2e/*.cjs` 与 `scripts/verify_m10_*_qt.py` 仍未运行。

与声源无关的现有失败，不要为了通过去改断言：

- `tests/parity/test_vocal_process.py::test_desktop_bridge_replies_to_oversize_vocal_request`：`SimpleNamespace` 没有 `vocal_slots`，`desktop/src/ptb_desktop/host.py` 和这个测试都有同期改动。
- `tests/parity/test_vocal_r15.py::test_mp4_failure_or_cancel_keeps_existing_target[False]`、`[True]`：MP4 编码环境在直接运行 pytest 时不可用。
- `packages/phonetic_core/tests/test_vocal_coarticulation.py::test_guard_checks_active_regional_and_global_tract_controls[W02]`、`[W02-2D]`：测试和 `coarticulation.py` 是同期未跟踪文件，只比较声道参数；换回旧声源数值结果相同。

### 第 2 步收尾

- `session.py` 中两行残留的 `live.source` 初始化已删除，修复后 `backend/tests -k vocal` 只剩 MP4 编码环境 1 项失败。
- 已删除 `baseline-repeat.json`、`baseline-after-step2.json`、`jd2_starters.before.py`，保留 `baseline-before.json`。
- Wasm 运行包确实打包了核心 Python 源码，但本机没有 Wasm 构建目录和 Emscripten SDK，无法重建，记为 blocked。浏览器 Wasm 路径在重建前仍运行旧核心源码。
- 独立 Chrome 中的声源下拉与三语显示未检查。

### 第 3 步（抖动）已完成的部分

方案和测量结果写在 [ADR](../decisions/ADR-M10-vtl-source-presets.md) 的“基频抖动”“振幅抖动”“实施细节”三节。要点：

- 基频抖动控件、全局调整、区段特征改为驱动 VTL `flutter`（0–100 %），默认取说话人 `modal` 形状的 25 %。`glottis()` 写入该值，`pitch_level_gain` 的参考向量写 0。
- Schoentgen jitter 在所有合成路径中原生强度为 0；`jitter` 字段仍可读、可存，不参与合成。方法号升为 `m10/source-2`，`m10/source-1` 文档可读。
- 反演重合成、句子反演及其子进程显式使用 flutter 0、shimmer 0。
- shimmer 实测为线性，强度 100 约对应 13.5 %（JD2）/ 9.3 %（W02）局部 shimmer。本次不改补丁，只在界面提示中写明换算。
- 前端：滑块驱动 flutter，旧文件 jitter > 0 时提示已停用；三语新增 5 键、删除 4 键、改 1 键，审阅记录已更新。
- 测量脚本 `tests/support/measure_m10_source_perturbation.py`，结果 `output/validation/m10-vtl-source-20261120/perturbation-{before,after}.json`；基线脚本在显式向量前把 flutter 设为 0，与 `baseline-before.json` 比对时无扰动组 0 差异。
- 验收报告见 [m10-vtl-source-perturbation](../testing/m10-vtl-source-perturbation.md)。

### 井井已决定（2026-11-20）

- 反演模板库（`frontend/public/vocal-tract/assets/inversion-{JD2,W02}.json`、`inversion-geometry-*.bin`、`resources/vocal_tract/native/sentence-grid-*.npz`）暂不重建，维持旧数值。
- 已存旧 `voiced` 数值：不提供切换入口，直接静默改为 `modal`，已实施，见 ADR“兼容”一节。
- 清音与 25 条逐音校准起点：先保留原校准数值（标 `custom`），改用 speaker `voiceless-*` 形状并重做擦音校准列入后续任务。
- shimmer：暂不改补丁，保留现补丁与界面换算提示。
- 网页服务器回退：保留 0.5 秒试听限制，只有本机 Wasm 路径实时合成。

### 后续任务

- 清音起点改用 speaker `voiceless-*` 形状，重跑擦音声学校准（`verify_m10_fricative_acoustics` 等）并比对频谱，未排期。
- shimmer 按局部百分比定标：需 Windows、macOS、Wasm 三端一起重编并登记来源，等可同时构建时再议。

## 记录

每一步完成后原位更新两个台账条目、[CHANGELOG](../../CHANGELOG.md) 未发布部分和 [模块说明](../../frontend/src/modules/vocal-tract/README.md)。验收报告写入 `docs/testing/`，截图和测量记录放 `output/validation/` 下的本任务目录，临时 WAV 随用随删。不 push，不发布。
