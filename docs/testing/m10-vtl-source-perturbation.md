# M10 声源预设收尾与基频抖动改接 flutter：验收报告

任务：台账 `M10-VTL-SOURCE-20261120`（第 2 步收尾、第 3 步抖动）。决定与测量结论见 [ADR](../decisions/ADR-M10-vtl-source-presets.md)，实施记录见[计划](../plans/2026-11-20-m10-source-and-model-visuals.md)。

日期 2026-11-20。环境：Windows 11，`.venv\m14`（Python），仓库自带 Node；均通过 `output/validation/m10-vtl-source-20261120/scratch/run_with_source_env.py` 绑定工作树源码运行。所有结论都是**源码级**证据；浏览器 Wasm、Qt 界面、最终 EXE、macOS 均未验证。

## 改了什么

- 基频抖动控件、全局调整、区段特征改为驱动 VTL `flutter`（0–100 %），默认取说话人 `modal` 形状的 `flutter`（JD2、W02 均为 25 %，测试从 XML 解析得出）。
- Schoentgen 随机 jitter 在所有合成路径原生强度为 0（引擎构造时即设置）；`jitter` 字段仍被接受和保存，不参与合成。抖动方法号 `m10/source-2`，`m10/source-1` 文档可读。
- 反演重合成、句子反演及其子进程显式使用 flutter 0。
- shimmer 补丁不变，界面提示写明强度与局部 shimmer 的换算。

## 测量

脚本：`tests/support/measure_m10_source_perturbation.py`。持续 /a/，F0 120 Hz，2 s，去掉前 0.3 s，种子 7。结果文件 `output/validation/m10-vtl-source-20261120/perturbation-before.json`（改动前，直接写原生向量）与 `perturbation-after.json`（改动后，增加经设置路径的默认值和 50 %）。未保存 WAV。

### flutter

| 设定 | 路径 | JD2 最大偏移 | W02 最大偏移 | 公式预测 | 逐周期 F0 均方根误差 |
| --- | --- | --- | --- | --- | --- |
| 0 % | 原生向量 | ±0.6 音分 | ±2.4 音分 | 0 | 0.015 / 0.063 Hz |
| 25 % | 原生向量 | ±24.3 | ±24.2 | ±26.2 | 0.163 / 0.171 Hz |
| 25 %（说话人默认） | 设置路径 | ±24.3 | ±24.2 | ±26.2 | 0.163 / 0.171 Hz |
| 50 % | 原生向量 | ±50.0 | ±51.1 | ±48.3 | 0.231 / 0.261 Hz |
| 50 % | 设置路径 | ±50.0 | ±51.1 | ±48.3 | 0.231 / 0.261 Hz |
| 100 % | 原生向量 | ±100.7 | ±100.1 | ±100.9 | 0.412 / 0.473 Hz |

公式见上游 `GeometricGlottis2025.cpp` 第 672–677 行。实测与公式相符；0 % 时的残余是峰值定位误差。设置路径与原生向量结果逐项相同。

### shimmer

| 强度 | 0 | 5 | 10 | 20 | 50 | 100 |
| --- | --- | --- | --- | --- | --- | --- |
| JD2 局部 shimmer % | 0.43 | 0.86 | 1.49 | 2.81 | 6.91 | 13.54 |
| W02 局部 shimmer % | 0.47 | 0.64 | 1.04 | 1.93 | 4.66 | 9.34 |

线性。目标因子理论值约 0.133·强度 %，JD2 约 1:1，W02 约 0.7 倍。改动前后数值相同（补丁未改）。

## 声道未变的证明

`tests/support/measure_m10_source_baseline.py --compare output/validation/m10-vtl-source-20261120/baseline-before.json`，显式声源向量的 flutter 置 0：24 个姿态的几何、面积函数和无扰动组音频摘要全部一致。144 项差异全部是带种子的 jitter 组（72 项 rms、72 项 sha256），原因是 Schoentgen jitter 停用，属预期。

## 测试与检查

| 命令 | 结果 |
| --- | --- |
| `pytest packages/phonetic_core/tests -k vocal` | 137 通过，2 失败（`test_vocal_coarticulation.py::test_guard_checks_active_regional_and_global_tract_controls[W02]`、`[W02-2D]`，同期未跟踪文件，只比声道参数，与声源无关） |
| `pytest tests/parity/test_vocal*.py` | 273 通过，3 失败（`test_vocal_process.py` 桌面桥 `vocal_slots`，`test_vocal_r15.py` 两项 MP4 编码环境），与声源无关 |
| `pytest backend/tests -k vocal` | 35 通过，1 失败（`test_vocal_web.py` MP4 编码环境） |
| `pytest desktop/tests -k vocal` | 11 通过 |
| 新增 `packages/phonetic_core/tests/test_vocal_source_perturbation.py` | 全部通过：默认 flutter 等于 XML；设置写入声门向量；原生 jitter 恒为 0；旧 jitter 值不改变 PCM、flutter 100 改变 PCM；`m10/source-1` 文档可读 |
| `frontend`：`node --test tests/*.test.ts` | 956 通过 |
| `frontend`：`vue-tsc --noEmit` | 通过 |
| `node scripts/generate-i18n.mjs --check` | 通过 |
| `register_m10_resources.py`、`build_m10_factory_packs.py --check`、`build_m10_starters.py --check` | 通过 |
| `run_quality_gate.py --scope app`（quick） | 8/8 通过（重跑 `register_m10_resources.py` 登记模型对话改动的两个 `.mjs` 哈希之后） |

已改但未运行：`tests/e2e/vocal-*.cjs`（5 个文件的 jitter 断言改为 flutter）、`scripts/verify_m10_shared_qt.py`。

## 追加：服务器回退子进程与网页实时合成

- 服务器回退子进程 `ptb_worker.vocal_child` 先以 `live=None` 构造会话、再挂 `BrowserAudio`。第 2 步曾在 `Runtime.__init__` 读写 `live.source`，导致子进程启动即崩溃（网页端会话 503）。删除后，`source=None` 由 `Engine.glottis` 取 `modal`：`glottis(120, source=None)` 与 `glottis(120, source=modal)` 向量逐项相同，`modal` 的 `audition_gain_db` 为 0。新增 `backend/tests/test_vocal_child_startup.py`，用 `process_entry.command` 启动真实子进程，请求 meta、0.5 秒 preview、`audio/pull` 至 EOF，检查退出码 0 与 PCM 有限非零。
- 网页实时合成（井井 2026-11-20 要求）：`VocalTractPage.vue` 自 v3.0.4 起只在 `execution` 不是 `browser-wasm`（本机组件启动失败、回退服务器）时弹出提示；`app.js` 只在 `meta.continuous_audio` 为假时禁用实时按钮；`browser_vocal.py` 给出 `continuous_audio=True`，`vocal_child.py` 给出 `False`，`vocal_web.validate_web_operation` 只约束服务器路径。线上 `https://www.phonetictoolbox.com/app/`（只读 GET/HEAD）：Worker `vocal.worker-DkY7mkFt.js` 固定的运行包哈希 `e81c6156…` 与线上 `vocal-wasm/vocal-runtime.zip` 及其清单一致。结论：本机计算路径无需改代码；服务器回退仍由服务器计算，保留限制。
- 改动：回退提示两条文案（三语）改为说明“本机组件未能启动、当前由服务器计算”和恢复办法；新增 `backend/tests/test_vocal_browser_realtime.py`，用 `BrowserVocalRuntime`（Worker 内运行的同一份 Python，本机原生库）连续拉流约 0.4 秒、发声中改姿态与 F0 后再拉约 0.4 秒、停止后 `audio/pull` 返回空 EOF；`tests/e2e/vocal-browser-controls.cjs` 的提示断言改为新文案（未运行）。
- 结果：两个新测试通过；backend `-k vocal` 37 通过、1 失败（MP4 编码环境，既有）；前端 `node --test` 956 通过；i18n `--check` 通过；统一门禁 8/8 通过。

## 追加：旧 voiced 默认数值静默改为 modal

- 依据：井井 2026-11-20 决定（不提供入口，静默切换）。识别条件：`mode` 为 `voiced`，键恰为 `mode` 加五项控制，张开 0.2 mm、后部间隙 3 mm²、振动 1（3.1.x `SOURCE_PRESETS['voiced']`，取自 `git show HEAD`）。结果为说话人 `modal`，保留气压与试听增益。
- 用例：核心 `test_stored_old_default_voiced_values_follow_the_speaker_modal_shape`（JD2/W02/M01，期望由 speaker XML 解析；含整数存储、无形状时原样、另存上缘不迁移）；编辑过的 `voiced`（0.25 mm、3.000001 mm²）原样保留；`transfer_source` 旧默认值改走 W02 `modal`。前端同类用例 1 条。
- 结果：核心 `-k vocal` 143 通过、2 失败（W02 guard，既有）；声道 parity 273 通过、3 失败（`vocal_slots`、MP4，既有）；backend `-k vocal` 37 通过、1 失败（MP4）；前端 957 通过；门禁 8/8 通过。随包资源中无 `voiced` 存储，出厂数据不变。

## 未验与限制

- 真实浏览器 Wasm 中的实时播放（Web Audio 调度、欠载计数、停止）未验证，本机没有 Wasm 构建；本地开发入口没有 `vocal-wasm` 目录时总会回退服务器并出现提示。

- 浏览器 Wasm 运行包打包了核心 Python 源码，本机无 Wasm 构建目录与 Emscripten SDK，未重建；重建前浏览器路径仍是旧行为。
- 独立 Chrome 中的声源面板、三语显示与 Qt 界面未检查。
- 听感、macOS 原生库、最终 EXE 不在本次范围。
