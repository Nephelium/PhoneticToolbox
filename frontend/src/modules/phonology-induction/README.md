# 音系归纳 · M14

M14（音系归纳）位于 PhoneticToolbox 统一工作台的 **标注与实验** 分组，用于将单音节方言或语音调查字表解析为声母、韵母和尾部数字调值，经人工调整调类、声韵顺序与归并映射后，生成两份 Word 同音字表（`.docx`）与一份声韵调二维表（`.xlsx`）。本模块专注于字表归纳与排印，不包含音频输入、语音识别、声学测量或试听功能。完整操作说明参见[手册章节](../../../../manual/chapters/m14.json)。

## 功能特点

- **四步向导式流程**：依次完成调查字表导入、调类与调值整理、声韵排序与归并、结果预览与三文件生成。
- **原始样例预检**：导入阶段先解析表头与前序样例行，核对工作表或表格编号、字符编码、文本分隔符及列映射后再替换当前数据。
- **声母韵母页内整理**：支持实时筛选符号，使用 Ctrl / Command 或 Shift 多选并拖动或按钮调整顺序。支持单选源项执行页内归并，归并前展示受影响字条数量与例字，并可随时取消、单条撤销或一键还原。
- **三种实时结果预览**：在生成正式文件前即可切换查看 **韵母到声母**（DOCX 版式）、**声母到韵母**（DOCX 版式）与 **声韵二维表**（XLSX 矩阵）。
- **全表实时搜索与审阅**：支持按全部字段、字头或 IPA 检索并逐条定位高亮。结果下方提供跳过行清单、异常符号警告与逐行解析审阅表。
- **本机草稿保存**：支持保存 `m14-draft/2` 草稿（含源文件引用、解析记录、调类与声韵设置、导入选项），不覆盖原始调查字表。

## 输入输出与格式限制

### 输入格式与映射选项

| 项目 | 说明与默认值 |
| --- | --- |
| 支持格式 | `.xlsx`、`.xls`、`.csv`、`.tsv`、`.txt`、`.docx` 表格，每条有效记录对应一个单音节 |
| 表单选择 | 支持多工作表 Excel 与多表格 DOCX，默认选择第 1 张表（`table_index = 0`） |
| 字段映射 | 必需 **字头列**（默认第 1 列）与 **IPA 列**（默认第 2 列），可选 **备注列**（默认第 3 列，可设为无），开始行默认为第 2 行 |
| 文本编码 | 默认自动识别 UTF-16 BOM 否则按 UTF-8 读取，可显式指定 UTF-8、GB18030 / GBK 或 UTF-16 |
| 文本分隔符 | 默认自动嗅探，可选 Tab、逗号、分号、中文逗号或空格（空格分隔需显式选择） |
| 零声母策略 | 默认开启 **单辅音作韵母且声母为 Ø**，可切换为作声母处理 |

### 数据预算与防护边界

| 限制项 | 上限值 |
| --- | --- |
| 单输入文件大小 | ≤ 2,000,000 字节 |
| 读取总行数 / 有效记录数 | 总读取 ≤ 10,001 行，有效音节记录 ≤ 10,000 条 |
| 表格列数 / 单元格长度 | 整表 ≤ 64 列，单单元格 ≤ 512 字符 |
| 压缩包展开（XLSX / DOCX） | ZIP 条目 ≤ 512 个，解压总量 ≤ 32,000,000 字节。含公式的 XLSX 会被拒绝，需先另存为纯值副本 |
| 输出规模与超时 | 声韵矩阵 ≤ 20,000 格，单格 ≤ 32,767 字符，三份结果合计 ≤ 16,000,000 字节。子进程执行上限 60 秒，前端等待上限 180 秒 |

### 输出文件

- `同音字表_韵母到声母.docx`：按韵母大类、声母小类及调类顺序编排，附带声母、韵母、声调双栏统计表与前五个不重复字头备注例项。
- `同音字表_声母到韵母.docx`：按声母大类、韵母小类及调类顺序编排，包含与上表一致的统计概览。
- `同音字表_二维表.xlsx`：以声母为列、韵母为行、单元格内按调类顺序汇集同音字头与下标备注，冻结 `B2` 窗格并按内容估算行高（上限 409 pt）。

## 核心参数与科学口径

- **音节解析（`m14/2` 计算版本）**：音标分类前进行 Unicode NFD 规范化，同时保留原始 IPA 字符串用于记录显示与去重统计。解析规则依次处理全角与上标数字调值、前置重音符、先剥离连音弧（`͡` / `͜`）以识别复合塞擦音、将 `龈腭`、`卷舌`、`龈后` 部位优先于 `舌尖中` 匹配、鼻化与成音节修饰符，以及后接元音时的近音 `ɹ` / `ɻ`。
- **字头与备注提取**：字头栏取首个汉字作为条目，括号内附注或无括号的多汉字词条其余部分自动提取为备注，并与备注列内容合并。完全重复的记录在正文中保留。
- **无效行与警告**：缺少字头或 IPA、仅含调值或重音符号、含空格或句点及中间插数字的疑似多音节记录会被自动跳过，并在审阅区列出源表行号与原因。含 `?` 或替换符（`U+FFFD`）的行给出核对提示。
- **非破坏性归并**：调类重命名与声母/韵母归并仅修改导出时的分类映射，不改写原始字头、IPA、备注或原调值。
- **字体排印**：Word 与 Excel 中的 IPA 符号固定采用 Doulos SIL 字体，中文与拉丁正文字体跟随生成时的工作台导出字体快照，导出文件不内嵌字体文件。
- **分页与矩阵渲染**：屏幕预览与 Word 纸面分页相互独立。分组列表每页 100 条，审阅表每页 100 条，二维矩阵视口为 12 行 × 10 列，单格超长时按每页 60 条内部分页。

## 基本操作流程

1. 点击 **选择调查字表** 导入表格文件，在样例表与左侧设置中核对工作表、编码、分隔符、开始行、列映射及单辅音策略，点击 **确认导入并继续**。
2. 在 **调类与调值** 步骤检查原调值、记录数与代表例字，编辑调类名称、拖动或微调顺序后点击保存。
3. 在 **声韵排序与归并** 步骤通过检索与多选调整声母、韵母排序，或将需合并项归并到目标符号，确认影响记录后保存设置。
4. 在 **结果** 步骤切换三种视图预览并检索字条，展开审阅栏检查跳过行与警告提示。
5. 确认无未保存的页内编辑后点击 **生成同音字表**，完成后在右侧保存整组结果或逐个下载，必要时点击顶部 **保存草稿** 留存当前工程。

## 桌面端与网页端差异

- **桌面端**：通过本地桥接（[m14_bridge.py](../../../../desktop/src/ptb_desktop/m14_bridge.py)）启动受限子进程完成表格解析与文档生成。点击 **保存全部结果** 时通过原生目录选择器选取输出文件夹，三份文件均通过校验后再原子写入，若目标目录中已存在任意一份同名结果则整组拒绝写入，防止误覆盖已有成果。
- **网页端**：在登录工作台后通过同源任务端口（[m14.ts](../../platform/m14.ts)）或本地 Worker 端口（[browser-m14.ts](../../platform/browser-m14.ts)）运行同一套解析与导出核心。点击 **保存全部结果** 时由前端打包下载 `同音字表_完整结果.zip`（内含完整三文件），也可点击单文件按钮逐份下载。

## 源码结构与延伸阅读

| 层级与文件 | 职责说明 |
| --- | --- |
| [PhonologyInductionPage.vue](PhonologyInductionPage.vue) | 四步流程控制、调类编辑、草稿存取、快照比对与文件交付 |
| [SymbolEditor.vue](SymbolEditor.vue) | 声母/韵母筛选、多选排序、页内归并确认与撤销还原 |
| [ResultPreview.vue](ResultPreview.vue) | 三种版式在线预览、实时搜索定位、矩阵分帧渲染与审阅表 |
| [state.ts](state.ts)、[port.ts](port.ts)、[diagnostic-display.ts](diagnostic-display.ts) | 初始默认选项、数据类型定义、分组排序与本地化诊断消息 |
| [m14.ts](../../platform/m14.ts)、[browser-m14.ts](../../platform/browser-m14.ts) | 平台任务轮询、文件校验、ZIP 打包与 Worker 适配 |
| [m14_models.py](../../../../backend/src/ptb_api/m14_models.py)、[m14_table.py](../../../../backend/src/ptb_worker/m14_table.py) | 请求契约校验、有界表格解码与样例检查 |
| [m14_jobs.py](../../../../backend/src/ptb_worker/m14_jobs.py)、[m14_task.py](../../../../backend/src/ptb_worker/m14_task.py)、[m14_executor.py](../../../../backend/src/ptb_worker/m14_executor.py)、[m14_child.py](../../../../backend/src/ptb_worker/m14_child.py) | 任务调度、受限子进程执行与完整三文件输出管理 |
| [m14_bridge.py](../../../../desktop/src/ptb_desktop/m14_bridge.py) | 桌面端文件导入、任务调用与非覆盖原子保存 |
| [parser.py](../../../../packages/phonetic_core/src/phonetic_core/transcription/phonology/parser.py)、[rules.py](../../../../packages/phonetic_core/src/phonetic_core/transcription/phonology/rules.py)、[config.py](../../../../packages/phonetic_core/src/phonetic_core/transcription/phonology/config.py) | 音节切分、分类规则与默认顺序生成 |
| [render.py](../../../../packages/phonetic_core/src/phonetic_core/transcription/phonology/render.py)、[presentation.py](../../../../packages/phonetic_core/src/phonetic_core/transcription/phonology/presentation.py)、[export.py](../../../../packages/phonetic_core/src/phonetic_core/transcription/phonology/export.py) | Word 与 Excel 文档排印与导出封装 |

延伸阅读：
- 开发入口：[Start-Research-Workbench.ps1](../../../../scripts/Start-Research-Workbench.ps1)
- 模块注册：[registry.ts](../../app/registry.ts)
- 依赖与来源说明：[NOTICE.md](../../../../packages/phonetic_core/src/phonetic_core/transcription/phonology/NOTICE.md)、[M14-source-map.md](../../../../docs/modules/evidence/M14-source-map.md)、[requirements-m14.in](../../../../requirements/requirements-m14.in)、[source-registry.json](../../../../third_party/source-registry.json)
