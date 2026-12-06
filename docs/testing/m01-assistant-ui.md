# 参数估计工具栏与助手交互验收

2026-11-13，Windows 源码工作台、默认 GPU、独立 Qt WebEngine 测试配置。未使用用户录音、现存数据库或外部 AI 服务，未重建发行包。

## 改动

参数估计页顶部操作保持单行，目录名称和未选择状态移到选择按钮的悬停提示，保留选择、恢复同音频目录、递归与结果目录操作。空间不足时仅工具栏横向滚动，按钮文字保持完整，键盘聚焦末端按钮时自动滚入视野。布局限定在 M01，不改变公共工具栏或科研配置。

助手沿用先加入用户消息、清空发送栏、保留下一轮草稿和失败原位重试的逻辑。新增发送前等待浏览器完成一帧绘制，再把文字和图片交给宿主，避免大图片序列化期间延后可见反馈。等待绘制后检查上下文版本，已失效的请求不再提交。

反馈截图仍显示旧的等待文案。只读进程与文件时间检查发现，当前源码窗口启动于 20:28，助手修订文件更新于 20:43，前端构建更新于 21:27，符合旧窗口仍载入旧资源的情况。新版前端已重新构建，已有用户窗口未关闭，重开源码工作台后载入当前资源。

## 验证

在工程根目录运行：

```powershell
.\.venv\m14\Scripts\python.exe -E -s -B -X utf8 scripts/verify_m01_assistant_ui_qt.py
```

- 独立 Qt 共 12 组布局通过，浅/深主题各覆盖 1920、1440、1000、800 逻辑像素窗口及 1440 窗口下 70%、150% 缩放。按钮中心线一致、按钮高度一致，末端按钮可聚焦并滚入视野。
- 选择空音频目录、独立 TextGrid 和唇形目录后，长目录名保存在悬停提示，恢复同目录操作通过，无常驻目录小字。
- 本地受控回复阻塞期间，用户文字和截图已在消息区显示，发送栏文字和附件已清空。重复点击不新增请求，下一轮草稿在回复后保留。
- 纯文字请求受控失败后可原位重试，同一轮消息不重复，清空上下文通过。
- 前端 `npm run typecheck`、`npm run ui-data:check`、`npm run contracts:check`、`npm run build:workbench` 通过。构建保留既有大 chunk 提示。
- 运行 `node --test tests/module-layout.test.ts tests/parameter-labels-i18n.test.ts tests/parameter-error-i18n.test.ts`，6 项通过。运行 `node --test tests/m01-state.test.ts tests/m01-display.test.ts tests/m01-r4.test.ts tests/release-notes.test.ts`，23 项通过。
- 补做 `npm run i18n:check` 未通过，失败项为既有论文重建模型的 `sources.metadata.MODEL-PAPER-AMPLITUDE-8000.reference_note` 和 `sources.metadata.MODEL-PAPER-AOKI-MEL.reference_note`。它们属于既有模型来源说明同步，未涉及本次 M01 模板和助手时序修改，本轮保留原内容。台账 JSON、所列文件及 `git diff --check` 通过。

本机证据：`output/validation/m01-assistant-ui/qt-055886f00dc041c9bc766a51fada1965/`，包含结构化结果和浅深主题、助手等待截图，已目视检查深色工具栏与助手等待截图。初轮夹具初始化遗漏、结果字段重名及跨尺寸重复聚焦导致的检查失败保留原记录，分别修正夹具和重新聚焦后完整复验，未放宽布局断言。四轮 scratch 均已清理。初轮在退出前未释放 Qt 对象导致收尾未完成，退出后通过既有清理入口补清。

未验：外部 AI 服务响应质量、独立浏览器、macOS/Linux 桌面及最终 EXE。本次未修改科学算法、目录授权或任务协议。

## 助手答复表达补充

2026-11-13 按后续反馈修改助手提示词与组装：直接解释操作及其目的，不要求正文报告依据，不再在句尾追加章节、图片或文件标识。内部 `sources` 核对、说明书章节和定位目标保持，前端只提供可读的说明书入口，移除原始来源列表。服务若回传旧式依据句和来源标签，组装时清理，保留解释正文及无关的语音学括注。

每段说明可指定需要展示的手册配图，前端按段落呈现并去重。不需要图时可返回空数组，未核对或任意网络图片不会成为配图。原 `answer` / `images` 字段仍保留，新增可选 `blocks`，前端兼容未提供分段的旧响应。无图注时显示操作示意图，不使用素材 ID。

- 在现有 `.venv/m14` 经 `workbench_source.configure` 绑定源码后运行 `pytest -c tests/pytest.ini desktop/tests/test_assistant_manual_text.py desktop/tests/test_vision_assistant.py -q`，10 项通过，临时输入使用验证目录的 scratch。直接运行 pytest 的首轮因没有源码绑定而未能收集，保留该失败，未修改导入规则或降低测试要求。
- 前端 `npm run typecheck`、`node --test tests/release-notes.test.ts`（6 项）、`npm run ui-data:check`、`npm run contracts:check`、`npm run build:workbench` 通过，构建仍有既有大 chunk 提示。
- 运行 `.\.venv\m14\Scripts\python.exe -E -s -B -X utf8 scripts/verify_assistant_explanations_qt.py`，实际 Qt WebChannel、后端组装与前端共同验证：三段说明仅第二段紧跟一张图，正文无依据标签和内部 ID，保留说明书入口，浅深主题无横向溢出。两张截图已目视核对。首轮脚本同一事件中填字并点击尚未更新启用状态的按钮，未实际发送，已修正为等待按钮启用后点击并完整通过。
- 再运行 `scripts/verify_m01_assistant_ui_qt.py`，12 组工具栏布局及即时发送、草稿保留、失败原位重试、清空上下文通过，同时验证无 `blocks` 的旧格式响应仍正常显示。证据 `output/validation/m01-assistant-ui/qt-51fe30b839914f4bb5ae2cd6915a546c/`，scratch 已清理。

本机证据：`output/validation/assistant-explanations/unit-dead85b688eb41aa9fd9f5c97b1fabbe/`、`output/validation/assistant-explanations/qt-3b2896aad8b847a2b7aa2cf84b510cdd/`。两轮 Qt 与单元测试的 scratch 均已清理。Qt 使用临时微型说明书、合成示意图与受控模型响应，不调用外部 API。实际外部模型的表达质量、其他平台和最终 EXE 未验，重开源码工作台后用于新问答。

## 连续发送、友善表达与设置顺序

2026-11-13，助手不再以等待回复锁定发送、加图和截图。新消息立即进入对话并清空发送栏，按先入先出顺序逐条请求，每条保留发送时的工具与图片，处理时引用其前面已回答的最近三条提问。失败继续处理后续队列，原位重试加入队尾，避免重复消息。未发送草稿在回复后保留，设置更新导致上下文重置时丢弃未提交队列并忽略旧回复。读取图片和截图期间仅暂缓发送，避免附件尚未准备好时误发。

回答提示词增加友善、耐心、承接补充问题的要求，减少命令式和审查式表达，界面的等待、空态和图片读取错误也相应调整。系统提示改为明确说明材料的用途及指令边界，不再将全部材料笼统称为不可信数据。内部来源核对、图文组装和素材使用范围保持。

AI 助手位于桌面设置分类末尾，语言、外观、字体、图标、音频及存储在前。默认仍打开外观页，保留键盘分类切换，并为 AI 设置补齐对应 tabpanel 的 ID 和关联。

实际检查：

- 通过既有 `workbench_source.configure` 绑定源码，运行 `pytest -c tests/pytest.ini desktop/tests/test_assistant_manual_text.py desktop/tests/test_vision_assistant.py -q`，10 项通过，包括友善提示词与材料指令边界的实际请求内容。夹具置于验证目录 scratch。
- 前端 `npm run typecheck`、`npm run ui-data:check`、`npm run contracts:check`、`node --test tests/release-notes.test.ts tests/module-layout.test.ts`（10 项）、`npm run build:workbench` 通过，仍有既有大 chunk 提示。
- `.\.venv\m14\Scripts\python.exe -E -s -B -X utf8 scripts/verify_assistant_queue_qt.py` 通过。真实 Qt、隔离 profile、受控延迟回复覆盖连续四条消息，等待期间的截图和文件附件、Ctrl+Enter、失败后继续、队尾原位重试、图片摘要与模块快照、草稿保持、设置更新清空旧队列和迟到回复、重新发送及设置末位/默认外观/Home/End。队列与设置各两张浅深主题截图已目视检查。
- 同次重新运行 `scripts/verify_m01_assistant_ui_qt.py` 和 `scripts/verify_assistant_explanations_qt.py`，12 组工具栏、即时显示、空内容重复点击保护、草稿、重试、清空上下文和图文旧响应兼容通过。原发送脚本将重复空发送检查放在填写下一轮草稿之前，符合现在允许主动发送下一条的行为，未放宽空发送保护。

证据：`output/validation/assistant-queue/unit-3a88fc2ab06e447b88bec2bd8e8a18c4/`、`output/validation/assistant-queue/qt-dac82f587df94b0e8bbcb76794add047/`；同次回归为 `output/validation/m01-assistant-ui/qt-ae734abcf8ac47f9a541266aae27c13b/` 和 `output/validation/assistant-explanations/qt-4368d2f1315e46cf97b32a740a107608/`，scratch 均为 deleted。

本次未调用外部 AI，实际服务的表达质量与长时间队列负载未验，未验证其他平台或重建发行包。源码窗口重开后生效。
