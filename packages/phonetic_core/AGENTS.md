# 科学核心 — 工作规则

继承[根规则](../../AGENTS.md)，结构见[本目录架构](ARCHITECTURE.md)。这里只补充本目录约束。

- 只依赖标准库、锁定科学库和明确的 ports。不得导入 Qt、FastAPI、HTTP、数据库、账号设置或固定开发机路径。
- 不原地覆盖输入数组，保留默认值、边界和 NaN 语义。迁移先解耦 import/I/O，不顺带改公式；音频设备与持久化放外层，移植实现保留 source_id。
- 使用对应科学环境运行本包 tests 和 tests/parity；改包结构时追加独立 wheel 安装检查，数值预期来自独立基准。
- 改算法或接入新估计器时，沿[结果到实现的检查路径](ARCHITECTURE.md#从研究结果追到实现)核对原生时间轴、缺失与导出，严格遵守[工程红线规范](../../docs/development/ENGINEERING_CONSTITUTION.md)第三条：明确奇偶窗长与 FFT 频点对应关系，按依赖图执行多参数列，无信息输入显式返回 `null/validity/reason`，区分观测值与限幅驱动值，交互方法有缓存时验证 `A→B→A` 与冷启动一致；改后必跑 `scripts/run_quality_gate.py --scope app`。
