# 接口、任务与存储 — 工作规则

继承[根规则](../AGENTS.md)，结构见[本目录架构](ARCHITECTURE.md)。这里只补充本目录约束。

- API 只做身份、协议与编排，长计算交 worker。认领使用租约和 fencing token；空间先原子预留，下载与取消同样鉴权。
- 私有数据不由静态服务器直接暴露，不接受任意本机路径，不使用跨用户全局设置；调用公共 core，不复制声学算法。遵守[工程红线规范](../docs/development/ENGINEERING_CONSTITUTION.md)：交互方法缓存必须验证 `A→B→A` 失效不变量，跨分块导出严禁重复计数，轨迹缺失值显式返回 `null/validity/reason` 禁止静默 `.fillna(0)`，`preferences.py` 模块白名单对齐 `contracts/modules.json`。
- 改后运行 `scripts/run_quality_gate.py --scope app`，定向运行 backend/tests、tests/security 与 tests/contracts；存储变更使用独立测试库并遵守迁移授权。
