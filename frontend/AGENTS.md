# 公共界面 — 工作规则

继承[根规则](../AGENTS.md)，结构见[本目录架构](ARCHITECTURE.md)。这里只补充本目录约束。

- 组件通过 contracts 和平台能力取数据，不读取服务器路径、调用 shell、连接数据库或承载 Python 算法。
- 复用公共主题、字体、弹层、播放和波形状态。主路由只登记页面，标签切换保留草稿，导出科研值走契约。
- 修改主页或控件外观时先查[同类实现与验收方法](../docs/design/UI_SPEC.md#主页与控件复用)。对照现有页面的 DOM、公共样式和实际获取焦点的元素，尤其检查包住禁用按钮的提示容器；遵守[工程红线规范](../docs/development/ENGINEERING_CONSTITUTION.md)，模块注册对齐 `contracts/modules.json` 与声明式宿主描述符，禁止硬编码版本字面量、非白名单 `outline:` 及未净化 `v-html`/`innerHTML`。
- 按改动运行 `scripts/run_quality_gate.py --scope app`、typecheck、相关前端测试和 build，涉及交互时验实际页面与浅深主题；命令见 [开发说明](../docs/development.md)。
