# 官网维护约定

继承根目录规则与[最高级别工程红线规范](../docs/development/ENGINEERING_CONSTITUTION.md)。中文正文维护 `content/home.zh-CN.html`，其他语言集中维护 `locales/<语言标记>.json`，当前为英文`en.json`和日文`ja.json`，统一入口为 `scripts/build_website_expansion.py`。`index.html`、`en/`和`ja/`为生成结果，禁止直接手改；运行后检查生成幂等与各语言翻译覆盖。CSS、JS按各自维护源修改。服务器基准导入后核对实际引用资源与下载身份，不能用复用资源目录中的旧元数据降级下载。

## 官网架构与交互红线

- **SSOT 与同步白名单**：引用目录与教程映射统一消费 `contracts/modules.json` 与 `frontend/src/generated/sources.json`，严禁正则刮取 `registry.ts`；新增共享静态脚本/样式须同步登记于 `scripts/sync_website_from_public.py` 与 `deployment/temporary-site/publish.py`。
- **渐进增强与无障碍**：关闭 JS 时核心阅读、下载、macOS 安装说明（禁止对 `<details>/<summary>` 施加 `display:none`）与全部历史更新正文必须可读可用；320–1440 px 全三语顶栏零相交、触控目标 `>= 44 px`。
- **安全渲染与身份隔离**：禁止未经净化的 `innerHTML`/`outerHTML`/`insertAdjacentHTML`/`document.write`；反馈草稿与附件严格绑定已验证身份，主动切换邮箱须清空旧草稿与附件。
- **资产体积预算与改后门禁**：禁止 SVG 内嵌 `> 32 KB` Base64 位图，所有 `<video>` 必须 `preload="none"`，非首屏统计历史懒加载；改动官网或发布管线前必须运行 `.\.venv\m14\Scripts\python.exe -B -X utf8 scripts/run_quality_gate.py --scope website`。

## 六图试听的基础 GL 对照

- “原始 GL”固定为基础 GL：10 ms Hann 窗、60 dB（−60～0 dB）幅度映射、固定随机种子20261015、随机相位初始化、32次迭代、momentum=0。沿用冻结的时间/频率标定、16 kHz/512 FFT/24样本帧移，试听为24 kHz PCM16。
- 禁用青木/Aoki脉冲或自动相位策略、动量加速、参数预测、Mel修复、声码器、去噪及其他重建优化。不得根据听感、损失或最新模型自动更换、重算或挑选处理前音频。
- `assets/spectrogram-examples/basic-gl-baseline.json`锁定六段音频及输入图SHA-256。页面构建、音频导入和发布前运行 `python -B -X utf8 scripts/website_audio_baseline.py`，不一致必须停止，不得重写摘要或绕过检查以通过验证。
- 更新处理后、模型、图标、文案、网页或部署时，处理前沿用原字节。试听响度只允许明确记录的衰减，不把波形处理混入基线。改变基线必须有井井对具体变更的最新明确授权，同时更新规则、来源、锁定清单及验收。
- 六图当前五路依次为原始GL、固定参数动量GL（0.99）、预测窗宽/dB的动量GL、同预测参数的青木初始化动量GL、第四路同一PCM接80带NAFNet与BigVGAN。前三路保持原字节，前两路10ms/60dB，后三路使用stream-v5预测值，窗宽整数毫秒四舍五入。GL均32次、hop24/16kHz、FFT512；仅第四/五路启用青木脉冲初始化，其余随机相位seed20261015。参数权重7ac61f07、修复第6000步a60a3587及BigVGAN固定，five-way-baseline.json绑定旧73段、前三路、预测/激励/同PCM/显示来源。基础/三路/四路旧锁保留。常规构建只验证/复用，显式一次性生成后拒绝重导出。
- 五按钮不显示波形与下方小字；每按钮悬停/聚焦显示当前例子的全部五路实际输出语谱图，强调对应图。比较采用相同显示标尺，预测参数和作图参数分别说明。五路解释默认展开并标明关键步骤。

2026-10-16井井明确将对照迭代次数由256改为32。使用独立32i文件名重建三路18段，256次历史文件保持原字节；只允许显式--migrate-to-32迁移一次，迁移后重新锁定，常规构建不得重新生成。

2026-10-16后续井井取消切回256，明确仍为32次并扩展到四路，恢复参数预测这一独立步骤。原始GL与固定参数动量GL沿用，新增预测GL及其声码器结果共12段，所有旧文件原字节保留。
