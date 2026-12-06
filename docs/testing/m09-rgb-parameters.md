# RGB 窗宽与动态范围模型替换

2026-11-14，按井井要求将语谱图转音频与论文精读批量转换的自动参数预测换成本轮训练模型。范围为 Windows 源码本机集成，不包含发布或重打包。

## 固定身份与处理

训练已经结束。本次冻结 `parameter-robust-20261113-v1/convnext-rgb-256f-384t-monitorfix-v1/best.pt`，第 3584 步。没有修改研究工程、训练状态或历史权重，也未读取原始训练语料。

| 项目 | 本次值 |
| --- | --- |
| 模型 | RGB ConvNeXt V2 Atto 骨干与四尺度物理回归头 |
| 输入 | 时间 384 × 频率 256，RGB，Pillow 双线性缩放 |
| 输出 | 窗宽 ms、相对分贝动态范围 dB |
| 参数数 | 4,319,306，FP32 |
| 推理权重 | `parameters-convnext-rgb-20261113.npz`，16,073,898 字节 |
| 原 checkpoint SHA256 | `9f13760570902951a733419324cf7b890d0aef7dc6c1a89084083885d91c7d8d` |
| 推理 NPZ SHA256 | `407c17ff1b970bf631e6869aa494dacc402988240fa588557facda424f488c38` |
| 训练侧结构源码 SHA256 | `64a67e0d77d2edb07da30b02e431a5d28c543eb4348775ca0a67cbdb645af434` |

应用内前向使用已有 NumPy/SciPy，SciPy 仅复用精确 GELU 所需的 erf，像素预处理使用既有 Pillow。LayerNorm、深度卷积、GRN、多尺度池化和输出物理变换按实际训练模型核对。应用不依赖研究 Python 或 PyTorch；只有导出与独立数值对照运行在已有研究环境。权重以无 pickle 的 NPZ 加载，核对 SHA、输入格式、有限 FP32 值，加载后只读。

M09 预览与自动重建、含修复声码器的预测调用均走 `m09_parameters.predict`。M18 的 `predictFigure` 和合成时缺省参数使用相同入口。矩形、四角、网格及涂鸦的预测保留 RGB，灰度图按三通道输入；音频重建保留原灰度像素处理链，手动窗宽/dB、整数毫秒取整、1/4 帧移及现有相位初始化规则保持。模型不估计窗型、频率轴或绝对录音声压。旧版模型资源保留，当前入口不静默回落到旧模型。

## 验证与证据

- 研究环境运行 `scripts/verify_m09_rgb_parameters.py --research-root <研究工程> --checkpoint <best.pt>`。6 组确定性 RAM 图覆盖灰度、RGB、不同尺寸、亮暗及线性/对数轴。直接对照训练侧 `RGBParameterPredictor` CPU FP32，同一 checkpoint 最大物理值绝对差 `7.62939453125e-06`，采用既有研究 CPU/CUDA 对照的 `rtol=atol=1e-4` 门槛。该运行单张 NumPy 推理中位 `0.1401 s`，仅代表当前机器和六幅输入，不代表质量提升或普遍性能。
- 当前应用 `.venv/m14` 经 `workbench_source.configure` 绑定源码，运行 `pytest -c tests/pytest.ini backend/tests/test_m09_parameters.py backend/tests/test_m09_vocoder.py desktop/tests/test_vision_assistant.py -q`，31 项通过。覆盖无 Torch/无可选组件预测、重复性和输入不变、论文 `predictFigure` 实际入口与 M09 同模型同预测、四角及反相保留颜色、手动覆盖、GL 产物及组件授权边界。论文页使用合成 RGB 图的页提供器，不属于真实论文准确率测试。保留两项依赖弃用提示。灰度处理链最后调整后完整复验同样为 31 项通过。
- `python -E -s -B -X utf8 scripts/verify_m09_parameters_qt.py --prediction-only` 在独立 profile、隔离任务库、默认 GPU Qt 中通过。彩色 PNG 的 UI 预测与同模型数值一致，预测窗宽 3.74 ms、填入 4 ms；禁用可选修复/声码器组件时仍可预测并完成 GL、保存四件套。浅深预测及完成结果截图已保存，深色与结果图已目视核对。结束后的后台查询出现一次 URLError，未影响前述流程；初次 scratch 收尾未完成，退出后经原清理入口补清。
- `node --test tests/m09.test.ts tests/m09-result-config.test.ts tests/papers.test.ts` 16 项通过，`npm run typecheck`、`npm run ui-data:check`、`npm run build:workbench` 通过。来源数据通过生成器更新，构建保留既有大 chunk 提示。一次前端测试入口名称误用已改为实际文件名执行。

本机证据：

- `output/validation/m09-rgb-parameters/reference-035303df1b9b4d35ae188de3ffa17709/`。
- `output/validation/m09-rgb-parameters/unit-final-0ca2dc6a3afe4b0296664edad9074386/`。
- `output/validation/m09-rgb-parameters/unit-gray-preserved-50922ae682614d779d5c15592ed91480/`，最终灰度链保留后的复验，scratch 为 deleted。
- `output/validation/m09-parameters/desktop-0977121c7f7d494fa04c42e444942045/`。

初轮研究对照误用了要求 GUI 的 `configure`，现改为同一入口提供的计算源码绑定 `bind_sources`，研究环境不安装 Qt；一次断言读取了不存在的 dB 结果字段，已改用固定手动参数直接重建的波形对照；论文页夹具补齐实际协议要求的 page。失败记录保留，修正后未降低数值门槛。所有生成图和 WAV 仅作临时测试，scratch 清理结果逐项记录。

## 来源与边界

模型为本项目训练，无外部预训练权重。结构归属保留 Meta Platforms, Inc. and affiliates 的 ConvNeXt V2 署名，[官方代码许可](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/LICENSE)存于 `third_party/licenses/ConvNeXt-V2-LICENSE.txt`，与项目自训权重的授权分开记录。原 v5 的公开分发授权仅针对旧 SHA，本次新权重和身份 JSON 保持 Git 忽略，仅完成本机集成。

独立对照验证应用与训练推理一致，不证明真实论文参数识别准确率或听感提升。本次未重训、上传或发布模型，未重新验证跨平台、最终 EXE，以及新参数下全部 NSPP/幅度修复/NAFNet/BigVGAN 组合。重新打开源码工作台后使用新模型，已有保存结果不自动覆盖。
