# 六例最新幅度与相位权重试听

2026-11-09，Windows 本地推理，六张裁图沿用网站 comparison.json 及其输入 SHA。幅度模型为研究项目正式训练第 8000 步 best，相位模型为第 34500 步 best。SHA-256 分别为 `5c33b97638ea7bd66e6055471cad34a23568e2e1f55abaf8db83520c09ec6eaa`、`7b1fe7b3b38c4df99e191538b89ff1c6f66434821b41db7bdda27bc14f0a6793`，与早间验收一致，推理前后再次核对一致。

入口命令如下，研究根目录在用户桌面的个人项目 SpectrogramReconstruction。

```powershell
.venv/m14/Scripts/python.exe -B -X utf8 scripts/build_nspp_listening.py --trained-research-root 'C:/Users/13680/Desktop/project/【个人项目】/SpectrogramReconstruction' --amplitude F:/SpectrogramReconstructionData/nspp-amplitude-formal80-20261109-v1/run/best.pt --phase F:/SpectrogramReconstructionData/nspp-phase-20261109-0600/run/best.pt
```

研究入口 `scripts/infer_six_paper_audio.py` 复用训练项目的 load_repair、冻结 v5 参数预测和 synthesize。图像、幅度谱和波形经 stdin/stdout NPZ 在内存传递。NSPP 使用 16 kHz、1024 FFT、320 点周期 Hann、80 点帧移。新幅度模型按部署默认补全到 8 kHz，未观测高频属于预测。直接投影接微调 NSPP 与原直接投影路线共用相同线性幅度，新幅度接原版或微调 NSPP 共用相同修复幅度。额外提供同修复幅度接青木初始化、32 次动量 GL（0.99）的结果。

当时 `torch.cuda.is_available()` 为 false，使用现有 pytorch_5090 环境的 CPU FP32。应用脚本复用先前九条路线的缓存音频，按每例共同 RMS 及 0.95 样本峰值上限匹配新增结果，必要时统一衰减。每例新增五条，共十四条、84 段。中间谱保留旧链路并新增修复幅度和微调 NSPP 输出的重分析。

独立 Chrome 用户配置目录完成 84 段 WAV 的 16 kHz 解码、时长、样本峰值和组内 RMS 检查，126 张方法与中间谱的加载和尺寸检查，播放器进度、旧路线展开和 380 px 无横向溢出检查，页面错误为零。解码检查显式使用 16 kHz AudioContext，避免浏览器默认重采样引入的峰值变化混入原 PCM 检查。研究项目 check_environment 与 verify_migration 通过。

本地结果为 `output/nspp-six-listening/index.html`，数值、模型及源码摘要见同目录 trained-verification.json，浏览器回执见 browser-verification.json，桌面与窄屏截图见 trained-desktop.png、trained-mobile.png。新幅度接微调或原版 NSPP 的六例平均灰度像素相关分别为 0.8337、0.8271。该指标为原图可见频带内的像素相关，听感由用户对听。

追加六例“青木初始波形 → 32 次动量 GL → 新幅度修复 → 微调 NSPP → BigVGAN”。复用原青木 GL 波形，按源整数窗宽、原图尺寸、可见频带和动态范围重绘灰度谱，已知渲染参数直接传给修复器。BigVGAN 经 22.05 kHz、80 带 Mel 合成，最终回采样至 16 kHz。新路线六例像素相关均值 0.8050，采用 CPU 推理。末两条旧 NAFNet 路线标签补全青木初始化。
