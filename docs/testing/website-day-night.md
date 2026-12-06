# 官网昼夜绘本换肤验收

日期：2026-10-23。状态：verified，范围限 Windows 独立 Chrome 本地静态预览。

## 来源与运行方式

正式内容取自当前 `temporary-site/index.html`，业务逻辑继续使用 `site.js`。构建器只添加展示层、主题控件与装饰背景；`/design-preview/` 跳转到完整内容的 `/day-night-preview.html`。

```powershell
& 'C:\Users\13680\Miniconda3\python.exe' -B -X utf8 scripts/build_website_day_night.py
& 'C:\Users\13680\Miniconda3\python.exe' -B -X utf8 scripts/verify_website_day_night.py
& 'C:\Users\13680\Miniconda3\python.exe' -B -X utf8 scripts/website_audio_baseline.py
& 'C:\Users\13680\Miniconda3\python.exe' -B -X utf8 scripts/validate_docs.py
```

浏览器验收使用项目独立 Chrome 进程与临时配置，地址 `http://127.0.0.1:8765/day-night-preview.html`。静态服务只绑定本机。报告与截图保留在 `output/validation/website-day-night/chrome-74e1b3e1d1e64b0fa6482eaa6c6506a7/`，该轮 scratch 清理回执为 `deleted`。

## 已通过检查

| 范围 | 实际结果 |
| --- | --- |
| 原内容完整性 | 4240 个文本片段、1319 个链接/控件、129 个媒体元素，文本顺序、控件属性和媒体属性逐项一致；九个原导航入口保留 |
| 标题与导航 | PhoneticToolbox 品牌、原手写语音学工具箱标题，桌面导航高 58 px；安装说明弹层及 Escape 关闭通过 |
| 昼夜与动效 | 连续插值、切换后滚动/布局稳定、本机记忆、显式选择优先于系统；双转盘旋转、手动暂停、离屏暂停、原生滚轮视差通过 |
| 绘本展示 | 单张不重复的水岸画面贯穿首屏至页脚，展示区、反馈、统计实际滚动位置背景容器始终覆盖视口；取消镜像铺接和雾状渐变，使用实色干笔触边缘与统一纸底，保留平滑主题过渡；组合截图无透视倾斜，查看首屏昼夜、所有主要后半页及窄屏教程/展示/反馈截图 |
| 侧边与右上角 | 目录/顶一下竖向书签可操作，目录打开及 Escape 关闭；GitHub 标签显示，暂停状态明确为播放动效 |
| 横屏视频 | 解码尺寸 1280×720，渲染内容 488×274，宽高比与 16∶9 误差不超过 1 px；播放及切换主题期间持续播放通过，截图核对无竖向空白容器 |
| 原交互 | 代表性音频试听、视频播放、截图查看器及 Escape、FAQ 展开、版本标签 End 键导航通过 |
| 布局与可读性 | 320、390、768、1024、1440、1920 px × 昼夜，共 12 组无横向溢出，正文/截图/卡片/按钮实际边界均在视口内；实际主要按钮与文字色对比度均至少 4.5；夜间反馈占位文本颜色核实 |
| 偏好与降级 | 减少动态效果关闭动态；系统主题变化与手动选择优先级正确；禁用 JavaScript 后原内容与导航保留 |
| 冻结试听 | 六段 GL 冻结控件基线一致，修改控制项会被基线检查拒绝 |

完整性摘要见 `temporary-site/design-preview/content-parity.json`。源首页 SHA-256 为 `2566b5556c74218ddbe7578468767f208ada22cb13a81f2bc0d154cd15048e7b`，生成预览为 `0500d0007b73d390c0e8b211abd897bf674d3d30db3e1c4e365ca43562a5b19a`。生成器重复执行的文件摘要一致，包含派生 CSS、完整预览、跳转页、完整性回执和 SVG 装饰资源。

最终重复构建核对 16 个生成文件摘要一致，新增的两份 SVG 仅用于清楚的笔触遮罩。六段冻结试听基线、文档校验与定向差异检查结果留在 `output/validation/website-day-night/final-checks-20261023.json`；历史快照已有断链单列。

## 范围与诊断

浏览器报告 `success: true`、页面异常为空。静态预览没有统计接口，三次 `site-stats.json` 404 单列在 unavailable；没有向反馈服务提交信息。正式首页替换、公开部署、反馈后端、统计服务、实体手机、Safari 和最终桌面包未新增验证。

早期精简稿不满足完整内容要求，已由完整预览取代。中间验收定位器、SVG 遮罩比例、标题指针位移及文字对比问题已修正。10 月 23 日验收另定位到视频边框使 16∶9 内容高度偏移，改为 content-box 后通过；用户随后明确否定渐变，已整体取消空间渐变并重新验证；旧报告保留为诊断，验收以本页指定的最终运行目录为准。参考视频帧仅留在本机验证目录，未加入网页；原创插画的完整提示词和摘要见 `temporary-site/design-preview/provenance.json`。
