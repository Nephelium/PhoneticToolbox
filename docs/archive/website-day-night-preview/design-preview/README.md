# 完整官网的昼夜预览

运行 `python -B -X utf8 scripts/build_website_day_night.py`，在原官网静态服务中打开 `/day-night-preview.html`。旧 `/design-preview/` 自动跳转。

原首页的内容和 `site.js` 是唯一来源。`../day-night-preview.html`、本目录 `base-themed.css`、`index.html` 与 `content-parity.json` 都由构建器生成。编辑 `design.css`、`design.js` 和 `theme-init.js` 调整表现，不另写或替换原有模块。

`assets/day.png`、`assets/night.png`、`assets/world.png` 为本轮原创素材，尺寸、摘要、工具、完整提示词和参考来源见 `provenance.json`。标题与媒体使用原官网文件；主题效果和圆盘动画只在浏览器合成。整页 `.painted-world` 从首屏到页脚共用一张不重复的水岸插画，画面随视口停留并随整页滚动轻移，两侧保留原色笔触，中间使用统一纸色。`world-frame.svg` 与 `scene-edge.svg` 只提供边界清楚的干笔触遮罩，不使用空间渐变、模糊或低透明度叠白。不要恢复镜像图块拼接，也不要把背景范围缩回功能展示区。科研截图保持原色。

`assets/brush-*.svg`、`assets/ink-icon-*.svg`、`assets/paper-grain.svg` 由构建器生成。主入口使用笔触，下载使用下划线链接，其余操作和纸面使用细边框，避免重复堆叠装饰。标题、导航、教程、实验、反馈与联系区使用同一组昼夜颜色变量。侧边目录/返回顶部合为竖向书签，GitHub 与暂停动效有明确文字。声道演示视频按原 1280×720 比例显示，边框放在 16∶9 内容尺寸之外。

本地静态预览不提供反馈后端或访问统计。原生产入口和下载地址在用户点击时打开官网，其他链接及业务逻辑保持。不要把此预览误记为已上线版本。

验收入口：`python -B -X utf8 scripts/verify_website_day_night.py`，使用独立 Chrome 配置；启动前需有原官网的本地静态服务监听 127.0.0.1:8765。
