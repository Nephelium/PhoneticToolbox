# 公告首次显示验收

## 2026-11-08 · 首次显示即保存

原逻辑仅在关闭公告或点击官网链接后保存已读ID。独立Windows Chrome在首次公告出现后直接刷新，确认同一ID再次自动弹出，回归断言失败为 `1 !== 0`。诊断保存在 `output/validation/announcements/chrome-8d8db637-cc90-4ab9-a7ee-75a9549e7dbf/report.json`，测试scratch已按回执清理。

共用AppShell通过最终安全检查后，先确认既有本机已读键保存成功，再显示公告。保存失败不自动弹出，候选因录音、实验或其他弹层而延期时不提前标记已读。旧已读ID直接兼容，公告中心继续读取当前清单，新的ID仍可首次提示。

已执行 `node --test tests/announcements.test.ts tests/announcements-shell.test.ts`，12项通过。`npm run typecheck`、`npm run contracts:check`、`npm run ui-data:check`、`npm run build:workbench`通过，构建保留既有大chunk提示。

`node tests/announcements-browser.mjs`在Windows独立持久Chrome配置与受控公告HTTPS响应下19组通过。首次公告未关闭即刷新保持静默，BFCache pagehide/pageshow不重弹，关闭Chrome进程后重开且离线仍不重弹；公告中心、同ID更新、新ID、多标签、其他弹层/采集延期、浅深主题和窄屏通过。报告为 `output/validation/announcements/chrome-910c1f8a-9d3c-4294-8cfb-92be4f333c57/report.json`。

`node tests/announcements-qt.mjs D:\PhoneticToolbox\PhoneticToolbox_v3\frontend\dist`使用当前源码Workbench和本次前端，10组通过，进程正常退出0。公告未关闭即重新加载保持静默，手动读取同ID新正文、新ID原生链接、首页延期、超时/离线和清单撤回通过。Qt窗口设置为不显示在屏幕上，采用独立临时数据目录与off-the-record profile，不读取用户项目。报告为 `output/validation/announcements/qt-4957df66-eacc-4f7f-8d5b-9055b5396417/report.json`。本轮不包含持久Qt进程重启验收。

修复前复现、修复后Chrome与Qt三份运行目录的 `cleanup.json` 均为 `deleted`，保留报告、日志、SHA清单及必要截图。

`scripts/validate_docs.py`检查2816文件、466来源、199任务，错误为0；既有历史快照断链单列。本次定向 `git diff --check`通过，源码/报告/台账UTF-8及无BOM检查通过。

已发布安装包及线上网页尚未更新，本轮不包含最终EXE、Mac/Safari或实体设备验收。已读记录按应用/浏览器的本机存储隔离，不跨设备或不同浏览器同步；清除应用数据或网站存储后会视作首次访问。
