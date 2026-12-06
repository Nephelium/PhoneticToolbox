# 质量门禁棘轮基线（Wave 3 已收紧）

本目录保存 `scripts/check_architecture.py` 与 `scripts/check_website_architecture.py` 的文件级棘轮基线（Ratchet Baselines）：

- **app-baselines.json**：Wave 2 修复前登记的 Ruff 存量（76 文件）、`AppShell.vue` 硬编码数组、`preferences.py` 缺失 `M19`、版本字面量及 13 文件 UI `outline:` 违规已在 Wave 3 全部压零并锁定（`pending_wave2_cleanup: false`）；保留项仅记录存量大文件（18 -> 15）、Python 分号（209 -> 204）与压缩 CSS 的只减不增上限。
- **website-baselines.json**：Wave 2 官网 14 项存量债务已在 Wave 3 全部压零锁定（`pending_wave2_cleanup: false`）；首屏 6 项非视频冷加载资产预算（含 `PTB-IPA-Regular.ttf` 与字标图，共 528,694 B）及 `site.css` 字节上限（85,917 B）由 [website-asset-budget.json](../website-asset-budget.json) 锁定。

## 严守规则

1. **只减不增**：任何新文件或已有文件新增哪怕 1 处违规，门禁立即非零失败。
2. **禁止反向抬高基线**：严禁调大本目录或资产预算数值掩盖新引入的违规；后续拆分大文件或进一步瘦身后应同步下调对应条目。
3. **检查命令**：统一运行 `scripts/run_quality_gate.py --scope <app|website|all> --mode <quick|full>`，或分别运行 `scripts/check_architecture.py --report-baselines` 与 `scripts/check_website_architecture.py --report-baselines`。
