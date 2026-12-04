# 手动更新机制

PPC 从 v12.0.1-cj-pre2 起内置**更新检查**。设计原则：

> **只提示，不动手** —— PPC 绝不自动下载、自动安装或自动执行任何更新。

## 工作方式（仓颉版）

1. 命令执行完成后（不阻塞、不提前），后台检查 GitHub Releases API
   （硬超时 4 秒，失败静默，绝不影响命令本身）
2. 只比较 **`-cj` 线** tag：`v12.0.1-cj-pre2 < v12.0.1-cj-pre3 < v12.0.1-cj`
   （正式版 > 同号预发布；Python 线 tag 不参与比较）
3. 发现新版本时输出提示：

```
┌─ 更新提示 ────────────────────────────────────────────
│  当前版本 v12.0.1-cj-pre2  →  最新版本 v12.0.1-cj-pre3（预发布）
│
│  PPC 不会自动下载或安装任何内容，请手动升级：
│    1. 打开发布页: https://github.com/BarbaterLI/PPC/releases/tag/...
│    2. 下载附件 ppc-cangjie-...-linux-x64.zip
│    3. 校验完整性: 对照发布页 SHA256SUMS.txt（sha256sum <zip>）
│    4. 解压到新目录后替换旧安装目录（自包含包，无需仓颉 SDK）
│
│  本提示每个版本仅显示一次；--no-update-check 或 PPC_NO_UPDATE_CHECK=1 可关闭
└──────────────────────────────────────────────────────
```

## 节流与缓存

- **24 小时**内至多发起一次网络检查（缓存于 `<项目根>/.cache/update-check.json`）
- 同一版本只提示一次
- 网络失败静默，且同样受 24h 节流（不会每条命令都重试）

## 关闭方式

| 方式 | 说明 |
| --- | --- |
| `--no-update-check` | 单次命令关闭 |
| `PPC_NO_UPDATE_CHECK=1` | 环境变量，长期关闭 |
| `--json` 模式 | 自动跳过（保证机器可读输出纯净） |
| 内部命令（`p0-1` 等） | 自动跳过 |

## Python 版（规划中）

Python 线将实现同构机制：数据源为 PyPI JSON API（`ppc-next` 包），
提示文案给出 `pip install -U ppc-next` 指引。代码位于 `ppc_update` 对应模块
（main 分支），接口与仓颉版一致。

## 实现索引（仓颉版）

| 文件 | 职责 |
| --- | --- |
| `ppc_update/src/checker.cj` | tag 解析/比较、Release JSON 提取（纯逻辑，可单测） |
| `ppc_update/src/fetcher.cj` | 4s 硬超时 HTTP GET + 24h 节流缓存 |
| `ppc_update/src/notice.cj` | 跳过判定、提示渲染、主入口 `maybeUpdateNotice` |
| `ppc_update/src/update_test.cj` | 13 项单元测试 |
