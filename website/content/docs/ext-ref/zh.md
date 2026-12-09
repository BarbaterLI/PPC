---
title: "扩展开发（三）：沙箱、安全与发布"
order: 8
desc: "静态扫描禁令、权限沙箱三档策略、宿主接缝与依赖方向铁律，以及 build_ext_zip.py 单源打包发布。"
---

> 对应源码：`src/extensions/scanner.py`（安全扫描）、`src/extensions/sandbox.py`（沙箱）、`src/cli/extension_api.py`（公共接缝）、`scripts/build_ext_zip.py`（打包）。

## 三层安全模型

| 层 | 时机 | 做什么 |
| --- | --- | --- |
| 静态安全扫描 | 安装时（`ppc ext install`） | 扫描代码里高危调用，命中即拒绝/告警 |
| 权限沙箱 | 运行时 | 受限文件系统 / 网络 / socket，越权操作按策略处置 |
| IPC 隔离 | 进程级 | 命名管道 / socket 通信，进程崩溃不拖垮宿主 |

### 静态扫描禁令（节选）

扫描器维护「模式 → 严重度」表，核心规则：

| 命中 | 严重度 | 建议 |
| --- | --- | --- |
| `eval(` | CRITICAL | 改用 `ast.literal_eval()` |
| `exec(` | CRITICAL | 重构，避免动态执行 |
| `pickle` | 高危 | 无对应权限且本身危险 |
| `ctypes` | 高危 | 同上 |
| `subprocess` + `shell=True` | 高危 | 用参数列表形式 |

原则：**无对应权限的高危调用一律不放行**；即使声明了 `subprocess` 权限，`shell=True` 仍会被点名。带修复建议输出，不会让你猜。

### 沙箱三档 SecurityLevel

`config.yml` 的 `extensions` 段控制对无权限操作的处置：

| 级别 | 行为 |
| --- | --- |
| `strict` | 直接抛错（默认推荐） |
| `warn` | 告警放行 |
| `allow` | 完全放行（仅开发调试） |

`allowed_hosts` 字段可以把网络权限再收窄到域名白名单；`resource_limits` 字段限制 CPU / 内存预算。

## 宿主接缝：能用什么，禁用什么

**唯一合法入口**是 `src/cli/extension_api.py`：

```python
from src.cli.extension_api import console, ColorTokens, get_icon
```

- `console` —— 富文本控制台输出
- `ColorTokens` —— 官方配色令牌（与宿主 UI 同源）
- `get_icon` —— 图标

**禁止反向导入宿主内部实现**，例如 `src.cli.design.tokens`、`src.cli.output.console`。这不是形式主义：扩展若直接 import 内部模块，宿主一次重构就会让所有插件崩掉；走公共接缝则由接缝保证兼容。

## 依赖方向铁律

仓库用单向依赖防环路，写扩展时同样遵守：

```text
engines ──单向──> extensions 协议层（ppc.tts.v1 归 engines 所有）
extensions ──单向──> engines （加载器负责注册/反注册后端）
cli 直连 src.cli.output；扩展走 extension_api 公共接缝
```

你的扩展可以 import `src.extensions.base`、`src.engines.tts_protocol`、`src.cli.extension_api`，但**不要**让宿主反过来依赖你。

## 打包与发布

### 单源原则

`extensions/<name>/` 目录是**唯一事实源**，`.ppcext.zip` 由脚本重建：

```bash
python scripts/build_ext_zip.py          # 重建 <name>.ppcext.zip
```

仓库有单源守护测试盯着这件事——**不要手改 zip**，改完目录跑脚本即可。README 的治理清单也写明：fanqie 目录为唯一事实源。

### 目录里可以放什么

以 fanqie 为参考，一个扩展包可以包含：

```text
extensions/fanqie/
├── manifest.yml               # 清单
├── extension.py               # 入口类
├── cli.py                     # CLI 子命令组（7 个命令）
├── downloader_core.py         # 业务实现（多个模块）
├── downloader_parser.py
├── downloader_network.py
├── webui/index.html           # WebUI 页面（可选）
└── .installed                 # 安装标记（宿主生成，别手建）
```

带 `requirements` 字段可以声明 pip 依赖（安装时装入隔离环境）；带 `webui/` 目录会出现在 WebUI 的扩展页面里。

### executable 扩展（非 Python 形态）

`package_type: executable` 时校验更严格：`sha256` 必填且为 64 位十六进制（完整性校验），`entry_point` 必填。适合不想分发源码的场景——经 IPC（命名管道 / socket）与宿主通信，`process_manager.py` 负责其生命周期。

## 发布前自检清单

- [ ] `ppc ext create` 生成的骨架能跑，`ppc ext list` 能看到
- [ ] manifest 的 `permissions` 只声明真正用到的权限
- [ ] `python scripts/build_ext_zip.py` 从目录重建 zip，而不是手压
- [ ] `ppc doctor` 的「扩展清单」检查项正常（发现 N 个）
- [ ] 代码里没有 `eval` / `exec` / `pickle` / `shell=True`
- [ ] 只 import 公共接缝（`extension_api`），没碰宿主内部模块
- [ ] `min_ppc_version` 填了真实测试过的最低版本

## 系列回顾

- [第一篇：第一个扩展](/docs/extensions) —— 骨架、manifest、CLI 子命令
- [第二篇：TTS 后端](/docs/ext-tts) —— ppc.tts.v1 协议六件套
- 有作品了？开个 PR 把扩展链接加进 README，或发到 [GitHub Issues](https://github.com/BarbaterLI/PPC/issues) 展示
