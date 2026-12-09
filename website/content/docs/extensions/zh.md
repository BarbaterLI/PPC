---
title: "扩展开发（一）：第一个扩展"
order: 6
desc: "用 ppc ext create 起步：.ppcext 包结构、manifest.yml 字段、权限声明与 CLI 子命令注册。"
---

> 代码示例均出自仓库真实源码（`extensions/`、`src/extensions/`），随 12.0.1 版本验证。

## 为什么用扩展而不是改源码

PPC 的 CLI 子命令、文本/音频处理钩子、TTS 后端、WebUI 页面都可以用 `.ppcext` 包的形式接入，不必 fork 主程序：

- **宿主稳定**：插件只能经公共接缝 `src/cli/extension_api.py`（`console` / `ColorTokens` / `get_icon`）使用宿主能力，宿主重构不破坏插件
- **安全可信**：安装前静态安全扫描，运行时权限沙箱（受限文件系统 / 网络 / socket）
- **秒装卸**：`ppc ext install` / `ppc ext uninstall`，不手动拷文件

仓库内置三个扩展，都是现成的参考模板：

| 扩展 | 做什么 |
| --- | --- |
| `fanqie` | 番茄小说下载器集成（install / update / tui / server，自带 WebUI 页面） |
| `balcon` | Balcon 语音引擎集成（外部 exe 调用 + ffmpeg 工具） |
| `blb2txt` | 电子书取正文，支持 34 种格式 |

## 一条命令生成骨架

```bash
ppc ext create my_extension
# 指定输出目录：
ppc ext create my_extension -o ./my_projects
```

执行后得到 `my_extension.ppcext.zip`，解包就是两个文件——也是手写扩展的最小结构：

```text
my_extension/
├── manifest.yml      # 扩展清单（身份、类型、权限、入口）
└── extension.py      # 入口实现（Extension + ToolIntegration）
```

类名由扩展名自动转驼峰：`my_extension` → `MyExtensionExtension`（驼峰名 + `Extension`）。

## manifest.yml 逐字段

```yaml
name: my_extension            # 必填；名称格式会校验
version: "1.0.0"              # 必填
description: 我的第一个扩展
author: your_name
extension_type: tool_integration
entry: "extension.py"         # 必填；入口文件（相对包根）
entry_point: "extension:MyExtensionExtension"   # module:Class
tags: [demo]
permissions: []               # 用到什么声明什么，沙箱按此校验
min_ppc_version: "12.0.1"     # 最低宿主版本
package_type: python          # python | executable
```

安装时校验必填字段（`name` / `version` / `entry`）与名称格式，缺了会直接报错，不会静默安装。

### extension_type：12 种扩展类型

| 值 | 用途 |
| --- | --- |
| `tool_integration` | 工具集成（fanqie / balcon / blb2txt 都是） |
| `tts_backend` | TTS 后端，自动注册进 `ppc.tts.v1` 注册表（见[第二篇](/docs/ext-tts)） |
| `text_preprocessor` / `text_postprocessor` | 文本前/后处理钩子 |
| `split_strategy` | 自定义章节分割策略 |
| `audio_converter` | 音频转换钩子 |
| `metadata_provider` | 元数据提供器 |
| `load_balance_strategy` | 分布式负载均衡策略 |
| `health_check_strategy` | 分布式健康检查策略 |
| `task_scheduling_strategy` | 分布式任务调度策略 |
| `metrics_exporter` | 指标导出器 |
| `executor` | 执行器 |

### permissions：8 种权限

| 权限 | 授予的能力 |
| --- | --- |
| `filesystem_read` / `filesystem_write` / `filesystem_delete` | 文件读 / 写 / 删 |
| `network` | 网络请求 |
| `subprocess` | 启动子进程 |
| `config_read` / `config_write` | 读 / 写配置 |
| `exec` | executable 类型执行 |

参考 fanqie 的真实声明——下载器要联网装 exe、要起 TUI 子进程、要删安装目录，所以五个权限全占：

```yaml
permissions:
  - network
  - subprocess
  - filesystem_read
  - filesystem_write
  - filesystem_delete
```

## 写入口类

骨架核心（由 `ppc ext create` 生成，已简化）：

```python
from src.extensions.base import (
    Extension, ExtensionMetadata, ExtensionType, ToolIntegration,
)

class MyExtensionExtension(Extension, ToolIntegration):
    def __init__(self):
        metadata = ExtensionMetadata(
            name="my_extension",
            version="1.0.0",
            description="我的第一个扩展",
            extension_type=ExtensionType.TOOL_INTEGRATION,
            tags=["demo"],
            permissions=[],
        )
        super().__init__(metadata)

    async def initialize(self) -> None:
        await super().initialize()    # 加载时调用：初始化资源

    async def cleanup(self) -> None:
        await super().cleanup()       # 卸载时调用：释放资源

    def is_available(self) -> bool:
        return True                   # 可用性检查（fanqie 在这里检查下载器是否已安装）
```

三个生命周期约定：`initialize()` / `cleanup()` 由加载器在装载与卸载时自动调用；`is_available()` 供宿主探活；`ToolIntegration` 混入让扩展可以挂 CLI 子命令。

### 注册 CLI 子命令

fanqie 的做法：在 `cli.py` 里建一个 `typer.Typer` 应用，再由扩展交出去。安装后 `ppc fanqie install` 这样直接用：

```python
# extensions/fanqie/cli.py（节选）
import typer

app = typer.Typer(help="番茄小说下载器")

@app.command("install")
def install():
    """安装/更新下载器"""
    ...
```

fanqie 实际注册了 7 个子命令（install / update / tui / server / status / config / uninstall），完整写法直接抄 `extensions/fanqie/cli.py`。

## 安装、验证、卸载

```bash
ppc ext install ./my_extension.ppcext.zip   # 安装时执行静态安全扫描
ppc ext list                                # 扩展清单
ppc ext info my_extension                   # 单个扩展详情
ppc doctor                                  # 「扩展清单」检查项会显示发现几个
ppc ext uninstall my_extension              # 卸载
```

安装成功后包内容解到仓库根的 `extensions/` 目录（已安装态），zip 只是可分发形态，两者是同一份内容的两种形式。

## 下一篇

- [扩展开发（二）：写一个 TTS 后端](/docs/ext-tts)——`ppc.tts.v1` 协议六件套，把 GPT-SoVITS 服务包装成 PPC 后端
- [扩展开发（三）：沙箱、安全与发布](/docs/ext-ref)——安全扫描禁令、依赖方向铁律、`build_ext_zip.py` 打包
