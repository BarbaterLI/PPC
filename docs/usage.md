# 命令速查

两条产品线命令语义一致。仓颉版入口 `./run.sh`（或链接后的 `ppc`），
Python 版入口 `python ppc.py`。下文以 `ppc` 代指。

## 核心转换

| 命令 | 说明 |
| --- | --- |
| `ppc convert <input> [output]` | 单文件转 MP3（--voice 音色 / --resume 断点续转） |
| `ppc batch <indir> <outdir>` | 目录批量转换（并发） |
| `ppc split <input> [outdir]` | 章节切分预览（分卷/章节目录结构） |
| `ppc resume <job>` | 从检查点继续未完成作业 |

## 引擎与音色

| 命令 | 说明 |
| --- | --- |
| `ppc voices` | 列出可用音色（stdx 直连 → Python edge-tts → 内置三级回退） |
| `ppc doctor` | 环境自检 15 项（引擎/网络/音频/扩展/目录） |

## 配置

| 命令 | 说明 |
| --- | --- |
| `ppc config list` | 列出全部配置项 |
| `ppc config get KEY` | 读取单项 |
| `ppc config set KEY VALUE` | 写入（preset 三档：speed / balanced / quality） |

## 扩展系统

| 命令 | 说明 |
| --- | --- |
| `ppc ext list` | 已安装扩展 |
| `ppc ext install <zip>` | 安装 `.ppcext.zip` 扩展包（含路径穿越/CRC 校验） |
| `ppc ext remove <name>` | 卸载 |

内置扩展：`balcon`（Windows TTS 桥）、`blb2txt`（有声书 BALB 解包）、
`fanqie`（番茄小说取文）。

## 分布式（进阶）

| 命令 | 说明 |
| --- | --- |
| `ppc dist master` | 启动主控服务 |
| `ppc dist node` | 启动工作节点 |
| `ppc dist add-node <addr>` | 注册节点 |
| `ppc dist status` | 集群状态（健康/负载/聚合统计） |
| `ppc dist convert ...` | 分布式分发转换（失败本机兜底） |

## Web 服务

| 命令 | 说明 |
| --- | --- |
| `ppc web` / `ppc webui` | HTTP 服务（waitress 生产服务器） |

## 全局选项

`--json`（机器可读输出，自动跳过更新检查）/ `--quiet` / `--no-color` /
`--no-emoji` / `--no-update-check` / `-V, --version`

完整 24 命令 48 选项以 `ppc help` 输出为准。
