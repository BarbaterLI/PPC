# PPC 仓颉全量重写（ppc-cj）

PPC_NEXT v12.0.1（Python）→ Cangjie 1.0.5 LTS 的大爆炸式全量重写工程。
M0→M5 六里程碑 45 任务全部完成，本仓库为工程本体。

## 总体状态：M0–M5 全部完成

- **构建**：17 包 workspace `cjpm build` 零错误
- **测试**：**251/251 用例全绿**（单元 + 集成 + 黄金对拍）
- **对等验收（G3）**：Python 参照实现现场再生对拍 **6/6 PASS**
  （MP3 35 行 SHA-256 / ZIP 三包 19 条清单 / YAML 178 键扁平转储 / 编码语料）
- **打包（G5/Linux）**：`bash scripts/dist.sh` 产出自验通过的分发包

| 里程碑 | 内容 | 状态 |
|---|---|---|
| M0 | PoC 闸门（六项 P0） | ✅ G0 达成 |
| M1 | 基础设施（core/utils/yaml/zip/cli_kit/ansi/config） | ✅ G1 达成 |
| M2 | 可靠性与引擎（熔断/重试/限流/超时/EdgeTTS/缓存） | ✅ G2 达成 |
| M3 | 文本与音频管线（分段/标注/合并/ID3/执行器） | ✅ G3 达成 |
| M4 | 命令行与 Web（13 命令组 + REST + SSE） | ✅ G2/G4 达成 |
| M5 | 扩展/分布式/验收（IPC/沙箱/三内置包/master-node/dist） | ✅ G5（Linux）达成 |

## 包结构（17 包）

| 包 | 职责 | 对齐 Python |
|---|---|---|
| ppc_core | Result / 异常体系 / 事件总线 | core + events |
| ppc_utils | 路径/格式化/编码探测/平台/合并 | utils |
| ppc_yaml | YAML 子集解析 + 注释往返 | PyYAML/ruamel |
| ppc_zip | ZIP 读 + 写 + 安全校验 | zipfile |
| ppc_cli_kit | 命令框架/解析/注册表/帮助 | typer 层 |
| ppc_ansi | 终端渲染（面板/表格/进度） | rich 层 |
| ppc_config | schema/校验/预设/迁移/热加载 | config |
| ppc_reliability | 熔断/重试/限流/超时计算器 | reliability + timeout |
| ppc_engines | Edge TTS WSS 全链路/DRM/SRT | engines |
| ppc_text | 分段/归一化/标注/LLM/cast/合并规划 | text |
| ppc_audio | 探测/静音/拼接/裁剪/ID3 章节/WAV | audio |
| ppc_cache | 内存/磁盘/多级缓存 + Journal | cache |
| ppc_executors | 批处理/工作池/检查点/隔离区/TTS | executors |
| ppc_extensions | manifest/扫描/沙箱/IPC/包管理/内置适配 | extensions |
| ppc_distributed | 任务队列/节点池/负载均衡/调度/master-node | distributed |
| ppc_web | HTTP 服务/路由/鉴权/限流/SSE | web |
| ppc | CLI 入口（13 命令组真实 handler） | cli |

## 构建与测试

```bash
source /home/z/my-project/scripts/cj-env.sh    # SDK + stdx 环境
cd ppc-cj
cjpm build        # 17 包全量构建
cjpm test         # 251 用例
```

## 命令矩阵（全部真实实现）

convert / resume / split / batch / config / voices / bench / doctor（14 项）/
webui（REST+SSE）/ dist {node,master,status,add-node,convert} /
ext {install,uninstall,list,info,create} / ai {assign,annotate,doctor,discover} /
help

```bash
# 端到端（分布式）
ppc dist master --port 9000 --local-fallback &
ppc dist node --port 8000 &
ppc dist add-node 127.0.0.1 8000 -m 127.0.0.1:9000
ppc dist convert input.txt outdir -m 127.0.0.1:9000   # → 真实 MP3

# 扩展
ppc ext install testdata/ppcext/balcon.ppcext.zip
ppc ext list && ppc ext info balcon

# AI（需 PPC_LLM_API_KEY）
ppc ai discover 小说目录 -o 工作目录    # 本地候选召回，无需 Key

# WebUI
ppc webui --port 5000    # curl 127.0.0.1:5000/api/v1/status
```

## 打包发布（G5/Linux）

```bash
bash scripts/dist.sh            # 19MB tar.gz + 独立环境 doctor 自验
bash scripts/dist.sh --minimal  # 不带黄金语料
```

## 双实现 fallback 原则

贯穿全工程的实现策略：主实现优先、失败回退，不做二选一。示例：
- SSH 推送链路：22 直连主通道 → ssh.github.com:443 回退
- Edge TTS：WSS 流式主路径 → 分段重试回退
- 内置扩展：Windows exe 直跑 → 非Windows结构化回退（含引导文案）
- 帧合并：零解码快路径 → 参数不匹配降级报告

## 已知边界

1. balcon/blb2txt 的 .exe 工具仅 Windows 可执行（Linux 下结构化回退并提示）；
   manifest 校验/安装/列表/info 在全平台可用（G2 清单 3/3）。
2. Windows 交叉编译（P1-4）未在本环境执行——工具链就位后
   `cjc --target x86_64-windows-gnu` 路径已预留。
3. bench 基线为模块级近似（单二进制无法自测进程冷启动），merge/io 为真实吞吐。


## Python↔仓颉 对等审计（2026-11-30 audit-1..6）

以 Python 参照实现为基准的**全命令/全选项** diff 审计与补齐，结果：

| 维度 | 状态 |
| --- | --- |
| 命令覆盖 | 24/24（help/webui/convert/resume/split/batch/config/voices/bench/doctor + dist×5 + ai×4 + ext×5） |
| 选项接线 | spec 定义项 100% 接线（audit 前缺 48 项：convert 18 / ai 17 / dist 9 / 其他 4） |
| 并发模型 | 段级并发（Semaphore= -c + spawn worker 池 + 两阶段按序组装），--ramp-up 渐进预热 |
| TTS 引擎 | 原生 stdx WSS（主）→ Python edge-tts（回退）双实现；--tts-backend 强制选择 |
| 验证 | 251/251 单测 + 27 帮助冒烟 + 24 命令端到端真实运行 + 黄金语料对拍 6/6 + dist 独立环境 doctor 15 项 |

### 与 Python 版的已知边界
- `--cast` 多角色需先 `ppc ai annotate` 生成 `.annotated.txt`（无标注时回退单音色并提示）
- `--merge-cut` 合批以段长上限方式生效（单角色路径）；`--timeout-mode` 四模式校验后以重试预算承接
- `ppc config wizard` 交互式向导未提供（用 `config set` 等价替代，命令会提示）
- `dist --config` 读取 tts.voice/tts.concurrency/distributed.port 作为默认值（CLI 显式参数优先）
- 网文数字编号标题（"001标题"/纯编号行/"328PK"）为仓颉版增强，Python 版无此模式
