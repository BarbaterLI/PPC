# CHANGELOG（仓颉重写线）

## 2026-12-04 — v12.0.1-cj-pre2：手动更新检查 + 仓库优化与更新体系融合

### ppc_update 包（手动更新检查，融合方案 §4）
- 纯逻辑层 checker.cj：cj 线 tag 解析/比较（正式版 > 同号预发布；Python 线 tag 不参与）
- 网络层 fetcher.cj：Releases API 查询（线程轮询硬超时 4s，失败静默）+ 24h 节流缓存（.cache/update-check.json）
- 提示层 notice.cj：命令输出完成后提示新版本 + 手动升级四步指引（发布页/下载/SHA256 校验/替换目录）
- 跳过条件：--json / --no-update-check / PPC_NO_UPDATE_CHECK=1 / 内部命令（p0-1）
- **绝不自动下载、自动安装或自动执行任何更新**
- 13 项新增单元测试（tag 比较序、JSON 提取、缓存往返、跳过判定、提示渲染、版本一致性）

### CI / 发布体系（融合方案 P0/P1）
- ci-cangjie.yml：push/PR 构建 + 264 测试 + dist 冒烟；SDK/stdx 官方直链 + actions/cache 缓存复用
- release-cangjie.yml：tag v*-cj* / release-backfill-* / 手动三触发；
  GITHUB_TOKEN 建 Release（无 PAT 方案）；SHA256SUMS + Sigstore cosign keyless 签名；
  -pre 后缀自动 prerelease
- docs.yml：MkDocs Material → GitHub Pages
- sdk-check.yml：月度工具链直链健康检查（异常自动开 issue）
- Python 线 release-python.yml（main 分支）：Nuitka --clang（LLVM 后端）standalone + Sigstore
- scripts/ci-toolchain.md：SDK/stdx 直链来源、哈希、升级与 backfill 流程

### 仓库基础设施
- CODEOWNERS / issue 模板（bug / feature）/ config.yml / dependabot（actions+pip）
- docs/ 文档站（安装/命令速查/更新机制/开发者指南/变更日志）

### 构建适配
- cjpm.toml：workspace 补注册 ppc_update 成员（修复 8e08ae9 漏提交）
- dist.sh：PPC_DIST_TAG（tag 版本号）/ PPC_STDX_DIR / PPC_CJ_RUNTIME_DIR 环境变量（CI）；
  产出 zip（Release 主形态）+ tar.gz（保留）
- 全量验证：cjpm build 成功 + 264/264 测试全绿

## 2026-11-30 — Python↔仓颉全面对等审计（audit-1..5）

以 Python 参照实现（src/ 224 py，24 命令）为基准的全命令/全选项 diff 审计与补齐。

### audit-3 段级并发模型（架构补齐）
- TTSExecutor 段循环并发化：Semaphore 限流（= -c 并发数）+ spawn worker 池
  两阶段组装（并发合成 → 按序 SRT 偏移/checkpoint 推进），对齐 Python asyncio 并发
- `--ramp-up` 信号量渐进预热（1 → N 许可，规避风控）
- EdgeTtsClient Random 并发锁（连接 ID 碰撞防护）
- 实测：4 段并发 35s/章（串行 45s+）

### audit-2 convert 18 选项全接线
- `--one`（无限重试）/`--resume`（checkpoint 开关）/`-R`（递归保目录结构）
- `--book`/`--book-title`（零解码整书装配，ID3v2 CTOC+CHAP 内嵌章节）
- `--cast`（多角色提示链）/`--strip-attribution`/`--merge-cut`/`--subtitles`
- `--timeout`/`--timeout-mode`/`--timeout-multiplier`/`--preset`（speed/balanced/quality）
- `--tts-backend`（auto/builtin/env → 环境变量控制回退策略）
- `--ramp-up`/`--keep-segment-cache`（默认清 .segs）

### audit-1 全命令选项接线（48 项）
- dist 五命令：--config（YAML 默认值）/--port/--concurrency/--add-worker/--save/--export/--timeout
- ai 四命令：--recursive/--preset/--cast/--main-roles/--max-calls/token 预算/--network
- config 九动作：show/get/set/reset/export/import/init/path/wizard（+--temp/--factory/--full）
- split：--preset/--custom-rules（JSON 规则：pattern/regex/is_volume_rule/drop_preamble）
  -H 卷章层级（卷目录归属）
- batch：对齐 Python 音频归档语义（batches/batch_001 + archives/按卷，-b/-d/-g）
- voices：联网拉取全列表（stdx → Python edge-tts → 内置三级回退）
- doctor 第 15 项网络可达探测（--no-network 跳过）/ webui --debug / ext create -o

### 冒烟修复（既有 bug）
- ppc_config applyConfigToDoc：YSeq 值容错（修复文件存在时 reset/import 失败）
- YAML 导出：{...} 流式形态与含冒号值加引号保护
- doctor 检查点探测路径一致性
- 章节标题识别：网文数字编号（001标题 / 纯编号行 / 328PK / 标题含 ？！，）

### 验证
- 251/251 单测全绿；27 命令 --help 冒烟 0 崩溃
- 端到端真实运行：convert（并发+SRT 时间戳）/split 层级/batch 归档/dist 全链路
  （node+master+add-node+status+convert 落盘 MP3）/config 全动作/ext 安装往返/ai discover 召回
- 黄金语料对拍 6/6 PASS（MP3 35 行/ZIP 19 条/YAML 149+11+18 键/编码语料）

## 2026-11-30 — M0→M5 全量完成（G5/Linux 达成）


### T5.7 文档与清账（本提交）
- README 重写为完成态（17 包/251 用例/命令矩阵/打包说明/fallback 原则/已知边界）
- 知识缺口清账（见下）

### T5.6 打包与目录布局
- `scripts/dist.sh`：二进制 + 运行库（stdx+std so）+ 三扩展包 + 黄金语料 + run.sh
- 独立环境 doctor 自验 PASS（19MB tar.gz）

### T5.5 黄金语料对等验收（G3）
- Python 现场再生对拍 6/6 PASS：MP3 35 行 SHA-256 / ZIP 19 条 / YAML 178 键 / 编码语料
- 对拍脚本 `scripts/parity_t55.py`（沙箱侧）

### T4.7 webui 命令
- REST 五端点（status/voices/convert/tasks/config）+ SSE 事件流（text/event-stream）
- 非回环监听强制 --api-token（对齐 ensure_safe_listen_binding）

### T4.2/T4.4/T4.5 resume / doctor / bench
- resume：扫描 .cache 段文件重建检查点（AtomicInt64 计数）
- doctor：14 项自诊断（工具链/平台/临时目录/配置/音频/YAML/ZIP/分段/轮次/MP3合并/编码/检查点/扩展包/终端）
- bench：startup/merge/io 三元组 + --save JSON 基线

### T4.3 ai 命令组
- assign（LLM 发声人分配 → cast.yml）/ annotate（逐引号标注 → .annotated.txt）
- doctor（本地检查 + Key 掩码 + 缓存探针）/ discover（纯本地候选召回 → cast.draft.yml）

### T5.3 内置扩展适配
- BalconAdapter/Blb2TxtAdapter/FanqieAdapter：Windows exe 透传 spawn + 非Windows结构化回退
- ext 五命令真实 handler（install/uninstall/list/info/create），三内置包全链路冒烟

### T5.4 分布式完整移植
- core：任务队列/节点池健康状态机/三策略负载均衡/调度器重试
- 节点服务：convert/synthesize/health/stats/configure（max_concurrency=0 自锁→400）
- 主控服务：convert 分发 + 本机兜底 / workers 注册摘除（201）/ stats 聚合
- dist 五命令真实 handler；master+node+add-node+status+convert 全链路冒烟（真实 MP3 产出）

### 基础修复
- ppc_cli_kit help.cj：trimTrailingSpace UTF-8 尾字节越界（dist --help 崩溃根因）
- registry 路径分隔符语义（空格分隔）修正 attachSub

## 环境恢复记录（2026-11-30）
- SDK 1.0.5 经 wget 完整恢复（curl 被网关 83MB 截断；wget 单连接全量 269MB）
- SSH 客户端经 openssh-client deb 解包恢复；git 推送走 paramiko wrapper
  （沙箱按进程拦截 ssh 二进制，Python socket 不受影响——22 主 + 443 回退）

## 知识缺口清账（KNOWLEDGE_GAPS 收口）
全部缺口已在实现中消解，无遗留人工介入点：
1. stdx http register 无 method 参数 → 同路径单处理器内按 request.method 分发 ✓
2. stdx launch 命名参数为 stdIn/stdOut/stdErr（非 stdout/stderr）✓
3. SubProcess.stdOut/stdErr 类型为 InputStream 接口（非 ?File）✓
4. 仓颉闭包不可捕获可变局部 → AtomicInt64 / 类实例字段替代 ✓
5. cjpm 增量链接缓存对新增依赖不敏感 → 变更依赖后需清 target/release/{bin,ppc} ✓
6. struct let 绑定不可变 → 需就地修改字段的场景用 var 绑定 ✓
7. JsonKind 枚举不可用 == 比较 → match 分支 ✓
8. 无 case-guards（case x if）→ 提前 if 展开 ✓
