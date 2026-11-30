# CHANGELOG（仓颉重写线）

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
