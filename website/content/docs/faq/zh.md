---
title: "常见问题"
order: 9
desc: "安装、合成、扩展、性能四类高频问题速查——答案都来自真实故障场景。"
---

## 安装与启动

### 装完第一步做什么？

`ppc doctor`——14 项独立检查（Python / 依赖 / edge-tts / pydub / ffmpeg / 配置 / 可写目录 / ppc.tts.v1 后端 / 扩展清单 / 网络可达性）。单项异常被隔离成一条 warn，不中断整体诊断；失败退出码 1。离线环境加 `--no-network`。

### 首次运行没有生成 config.yml？

九成是用裸 nuitka 命令打的包，缺 `--include-package-data=src` 丢了 `config_template.yml`。用官方 `scripts/build_exe.ps1` 重打。

### `ppc.exe` 报「未对文件进行数字签名」

PowerShell 执行策略问题：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 合成相关

### 整章失败，日志里有 NoAudioReceived

正文里存在无可发音字符的纯标点引号（如 `“……”`）。v12.0.1 起自动把纯标点引号并入相邻轮次，一般不会再遇到；遇到先升级，再检查是否极老版本缓存。

### 中断后怎么续跑？

```bash
ppc convert ./novel_chapters ./audio --resume
```

段级缓存 + 段级 Journal（`.cache/<stem>/journal.json` 逐段记录 `index/size/text-sha1`，命中判断 O(1)）；分段文本或配置变更哈希自动失效，杜绝「同名段内容已变却被复用」。进程崩溃也续得上。

### 对话串音 / 引号判错

上 `ppc ai annotate`（引号级标注，20 章 633 引号 1 次调用），失败自动回退正则。常见根因：「引号在前归属在后」「连续引号换人」「整段内心独白」。

### 同一角色语速时快时慢？

检查 cast.yml 是否对同音色角色配了不同 rate/pitch——合并分组键是 `(音色, 语速, 音调, 音量)`，韵律不同的角色不合批，各自单独请求，行为正确但请求数变多。

### 旁白把「李明说道：」也念了？

加 `--strip-attribution` 剥归属语；`mode: verb` 连句尾言说动词一起修（保留动作描写）。

### 配置写错会怎样？

直接报错指出位置，不静默忽略。典型：`rate: 快`（值非法）、`speed:`（键名拼错）、角色缺 `voice`。

## 扩展相关

### doctor 显示「扩展清单 发现 0 个」

`extensions/` 目录没随包带上，或目录被移动。核心 edge-tts 转换不受影响；要恢复就把 `extensions/` 放回可执行文件同级目录，或 `ppc ext install xxx.ppcext.zip`。

### 选 balcon 后端报「未找到 balcon.exe」

`balcon/` 目录（1.9 MB）没随包。可用环境变量 `PPC_BALCON` 指向你自放的引擎路径。

### 扩展装不上：安全扫描报 eval/exec

扫描器红线：`eval()` / `exec()` 是 CRITICAL，改用 `ast.literal_eval()` 或重构；`shell=True` 换参数列表。详见[扩展开发（三）](/docs/ext-ref)。

### WebUI 的 /api 接口 401

你设置了 `PPC_API_TOKEN`——所有 `/api/*` 要求 `Authorization: Bearer <token>`。

## 性能与测试

### 想知道机器跑不跑得动？

```bash
ppc bench            # 冷启动 / 音频合并 / IO 遍数 三元组
ppc bench --save     # 落盘，改动后对照
```

### 合并很慢？

同构 MP3 走零解码快路由（60 段 28.7s → 0.16s）。变慢通常意味着源音频不是同构 MP3（走了 pydub 解码路径）——装 `ppc-next[audio]` 并检查 `tts.backend_plugin` 是否输出了别的格式。

### Windows 下测试大批 ERROR（单文件跑却全过）

EDR / 沙箱把「一轮删 50 个文件」当批量删除并 `SystemExit: 1`。用 `scripts/run_tests.sh` 跑——它在进程启动前设 `CODEBUDDY_SAFE_DELETE_ENABLED=0`。删的都是 tmp 目录，不影响真实数据。

### 从 11.x 升级要改配置吗？

不用。`src/config/migration.py` 自动迁移并打印摘要（剥离 12.x 移除的死段、补元数据），新键自动取默认值。
