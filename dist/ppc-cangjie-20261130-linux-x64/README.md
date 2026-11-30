# PPC 仓颉全量重写（ppc-cj）

PPC_NEXT v12.0.1（Python）→ Cangjie 1.0.5 LTS 的大爆炸式全量重写工程。
重写计划见 `download/PPC仓颉全量重写计划.docx`；本仓库为工程本体。

## 当前状态：M0（PoC 闸门）已通过 —— G0 达成

六项 P0 验证全部通过（40/40 单元测试 + 联网端到端验证），详见
[docs/G0-验证报告.md](docs/G0-验证报告.md)。

| P0 | 验证项 | 状态 | 实现位置 |
|---|---|---|---|
| P0-1 | Edge TTS WebSocket 全链路（合成 MP3 + SRT 时间对齐 ≤50ms） | PASS | ppc_engines/edge_tts.cj + srt.cj |
| P0-2 | DRM 令牌（微软变体 SHA-256 + CS64，14 组黄金向量字节级一致） | PASS | ppc_engines/drm.cj + bytes.cj |
| P0-3 | YAML 子集解析 + 注释往返 100%（PyYAML 对拍 178 项） | PASS | ppc_yaml/ |
| P0-4 | ZIP 解包（19 条目 SHA-256 对等 + 路径穿越拒绝） | PASS | ppc_zip/ |
| P0-5 | MP3 帧级零解码合并（10 组拼接 SHA-256 对等） | PASS | ppc_audio/ |
| P0-6 | 并发工作池 + 熔断器（64 并发压测开合恢复时序） | PASS | ppc_reliability/ |

## 构建与测试

```bash
source /home/z/my-project/cangjie/envsetup.sh   # SDK 环境（每次新 shell）
cd ppc-cj
cjpm build        # 16 包 workspace 全量构建
cjpm test         # 40 用例（需在根目录执行）
# 联网验证 P0-1（Edge TTS 实网合成）：
LD_LIBRARY_PATH=/home/z/.cangjie/stdx/cangjie-stdx-linux-x64-1.0.5.1/dynamic/stdx \
  ./target/release/bin/ppc p0-1
```

## 包结构（对齐计划第 7 章）

```
ppc              可执行入口（M0：PoC 运行器）
ppc_core         结果类型、异常体系、事件总线        [M1]
ppc_utils        路径、格式化、文件、平台探测        [M1]
ppc_yaml         YAML 子集解析与注释往返（自研）      [M0 已验证]
ppc_zip          ZIP 读写与安全校验（自研）          [M0 已验证]
ppc_cli_kit      命令行框架（自研）                  [M1]
ppc_ansi         终端渲染与进度条（自研）            [M1]
ppc_config       schema、校验、迁移、热加载          [M1]
ppc_reliability  熔断、重试、限流、超时、工作池      [M0 已验证]
ppc_engines      Edge TTS、DRM、SRT                 [M0 已验证]
ppc_text         分割、归一化、说话人、LLM 标注      [M2/M3]
ppc_audio        MP3 帧路由、ID3、SRT、WAV          [M0 已验证]
ppc_executors    转换执行器、批处理、检查点          [M3]
ppc_extensions   扩展加载、IPC、沙箱、安全扫描       [M5]
ppc_distributed  master/node、调度、健康检查         [M5]
ppc_web          HTTP 服务、SSE、静态资源、鉴权      [M4]
```

## 测试语料

`testdata/` 内含黄金语料（由冻结的 Python 参照实现生成）：
- `config.yml` / `cast.yml` / `manifest.yml` + `.golden.txt`（PyYAML 对拍）
- `zipgolden/`（3 个内置 .ppcext + 恶意穿越样本 + stored/CRC 损坏样本 + 清单）
- `mp3/`（5 组码率样本 + Python 拼接黄金）

## 里程碑

- [x] M0 PoC 闸门（G0 达成）
- [ ] M1 基础设施（ppc_core / ppc_utils / ppc_config / cli_kit / ansi）
- [ ] M2 可靠性引擎（重试/限流/超时移植，DRM 自动校时）
- [ ] M3 文本音频管线（分割器黄金语料对齐、执行器）
- [ ] M4 CLI 与 Web
- [ ] M5 扩展与分布式验收
