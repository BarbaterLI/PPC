# 开发者指南

## 仓库布局（双分支）

| 分支 | 内容 |
| --- | --- |
| `main` | Python 原版（ppc.py + src/） |
| `main-cangjie` | 仓颉版（17 包 workspace，本文档主线） |

```text
main-cangjie/
├── ppc/            主 CLI 入口（main.cj / commands.cj / poc.cj）
├── ppc_core/       领域模型
├── ppc_utils/      通用工具
├── ppc_yaml/       YAML 解析
├── ppc_zip/        zip 读写（扩展包）
├── ppc_cli_kit/    CLI 框架（registry/dispatcher/help/branding）
├── ppc_ansi/       颜色与 emoji 控制
├── ppc_config/     配置系统
├── ppc_reliability/ 重试与容错（含 EdgeTts 瞬时限流重试）
├── ppc_engines/    语音引擎（EdgeTTS stdx 直连 / WSS）
├── ppc_text/       文本处理
├── ppc_audio/      音频处理（零解码帧路由）
├── ppc_cache/      检查点缓存
├── ppc_executors/  执行器
├── ppc_extensions/ 扩展系统
├── ppc_distributed/ 分布式
├── ppc_web/        Web 服务
├── ppc_update/     手动更新检查（v12.0.1-cj-pre2+）
├── scripts/dist.sh dist 打包
└── scripts/ci-toolchain.md  CI 工具链来源与升级流程
```

## 本地构建与测试

需先安装[仓颉 SDK 1.0.5](https://cangjie-lang.cn/download/1.0.5)与
[cangjie-stdx 1.0.6.1](https://gitcode.com/Cangjie/cangjie_stdx)（解压到仓库根
`cangjie-stdx/`）。

```bash
source <SDK>/envsetup.sh
cjpm build     # 注意：cjpm 1.0.5 无 --release 选项，默认即优化构建
cjpm test      # 264 项测试
```

## CI / 发布流水线

| Workflow | 触发 | 作用 |
| --- | --- | --- |
| `ci-cangjie.yml` | push / PR → main-cangjie | 构建 + 264 测试 + dist 冒烟（SDK/stdx 缓存复用） |
| `release-cangjie.yml` | push tag `v*-cj*`；`release-backfill-*`；手动 | 构建 → 测试门禁 → dist → SHA256SUMS → Sigstore 签名 → Release |
| `release-python.yml`（main 分支） | push tag `v*`（排除 `-cj`） | Nuitka/clang 构建 → 冒烟 → Release |
| `docs.yml` | docs/ 或 mkdocs.yml 变更 | MkDocs Material → GitHub Pages |
| `sdk-check.yml` | 每月 1 日 | SDK/stdx 官方直链健康检查，异常自动开 issue |

### 发版流程（仓颉线）

1. 更新 `ppc_update/src/notice.cj` 的 `PPC_CJ_TAG` 与 CHANGELOG
2. 提交并推送 main-cangjie
3. `git tag v12.0.1-cj-preN && git push origin v12.0.1-cj-preN`
4. `release-cangjie.yml` 自动：构建 + 全量测试（门禁）→ dist → 哈希 →
   cosign keyless 签名 → 以 GITHUB_TOKEN 创建 Release（`-pre` 后缀自动标 prerelease）

### 历史版本补发

见 `scripts/ci-toolchain.md` 第 5 节（`release-backfill-*` tag 机制）。

## 工具链说明

- cjpm 1.0.5 **无** `--release` 选项（默认构建即优化档；`-g` 为调试档）
- 产物路径 `target/release/bin/ppc`
- stdx 升级过一次：1.0.5.1（上游下架）→ 1.0.6.1（提交 `c1b332a`）
- 工具链直链、哈希与升级流程：`scripts/ci-toolchain.md`
