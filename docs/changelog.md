# 变更日志

完整历史见仓库根 [CHANGELOG.md](https://github.com/BarbaterLI/PPC/blob/main-cangjie/CHANGELOG.md)。

## v12.0.1-cj-pre2（2026-12）

- **手动更新检查（ppc_update 包）**：启动时提示新版本并给出手动升级指引；
  24h 节流、每版本一次提示、`--no-update-check` / `PPC_NO_UPDATE_CHECK=1` 可关闭；
  网络失败静默，绝不影响命令执行。13 项新增单元测试（全量 264/264）
- **CI / 发布体系**：ci-cangjie（SDK/stdx 缓存复用）、release-cangjie
  （GITHUB_TOKEN 建 Release + SHA256SUMS + Sigstore cosign keyless 签名）、
  sdk-check 月度直链健康检查、docs（MkDocs Material → GitHub Pages）
- **dist.sh CI 适配**：`PPC_DIST_TAG`（tag 版本号）、`PPC_STDX_DIR` /
  `PPC_CJ_RUNTIME_DIR`（环境变量路径）、zip 产物（Release 主形态）
- 仓库基础设施：CODEOWNERS、issue 模板、Dependabot、CI 工具链文档

## v12.0.1-cj-pre1（2026-12-01）

- 17 包全量移植完成，251/251 测试全绿
- EdgeTts 瞬时限流重试修复（maxRetries=5 / retryBaseDelayMs=1000ms）
- dist 自包含包（bin/lib/extensions/testdata/run.sh）
