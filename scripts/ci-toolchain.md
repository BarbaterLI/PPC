# CI 工具链来源与升级流程

CI（`ci-cangjie.yml`）与发布（`release-cangjie.yml`）依赖两个外部二进制：
仓颉 SDK 与 cangjie-stdx 扩展库。本文记录其**官方直链、哈希、获取方法与升级流程**，
供 `sdk-check.yml` 失败后排查使用。

## 1. 仓颉 SDK 1.0.5（LTS，linux-x64）

| 项 | 值 |
| --- | --- |
| 官方下载页 | https://cangjie-lang.cn/download/1.0.5 |
| 直链 | `https://cangjie-lang.cn/v1/files/auth/downLoad?nsId=142267&fileName=cangjie-sdk-linux-x64-1.0.5.tar.gz&objectKey=698acf46bd66ae22b62330b0` |
| SHA256 | `bacad84df8e0281c5395bab4c40e481e3ea6cc712eed5c953903b0d561a14562` |
| 大小 | 281,715,855 字节（268.67 MB） |
| cjc 版本 | `Cangjie Compiler: 1.0.5 (cjnative)`（与 cjpm.toml 的 `cjc-version = "1.0.5"` 一致） |

**直链获取方法**（页面为 JS 动态渲染，不能直接复制按钮）：

1. 打开 https://cangjie-lang.cn/download/1.0.5
2. 浏览器 DevTools → 任意选中 Linux 表格行 → 控制台遍历 Vue 组件树
   （`#app.__vue__` 的 `$children` → down-item 组件的 `propsData.item.list`），
   取 `cangjie-sdk-linux-x64-1.0.5.tar.gz` 条目的 `url` 字段（`/v1/files/auth/downLoad?...` 相对路径）
3. 拼接 `https://cangjie-lang.cn` + 相对路径即为完整直链；匿名可下载，无需登录
4. 下载后 `sha256sum` 记录哈希

## 2. cangjie-stdx 1.0.6.1（linux-x64）

| 项 | 值 |
| --- | --- |
| 官方仓库 | https://gitcode.com/Cangjie/cangjie_stdx |
| 直链 | `https://gitcode.com/Cangjie/cangjie_stdx/releases/download/v1.0.6.1/cangjie-stdx-linux-x64-1.0.6.1.zip` |
| SHA256 | `e39f618c546fbd4b268a1d2011b91a9cd71c5c4beb0c91d25dc74fb731aeb194` |
| 大小 | 16,668,780 字节（15.9 MB） |
| 直链 API | `https://gitcode.com/api/v5/repos/Cangjie/cangjie_stdx/releases/tags/v1.0.6.1` |

注意：stdx 1.0.5.1 已被上游下架（2026-11 发现），1.0.6.1 为兼容替代，
升级提交为 `c1b332a`。

## 3. 解压布局约定

- SDK 解压至 `/home/runner/cangjie-toolchain/`（得 `cangjie/` 目录，`CJ_HOME=.../cangjie`）
- stdx 解压至仓库根 `cangjie-stdx/cangjie-stdx-linux-x64-1.0.6.1/`
  ——与 `cjpm.toml` 的 `bin-dependencies.path-option`（仓库相对路径）对应
- 两者均由 `actions/cache@v4` 缓存，key 含 SHA256（升级自动失效）

## 4. 升级流程（SDK 或 stdx 换版本时）

1. 按上文方法取新直链与新 SHA256
2. 同步修改 **两个** workflow 的 `env`（`ci-cangjie.yml` 与 `release-cangjie.yml`），
   以及 `cjpm.toml` 的 stdx 相对路径（若 stdx 换版本）
3. 同步修改 `sdk-check.yml` 中的两个直链
4. 更新本文档的表格
5. 首跑会因缓存 key 变化自动重新下载；无需手动清缓存

## 5. 历史版本补发（release-backfill tag）

早期 tag（如 `v12.0.1-cj-pre1`）的 `cjpm.toml`/`scripts/dist.sh` 使用
本机绝对路径与旧 stdx 版本，无法在 CI 直接构建。补发方法：

1. 从目标 tag 切出补丁分支：`git checkout -b release/<tag> <tag>`
2. cherry-pick 构建适配提交（stdx 相对路径 `c1b332a` + dist.sh CI 适配），
   并确认 `.github/workflows/release-cangjie.yml` 存在于该分支
   （PPC 功能代码保持与 tag 完全一致，仅构建脚本适配）
3. 打触发 tag：`git tag release-backfill-<tag> && git push origin release-backfill-<tag>`
4. `release-cangjie.yml` 解析目标 tag，用触发 commit 构建，
   以 `tag_name=<tag>` 创建 Release（已在 backfill 分支自动覆盖新版 dist.sh）

## 6. 相关文件索引

- `.github/workflows/ci-cangjie.yml` —— CI 构建/测试/dist 冒烟
- `.github/workflows/release-cangjie.yml` —— 发版（含 backfill）
- `.github/workflows/sdk-check.yml` —— 月度直链健康检查
- `scripts/dist.sh` —— dist 打包（支持 `PPC_DIST_TAG`/`PPC_STDX_DIR`/`PPC_CJ_RUNTIME_DIR` 环境变量）
