# PPC 官方站点（本目录：`website/`）

PPC 官网源码：Next.js 16 静态导出，中英双语（默认中文），部署于 GitHub Pages。

- 线上地址：https://barbaterli.github.io/PPC/
- 设计：元气 Q 版 × 贴纸拼贴（吉祥物 BynaC）
- 内容：首页 / 文档（9 篇）/ 博客（5 篇）/ 展示 / 下载 / 关于 + 英文镜像

## 自动部署

推送到 `main` 且改动 `website/**` 时，`.github/workflows/website.yml` 自动构建并发布
（Pages 环境仅允许 main 分支部署）。

## 本地开发

```bash
cd website
npm install
npm run dev        # http://localhost:3000（无 /PPC 前缀）
```

## 构建（与 CI 一致）

```bash
NEXT_PUBLIC_BASE_PATH=/PPC npm run build   # 输出到 out/
```

## 内容维护

- 全站文案与站点信息：`src/content/site.ts`
- 文档 Markdown：`content/docs/<slug>/{zh,en}.md`
- 博客 Markdown：`content/posts/<slug>/{zh,en}.md`
- 图片资产：`public/assets/`，示例音频：`public/audio/`

## 备用发布通道

`gh-pages` 分支保存了已构建的静态站点（含 `.nojekyll`）。
若将 Pages 切换为 "Deploy from a branch" 并选择 `gh-pages`，可脱离 Actions 直接发布。
