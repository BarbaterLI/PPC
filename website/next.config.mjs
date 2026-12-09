/** @type {import('next').NextConfig} */

/**
 * 静态导出（GitHub Pages 部署）：
 * - NEXT_PUBLIC_BASE_PATH=/PPC npm run build  → 输出到 out/，所有路由带 /PPC 前缀
 * - npm run dev                              → 无前缀，本地预览
 */
const BASE_PATH = process.env.NEXT_PUBLIC_BASE_PATH || ''

const nextConfig = {
  reactStrictMode: true,
  // GitHub Pages 仅支持静态托管
  output: 'export',
  ...(BASE_PATH ? { basePath: BASE_PATH } : {}),
  // 每个路由输出为 <route>/index.html，与 GitHub Pages 目录式 URL 一致
  trailingSlash: true,
  images: { unoptimized: true },
  // 把前缀注入客户端代码（<img>/<audio> 等 public 资源引用）
  env: { NEXT_PUBLIC_BASE_PATH: BASE_PATH },
  // 允许沙箱预览域名访问 dev server（跨域字体/HMR 资源）
  allowedDevOrigins: [
    'preview-chat-de55f3c5-e2d4-4182-af69-e7a4a8f1024c.space.zhipuaidemo.cn',
    '*.space-z.ai',
    '*.space.zhipuaidemo.cn',
    'localhost:3000'
  ]
}
export default nextConfig
