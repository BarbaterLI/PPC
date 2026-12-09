/**
 * 站点部署子路径（GitHub Pages 项目页为 /PPC）。
 * 构建时通过 NEXT_PUBLIC_BASE_PATH=/PPC 注入；本地 dev 默认 ''。
 */
export const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? ''
