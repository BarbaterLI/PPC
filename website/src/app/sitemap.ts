import type { MetadataRoute } from 'next'
import { getAllPostSlugs, getAllDocSlugs } from '@/lib/content'
import { site } from '@/content/site'

export const dynamic = 'force-static'

export default function sitemap(): MetadataRoute.Sitemap {
  const base = site.siteUrl
  const routes = ['', '/docs', '/blog', '/showcase', '/download', '/about']
  const enRoutes = ['/en', '/en/docs', '/en/blog', '/en/showcase', '/en/download', '/en/about']
  const posts = getAllPostSlugs().flatMap((slug) => [`/blog/${slug}`, `/en/blog/${slug}`])
  const docs = getAllDocSlugs().flatMap((slug) => [`/docs/${slug}`, `/en/docs/${slug}`])
  return [...routes, ...enRoutes, ...posts, ...docs].map((path) => ({
    url: `${base}${path}`,
    lastModified: new Date(),
    changeFrequency: 'weekly' as const,
    priority: path === '' || path === '/en' ? 1 : 0.7
  }))
}
