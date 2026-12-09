import { getPosts } from '@/lib/content'
import { site, dict } from '@/content/site'

export const dynamic = 'force-static'

function esc(s: string) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
}

export async function GET() {
  const zh = getPosts('zh')
  const en = getPosts('en')
  const items = [
    ...zh.map((p) => ({ lang: 'zh-CN', href: `/blog/${p.slug}`, p })),
    ...en.map((p) => ({ lang: 'en', href: `/en/blog/${p.slug}`, p }))
  ]
  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/">
<channel>
<title>${esc(dict.zh._title)}</title>
<link>${site.siteUrl}</link>
<description>${esc(dict.zh._desc)}</description>
<language>zh-CN</language>
${items.map(({ p, href, lang }) => `  <item>
    <title>${esc(p.title)}</title>
    <link>${site.siteUrl}${href}</link>
    <guid>${site.siteUrl}${href}</guid>
    <pubDate>${new Date(p.date).toUTCString()}</pubDate>
    <dc:language>${lang}</dc:language>
    <description>${esc(p.excerpt)}</description>
  </item>`).join('\n')}
</channel>
</rss>`
  return new Response(xml, {
    headers: { 'Content-Type': 'application/rss+xml; charset=utf-8' }
  })
}
