import fs from 'fs'
import path from 'path'
import matter from 'gray-matter'
import type { Lang } from '@/content/site'

const CONTENT_DIR = path.join(process.cwd(), 'content')

export interface Post {
  slug: string
  lang: Lang
  title: string
  date: string
  tags: string[]
  excerpt: string
  content: string
}

export interface Doc {
  slug: string
  lang: Lang
  title: string
  order: number
  desc: string
  content: string
}

function readMd(dir: string, slug: string, lang: Lang): matter.GrayMatterFile<string> | null {
  const file = path.join(CONTENT_DIR, dir, slug, `${lang}.md`)
  if (!fs.existsSync(file)) return null
  return matter(fs.readFileSync(file, 'utf-8'))
}

/** frontmatter 日期可能被 YAML 解析为 Date 对象，统一转 yyyy-mm-dd 字符串 */
function normDate(v: unknown): string {
  if (v instanceof Date) return v.toISOString().slice(0, 10)
  if (typeof v === 'string') return v.slice(0, 10)
  return String(v ?? '')
}

function slugsOf(dir: string): string[] {
  const base = path.join(CONTENT_DIR, dir)
  if (!fs.existsSync(base)) return []
  return fs.readdirSync(base).filter((d) => fs.statSync(path.join(base, d)).isDirectory()).sort()
}

/* ---------- 博客 ---------- */
export function getPosts(lang: Lang): Post[] {
  return slugsOf('posts')
    .map((slug) => {
      const md = readMd('posts', slug, lang) ?? readMd('posts', slug, 'zh')
      if (!md) return null
      const d = md.data as Record<string, any>
      return {
        slug,
        lang,
        title: d.title ?? slug,
        date: normDate(d.date),
        tags: Array.isArray(d.tags) ? d.tags : [],
        excerpt: d.excerpt ?? '',
        content: md.content
      } as Post
    })
    .filter(Boolean)
    .sort((a: any, b: any) => (a.date < b.date ? 1 : -1)) as Post[]
}

export function getPost(slug: string, lang: Lang): Post | null {
  const md = readMd('posts', slug, lang) ?? readMd('posts', slug, 'zh')
  if (!md) return null
  const d = md.data as Record<string, any>
  return {
    slug,
    lang,
    title: d.title ?? slug,
    date: normDate(d.date),
    tags: Array.isArray(d.tags) ? d.tags : [],
    excerpt: d.excerpt ?? '',
    content: md.content
  }
}

export function getAllPostSlugs(): string[] {
  return slugsOf('posts')
}

export function postExists(slug: string): boolean {
  return fs.existsSync(path.join(CONTENT_DIR, 'posts', slug))
}

/* ---------- 文档 ---------- */
export function getDocs(lang: Lang): Doc[] {
  return slugsOf('docs')
    .map((slug) => {
      const md = readMd('docs', slug, lang) ?? readMd('docs', slug, 'zh')
      if (!md) return null
      const d = md.data as Record<string, any>
      return {
        slug,
        lang,
        title: d.title ?? slug,
        order: Number(d.order ?? 99),
        desc: d.desc ?? '',
        content: md.content
      } as Doc
    })
    .filter(Boolean)
    .sort((a: any, b: any) => a.order - b.order) as Doc[]
}

export function getDoc(slug: string, lang: Lang): Doc | null {
  const md = readMd('docs', slug, lang) ?? readMd('docs', slug, 'zh')
  if (!md) return null
  const d = md.data as Record<string, any>
  return {
    slug,
    lang,
    title: d.title ?? slug,
    order: Number(d.order ?? 99),
    desc: d.desc ?? '',
    content: md.content
  }
}

export function getAllDocSlugs(): string[] {
  return slugsOf('docs')
}

/* ---------- 目录（从 markdown 提取 h2） ---------- */
export interface TocItem { id: string; text: string }

export function extractToc(markdown: string): TocItem[] {
  const items: TocItem[] = []
  let inCode = false
  for (const line of markdown.split('\n')) {
    if (line.trim().startsWith('```')) inCode = !inCode
    if (inCode) continue
    const m = /^##\s+(.+)$/.exec(line.trim())
    if (m) items.push({ id: anchorId(m[1]), text: m[1].replace(/[`*]/g, '') })
  }
  return items
}

export function anchorId(text: string): string {
  return text.trim().toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').replace(/\s+/g, '-').slice(0, 60)
}
