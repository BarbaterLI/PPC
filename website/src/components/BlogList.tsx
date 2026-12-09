'use client'

import { useMemo, useState } from 'react'
import Link from 'next/link'
import type { Lang } from '@/content/site'
import { blogPage } from '@/content/site'

export interface PostLite {
  slug: string
  title: string
  date: string
  tags: string[]
  excerpt: string
}

/** 博客列表（客户端搜索 + 标签过滤） */
export default function BlogList({ lang, posts }: { lang: Lang; posts: PostLite[] }) {
  const t = blogPage[lang]
  const en = lang === 'zh'
  const [q, setQ] = useState('')
  const [tag, setTag] = useState<string>('')
  const tags = useMemo(() => {
    const set = new Set<string>()
    posts.forEach((p) => p.tags.forEach((x) => set.add(x)))
    return Array.from(set)
  }, [posts])
  const filtered = posts.filter((p) => {
    const hitQ = !q || (p.title + ' ' + p.excerpt + ' ' + p.tags.join(' ')).toLowerCase().includes(q.toLowerCase())
    const hitT = !tag || p.tags.includes(tag)
    return hitQ && hitT
  })
  return (
    <>
      <div className="search-box">
        <input
          className="search-input"
          placeholder={t.search}
          value={q}
          onChange={(e) => setQ(e.target.value)}
          aria-label={t.search}
        />
        <div className="tag-filter">
          <button className={`tag-pill${tag === '' ? 'active' : ''}`} onClick={() => setTag('')}>{t.all}</button>
          {tags.map((x) => (
            <button key={x} className={`tag-pill${tag === x ? 'active' : ''}`} onClick={() => setTag(tag === x ? '' : x)}>{x}</button>
          ))}
        </div>
      </div>
      <section className="blog" style={{ paddingTop: 0 }}>
        <div className="container">
          {filtered.length === 0 ? (
            <div className="sticker empty-tip">{t.empty}</div>
          ) : (
            <div className="list-grid">
              {filtered.map((p, i) => (
                <Link className="sticker post-card" href={`${en ? '' : '/en'}/blog/${p.slug}`} key={p.slug}>
                  <span className="post-tag" style={{ background: i % 3 === 1 ? 'var(--pink)' : i % 3 === 2 ? 'var(--orange)' : 'var(--teal)' }}>
                    {p.tags[0] ?? 'PPC'}
                  </span>
                  <h3>{p.title}</h3>
                  <p>{p.excerpt}</p>
                  <div className="post-meta"><span>{p.date}</span><span>{lang === 'zh' ? '阅读全文 →' : 'Read more →'}</span></div>
                </Link>
              ))}
            </div>
          )}
        </div>
      </section>
    </>
  )
}
