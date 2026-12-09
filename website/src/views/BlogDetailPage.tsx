import Link from 'next/link'
import Nav from '@/components/Nav'
import Footer from '@/components/Footer'
import Markdown from '@/components/Markdown'
import { blogPage, type Lang } from '@/content/site'
import { getPost, getPosts, extractToc, type Post } from '@/lib/content'

/** 博客详情页（目录 + 上下篇） */
export default function BlogDetailPage({ lang, slug }: { lang: Lang; slug: string }) {
  const t = blogPage[lang]
  const en = lang === 'zh'
  const post: Post | null = getPost(slug, lang)
  if (!post) return null
  const posts = getPosts(lang)
  const idx = posts.findIndex((p) => p.slug === slug)
  const prev = idx > 0 ? posts[idx - 1] : null
  const next = idx >= 0 && idx < posts.length - 1 ? posts[idx + 1] : null
  const toc = extractToc(post.content)
  const base = en ? '' : '/en'
  return (
    <>
      <Nav lang={lang} active="blog" />
      <div className="page-hero">
        <div className="crumb">
          <Link href={`${base}/blog`}>{t.title}</Link>
          <span>/</span><span>{post.title}</span>
        </div>
      </div>
      <div className="article-layout">
        <article className="article-body">
          <header className="article-head">
            <span className="post-tag">{post.tags[0] ?? 'PPC'}</span>
            <h1>{post.title}</h1>
            <div className="meta">
              <span>📅 {post.date}</span>
              {post.tags.map((x) => <span key={x}>🏷 {x}</span>)}
            </div>
          </header>
          <Markdown source={post.content} />
          <nav className="article-nav">
            {prev ? <Link className="btn btn-ghost btn-sm" href={`${base}/blog/${prev.slug}`}>← {prev.title.slice(0, 18)}…</Link> : <span />}
            {next ? <Link className="btn btn-ghost btn-sm" href={`${base}/blog/${next.slug}`}>{next.title.slice(0, 18)}… →</Link> : <span />}
          </nav>
        </article>
        <aside className="sticker toc-card">
          <h4>{t.contents}</h4>
          <ol>
            {toc.map((x) => (
              <li key={x.id}><a href={`#${x.id}`}>{x.text}</a></li>
            ))}
          </ol>
        </aside>
      </div>
      <Footer lang={lang} />
    </>
  )
}
