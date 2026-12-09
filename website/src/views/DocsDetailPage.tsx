import Link from 'next/link'
import Nav from '@/components/Nav'
import Footer from '@/components/Footer'
import Markdown from '@/components/Markdown'
import { docsPage, type Lang } from '@/content/site'
import { getDoc, getDocs, extractToc } from '@/lib/content'

/** 文档详情页（左侧导航 + 正文 + 目录） */
export default function DocsDetailPage({ lang, slug }: { lang: Lang; slug: string }) {
  const t = docsPage[lang]
  const en = lang === 'zh'
  const doc = getDoc(slug, lang)
  if (!doc) return null
  const docs = getDocs(lang)
  const toc = extractToc(doc.content)
  const base = en ? '' : '/en'
  return (
    <>
      <Nav lang={lang} active="docs" />
      <div className="page-hero" style={{ paddingBottom: 8 }}>
        <div className="crumb">
          <Link href={`${base}/docs`}>{t.back}</Link>
        </div>
        <h1>{doc.title}</h1>
        <p className="desc">{doc.desc}</p>
      </div>
      <div className="docs-layout">
        <aside className="sticker docs-nav">
          <h4>{t.nav}</h4>
          <ol>
            {docs.map((d) => (
              <li key={d.slug}>
                <Link href={`${base}/docs/${d.slug}`} className={d.slug === slug ? 'active' : ''}>
                  {String(d.order).padStart(2, '0')} · {d.title}
                </Link>
              </li>
            ))}
          </ol>
        </aside>
        <div>
          <article className="article-body">
            <Markdown source={doc.content} />
          </article>
          {toc.length > 0 && (
            <aside className="sticker toc-card" style={{ marginTop: 24 }}>
              <h4>{t.contents}</h4>
              <ol>
                {toc.map((x) => (
                  <li key={x.id}><a href={`#${x.id}`}>{x.text}</a></li>
                ))}
              </ol>
            </aside>
          )}
        </div>
      </div>
      <Footer lang={lang} />
    </>
  )
}
