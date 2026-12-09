import Link from 'next/link'
import Nav from '@/components/Nav'
import Footer from '@/components/Footer'
import Reveal from '@/components/Reveal'
import { docsPage, type Lang } from '@/content/site'
import { getDocs } from '@/lib/content'

/** 文档中心首页（章节卡片） */
export default function DocsHomePage({ lang }: { lang: Lang }) {
  const t = docsPage[lang]
  const docs = getDocs(lang)
  const en = lang === 'zh'
  return (
    <>
      <Nav lang={lang} active="docs" />
      <div className="page-hero">
        <Reveal>
          <div className="crumb">
            <Link href={en ? '/' : '/en'}>{lang === 'zh' ? '首页' : 'Home'}</Link>
            <span>/</span><span>{t.title}</span>
          </div>
          <h1>{t.title}</h1>
          <p className="desc">{t.desc}</p>
        </Reveal>
      </div>
      <section style={{ background: 'var(--bg-cream)' }}>
        <div className="container">
          <div className="docs-grid">
            {docs.map((d, i) => (
              <Reveal key={d.slug}>
                <div className="sticker doc-card">
                  <span className="post-tag" style={{ background: ['#3EC8E0', '#FF5C8A', '#E8A468', '#4EA8FF', '#7BE0C3', '#FFC53D'][i % 6] }}>
                    {String(i + 1).padStart(2, '0')}
                  </span>
                  <h3>{d.title}</h3>
                  <p>{d.desc}</p>
                  <div className="post-meta" style={{ marginTop: 10 }}>
                    <span></span>
                    <Link href={`${en ? '' : '/en'}/docs/${d.slug}`} style={{ fontWeight: 800, color: 'var(--sky)' }}>
                      {lang === 'zh' ? '开始阅读 →' : 'Start reading →'}
                    </Link>
                  </div>
                </div>
              </Reveal>
            ))}
          </div>
        </div>
      </section>
      <Footer lang={lang} />
    </>
  )
}
