import Link from 'next/link'
import Nav from '@/components/Nav'
import Footer from '@/components/Footer'
import Reveal from '@/components/Reveal'
import { aboutPage, site, type Lang } from '@/content/site'
import { BASE } from '@/lib/base'

/** 关于页 */
export default function AboutPage({ lang }: { lang: Lang }) {
  const t = aboutPage[lang]
  const en = lang === 'zh'
  return (
    <>
      <Nav lang={lang} active="about" />
      <div className="page-hero">
        <Reveal>
          <div className="crumb">
            <Link href={en ? '/' : '/en'}>{lang === 'zh' ? '首页' : 'Home'}</Link>
            <span>/</span><span>{lang === 'zh' ? '关于' : 'About'}</span>
          </div>
          <h1>{t.title}</h1>
          <p className="desc">{t.desc}</p>
        </Reveal>
      </div>
      <section style={{ background: 'var(--bg-cream)' }}>
        <div className="container">
          <div className="about-grid">
            <div className="about-fig">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={`${BASE}/assets/bynac_forest.png`} alt="BynaC in autumn forest" />
            </div>
            <div>
              <Reveal>
                <div className="sticker" style={{ padding: '28px 32px', marginBottom: 24 }}>
                  <h3 style={{ fontSize: 18, fontWeight: 900, marginBottom: 10 }}>PPC</h3>
                  <p style={{ color: 'var(--ink-soft)' }}>{t.what}</p>
                </div>
              </Reveal>
              <Reveal>
                <div className="sticker" style={{ padding: '28px 32px' }}>
                  <h3 style={{ fontSize: 18, fontWeight: 900, marginBottom: 10 }}>BynaC</h3>
                  <p style={{ color: 'var(--ink-soft)' }}>{t.mascot}</p>
                </div>
              </Reveal>
            </div>
          </div>

          <div className="two-col">
            <Reveal>
              <div className="sticker" style={{ padding: '28px 32px' }}>
                <span className="ribbon">{t.roadmap}</span>
                <ul style={{ margin: '18px 0 0 22px' }}>
                  {t.roadmap_items.map((x) => <li key={x} style={{ marginBottom: 8, fontWeight: 600 }}>{x}</li>)}
                </ul>
              </div>
            </Reveal>
            <Reveal>
              <div className="sticker" style={{ padding: '28px 32px' }}>
                <span className="ribbon" style={{ background: 'var(--teal)' }}>{t.contrib}</span>
                <p style={{ margin: '18px 0 0', color: 'var(--ink-soft)' }}>{t.contrib_desc}</p>
                <div className="hero-cta" style={{ marginTop: 18 }}>
                  <a className="btn btn-dark btn-sm" href={site.repo} target="_blank" rel="noopener noreferrer">GitHub</a>
                  <a className="btn btn-ghost btn-sm" href={site.repoIssues} target="_blank" rel="noopener noreferrer">Issues</a>
                </div>
              </div>
            </Reveal>
          </div>
        </div>
      </section>
      <Footer lang={lang} />
    </>
  )
}
