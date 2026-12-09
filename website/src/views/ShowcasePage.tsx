import Link from 'next/link'
import Nav from '@/components/Nav'
import Footer from '@/components/Footer'
import Reveal from '@/components/Reveal'
import { showcasePage, site, type Lang } from '@/content/site'
import { BASE } from '@/lib/base'

/** 展示页（音色示例） */
export default function ShowcasePage({ lang }: { lang: Lang }) {
  const t = showcasePage[lang]
  const en = lang === 'zh'
  const samples = [
    {
      img: `${BASE}/assets/bynac_mascot.png`,
      title: t.narrator,
      audio: `${BASE}/audio/sample-narrator.wav`,
      params: ['Engine: demo', 'Voice: narrator', 'Rate: 1.0x', 'Pitch: 0']
    },
    {
      img: `${BASE}/assets/bynac_chibi_listen.png`,
      title: t.heroine,
      audio: `${BASE}/audio/sample-heroine.wav`,
      params: ['Engine: demo', 'Voice: heroine', 'Rate: 1.1x', 'Pitch: +2']
    },
    {
      img: `${BASE}/assets/bynac_forest.png`,
      title: t.elder,
      audio: `${BASE}/audio/sample-elder.wav`,
      params: ['Engine: demo', 'Voice: elder', 'Rate: 0.9x', 'Pitch: -2']
    }
  ]
  return (
    <>
      <Nav lang={lang} active="showcase" />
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
          <div className="show-grid">
            {samples.map((s) => (
              <Reveal key={s.audio}>
                <div className="sticker audio-card">
                  <div className="head">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={s.img} alt={s.title} />
                    <div>
                      <h3>{s.title}</h3>
                      <div className="sub">{t.demo}</div>
                    </div>
                  </div>
                  <audio controls preload="none" src={s.audio} />
                  <div className="params">
                    {s.params.map((p) => <span key={p}>{p}</span>)}
                  </div>
                </div>
              </Reveal>
            ))}
          </div>
          <div className="cta-box" style={{ marginTop: 48 }}>
            <div>
              <h2>{t.tip}</h2>
              <div className="hero-cta">
                <a className="btn btn-primary" href={site.repoIssues} target="_blank" rel="noopener noreferrer">GitHub Issues</a>
              </div>
            </div>
            <div className="cta-fig">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={`${BASE}/assets/bynac_speech.png`} alt="BynaC recording" />
            </div>
          </div>
        </div>
      </section>
      <Footer lang={lang} />
    </>
  )
}
