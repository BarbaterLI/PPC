import Link from 'next/link'
import Nav from '@/components/Nav'
import Footer from '@/components/Footer'
import Reveal from '@/components/Reveal'
import SakuraLayer from '@/components/SakuraLayer'
import { dict, site, type Lang } from '@/content/site'
import { getPosts } from '@/lib/content'
import { BASE } from '@/lib/base'

const icons: Record<string, React.ReactNode> = {
  batch: <svg viewBox="0 0 24 24"><path d="M12 3 3 7.5 12 12l9-4.5L12 3z" /><path d="M3 12l9 4.5 9-4.5" /><path d="M3 16.5 12 21l9-4.5" /></svg>,
  split: <svg viewBox="0 0 24 24"><circle cx="6" cy="6" r="3" /><circle cx="6" cy="18" r="3" /><path d="M8.5 7.5 20 18M8.5 16.5 20 6" /></svg>,
  cpu: <svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2" /><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" /></svg>,
  mic: <svg viewBox="0 0 24 24"><rect x="9" y="2" width="6" height="12" rx="3" /><path d="M5 10v1a7 7 0 0 0 14 0v-1M12 18v4M9 22h6" /></svg>,
  broom: <svg viewBox="0 0 24 24"><path d="M4 6h16M4 6v2c0 1 3 2 8 2s8-1 8-2V6M9 10v9M15 10v9M4 20h16M7 6c0-4 10-4 10 0" /></svg>,
  gauge: <svg viewBox="0 0 24 24"><path d="M12 4a8 8 0 0 0-8 8c0 2.5 1.2 4.7 3 6.2V20h10v-1.8c1.8-1.5 3-3.7 3-6.2a8 8 0 0 0-8-8z" /><path d="M12 12l3.5-3.5" /><circle cx="12" cy="12" r="1.2" /></svg>
}

export default function HomePage({ lang }: { lang: Lang }) {
  const t = dict[lang]
  const en = lang === 'zh'
  const posts = getPosts(lang).slice(0, 3)
  const features = [
    { icon: 'batch', t: t.f1_t, d: t.f1_d },
    { icon: 'split', t: t.f2_t, d: t.f2_d },
    { icon: 'cpu', t: t.f3_t, d: t.f3_d },
    { icon: 'mic', t: t.f4_t, d: t.f4_d },
    { icon: 'broom', t: t.f5_t, d: t.f5_d },
    { icon: 'gauge', t: t.f6_t, d: t.f6_d }
  ]
  const pipes = [
    { t: t.p1_t, d: t.p1_d },
    { t: t.p2_t, d: t.p2_d },
    { t: t.p3_t, d: t.p3_d },
    { t: t.p4_t, d: t.p4_d }
  ]
  const stickers = [
    { img: `${BASE}/assets/bynac_speech.png`, cap: t.s1 },
    { img: `${BASE}/assets/bynac_chibi_listen.png`, cap: t.s2 },
    { img: `${BASE}/assets/bynac_chibi_read.png`, cap: t.s3 },
    { img: `${BASE}/assets/bynac_chibi_cheer.png`, cap: t.s4 }
  ]
  return (
    <>
      <SakuraLayer />
      <div className="cloud" style={{ top: '12%', left: '4%' }} aria-hidden="true" />
      <div className="cloud" style={{ top: '6%', right: '8%', animationDelay: '-6s', transform: 'scale(.8)' }} aria-hidden="true" />
      <div className="cloud" style={{ top: '38%', right: '2%', animationDelay: '-3s', transform: 'scale(.65)' }} aria-hidden="true" />
      <Nav lang={lang} active="home" />

      <header className="hero">
        <div className="blob hero-blob-1" aria-hidden="true" />
        <div className="blob hero-blob-2" aria-hidden="true" />
        <div className="blob hero-blob-3" aria-hidden="true" />
        <div className="hero-left">
          <span className="ribbon">{t.hero_ribbon}</span>
          <h1>
            {t.hero_title[0]}<br />
            {t.hero_title[1].replace(t.hero_title_hl, '')}
            <span className="hl">{t.hero_title_hl}</span>
          </h1>
          <p className="hero-sub">{t.hero_sub}</p>
          <div className="hero-cta">
            <a className="btn btn-primary" href={site.repo} target="_blank" rel="noopener noreferrer">{t.hero_cta1}</a>
            <Link className="btn btn-ghost" href={en ? '/docs' : '/en/docs'}>{t.hero_cta2}</Link>
          </div>
          <div className="hero-meta">
            <span>{site.version}</span><span>{site.commits} commits</span><span>{site.stack}</span><span>{site.license}</span>
          </div>
        </div>
        <div className="hero-right">
          <div className="starburst" aria-hidden="true" />
          <div className="hero-bubble"><div className="bubble">{t.hero_bubble}</div></div>
          <div className="hero-badge">{t.hero_badge}</div>
          <span className="note" style={{ top: '-8px', right: '-34px' }} aria-hidden="true">♪</span>
          <span className="note" style={{ bottom: '36px', left: '-44px', animationDelay: '-1.5s' }} aria-hidden="true">♫</span>
          <figure className="hero-figure">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={`${BASE}/assets/bynac_hero.png`} alt="BynaC mascot" />
          </figure>
        </div>
      </header>

      <section className="stats">
        <div className="container">
          <div className="stats-grid">
            <div className="sticker stat-card"><div className="num">{site.version}</div><div className="label">{t.stat1}</div></div>
            <div className="sticker stat-card"><div className="num">{site.tests}</div><div className="label">{t.stat2}</div></div>
            <div className="sticker stat-card"><div className="num">{site.license}</div><div className="label">{t.stat3}</div></div>
            <div className="sticker stat-card"><div className="num">{site.loc}</div><div className="label">{t.stat4}</div></div>
          </div>
        </div>
      </section>

      <section className="features" id="features">
        <div className="container">
          <div className="sec-head">
            <span className="ribbon">{t.feat_ribbon}</span>
            <h2>{t.feat_title}</h2>
            <span className="en">{t.feat_en}</span>
          </div>
          <div className="features-grid">
            {features.map((f, i) => (
              <Reveal key={i}>
                <div className="sticker feature-card">
                  <div className="feature-icon">{icons[f.icon]}</div>
                  <h3>{f.t}</h3>
                  <p>{f.d}</p>
                </div>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      <section className="pipeline" id="pipeline">
        <div className="container">
          <div className="sec-head">
            <span className="ribbon">{t.pipe_ribbon}</span>
            <h2>{t.pipe_title}</h2>
            <span className="en">{t.pipe_en}</span>
          </div>
          <div className="pipe-grid">
            {pipes.map((p, i) => (
              <div className="sticker pipe-card" key={i}>
                <h4>{p.t}</h4>
                <p>{p.d}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="stickers" id="stickers">
        <div className="container">
          <div className="sec-head">
            <span className="ribbon">{t.stk_ribbon}</span>
            <h2>{t.stk_title}</h2>
            <span className="en">{t.stk_en}</span>
          </div>
          <div className="sticker-row">
            {stickers.map((s, i) => (
              <div className="sticker sticker-card" key={i}>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={s.img} alt={`BynaC ${s.cap}`} />
                <div className="cap">{s.cap}</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="blog" id="blog">
        <div className="container">
          <div className="sec-head">
            <span className="ribbon">{t.blog_ribbon}</span>
            <h2>{t.blog_title}</h2>
            <span className="en">{t.blog_en}</span>
          </div>
          <div className="blog-grid">
            {posts.map((p, i) => (
              <Link className={`sticker post-card`} href={`${en ? '' : '/en'}/blog/${p.slug}`} key={p.slug}>
                <span className="post-tag">{p.tags[0] ?? 'PPC'}</span>
                <h3>{p.title}</h3>
                <p>{p.excerpt}</p>
                <div className="post-meta"><span>{p.date}</span><span>{t.read_more}</span></div>
              </Link>
            ))}
          </div>
          <div style={{ textAlign: 'center', marginTop: '36px' }}>
            <Link className="btn btn-ghost" href={en ? '/blog' : '/en/blog'}>{t.all_posts}</Link>
          </div>
        </div>
      </section>

      <section className="cta" id="cta">
        <div className="container">
          <div className="cta-box">
            <div>
              <h2>{t.cta_t}</h2>
              <p>{t.cta_d}</p>
              <div className="hero-cta">
                <a className="btn btn-primary" href={site.repo} target="_blank" rel="noopener noreferrer">{t.cta_b1}</a>
                <Link className="btn btn-ghost" href={en ? '/docs' : '/en/docs'}>{t.cta_b2}</Link>
              </div>
            </div>
            <div className="cta-fig">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={`${BASE}/assets/bynac_chibi_cheer.png`} alt="BynaC cheer" />
            </div>
          </div>
        </div>
      </section>

      <Footer lang={lang} />
    </>
  )
}
