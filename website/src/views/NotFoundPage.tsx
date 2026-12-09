import Link from 'next/link'
import Nav from '@/components/Nav'
import { notFoundPage, type Lang } from '@/content/site'
import { BASE } from '@/lib/base'

/** 404 页（BynaC 迷路了） */
export default function NotFoundPage({ lang }: { lang: Lang }) {
  const t = notFoundPage[lang]
  const en = lang === 'zh'
  return (
    <div>
      <Nav lang={lang} />
      <div className="nf">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={`${BASE}/assets/bynac_forest.png`} alt="BynaC lost in the forest" />
        <h1>{t.code}</h1>
        <div className="sub">{t.sub}</div>
        <p>{t.desc}</p>
        <div className="hero-cta" style={{ justifyContent: 'center' }}>
          <Link className="btn btn-primary" href={en ? '/' : '/en'}>{t.home}</Link>
          <Link className="btn btn-ghost" href={en ? '/blog' : '/en/blog'}>{t.blog}</Link>
        </div>
      </div>
    </div>
  )
}
