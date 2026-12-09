import Link from 'next/link'
import { dict, site, type Lang } from '@/content/site'
import { BASE } from '@/lib/base'

/** 页脚 */
export default function Footer({ lang }: { lang: Lang }) {
  const t = dict[lang]
  const en = lang === 'zh'
  return (
    <footer>
      <div className="foot-inner">
        <div className="foot-brand">
          <Link className="logo" href={en ? '/' : '/en'}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={`${BASE}/assets/bynac_mascot.png`} alt="BynaC" />
            <span>PPC</span>
          </Link>
          <p>{t.foot_desc}</p>
        </div>
        <div>
          <h5>{t.foot_h1}</h5>
          <ul>
            <li><a href={site.repo} target="_blank" rel="noopener noreferrer">GitHub</a></li>
            <li><a href={site.repoIssues} target="_blank" rel="noopener noreferrer">Issues</a></li>
            <li><a href={site.repoReleases} target="_blank" rel="noopener noreferrer">Releases</a></li>
          </ul>
        </div>
        <div>
          <h5>{t.foot_h2}</h5>
          <ul>
            <li><Link href={en ? '/docs' : '/en/docs'}>{t.foot_l1}</Link></li>
            <li><Link href={en ? '/blog' : '/en/blog'}>{t.foot_l2}</Link></li>
            <li><Link href={en ? '/showcase' : '/en/showcase'}>{t.foot_l3}</Link></li>
          </ul>
        </div>
        <div>
          <h5>{t.foot_h3}</h5>
          <ul>
            <li><Link href={en ? '/docs/extensions' : '/en/docs/extensions'}>{t.foot_l4}</Link></li>
            <li><Link href={en ? '/docs/cli' : '/en/docs/cli'}>{t.foot_l5}</Link></li>
          </ul>
        </div>
      </div>
      <div className="foot-bottom">
        <span>© {site.year} PPC · {site.license}</span>
        <span>{t.foot_note}</span>
      </div>
    </footer>
  )
}
