'use client'

import { useState } from 'react'
import Link from 'next/link'
import { nav, dict, type Lang } from '@/content/site'
import { BASE } from '@/lib/base'

/** 顶部导航（含移动端菜单与语言切换） */
export default function Nav({ lang, active }: { lang: Lang; active?: 'home' | 'docs' | 'blog' | 'showcase' | 'download' | 'about' }) {
  const [open, setOpen] = useState(false)
  const t = dict[lang]
  const n = nav[lang]
  const en = lang === 'zh'
  const links = [
    { href: en ? '/' : '/en', label: n.home, key: 'home' },
    { href: en ? '/docs' : '/en/docs', label: n.docs, key: 'docs' },
    { href: en ? '/blog' : '/en/blog', label: n.blog, key: 'blog' },
    { href: en ? '/showcase' : '/en/showcase', label: n.showcase, key: 'showcase' },
    { href: en ? '/download' : '/en/download', label: n.download, key: 'download' },
    { href: en ? '/about' : '/en/about', label: n.about, key: 'about' }
  ]
  return (
    <nav>
      <div className="nav-inner">
        <Link className="logo" href={en ? '/' : '/en'}>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={`${BASE}/assets/bynac_mascot.png`} alt="BynaC" />
          <span>PPC<small>{en ? ' · BynaC' : ' · BynaC 站'}</small></span>
        </Link>
        <div className={`nav-links${open ? ' open' : ''}`} id="navLinks">
          {links.map((l) => (
            <Link key={l.key} href={l.href} className={active === l.key ? 'active' : ''} onClick={() => setOpen(false)}>
              {l.label}
            </Link>
          ))}
        </div>
        <Link className="lang-toggle" href={en ? '/en' : '/'} title={en ? 'English' : '中文'}>
          {en ? 'EN' : '中'}
        </Link>
        <a className="btn btn-dark btn-sm" href="https://github.com/BarbaterLI/PPC" target="_blank" rel="noopener noreferrer">
          GitHub
        </a>
        <button className="hamburger" onClick={() => setOpen(!open)} aria-label="menu">
          <span></span><span></span><span></span>
        </button>
      </div>
    </nav>
  )
}
