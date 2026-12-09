import Link from 'next/link'
import Nav from '@/components/Nav'
import Footer from '@/components/Footer'
import Reveal from '@/components/Reveal'
import { downloadPage, site, type Lang } from '@/content/site'

/** 下载页（版本表 + 更新日志） */
export default function DownloadPage({ lang }: { lang: Lang }) {
  const t = downloadPage[lang]
  const en = lang === 'zh'
  const releases = [
    {
      version: 'v12.0.1',
      date: '2026-11-04',
      file: 'Source code (zip / tar.gz)',
      href: `${site.repoReleases}/tag/v12.0.1`,
      latest: true,
      note: lang === 'zh'
        ? '正式维护版：多角色三连升级（--merge-cut / ai assign / 角色级韵律），两轮全仓审计 46 项修复，TTSEngine() 构造 12.5s → 1.0s。'
        : 'Stable maintenance release: the casting trio (--merge-cut / ai assign / per-role prosody), 46 audit fixes, TTSEngine() construction 12.5s → 1.0s.'
    },
    {
      version: '12.0.0-rc1',
      date: '2026-10-01',
      file: 'Source code (zip / tar.gz)',
      href: `${site.repoReleases}/tag/12.0.0-rc1`,
      latest: false,
      note: lang === 'zh'
        ? '12.0.0 系列首个候选版：--book 整书输出（ID3v2.4 CTOC/CHAP）、cast.yml 多角色、ppc.tts.v1 协议、ppc doctor、段级 Journal；同构 MP3 合并快约 180 倍。正式版 12.0.1 已发布，建议直接用新版。'
        : 'First release candidate of the 12.0.0 line: --book whole-book output (ID3v2.4 CTOC/CHAP), cast.yml casting, ppc.tts.v1 protocol, ppc doctor, segment journal; same-structure MP3 merging ~180x faster. The stable 12.0.1 is out — prefer it.'
    },
    {
      version: 'v10.1.0',
      date: '2026-06-20',
      file: 'Source code (zip / tar.gz)',
      href: `${site.repoReleases}/tag/v10.1.0`,
      latest: false,
      note: lang === 'zh'
        ? '历史版本，详见 CHANGELOG。旧配置升级 12.x 时自动迁移。'
        : 'Legacy line, see the CHANGELOG. Configs auto-migrate when upgrading to 12.x.'
    }
  ]
  return (
    <>
      <Nav lang={lang} active="download" />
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
          <Reveal>
            <table className="dl-table">
              <thead>
                <tr><th>{t.latest}</th><th>{t.file}</th><th>{t.date}</th><th>{t.get}</th></tr>
              </thead>
              <tbody>
                {releases.map((r) => (
                  <tr key={r.version} className={r.latest ? 'latest' : ''}>
                    <td>{r.version}{r.latest && <span className="dl-tag">LATEST</span>}</td>
                    <td>{r.file}</td>
                    <td>{r.date}</td>
                    <td><a className="btn btn-ghost btn-sm" href={r.href} target="_blank" rel="noopener noreferrer">{t.get}</a></td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p style={{ marginTop: 14, fontSize: 14, color: 'var(--ink-soft)' }}>{releases[0].note}</p>
          </Reveal>

          <Reveal style={{ marginTop: 48 }}>
            <div className="sticker" style={{ padding: '32px 36px' }}>
              <h2 style={{ fontSize: 22, fontWeight: 900, marginBottom: 14 }}>{t.notes}</h2>
              <div className="md">
                <h2>v12.0.1</h2>
                <ul>
                  <li>{lang === 'zh' ? '按角色池合并 --merge-cut：同一角色的多句话合批成一次请求，实测 591 段 → 98 请求（省 83%）' : 'Per-role pooling --merge-cut: batch all lines of a character into one request; measured 591 segments → 98 requests (83% saved)'}</li>
                  <li>{lang === 'zh' ? 'LLM 自动分配发声人（ppc ai assign）+ 引号级标注（20 章 633 引号 1 次调用）' : 'LLM voice assignment (ppc ai assign) + quote-level annotation (633 quotes in one call)'}</li>
                  <li>{lang === 'zh' ? '角色级语速/音调/音量偏移，字幕输出 .srt，归属语剥离' : 'Per-role rate/pitch/volume offsets, .srt subtitles, attribution stripping'}</li>
                  <li>{lang === 'zh' ? '启动性能：TTSEngine() 构造 12.5s → 1.0s；两轮全仓审计 46 项修复（含 6 个 P0）' : 'Startup: TTSEngine() construction 12.5s → 1.0s; 46 audit fixes (incl. 6 P0s)'}</li>
                </ul>
              </div>
              <p style={{ marginTop: 18 }}>
                <a href={site.repoReleases} target="_blank" rel="noopener noreferrer" style={{ fontWeight: 800, color: 'var(--sky)' }}>
                  {t.viewAll}
                </a>
              </p>
            </div>
          </Reveal>
        </div>
      </section>
      <Footer lang={lang} />
    </>
  )
}
