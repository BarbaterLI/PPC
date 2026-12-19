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
      version: 'v13.0.0',
      date: '2026-12-19',
      file: 'Source code (zip / tar.gz)',
      href: `${site.repoReleases}/tag/v13.0.0`,
      latest: true,
      note: lang === 'zh'
        ? '13.0.0：ppc ai 命令组、扩展系统全类型接线、split 多预设与清洗、batch 历史批次/解散、深度性能优化与审计 P0 修复。'
        : '13.0.0: ppc ai command group, full extension wiring, multi-preset split & cleaning, batch re-split/unbatch, deep performance work and audit P0 fixes.'
    },
    {
      version: 'v12.0.1',
      date: '2026-11-04',
      file: 'Source code (zip / tar.gz)',
      href: `${site.repoReleases}/tag/v12.0.1`,
      latest: false,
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
        ? '12.0.0 系列首个候选版：--book 整书输出（ID3v2.4 CTOC/CHAP）、cast.yml 多角色、ppc.tts.v1 协议、ppc doctor、段级 Journal；同构 MP3 合并快约 180 倍。正式版 13.0.0 已发布，建议直接用新版。'
        : 'First release candidate of the 12.0.0 line: --book whole-book output (ID3v2.4 CTOC/CHAP), cast.yml casting, ppc.tts.v1 protocol, ppc doctor, segment journal; same-structure MP3 merging ~180x faster. The stable 13.0.0 is out — prefer it.'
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
                <h2>v13.0.0</h2>
                <ul>
                  <li>{lang === 'zh' ? 'ppc ai 命令组（assign / annotate / doctor / discover）+ 统一 token 预算' : 'ppc ai command group (assign / annotate / doctor / discover) + unified token budget'}</li>
                  <li>{lang === 'zh' ? '扩展系统全类型接线与执行钩子；split 多预设竞争、标题合理性校验、目录/广告清洗与诊断' : 'Full extension wiring & execution hooks; multi-preset split competition, title plausibility, TOC/ad cleaning and diagnostics'}</li>
                  <li>{lang === 'zh' ? 'batch 支持历史批次重分批与 --unbatch 解散；熔断器敏感度/半开重试与审计 P0 修复' : 'batch re-split from historical batches and --unbatch; circuit-breaker sensitivity / half-open retry and audit P0 fixes'}</li>
                  <li>{lang === 'zh' ? '深度性能优化：扩展按需加载、CLI 延迟导入、文本快路径、落盘与熔断去阻塞' : 'Deep performance work: on-demand extensions, lazy CLI imports, fast text paths, non-blocking persistence and circuit breaker'}</li>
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
