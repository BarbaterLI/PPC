import Link from 'next/link'
import Nav from '@/components/Nav'
import Footer from '@/components/Footer'
import Reveal from '@/components/Reveal'
import BlogList from '@/components/BlogList'
import { blogPage, type Lang } from '@/content/site'
import { getPosts } from '@/lib/content'

/** 博客列表页 */
export default function BlogListPage({ lang }: { lang: Lang }) {
  const t = blogPage[lang]
  const posts = getPosts(lang)
  const en = lang === 'zh'
  return (
    <>
      <Nav lang={lang} active="blog" />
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
      <BlogList lang={lang} posts={posts.map(({ content, ...rest }) => rest)} />
      <Footer lang={lang} />
    </>
  )
}
