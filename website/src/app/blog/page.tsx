import type { Metadata } from 'next'
import BlogListPage from '@/views/BlogListPage'
import { blogPage } from '@/content/site'

export const metadata: Metadata = {
  title: blogPage.zh.title,
  description: blogPage.zh.desc,
  alternates: { canonical: `/blog`, languages: { 'zh-CN': `/blog`, en: `/en/blog` } }
}

export default function Page() {
  return <BlogListPage lang="zh" />
}
