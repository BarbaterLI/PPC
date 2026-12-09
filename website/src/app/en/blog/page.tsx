import type { Metadata } from 'next'
import BlogListPage from '@/views/BlogListPage'
import { blogPage } from '@/content/site'

export const metadata: Metadata = {
  title: blogPage.en.title,
  description: blogPage.en.desc,
  alternates: { canonical: `/en/blog`, languages: { 'zh-CN': `/blog`, en: `/en/blog` } }
}

export default function Page() {
  return <BlogListPage lang="en" />
}
