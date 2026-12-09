import type { Metadata } from 'next'
import DocsHomePage from '@/views/DocsHomePage'
import { docsPage } from '@/content/site'

export const metadata: Metadata = {
  title: docsPage.zh.title,
  description: docsPage.zh.desc,
  alternates: { canonical: `/docs`, languages: { 'zh-CN': `/docs`, en: `/en/docs` } }
}

export default function Page() {
  return <DocsHomePage lang="zh" />
}
