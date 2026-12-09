import type { Metadata } from 'next'
import DocsHomePage from '@/views/DocsHomePage'
import { docsPage } from '@/content/site'

export const metadata: Metadata = {
  title: docsPage.en.title,
  description: docsPage.en.desc,
  alternates: { canonical: `/en/docs`, languages: { 'zh-CN': `/docs`, en: `/en/docs` } }
}

export default function Page() {
  return <DocsHomePage lang="en" />
}
