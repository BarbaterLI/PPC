import type { Metadata } from 'next'
import ShowcasePage from '@/views/ShowcasePage'
import { showcasePage } from '@/content/site'

export const metadata: Metadata = {
  title: showcasePage.zh.title,
  description: showcasePage.zh.desc,
  alternates: { canonical: `/showcase`, languages: { 'zh-CN': `/showcase`, en: `/en/showcase` } }
}

export default function Page() {
  return <ShowcasePage lang="zh" />
}
