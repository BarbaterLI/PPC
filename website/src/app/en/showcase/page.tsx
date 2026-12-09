import type { Metadata } from 'next'
import ShowcasePage from '@/views/ShowcasePage'
import { showcasePage } from '@/content/site'

export const metadata: Metadata = {
  title: showcasePage.en.title,
  description: showcasePage.en.desc,
  alternates: { canonical: `/en/showcase`, languages: { 'zh-CN': `/showcase`, en: `/en/showcase` } }
}

export default function Page() {
  return <ShowcasePage lang="en" />
}
