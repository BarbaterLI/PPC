import type { Metadata } from 'next'
import AboutPage from '@/views/AboutPage'
import { aboutPage } from '@/content/site'

export const metadata: Metadata = {
  title: aboutPage.en.title,
  description: aboutPage.en.desc,
  alternates: { canonical: `/en/about`, languages: { 'zh-CN': `/about`, en: `/en/about` } }
}

export default function Page() {
  return <AboutPage lang="en" />
}
