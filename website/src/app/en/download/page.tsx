import type { Metadata } from 'next'
import DownloadPage from '@/views/DownloadPage'
import { downloadPage } from '@/content/site'

export const metadata: Metadata = {
  title: downloadPage.en.title,
  description: downloadPage.en.desc,
  alternates: { canonical: `/en/download`, languages: { 'zh-CN': `/download`, en: `/en/download` } }
}

export default function Page() {
  return <DownloadPage lang="en" />
}
