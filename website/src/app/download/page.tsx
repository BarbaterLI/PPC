import type { Metadata } from 'next'
import DownloadPage from '@/views/DownloadPage'
import { downloadPage } from '@/content/site'

export const metadata: Metadata = {
  title: downloadPage.zh.title,
  description: downloadPage.zh.desc,
  alternates: { canonical: `/download`, languages: { 'zh-CN': `/download`, en: `/en/download` } }
}

export default function Page() {
  return <DownloadPage lang="zh" />
}
