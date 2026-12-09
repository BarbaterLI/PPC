import type { Metadata } from 'next'
import './globals.css'
import { dict, site } from '@/content/site'

export const metadata: Metadata = {
  metadataBase: new URL(site.siteUrl),
  title: {
    default: dict.zh._title,
    template: '%s · PPC'
  },
  description: dict.zh._desc,
  openGraph: {
    title: dict.zh._title,
    description: dict.zh._desc,
    images: ['/og.png'],
    type: 'website'
  },
  alternates: {
    canonical: `/`,
    languages: {
      'zh-CN': `/`,
      en: `/en`
    }
  }
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  )
}
