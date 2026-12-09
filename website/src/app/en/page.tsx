import type { Metadata } from 'next'
import HomePage from '@/views/HomePage'
import { dict } from '@/content/site'

export const metadata: Metadata = {
  title: {
    default: dict.en._title,
    template: '%s · PPC'
  },
  description: dict.en._desc,
  openGraph: {
    title: dict.en._title,
    description: dict.en._desc,
    images: ['/og.png'],
    type: 'website'
  },
  alternates: {
    canonical: `/en`,
    languages: { 'zh-CN': `/`, en: `/en` }
  }
}

export default function Page() {
  return <HomePage lang="en" />
}
