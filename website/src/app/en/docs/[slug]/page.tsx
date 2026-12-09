import type { Metadata } from 'next'
import { notFound } from 'next/navigation'
import DocsDetailPage from '@/views/DocsDetailPage'
import { getAllDocSlugs, getDoc } from '@/lib/content'

export function generateStaticParams() {
  return getAllDocSlugs().map((slug) => ({ slug }))
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params
  const doc = getDoc(slug, 'en')
  if (!doc) return {}
  return {
    title: doc.title,
    description: doc.desc,
    alternates: { canonical: `/en/docs/${slug}`, languages: { 'zh-CN': `/docs/${slug}`, en: `/en/docs/${slug}` } }
  }
}

export default async function Page({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params
  const doc = getDoc(slug, 'en')
  if (!doc) notFound()
  return <DocsDetailPage lang="en" slug={slug} />
}
