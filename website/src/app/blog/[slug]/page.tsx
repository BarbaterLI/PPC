import type { Metadata } from 'next'
import { notFound } from 'next/navigation'
import BlogDetailPage from '@/views/BlogDetailPage'
import { getAllPostSlugs, getPost } from '@/lib/content'

export function generateStaticParams() {
  return getAllPostSlugs().map((slug) => ({ slug }))
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params
  const post = getPost(slug, 'zh')
  if (!post) return {}
  return {
    title: post.title,
    description: post.excerpt,
    alternates: { canonical: `/blog/${slug}`, languages: { 'zh-CN': `/blog/${slug}`, en: `/en/blog/${slug}` } }
  }
}

export default async function Page({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params
  const post = getPost(slug, 'zh')
  if (!post) notFound()
  return <BlogDetailPage lang="zh" slug={slug} />
}
