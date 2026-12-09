import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { extractToc } from '@/lib/content'
import { BASE } from '@/lib/base'

/** Markdown 渲染（自动为 h2 生成锚点；站内链接自动加部署前缀） */
export default function Markdown({ source }: { source: string }) {
  const ids = new Map(extractToc(source).map((x) => [x.text, x.id]))
  return (
    <div className="md">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          h2: ({ children }) => {
            const text = String(children)
            const id = ids.get(text.replace(/[`*]/g, '')) ?? text
            return <h2 id={id}>{children}</h2>
          },
          a: ({ href = '', children }) => {
            const internal = href.startsWith('/') && !href.startsWith('//')
            if (internal) {
              return <a href={`${BASE}${href}`}>{children}</a>
            }
            return (
              <a href={href} target="_blank" rel="noopener noreferrer">
                {children}
              </a>
            )
          }
        }}
      >
        {source}
      </ReactMarkdown>
    </div>
  )
}
