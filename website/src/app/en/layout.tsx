'use client'

import { useEffect } from 'react'

/** 英文子树布局：把 <html lang> 切到 en */
export default function EnLayout({ children }: { children: React.ReactNode }) {
  useEffect(() => {
    document.documentElement.lang = 'en'
  }, [])
  return <>{children}</>
}
