'use client'

import { useEffect, useRef } from 'react'

/** 樱花飘落层（尊重 prefers-reduced-motion） */
export default function SakuraLayer() {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    if (reduced || !ref.current) return
    const layer = ref.current
    const frag = document.createDocumentFragment()
    for (let i = 0; i < 16; i++) {
      const p = document.createElement('i')
      p.className = 'petal'
      p.style.left = Math.random() * 100 + '%'
      p.style.animationDelay = (Math.random() * 8).toFixed(1) + 's'
      p.style.animationDuration = (6 + Math.random() * 5).toFixed(1) + 's'
      p.style.transform = 'scale(' + (0.7 + Math.random() * 0.7).toFixed(2) + ')'
      frag.appendChild(p)
    }
    layer.appendChild(frag)
    return () => { layer.innerHTML = '' }
  }, [])
  return <div className="sakura-layer" ref={ref} aria-hidden="true" />
}
