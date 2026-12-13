import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, clock, type BallItem } from './api'

// "Label the ball": one frame at a time with gegen's guess circled. M (or Enter) = the guess is right, click = the ball is
// here, N = no ball in this frame, Backspace = back. The labels train the ball detector on this footage
// (gegen/ball_label.py).
const ZOOM = 3   // magnifier: video pixels shown 3x

export default function BallLabel() {
  const [items, setItems] = useState<BallItem[] | null>(null)
  const [cur, setCur] = useState(0)
  const [error, setError] = useState('')
  const [hover, setHover] = useState<{ x: number; y: number } | null>(null)
  const img = useRef<HTMLImageElement>(null)
  useEffect(() => {
    api.ballLabels().then(r => {
      // matches taken in turn (each in time order), so stopping early still covers every pitch and light
      const by = new Map<number | string, BallItem[]>()
      r.items.forEach(i => by.set(i.match, [...(by.get(i.match) ?? []), i]))
      const lists = [...by.values()], mixed: BallItem[] = []
      for (let k = 0; mixed.length < r.items.length; k++) lists.forEach(l => { if (k < l.length) mixed.push(l[k]) })
      setItems(mixed.filter(i => i.label === null)); setCur(0)   // only frames still to label; Backspace still reaches ones done since
    }).catch(e => setError(String(e)))
  }, [])
  const it = items?.[cur]
  const done = items?.filter(i => i.label !== null).length ?? 0
  const answer = useCallback(async (label: BallItem['label']) => {
    if (!it) return
    try {
      const saved = await api.setBallLabel(it.key, label)
      const xs = items!.map(x => x.key === saved.key ? saved : x)
      setItems(xs)
      // next frame still to label (round-1 frames already done are skipped); none left: stay
      const k = xs.findIndex((x, i) => i > cur && x.label === null)
      setCur(k >= 0 ? k : Math.min(cur + 1, xs.length - 1))
    } catch (e) { setError(e instanceof Error ? e.message : String(e)) }
  }, [it, items, cur])
  // ball size for a click: the guess's size, else bigger lower in the picture (closer to the camera)
  const sizeAt = useCallback((y: number) => it?.guess ? Math.max(it.guess[2], it.guess[3]) : 8 + 16 * Math.max(0, Math.min(1, (y - 300) / 780)), [it])
  const toVideo = (e: React.MouseEvent) => {
    const r = img.current!.getBoundingClientRect()
    return { x: (e.clientX - r.left) * 1920 / r.width, y: (e.clientY - r.top) * 1080 / r.height }
  }
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (e.key === 'm' || e.key === 'M' || e.key === 'Enter') { e.preventDefault(); if (it?.guess) answer(it.guess) }
      else if (e.key === 'n' || e.key === 'N') answer('none')
      else if (e.key === 'Backspace' || e.key === 'ArrowLeft') { e.preventDefault(); setCur(c => Math.max(0, c - 1)) }
      else if (e.key === 'ArrowRight') setCur(c => Math.min((items?.length ?? 1) - 1, c + 1))
    }
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [it, items, answer])
  const next = items?.[cur + 1]
  const shown = it?.label && it.label !== 'none' ? it.label : it?.guess
  const zoomAt = hover ?? (shown ? { x: shown[0] + shown[2] / 2, y: shown[1] + shown[3] / 2 } : null)
  const zoomStyle = useMemo(() => it && zoomAt ? {
    backgroundImage: `url(${api.ballImage(it)})`, backgroundSize: `${1920 * ZOOM}px ${1080 * ZOOM}px`,
    backgroundPosition: `${-(zoomAt.x * ZOOM - 120)}px ${-(zoomAt.y * ZOOM - 120)}px`,
  } : {}, [it, zoomAt])

  if (error) return <p className="error">{error}</p>
  if (!items) return <p className="muted">Loading…</p>
  if (!it) return <p className="muted">Nothing left to label. More frames may still be coming: reload in a few minutes.</p>
  return (
    <section className="label-page">
      <div className="label-head">
        <h1>Label the ball</h1>
        <span className="small ink-2"><b>{items.length - done} left</b>{done > 0 && ` (${done} done now)`} · match {it.match} at {clock(it.t)}
          {it.label === 'none' ? ' · you said: no ball' : it.label ? ' · you placed the ball' : ''}</span>
      </div>
      <p className="small ink-2"><b>M</b>: the circle is on the ball · <b>click</b> (on the picture or, more precisely, in the zoom): the ball is here · <b>N</b>: no ball in this frame
        (hidden, out of shot, or only another game's ball) · <b>Backspace</b>: back. Only the match ball counts.</p>
      <div className="label-work">
        <div className="label-img" onMouseMove={e => setHover(toVideo(e))} onMouseLeave={() => setHover(null)}
             onClick={e => { const p = toVideo(e), s = sizeAt(p.y); answer([p.x - s / 2, p.y - s / 2, s, s]) }}>
          <img ref={img} src={api.ballImage(it)} alt={`Match ${it.match} at ${clock(it.t)}`} draggable={false} />
          <svg viewBox="0 0 1920 1080" className="label-overlay" aria-hidden>
            {shown && <circle cx={shown[0] + shown[2] / 2} cy={shown[1] + shown[3] / 2} r={Math.max(shown[2], shown[3]) / 2 + 14}
                              fill="none" stroke={it.label ? '#22c55e' : '#ff3df0'} strokeWidth={3} />}
          </svg>
        </div>
        <div className="label-zoom" style={zoomStyle} title="Click here to place the ball precisely"
             onClick={e => {
               if (!zoomAt) return
               const r = e.currentTarget.getBoundingClientRect()
               const x = zoomAt.x + (e.clientX - r.left - 120) / ZOOM, y = zoomAt.y + (e.clientY - r.top - 120) / ZOOM, sz = sizeAt(y)
               answer([x - sz / 2, y - sz / 2, sz, sz])
             }}>
          <span className="label-cross" />
        </div>
      </div>
      {next && <link rel="prefetch" href={api.ballImage(next)} />}
    </section>
  )
}
