import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type PitchLabel as Label, type PitchPoints } from './api'
import { NAMES } from './PitchCheckDialog'

// "Label pitches": one stitched whole-pitch picture per venue (gegen/pitchlabel.py), opened with gegen's automatic pitch
// drawn (yellow dots). Drag the wrong dots onto the paint (green); once 4+ dots are yours the rest follow a pitch fitted
// through them. Enter = the pitch is right (saved for training), B = skip this pitch, S = the selected point isn't
// visible, click = put the selected point here, Backspace = undo your last dot, ] / [ = next / previous pitch.
const ZOOM = 2

export default function PitchLabel() {
  const [list, setList] = useState<{ name: string; bad: boolean; confirmed: boolean }[] | null>(null)
  const [order, setOrder] = useState<string[]>([])
  const [cur, setCur] = useState(0)
  const [lab, setLab] = useState<Label | null>(null)
  const [target, setTarget] = useState<string | null>(null)
  const [size, setSize] = useState<{ w: number; h: number } | null>(null)
  const [hover, setHover] = useState<{ x: number; y: number } | null>(null)
  const [drag, setDrag] = useState<{ k: string; x: number; y: number } | null>(null)
  const [error, setError] = useState('')
  const img = useRef<HTMLImageElement>(null)

  useEffect(() => {
    api.pitchLabels().then(r => {
      // #/pitches?only=a,b: just these pitches (e.g. ones to fix), from the first
      const only = new URLSearchParams(location.hash.split('?')[1] ?? '').get('only')?.split(',')
      const items = only ? r.items.filter(i => only.includes(i.name)) : r.items
      setList(items); setOrder(r.order)
      setCur(only ? 0 : Math.max(0, items.findIndex(i => !i.bad && !i.confirmed)))
    }).catch(e => setError(String(e)))
  }, [])
  const name = list?.[cur]?.name
  // undo history: the points before each change on this pitch, newest last
  const hist = useRef<PitchPoints[]>([])
  useEffect(() => { if (name) { hist.current = []; setLab(null); api.pitchLabel(name).then(setLab).catch(e => setError(String(e))) } }, [name])
  // a cached picture can finish loading before onLoad is attached: read its size here too
  useEffect(() => { const el = img.current; if (el?.complete && el.naturalWidth) setSize({ w: el.naturalWidth, h: el.naturalHeight }) }, [name, lab])
  // point a click places: the first one not drawn and not answered
  useEffect(() => { if (lab) setTarget(order.find(k => !lab.shown[k] && !lab.user.includes(k)) ?? null) }, [lab, order])

  const save = useCallback(async (points: PitchPoints, bad = lab?.bad ?? false, confirmed = false, undoing = false, moved?: string[]) => {
    if (!name) return null
    if (!undoing && lab) hist.current.push(lab.points)
    try {
      const r = await api.setPitchLabel(name, points, bad, confirmed, moved)
      setLab(r); setList(xs => xs!.map(x => x.name === name ? { name, bad: r.bad, confirmed: r.confirmed } : x))
      return r
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); return null }
  }, [name, lab])
  const next = useCallback(() => setCur(c => Math.min((list?.length ?? 1) - 1, c + 1)), [list])
  // pitch not usable (not visible, too dark...): mark it and go on; pressing again on a skipped one un-marks it
  const skip = useCallback(async () => {
    if (!lab) return
    await save(lab.points, !lab.bad)
    if (!lab.bad) next()
  }, [lab, save, next])
  // the drawn pitch is right: every drawn dot becomes a label
  const confirm = useCallback(async () => {
    if (!lab) return
    if (await save(Object.fromEntries(order.map(k => [k, lab.shown[k] ?? null])), false, true, false, lab.user)) next()   // your dots stay yours
  }, [lab, order, save, next])
  const undo = useCallback(() => {
    const prev = hist.current.pop()
    if (prev && lab) save(prev, lab.bad, false, true)
  }, [lab, save])
  const toImg = (e: { clientX: number; clientY: number }) => {
    const r = img.current!.getBoundingClientRect()
    return { x: (e.clientX - r.left) * size!.w / r.width, y: (e.clientY - r.top) * size!.h / r.height }
  }
  const put = (k: string, p: { x: number; y: number }) => lab && save({ ...lab.points, [k]: [Math.round(p.x * 10) / 10, Math.round(p.y * 10) / 10] })
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (!lab || !list) return
      if (e.key === 's' || e.key === 'S') { if (target) save({ ...lab.points, [target]: null }) }
      else if (e.key === 'Backspace' || ((e.ctrlKey || e.metaKey) && e.key === 'z')) { e.preventDefault(); undo() }
      else if (e.key === 'b' || e.key === 'B') skip()
      else if (e.key === 'Enter') { e.preventDefault(); confirm() }
      else if (e.key === ']') next()
      else if (e.key === '[') setCur(c => Math.max(0, c - 1))
    }
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [lab, list, target, order, save, skip, confirm, next, undo])

  if (error) return <p className="error">{error}</p>
  if (!list) return <p className="muted">Loading…</p>
  if (!list.length) return <p className="muted">No pitch pictures yet (python -m gegen.pitchlabel stitch VIDEO NAME).</p>
  const done = list.filter(i => i.bad || i.confirmed).length
  const r = size && img.current ? size.w / img.current.getBoundingClientRect().width : 1   // picture px per screen px
  const dots = lab ? Object.entries(lab.shown).filter(([, p]) => p).map(([k, p]) => [k, drag?.k === k ? [drag.x, drag.y] : p!] as const) : []
  const zoomAt = drag ?? hover ?? (target && lab?.shown[target] ? { x: lab.shown[target]![0], y: lab.shown[target]![1] } : null)
  return (
    <section className="label-page">
      <div className="label-head">
        <h1>Label pitches</h1>
        <span className="small ink-2">pitch {cur + 1} of {list.length} ({name}) · {done} done
          {lab?.source && <> · <a href={lab.source} target="_blank" rel="noreferrer">source</a></>}
          {lab?.bad && <b> · skipped</b>}{lab?.confirmed && <b> · confirmed</b>}</span>
        <button onClick={confirm}>Pitch is right (Enter)</button>
        <button className="ghost" onClick={undo} disabled={!hist.current.length}>Undo (Backspace)</button>
        <button className="ghost" onClick={skip}>{lab?.bad ? 'Un-skip this pitch' : 'Skip this pitch (B)'}</button>
      </div>
      <p className="small ink-2">
        Yellow = Gegen's guess, green = yours, red = a guess that doesn't fit your dots. <b>Drag</b> wrong dots onto the paint; after 4 of yours the rest follow.
        <b> Enter</b>: pitch is right · <b>B</b>: skip · <b>click</b>: put <b>{target ? NAMES[target] ?? target : 'the selected point'}</b> here
        (pick another in the list) · <b>S</b>: it isn't visible · <b>Backspace</b> / <b>Ctrl+Z</b>: undo your last change · <b>]</b> / <b>[</b>: next / previous.
        Left/right as seen in the picture; near = camera side.</p>
      <div className="label-work">
        <div className="label-img" onMouseMove={e => { if (!size) return; const p = toImg(e); setHover(p); if (drag) setDrag({ ...drag, ...p }) }}
             onMouseUp={e => { if (drag) { const p = toImg(e); setDrag(null); put(drag.k, p) } }}
             onClick={e => { if (!drag && size && target) put(target, toImg(e)) }}>
          {name && <img ref={img} src={api.pitchLabelImage(name)} alt={`Stitched picture of pitch ${name}`} draggable={false}
                        onLoad={e => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />}
          {size && lab && <svg viewBox={`0 0 ${size.w} ${size.h}`} className="label-overlay">
            {lab.lines.map((l, i) => <polyline key={i} points={l.map(p => p.join(',')).join(' ')} fill="none" stroke="#ff3df0" strokeWidth={2 * r} opacity={0.8} />)}
            {dots.map(([k, p]) => (
              <g key={k} style={{ pointerEvents: 'all', cursor: 'move' }} onMouseDown={e => { e.preventDefault(); e.stopPropagation(); setTarget(k); setDrag({ k, x: p[0], y: p[1] }) }}
                 onClick={e => e.stopPropagation()}>
                <circle cx={p[0]} cy={p[1]} r={(k === target ? 8 : 6) * r} stroke="#000" strokeWidth={r}
                        fill={lab.user.includes(k) ? '#22c55e' : (lab.err[k] ?? 0) > 0.3 ? '#ef4444' : '#facc15'} />
                <title>{NAMES[k] ?? k}</title>
              </g>))}
          </svg>}
        </div>
        <div>
          <div className="label-zoom" style={name && size && zoomAt ? {
            backgroundImage: `url(${api.pitchLabelImage(name)})`, backgroundSize: `${size.w * ZOOM}px ${size.h * ZOOM}px`,
            backgroundPosition: `${-(zoomAt.x * ZOOM - 120)}px ${-(zoomAt.y * ZOOM - 120)}px`,
          } : {}} title="Click here to put the selected point precisely"
               onClick={e => {
                 if (!zoomAt || !target) return
                 const b = e.currentTarget.getBoundingClientRect()
                 put(target, { x: zoomAt.x + (e.clientX - b.left - 120) / ZOOM, y: zoomAt.y + (e.clientY - b.top - 120) / ZOOM })
               }}>
            <span className="label-cross" />
          </div>
          <ol className="small" style={{ paddingLeft: 18, maxHeight: 420, overflow: 'auto' }}>
            {order.map(k => {
              const mine = lab?.user.includes(k)
              return <li key={k} style={{ cursor: 'pointer', fontWeight: k === target ? 700 : 400, color: !mine && (lab?.err[k] ?? 0) > 0.3 ? '#ef4444' : undefined }}
                         onClick={() => setTarget(k)}>
                {mine ? (lab?.points[k] ? '✓ ' : '– ') : lab?.shown[k] ? '· ' : '  '}{NAMES[k] ?? k}</li>
            })}
          </ol>
        </div>
      </div>
    </section>
  )
}
