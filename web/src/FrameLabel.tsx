import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, type FrameItem, type FrameDetail } from './api'

// "Label pitch frames": video frames with gegen's pitch drawn (gegen/frame_label.py). Drag the pitch onto the paint:
// grab any line or dot and pull. 1 dot moves the pitch, 2 also turn / size it, 3 tilt it, 4+ fit it fully.
// Enter = right (saved for training), B = skip (no pitch / can't tell), Backspace = undo, R = reset, ← / → = frames.
type M3 = number[][]
type Pin = { w: [number, number]; p: [number, number] }
const W = 960, H = 540

const mul = (a: M3, b: M3): M3 => a.map(r => [0, 1, 2].map(j => r[0] * b[0][j] + r[1] * b[1][j] + r[2] * b[2][j]))
const apply = (m: M3, x: number, y: number): [number, number, number] => {
  const z = m[2][0] * x + m[2][1] * y + m[2][2]
  return [(m[0][0] * x + m[0][1] * y + m[0][2]) / z, (m[1][0] * x + m[1][1] * y + m[1][2]) / z, z]
}
// least squares A h = b (rows weighted): normal equations, Gaussian elimination; null if singular
function lsq(A: number[][], b: number[], w: number[]): number[] | null {
  const n = A[0].length
  const N = Array.from({ length: n }, () => new Array(n + 1).fill(0))
  A.forEach((r, k) => { for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) N[i][j] += w[k] * r[i] * r[j]; N[i][n] += w[k] * r[i] * b[k] } })
  for (let c = 0; c < n; c++) {
    let p = c
    for (let r = c + 1; r < n; r++) if (Math.abs(N[r][c]) > Math.abs(N[p][c])) p = r
    if (Math.abs(N[p][c]) < 1e-10) return null
    ;[N[c], N[p]] = [N[p], N[c]]
    for (let r = 0; r < n; r++) if (r !== c) { const f = N[r][c] / N[c][c]; for (let j = c; j <= n; j++) N[r][j] -= f * N[c][j] }
  }
  return N.map((r, i) => r[n] / r[i])
}
const norm = (pts: number[][]): M3 => {   // Hartley: mean 0, mean distance sqrt 2
  const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length, my = pts.reduce((s, p) => s + p[1], 0) / pts.length
  const d = pts.reduce((s, p) => s + Math.hypot(p[0] - mx, p[1] - my), 0) / pts.length || 1
  const s = Math.SQRT2 / d
  return [[s, 0, -s * mx], [0, s, -s * my], [0, 0, 1]]
}
const inv = (m: M3): M3 => {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2]
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C
  return [[A, -(b * i - c * h), b * f - c * e], [B, a * i - c * g, -(a * f - c * d)], [C, -(a * h - b * g), a * e - b * d]].map(r => r.map(v => v / det))
}
// homography src -> dst (weighted), or null
function homog(src: number[][], dst: number[][], w: number[]): M3 | null {
  const Ts = norm(src), Td = norm(dst), A: number[][] = [], b: number[] = [], ww: number[] = []
  src.forEach((s, k) => {
    const [X, Y] = apply(Ts, s[0], s[1]), [x, y] = apply(Td, dst[k][0], dst[k][1])
    A.push([X, Y, 1, 0, 0, 0, -x * X, -x * Y]); b.push(x); ww.push(w[k])
    A.push([0, 0, 0, X, Y, 1, -y * X, -y * Y]); b.push(y); ww.push(w[k])
  })
  const h = lsq(A, b, ww)
  if (!h || h.some(v => !isFinite(v))) return null
  return mul(mul(inv(Td), [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]]), Ts)
}
// image move taking the pins from where H0 draws them to where the user put them: 1 shift, 2 + turn/size, 3 affine
function imageMove(src: number[][], dst: number[][]): M3 {
  const [s0, t0] = [src[0], dst[0]]
  if (src.length >= 3) {
    const A: number[][] = [], b: number[] = []
    src.slice(0, 3).forEach((s, k) => { A.push([s[0], s[1], 1, 0, 0, 0]); b.push(dst[k][0]); A.push([0, 0, 0, s[0], s[1], 1]); b.push(dst[k][1]) })
    const h = lsq(A, b, [1, 1, 1, 1, 1, 1])
    if (h) return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [0, 0, 1]]
  }
  if (src.length >= 2 && Math.hypot(src[1][0] - s0[0], src[1][1] - s0[1]) > 15) {
    // complex: t = a s + c
    const sx = src[1][0] - s0[0], sy = src[1][1] - s0[1], tx = dst[1][0] - t0[0], ty = dst[1][1] - t0[1], d = sx * sx + sy * sy
    const ar = (tx * sx + ty * sy) / d, ai = (ty * sx - tx * sy) / d
    return [[ar, -ai, t0[0] - (ar * s0[0] - ai * s0[1])], [ai, ar, t0[1] - (ai * s0[0] + ar * s0[1])], [0, 0, 1]]
  }
  return [[1, 0, t0[0] - s0[0]], [0, 1, t0[1] - s0[1]], [0, 0, 1]]
}
function solve(H0: M3, pins: Pin[], L: number, Wd: number): M3 {
  if (!pins.length) return H0
  const src = pins.map(p => apply(H0, p.w[0], p.w[1])), dst = pins.map(p => p.p)
  const Ha = mul(imageMove(src, dst), H0)
  if (pins.length < 4) return Ha
  // 4+: full fit through the pins, held lightly to the 3-dot pitch where they don't fix it (dots along one line)
  const anchors: number[][] = []
  for (let i = 0; i <= 7; i++) for (let j = 0; j <= 4; j++) anchors.push([L * i / 7, Wd * j / 4])
  const Hf = homog([...pins.map(p => p.w), ...anchors], [...dst, ...anchors.map(a => apply(Ha, a[0], a[1]).slice(0, 2))],
    [...pins.map(() => 1), ...anchors.map(() => 0.002)])
  return Hf ?? Ha
}

export default function FrameLabel() {
  const [items, setItems] = useState<FrameItem[] | null>(null)
  const [cur, setCur] = useState(0)
  const [det, setDet] = useState<FrameDetail | null>(null)
  const [pins, setPins] = useState<Pin[]>([])
  const [drag, setDrag] = useState<number | null>(null)
  const [error, setError] = useState('')
  const hist = useRef<Pin[][]>([])
  const svg = useRef<SVGSVGElement>(null)

  const refresh = useCallback((keep?: FrameItem[]) => api.frameLabels().then(r => {
    if (!keep) { setItems(r.items.filter(i => i.status === null && i.pick)); setCur(0); return }
    const have = new Set(keep.map(i => i.key))
    setItems([...keep, ...r.items.filter(i => i.status === null && i.pick && !have.has(i.key))])
  }).catch(e => setError(String(e))), [])
  useEffect(() => { refresh() }, [refresh])
  const it = items?.[cur]
  useEffect(() => {
    if (!it) return
    setDet(null); setPins([]); hist.current = []
    api.frameLabel(it.key).then(setDet).catch(e => setError(String(e)))
  }, [it?.key])   // eslint-disable-line react-hooks/exhaustive-deps

  const H0 = useMemo<M3 | null>(() => det ? (det.label?.H ?? det.H) : null, [det])
  const Hc = useMemo(() => H0 && det ? solve(H0, pins, det.parts.touch_far[1][0], det.parts.touch_near[0][1]) : null, [H0, pins, det])
  const lines = useMemo(() => {
    if (!det || !Hc) return []
    const out: string[] = []
    for (const l of Object.values(det.parts)) {
      let seg: string[] = []
      const flush = () => { if (seg.length > 1) out.push(seg.join(' ')); seg = [] }
      for (let i = 0; i + 1 < l.length; i++) {
        const n = Math.max(2, Math.ceil(Math.hypot(l[i + 1][0] - l[i][0], l[i + 1][1] - l[i][1]) / 0.5))
        for (let k = 0; k <= n; k++) {
          const x = l[i][0] + (l[i + 1][0] - l[i][0]) * k / n, y = l[i][1] + (l[i + 1][1] - l[i][1]) * k / n
          const [u, v, z] = apply(Hc, x, y)
          if (z <= 0 || Math.abs(u) > 4 * W || Math.abs(v) > 4 * H) flush(); else seg.push(`${u.toFixed(1)},${v.toFixed(1)}`)
        }
      }
      flush()
    }
    return out
  }, [det, Hc])
  const dots = useMemo(() => !det || !Hc ? [] : det.kp.map(w => {
    if (w[0] < -1e3) return null
    const [u, v, z] = apply(Hc, w[0], w[1])
    return z > 0 && u >= -5 && u <= W + 5 && v >= -5 && v <= H + 5 ? { w: w as [number, number], u, v } : null
  }).filter(Boolean) as { w: [number, number]; u: number; v: number }[], [det, Hc])

  const toPx = (e: React.MouseEvent): [number, number] => {
    const r = svg.current!.getBoundingClientRect()
    return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height]
  }
  // grab: a dot near the mouse, else the nearest point on a line (segment by segment in the picture)
  const grab = (p: [number, number]): [number, number] | null => {
    if (!det || !Hc) return null
    const d = dots.map(o => ({ w: o.w, d: Math.hypot(o.u - p[0], o.v - p[1]) })).sort((a, b) => a.d - b.d)[0]
    if (d && d.d < 14) return d.w
    let best: [number, number] | null = null, bd = 25
    for (const l of Object.values(det.parts)) for (let i = 0; i + 1 < l.length; i++) {
      const n = Math.max(2, Math.ceil(Math.hypot(l[i + 1][0] - l[i][0], l[i + 1][1] - l[i][1]) / 0.5))
      let prev: { w: [number, number]; u: number; v: number } | null = null
      for (let k = 0; k <= n; k++) {
        const w: [number, number] = [l[i][0] + (l[i + 1][0] - l[i][0]) * k / n, l[i][1] + (l[i + 1][1] - l[i][1]) * k / n]
        const [u, v, z] = apply(Hc, w[0], w[1])
        if (z <= 0) { prev = null; continue }
        if (prev) {
          const dx = u - prev.u, dy = v - prev.v, l2 = dx * dx + dy * dy || 1
          const t = Math.max(0, Math.min(1, ((p[0] - prev.u) * dx + (p[1] - prev.v) * dy) / l2))
          const dd = Math.hypot(prev.u + t * dx - p[0], prev.v + t * dy - p[1])
          if (dd < bd) { bd = dd; best = [prev.w[0] + (w[0] - prev.w[0]) * t, prev.w[1] + (w[1] - prev.w[1]) * t] }
        }
        prev = { w, u, v }
      }
    }
    return best
  }
  const down = (e: React.MouseEvent) => {
    if (e.button !== 0) return
    const p = toPx(e), w = grab(p)
    if (!w) return
    hist.current.push(pins)
    // re-grabbing a pinned point moves that pin (no second, conflicting pin for the same spot)
    const k = pins.findIndex(q => Math.hypot(q.w[0] - w[0], q.w[1] - w[1]) < 1.5)
    const np = k >= 0 ? pins.map((q, i) => i === k ? { ...q, p } : q) : [...pins, { w, p }]
    setPins(np); setDrag(k >= 0 ? k : np.length - 1)
  }
  const move = (e: React.MouseEvent) => {
    if (drag === null) return
    const p = toPx(e)
    setPins(ps => ps.map((q, i) => i === drag ? { ...q, p } : q))
  }

  const answer = useCallback(async (status: 'good' | 'skip') => {
    if (!it || !Hc) return
    try {
      await api.setFrameLabel(it.key, status, status === 'good' ? Hc : undefined)
      const xs = items!.map(x => x.key === it.key ? { ...x, status } : x)
      const k = xs.findIndex((x, i) => i > cur && x.status === null)
      if (k >= 0) { setItems(xs); setCur(k) } else { await refresh(xs); setCur(c => c + 1) }   // at the end: fetch frames made since
    } catch (e) { setError(e instanceof Error ? e.message : String(e)) }
  }, [it, Hc, items, cur, refresh])
  const undo = useCallback(() => { const p = hist.current.pop(); if (p) setPins(p) }, [])
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (e.key === 'Enter') { e.preventDefault(); answer('good') }
      else if (e.key === 'b' || e.key === 'B') answer('skip')
      else if (e.key === 'Backspace' || ((e.ctrlKey || e.metaKey) && e.key === 'z')) { e.preventDefault(); undo() }
      else if (e.key === 'r' || e.key === 'R') { hist.current.push(pins); setPins([]) }
      else if (e.key === 'ArrowLeft') setCur(c => Math.max(0, c - 1))
      else if (e.key === 'ArrowRight') setCur(c => Math.min((items?.length ?? 1) - 1, c + 1))
    }
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [answer, undo, pins, items])

  if (error) return <p className="error">{error}</p>
  if (!items) return <p className="muted">Loading…</p>
  if (!it) return <p className="muted">Nothing to label yet. Frames are still being made: reload in a few minutes.</p>
  const done = items.filter(i => i.status !== null).length
  const next = items[cur + 1]
  return (
    <section className="label-page">
      <div className="label-head">
        <h1>Label pitch frames</h1>
        <span className="small ink-2"><b>{items.length - done} left</b>{done > 0 && ` (${done} done now)`} · {it.pitch} at {Math.floor(it.t / 60)}:{String(Math.floor(it.t % 60)).padStart(2, '0')}
          {it.status && ` · you said: ${it.status === 'good' ? 'right' : 'skip'}`}</span>
      </div>
      <p className="small ink-2"><b>Drag</b> any pink line or dot onto the paint (1 dot moves the pitch, 2 turn and size it, 3–4+ tilt it)
        · <b>Enter</b>: right · <b>B</b>: skip (can't tell) · <b>Backspace</b>: undo · <b>R</b>: start again · <b>← →</b>: frames</p>
      <div className="frame-btns">
        <button className="btn primary" onClick={() => answer('good')} disabled={!Hc}>Right (Enter)</button>
        <button className="btn" onClick={() => answer('skip')}>Skip (B)</button>
        <button className="btn" onClick={undo} disabled={!hist.current.length}>Undo</button>
        <button className="btn" onClick={() => { hist.current.push(pins); setPins([]) }} disabled={!pins.length}>Start again</button>
      </div>
      <div className="label-img frame-img">
        <img src={api.frameLabelImage(it.key)} alt={`${it.pitch} at ${it.t} s`} draggable={false} />
        <svg ref={svg} viewBox={`0 0 ${W} ${H}`} className="label-overlay frame-overlay"
             onMouseDown={down} onMouseMove={move} onMouseUp={() => setDrag(null)} onMouseLeave={() => setDrag(null)}>
          {lines.map((d, i) => <polyline key={i} points={d} fill="none" stroke="#ff3df0" strokeWidth={1.2} opacity={0.9} />)}
          {dots.map((o, i) => <circle key={i} cx={o.u} cy={o.v} r={3} fill="#ff3df0" />)}
          {pins.map((q, i) => <circle key={`p${i}`} cx={q.p[0]} cy={q.p[1]} r={5} fill="none" stroke="#22c55e" strokeWidth={2} />)}
        </svg>
      </div>
      {next && <link rel="prefetch" href={api.frameLabelImage(next.key)} />}
    </section>
  )
}
