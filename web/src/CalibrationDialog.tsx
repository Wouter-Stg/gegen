import { useEffect, useMemo, useRef, useState } from 'react'
import { api, clock, type CalibFrame, type Calibration, type Match } from './api'

// "Map the pitch": the user matches 4+ spots between a video frame and a pitch diagram. Pitch coordinates are metres
// with x along the length from the left goal line and y across from the far touchline, like the pipeline.
type Pair = { u: number; v: number; x: number; y: number; name: string }
type Snap = { name: string; x: number; y: number }

function snapPoints(L: number, W: number): Snap[] {
  const pts: Snap[] = [
    { name: 'Corner, far left', x: 0, y: 0 }, { name: 'Corner, far right', x: L, y: 0 },
    { name: 'Corner, near left', x: 0, y: W }, { name: 'Corner, near right', x: L, y: W },
    { name: 'Halfway line, far end', x: L / 2, y: 0 }, { name: 'Halfway line, near end', x: L / 2, y: W },
    { name: 'Centre spot', x: L / 2, y: W / 2 },
    { name: 'Centre circle, far side (on halfway line)', x: L / 2, y: W / 2 - 9.15 },
    { name: 'Centre circle, near side (on halfway line)', x: L / 2, y: W / 2 + 9.15 },
  ]
  const dy = Math.sqrt(9.15 ** 2 - 5.5 ** 2)
  for (const [x0, side, end] of [[0, 1, 'left'], [L, -1, 'right']] as const) {
    for (const [depth, width, box] of [[16.5, 40.32, 'penalty box'], [5.5, 18.32, 'six-yard box']] as const) {
      for (const [y, edge] of [[W / 2 - width / 2, 'far'], [W / 2 + width / 2, 'near']] as const) {
        pts.push({ name: `${end} ${box}, ${edge} corner on the goal line`, x: x0, y })
        pts.push({ name: `${end} ${box}, ${edge} front corner`, x: x0 + side * depth, y })
      }
    }
    pts.push({ name: `${end} penalty spot`, x: x0 + side * 11, y: W / 2 })
    pts.push({ name: `${end} penalty arc, far end`, x: x0 + side * 16.5, y: W / 2 - dy })
    pts.push({ name: `${end} penalty arc, near end`, x: x0 + side * 16.5, y: W / 2 + dy })
  }
  return pts.map(p => ({ ...p, name: p.name[0].toUpperCase() + p.name.slice(1) }))
}

function modelLines(L: number, W: number): [number, number][][] {
  const box = (x0: number, s: number, d: number, w: number): [number, number][] =>
    [[x0, W / 2 - w / 2], [x0 + s * d, W / 2 - w / 2], [x0 + s * d, W / 2 + w / 2], [x0, W / 2 + w / 2]]
  const arc = (cx: number, cy: number, r: number, a0: number, a1: number) =>
    Array.from({ length: 40 }, (_, i) => { const a = a0 + (a1 - a0) * i / 39; return [cx + r * Math.cos(a), cy + r * Math.sin(a)] as [number, number] })
  const a = Math.acos(5.5 / 9.15)
  return [[[0, 0], [L, 0], [L, W], [0, W], [0, 0]], [[L / 2, 0], [L / 2, W]], arc(L / 2, W / 2, 9.15, 0, 2 * Math.PI),
    box(0, 1, 16.5, 40.32), box(L, -1, 16.5, 40.32), box(0, 1, 5.5, 18.32), box(L, -1, 5.5, 18.32),
    arc(11, W / 2, 9.15, -a, a), arc(L - 11, W / 2, 9.15, Math.PI - a, Math.PI + a)]
}

/** Least-squares homography pitch -> image from 4+ pairs (normalised DLT with h33 = 1, Gaussian elimination). */
function homography(pairs: Pair[]): number[] | null {
  if (pairs.length < 4) return null
  const sx = 100, su = 1000
  const A: number[][] = [], b: number[] = []
  for (const p of pairs) {
    const x = p.x / sx, y = p.y / sx, u = p.u / su, v = p.v / su
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u)
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v)
  }
  const M = Array.from({ length: 8 }, (_, i) => [...Array.from({ length: 8 }, (_, j) => A.reduce((s, r) => s + r[i] * r[j], 0)), A.reduce((s, r, k) => s + r[i] * b[k], 0)])
  for (let c = 0; c < 8; c++) {
    let piv = c
    for (let r = c + 1; r < 8; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r
    if (Math.abs(M[piv][c]) < 1e-12) return null
    ;[M[c], M[piv]] = [M[piv], M[c]]
    for (let r = 0; r < 8; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= 8; k++) M[r][k] -= f * M[c][k] }
  }
  const h = M.map((r, i) => r[8] / r[i])
  // undo the scaling: H = S_u^-1 * H' * S_x
  return [h[0] * su / sx, h[1] * su / sx, h[2] * su, h[3] * su / sx, h[4] * su / sx, h[5] * su, h[6] / sx, h[7] / sx, 1]
}
const apply = (H: number[], x: number, y: number) => { const w = H[6] * x + H[7] * y + H[8]; return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w, w] }

export default function CalibrationDialog({ match: m, onClose, onDone }: { match: Match; onClose: () => void; onDone: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [cal, setCal] = useState<Calibration | null>(null)
  const [size, setSize] = useState<[number, number]>(m.pitch ?? [105, 68])
  const [autoSize, setAutoSize] = useState(true)   // size unknown: gegen works it out from the spots (diagram stays standard)
  const [frames, setFrames] = useState<{ t: number; pairs: Pair[] }[]>([])
  const [cur, setCur] = useState(0)
  const [pending, setPending] = useState<{ u?: number; v?: number; snap?: Snap } | null>(null)
  const [img, setImg] = useState<{ w: number; h: number } | null>(null)
  const [hover, setHover] = useState<string>('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [L, W] = autoSize ? [105, 68] : size
  const snaps = useMemo(() => snapPoints(L, W), [L, W])
  const lines = useMemo(() => modelLines(L, W), [L, W])

  useEffect(() => { dialog.current?.showModal() }, [])
  useEffect(() => {
    api.calibration(m.id).then(c => {
      setCal(c)
      if (!frames.length) setFrames(c.landmarks?.frames?.length
        ? c.landmarks.frames.map(f => ({ t: f.t, pairs: f.points.map(([x, y, u, v]) => ({ x, y, u, v, name: snaps.find(s => Math.hypot(s.x - x, s.y - y) < 0.2)?.name ?? 'pitch point' })) }))
        : [{ t: c.suggested[0] ?? 60, pairs: [] }])
    }).catch(e => setError(String(e)))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [m.id])
  useEffect(() => {   // follow a running job
    if (cal?.status !== 'running') return
    const id = window.setInterval(() => api.calibration(m.id).then(c => {
      setCal(c)
      if (c.status !== 'running' && c.job?.state === 'done') onDone()
    }).catch(() => {}), 5000)
    return () => window.clearInterval(id)
  }, [cal?.status, m.id, onDone])

  const f = frames[cur]
  const pairs = f?.pairs ?? []
  const H = homography(pairs)
  const setPairs = (p: Pair[]) => setFrames(fs => fs.map((x, i) => i === cur ? { ...x, pairs: p } : x))
  const addPair = (pd: { u?: number; v?: number; snap?: Snap }) => {
    if (pd.u != null && pd.v != null && pd.snap) { setPairs([...pairs, { u: pd.u, v: pd.v, x: pd.snap.x, y: pd.snap.y, name: pd.snap.name }]); setPending(null) }
    else setPending(pd)
  }
  const onImage = (e: React.MouseEvent<HTMLImageElement>) => {
    if (!img) return
    const r = e.currentTarget.getBoundingClientRect()
    addPair({ ...pending, u: Math.round((e.clientX - r.left) * img.w / r.width), v: Math.round((e.clientY - r.top) * img.h / r.height) })
  }
  // reprojection check: how far each clicked spot is from where the fitted pitch puts it
  const errs = H ? pairs.map(p => { const [u, v] = apply(H, p.x, p.y); return Math.hypot(u - p.u, v - p.v) }) : []
  const front = H && pairs.length ? Math.sign(apply(H, pairs[0].x, pairs[0].y)[2]) : 1
  const projected = H ? lines.map(l => l.map(([x, y]) => apply(H, x, y)).filter(p => p[2] * front > 0).map(p => `${p[0]},${p[1]}`).join(' ')) : []
  const ready = frames.every(x => x.pairs.length >= 4) && frames.length > 0

  const save = async () => {
    setBusy(true); setError('')
    try {
      const body = { pitch: autoSize ? 'auto' as const : size, frames: frames.map(x => ({ t: x.t, points: x.pairs.map(p => [p.x, p.y, p.u, p.v]) }) as CalibFrame) }
      setCal(await api.setCalibration(m.id, body))
    } catch (e) { setError(e instanceof Error ? e.message : String(e)) } finally { setBusy(false) }
  }

  const running = cal?.status === 'running'
  return (
    <dialog ref={dialog} className="modal calib" onClose={onClose} aria-labelledby="calib-title">
      <div className="modal-head">
        <h2 id="calib-title">Map the pitch</h2>
        <span className="ink-2 small">{m.title}</span>
        <button className="ghost close" onClick={() => dialog.current?.close()} aria-label="Close">×</button>
      </div>
      <div className="calib-body">
        {cal && cal.status !== 'ok' && !running && (
          <div className={`calib-banner ${cal.status}`}>
            {cal.status === 'missing' ? 'This match has no pitch map yet, so heat maps, the tactical view and xG are unavailable.'
              : `The pitch couldn't be followed for ${Math.round(cal.lost_share * 100)}% of the video. Adding points for those parts fixes it.`}
            {cal.status === 'missing' && cal.auto_report?.reason && <> Gegen tried to find it automatically, but {cal.auto_report.reason}.</>}
            {cal.job?.state === 'failed' && <> The last attempt failed: {cal.job.step}.</>}
          </div>
        )}
        {running ? (
          <div className="calib-running" role="status">
            <div className="spinner" aria-hidden />
            <div><b>Mapping the pitch…</b><p className="ink-2 small">{cal?.job?.step}. You can close this window; the match updates on its own when it's done.</p></div>
          </div>
        ) : <>
          <details className="calib-help" open={!cal?.landmarks}>
            <summary>What is this and how do I do it? <span className="muted small">(2 minutes)</span></summary>
            <p>To place players on the pitch, Gegen needs to know where the pitch is in the picture. You show it by matching a few spots:
              <b> click a spot on the video frame, then click the same spot on the pitch diagram</b>. Four spots are enough.</p>
            <img src="/calib_example.jpg" alt="Example: four numbered spots on a video frame and the same four spots on the pitch diagram" className="calib-example" />
            <ol className="small">
              <li><b>1</b> where the six-yard box meets the goal line (near side) → the same corner on the diagram</li>
              <li><b>2</b> the front corner of that six-yard box</li>
              <li><b>3</b> the front corner of the penalty box (near side)</li>
              <li><b>4</b> where the far side of the penalty box meets the goal line</li>
            </ol>
            <p className="small ink-2">Good spots are corners where lines meet, the ends of the penalty arc, and where the centre circle crosses the halfway line.
              Spread them out, not all along one line. If the camera turns between the two halves of the pitch, add a frame near each goal.</p>
          </details>

          <div className="calib-controls">
            <label className="check"><input type="checkbox" checked={autoSize} onChange={e => setAutoSize(e.target.checked)} />
              I don't know the pitch size: work it out from my spots</label>
            {autoSize
              ? <span className="muted small">Match each spot to its place on the diagram as if it were a full-size pitch (same names: box corners, halfway line, centre circle). Gegen measures the real size and markings, for any format.</span>
              : <>
                <label>Pitch size
                  <span className="size"><input type="number" min={45} max={120} step={0.5} value={L} onChange={e => setSize([Number(e.target.value), W])} aria-label="Pitch length in metres" /> ×
                    <input type="number" min={25} max={90} step={0.5} value={W} onChange={e => setSize([L, Number(e.target.value)])} aria-label="Pitch width in metres" /> m</span>
                </label>
                <span className="muted small">Standard 11-a-side is 105 × 68 with standard boxes. Small-sided pitches have smaller boxes: use the option above.</span>
              </>}
          </div>

          <div className="calib-frames" role="tablist" aria-label="Frames">
            {frames.map((x, i) => (
              <button key={i} role="tab" aria-selected={i === cur} onClick={() => { setCur(i); setPending(null); setImg(null) }}>
                Frame {i + 1} · {clock(x.t)} · {x.pairs.length}/4+ {x.pairs.length >= 4 ? '✓' : ''}
              </button>
            ))}
            {frames.length < 8 && <button className="ghost" onClick={() => { setFrames([...frames, { t: cal?.suggested[frames.length % 4] ?? 60, pairs: [] }]); setCur(frames.length); setImg(null) }}>+ Add a frame</button>}
            {frames.length > 1 && <button className="ghost" onClick={() => { setFrames(frames.filter((_, i) => i !== cur)); setCur(0); setImg(null) }}>Remove this frame</button>}
          </div>

          {f && <>
            <div className="calib-time">
              <span className="small ink-2">Choose a moment where lines are clearly visible:</span>
              <input type="range" min={0} max={Math.round(m.duration_min * 60)} step={1} value={f.t} aria-label="Frame time"
                     onChange={e => { setFrames(fs => fs.map((x, i) => i === cur ? { t: Number(e.target.value), pairs: [] } : x)); setImg(null); setPending(null) }} />
              <span className="num">{clock(f.t)}</span>
              {pairs.length > 0 && <span className="muted small">changing the time clears this frame's spots</span>}
            </div>
            <div className="calib-work">
              <div className="calib-image">
                <img src={api.frame(m.id, f.t)} alt={`Video frame at ${clock(f.t)}`} onClick={onImage} draggable={false}
                     onLoad={e => setImg({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
                {img && (
                  <svg viewBox={`0 0 ${img.w} ${img.h}`} className="calib-overlay" aria-hidden>
                    {projected.map((p, i) => p && <polyline key={i} points={p} fill="none" stroke="#ff3df0" strokeWidth={img.w / 500} opacity={0.85} />)}
                    {pairs.map((p, i) => (
                      <g key={i} transform={`translate(${p.u} ${p.v})`}>
                        <circle r={img.w / 90} fill="#000" stroke={errs[i] > 25 ? '#ef4444' : '#facc15'} strokeWidth={img.w / 400} />
                        <text y={img.w / 240} textAnchor="middle" fontSize={img.w / 75} fontWeight={700} fill="#fff">{i + 1}</text>
                      </g>
                    ))}
                    {pending?.u != null && <circle cx={pending.u} cy={pending.v} r={img.w / 110} fill="none" stroke="#fff" strokeWidth={img.w / 400} strokeDasharray={`${img.w / 300}`} />}
                  </svg>
                )}
              </div>
              <div className="calib-pitch">
                <svg viewBox={`-3 -3 ${L + 6} ${W + 6}`} aria-label="Pitch diagram: click the spot you clicked on the frame">
                  <rect x={-3} y={-3} width={L + 6} height={W + 6} fill="#1e5631" rx={1.5} />
                  {lines.map((l, i) => <polyline key={i} points={l.map(p => p.join(',')).join(' ')} fill="none" stroke="#e8e8e8" strokeWidth={0.35} />)}
                  {snaps.map(s => {
                    const used = pairs.findIndex(p => Math.hypot(p.x - s.x, p.y - s.y) < 0.01)
                    const picked = pending?.snap === s
                    return (
                      <g key={s.name} transform={`translate(${s.x} ${s.y})`} className="snap" role="button" tabIndex={0} aria-label={s.name}
                         onClick={() => addPair({ ...pending, snap: s })} onKeyDown={e => e.key === 'Enter' && addPair({ ...pending, snap: s })}
                         onMouseEnter={() => setHover(s.name)} onMouseLeave={() => setHover('')}>
                        <circle r={2.6} fill="transparent" />
                        <circle r={used >= 0 ? 1.6 : 1.0} fill={used >= 0 ? '#000' : picked ? '#fff' : '#facc15'} stroke={used >= 0 ? '#facc15' : '#000'} strokeWidth={0.3} />
                        {used >= 0 && <text y={0.6} textAnchor="middle" fontSize={1.6} fontWeight={700} fill="#fff">{used + 1}</text>}
                      </g>
                    )
                  })}
                </svg>
                <p className="small ink-2 calib-hint" aria-live="polite">
                  {hover || (pending?.u != null ? 'Now click the same spot on this diagram.' : pending?.snap ? `Now click "${pending.snap.name}" on the video frame.`
                    : pairs.length < 4 ? `Click a spot on the video frame (${pairs.length} of 4 done).` : 'Done: check the pink lines sit on the real markings, or add more spots.')}
                </p>
                <ol className="calib-pairs small">
                  {pairs.map((p, i) => (
                    <li key={i}><b>{i + 1}</b> {p.name}{errs[i] > 25 && <span className="bad"> doesn't fit the others: check it</span>}
                      <button className="ghost" onClick={() => setPairs(pairs.filter((_, j) => j !== i))} aria-label={`Remove spot ${i + 1}`}>×</button></li>
                  ))}
                </ol>
              </div>
            </div>
          </>}

          {error && <p className="error" role="alert">{error}</p>}
          <div className="calib-actions">
            <span className="small ink-2">{H ? 'Pink lines show where Gegen thinks the pitch is. If they sit on the real markings, save.' : 'At least 4 spots per frame.'}</span>
            <button className="primary" disabled={!ready || busy} onClick={save}>{busy ? 'Saving…' : 'Save and map the pitch'}</button>
          </div>
        </>}
      </div>
    </dialog>
  )
}
