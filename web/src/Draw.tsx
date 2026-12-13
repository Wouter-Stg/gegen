import { useCallback, useEffect, useState } from 'react'
import { api, clock, type DrawingRec, type Shape, type Tool } from './api'

// Telestration on the tactical board, saved per moment. Shapes are in pitch metres (the SVG's own units), so they
// stay put when the board is resized or goes full screen. A drawn moment shows from its time for its duration
// (20 s unless extended, up to the rest of the match); strokes made while it is on the board are added to it.
type Pt = [number, number]
export const COLORS: [string, string][] = [
  ['#ffffff', 'White'], ['#facc15', 'Yellow'], ['#ef4444', 'Red'], ['var(--team-0)', 'Team 1'], ['var(--team-1)', 'Team 2'],
]
const WIDTH = 0.55       // metres
const LEAD_S = 0.3       // a drawing appears this much before its moment
export const SPANS: [number, string][] = [[5, '5 s'], [10, '10 s'], [20, '20 s'], [30, '30 s'], [60, '1 min'], [120, '2 min'], [300, '5 min']]

export function useDrawing(matchId: number, endT: number) {
  const [scenes, setScenes] = useState<DrawingRec[]>([])
  const [show, setShowState] = useState(() => localStorage.getItem('showDrawings') !== 'off')
  const [tool, setTool] = useState<Tool>('arrow')
  const [color, setColor] = useState(COLORS[1][0])
  const [error, setError] = useState('')
  useEffect(() => { api.drawings(matchId).then(setScenes).catch(e => setError(String(e))) }, [matchId])
  const fail = (e: unknown) => setError(e instanceof Error ? e.message : String(e))
  const put = (d: DrawingRec) => setScenes(s => s.map(x => x.id === d.id ? d : x))

  const covers = (s: DrawingRec, t: number) => t >= s.t - LEAD_S && t <= s.t + s.duration
  const sceneAt = useCallback((t: number) =>   // the drawing on the board now (the most recent one if several)
    scenes.filter(s => covers(s, t)).sort((a, b) => b.t - a.t)[0], [scenes])
  const visibleAt = (t: number) => show ? scenes.filter(s => s.visible && covers(s, t)) : []
  const setDuration = (id: number, duration: number) => {
    const s = scenes.find(x => x.id === id)
    if (!s) return
    put({ ...s, duration })
    api.editDrawing(id, { duration }).then(put).catch(fail)
  }
  const untilEnd = (s: DrawingRec) => s.t + s.duration >= endT - 1

  const addShape = (shape: Shape, t: number) => {
    const s = sceneAt(t)
    if (s) {
      const next = { ...s, shapes: [...s.shapes, shape], visible: true }
      put(next)
      api.editDrawing(s.id, { shapes: next.shapes, visible: true }).then(put).catch(fail)
    } else {
      api.addDrawing(matchId, { t: Math.round(t * 100) / 100, shapes: [shape] })
        .then(d => setScenes(x => [...x, d].sort((a, b) => a.t - b.t))).catch(fail)
    }
  }
  const undo = (t: number) => {
    const s = sceneAt(t)
    if (!s) return
    if (s.shapes.length <= 1) return remove(s.id)
    const shapes = s.shapes.slice(0, -1)
    put({ ...s, shapes })
    api.editDrawing(s.id, { shapes }).then(put).catch(fail)
  }
  const remove = (id: number) => {
    setScenes(x => x.filter(s => s.id !== id))
    api.deleteDrawing(id).catch(fail)
  }
  const toggle = (id: number) => {
    const s = scenes.find(x => x.id === id)
    if (!s) return
    put({ ...s, visible: !s.visible })
    api.editDrawing(id, { visible: !s.visible }).then(put).catch(fail)
  }
  const setShow = (on: boolean) => { setShowState(on); localStorage.setItem('showDrawings', on ? 'on' : 'off') }
  return { scenes, show, setShow, tool, setTool, color, setColor, error, sceneAt, visibleAt, addShape, undo, remove, toggle, setDuration, untilEnd, endT }
}
export type Drawing = ReturnType<typeof useDrawing>

/** Pitch point under the pointer, from the SVG's own transform. */
function toPitch(e: React.PointerEvent<SVGElement>): Pt {
  const svg = (e.currentTarget as SVGElement).ownerSVGElement!
  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM()!.inverse())
  return [p.x, p.y]
}

function ShapeEl({ s }: { s: Shape }) {
  const common = { stroke: s.color, strokeWidth: WIDTH, fill: 'none', strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const }
  if (s.tool === 'pen') return <polyline points={s.pts.map(p => p.join(',')).join(' ')} {...common} />
  const [a, b] = [s.pts[0], s.pts[s.pts.length - 1]]
  if (s.tool === 'circle') {   // older drawings: dragged from the centre
    const r = Math.hypot(b[0] - a[0], b[1] - a[1])
    return <circle cx={a[0]} cy={a[1]} r={r} {...common} fill={s.color} fillOpacity={0.15} />
  }
  if (s.tool === 'ellipse' || s.tool === 'rect') {   // dragged corner to corner, like any drawing app
    const x = Math.min(a[0], b[0]), y = Math.min(a[1], b[1]), w = Math.abs(b[0] - a[0]), h = Math.abs(b[1] - a[1])
    return s.tool === 'rect'
      ? <rect x={x} y={y} width={w} height={h} rx={0.4} {...common} fill={s.color} fillOpacity={0.15} />
      : <ellipse cx={x + w / 2} cy={y + h / 2} rx={w / 2} ry={h / 2} {...common} fill={s.color} fillOpacity={0.15} />
  }
  if (s.tool === 'line') return <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} {...common} />
  // arrow: shaft plus a filled head sized in metres, pointing along the drag
  const ang = Math.atan2(b[1] - a[1], b[0] - a[0]), hl = 2.2, hw = 1.3
  const base: Pt = [b[0] - hl * Math.cos(ang), b[1] - hl * Math.sin(ang)]
  const left: Pt = [base[0] + hw * Math.sin(ang), base[1] - hw * Math.cos(ang)]
  const right: Pt = [base[0] - hw * Math.sin(ang), base[1] + hw * Math.cos(ang)]
  return (
    <g>
      <line x1={a[0]} y1={a[1]} x2={base[0]} y2={base[1]} {...common} />
      <polygon points={[b, left, right].map(p => p.join(',')).join(' ')} fill={s.color} stroke={s.color} strokeWidth={0.2} strokeLinejoin="round" />
    </g>
  )
}

/** Goes inside <PitchBase>: the saved shapes for this moment, plus the pointer surface while drawing. */
export function DrawLayer({ d, t, active, onStart }: { d: Drawing; t: number; active: boolean; onStart: () => void }) {
  const [cur, setCur] = useState<Shape | null>(null)
  const shown = d.visibleAt(t)
  const here = active ? d.sceneAt(t) : undefined   // while drawing, the moment being edited shows even if hidden
  const scenes = here && !shown.includes(here) ? [...shown, here] : shown
  return (
    <g className="draw-layer">
      {scenes.flatMap(s => s.shapes.map((sh, i) => <ShapeEl key={`${s.id}-${i}`} s={sh} />))}
      {cur && <ShapeEl s={cur} />}
      {active && (
        <rect x={-50} y={-50} width={400} height={300} fill="transparent" style={{ cursor: 'crosshair', touchAction: 'none' }}
              onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); onStart(); const p = toPitch(e); setCur({ tool: d.tool, color: d.color, pts: [p, p] }) }}
              onPointerMove={e => {
                if (!cur) return
                let p = toPitch(e)
                const a = cur.pts[0]
                if (e.shiftKey && (cur.tool === 'ellipse' || cur.tool === 'rect')) {   // Shift: perfect circle / square
                  const dx = p[0] - a[0], dy = p[1] - a[1], k = Math.max(Math.abs(dx), Math.abs(dy))
                  p = [a[0] + Math.sign(dx || 1) * k, a[1] + Math.sign(dy || 1) * k]
                }
                setCur({ ...cur, pts: cur.tool === 'pen' ? [...cur.pts, p] : [a, p] })
              }}
              onPointerUp={() => {
                if (cur) {
                  const [a, b] = [cur.pts[0], cur.pts[cur.pts.length - 1]]
                  const pts = cur.pts.map(p => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10] as Pt)
                  if (cur.tool === 'pen' ? cur.pts.length > 2 : Math.hypot(b[0] - a[0], b[1] - a[1]) > 0.8) d.addShape({ ...cur, pts }, t)
                }
                setCur(null)
              }} />
      )}
    </g>
  )
}

const TOOLS: [Tool, string, string][] = [
  ['arrow', '➚', 'Arrow'], ['pen', '✎', 'Pen'], ['line', '╱', 'Line'],
  ['ellipse', '◯', 'Circle / oval: drag corner to corner (Shift for a circle)'],
  ['rect', '▭', 'Rectangle: drag corner to corner (Shift for a square)'],
]

/** Tools on the left, saved moments at the bottom left. Ctrl+Z undoes the last stroke of this moment. */
export function DrawToolbar({ d, t, onSeek }: { d: Drawing; t: number; onSeek: (t: number) => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); d.undo(t) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })
  const here = d.sceneAt(t)
  return (
    <>
      <div className="draw-bar" role="toolbar" aria-label="Drawing tools">
        {TOOLS.map(([k, icon, label]) => (
          <button key={k} aria-pressed={d.tool === k} onClick={() => d.setTool(k)} title={label} aria-label={label}>{icon}</button>
        ))}
        <span className="sep" />
        {COLORS.map(([c, label]) => (
          <button key={label} className="swatch-btn" aria-pressed={d.color === c} onClick={() => d.setColor(c)} title={label} aria-label={`Colour ${label}`}>
            <i style={{ background: c }} />
          </button>
        ))}
        <span className="sep" />
        <button onClick={() => d.undo(t)} disabled={!here} title="Undo last stroke here (Ctrl+Z)" aria-label="Undo">↶</button>
        <button onClick={() => here && d.remove(here.id)} disabled={!here} title="Delete this moment's drawing" aria-label="Delete this drawing">✕</button>
      </div>
      <div className="moments" aria-label="Saved drawings">
        <b>Drawn moments</b>
        {!d.scenes.length && <span className="hint">Pause on a moment and draw: it's saved automatically.</span>}
        <ul>
          {d.scenes.map(s => (
            <li key={s.id} className={here?.id === s.id ? 'current' : ''}>
              <button className="ghost jump num" onClick={() => onSeek(s.t)} title="Jump to this moment">{clock(s.t)}</button>
              <select className="span" aria-label={`How long the drawing at ${clock(s.t)} stays`} title="How long it stays on the board"
                      value={d.untilEnd(s) ? 'end' : String(SPANS.find(([v]) => v === s.duration)?.[0] ?? s.duration)}
                      onChange={e => d.setDuration(s.id, e.target.value === 'end' ? Math.max(1, Math.ceil(d.endT - s.t) + 1) : Number(e.target.value))}>
                {SPANS.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
                {!SPANS.some(([v]) => v === s.duration) && !d.untilEnd(s) && <option value={s.duration}>{Math.round(s.duration)} s</option>}
                <option value="end">to the end</option>
              </select>
              <span className="count">{s.shapes.length} mark{s.shapes.length === 1 ? '' : 's'}</span>
              <button className="ghost" onClick={() => d.toggle(s.id)} aria-pressed={s.visible} title={s.visible ? 'Hide' : 'Show'}
                      aria-label={`${s.visible ? 'Hide' : 'Show'} drawing at ${clock(s.t)}`}>{s.visible ? '👁' : '⊘'}</button>
              <button className="ghost" onClick={() => d.remove(s.id)} aria-label={`Delete drawing at ${clock(s.t)}`} title="Delete">🗑</button>
            </li>
          ))}
        </ul>
        {d.error && <span className="err" role="alert">{d.error}</span>}
      </div>
    </>
  )
}
