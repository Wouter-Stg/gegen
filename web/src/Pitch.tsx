import { useState, type ReactNode } from 'react'
import type { Player, Team } from './api'

// pitch metres, y = 0 at the far touchline (same as the pipeline): SVG units are metres.
// 105 x 68 by default; a match on a smaller pitch sets its own size (live bindings: importers see the change)
export let L = 105, W = 68
export const setPitch = ([l, w]: [number, number]) => { L = l; W = w }
export const teamVar = (side: number) => `var(--team-${side})`

/** Mirror a team that attacks right-to-left so every view shows it attacking left to right. */
export const flipXY = (flip: boolean, x: number, y: number): [number, number] => flip ? [L - x, W - y] : [x, y]

export function PitchBase({ children, label, pad = 2 }: { children?: ReactNode; label: string; pad?: number }) {
  const box = (atRight: boolean, depth: number, width: number) =>
    <rect x={atRight ? L - depth : 0} y={(W - width) / 2} width={depth} height={width} />
  return (
    <svg className="pitch" viewBox={`${-pad} ${-pad} ${L + 2 * pad} ${W + 2 * pad}`} role="img" aria-label={label}>
      <rect className="surface" x={-pad} y={-pad} width={L + 2 * pad} height={W + 2 * pad} rx={1.5} />
      <g className="lines">
        <rect x={0} y={0} width={L} height={W} />
        <line x1={L / 2} y1={0} x2={L / 2} y2={W} />
        <circle cx={L / 2} cy={W / 2} r={9.15} />
        {[false, true].map(r => (
          <g key={String(r)}>
            {box(r, 16.5, 40.32)}
            {box(r, 5.5, 18.32)}
            <rect x={r ? L : -1.2} y={W / 2 - 3.66} width={1.2} height={7.32} />
          </g>
        ))}
      </g>
      <circle className="spot" cx={L / 2} cy={W / 2} r={0.45} />
      <circle className="spot" cx={11} cy={W / 2} r={0.45} />
      <circle className="spot" cx={L - 11} cy={W / 2} r={0.45} />
      {children}
    </svg>
  )
}

export type Tip = { x: number; y: number; title: string; rows: [string, string][] } | null

/** Position a tooltip over the element that fired the event, relative to the wrapper. */
export function tipAt(e: { currentTarget: Element }, wrap: HTMLElement | null, title: string, rows: [string, string][]): Tip {
  const r = e.currentTarget.getBoundingClientRect(), w = wrap?.getBoundingClientRect()
  return w ? { x: r.left + r.width / 2 - w.left, y: r.top - w.top, title, rows } : null
}

export function Tooltip({ tip }: { tip: Tip }) {
  if (!tip) return null
  return (
    <div className="tooltip" style={{ left: tip.x, top: tip.y }} role="status">
      <b>{tip.title}</b>
      {tip.rows.map(([k, v]) => <div key={k} className="row"><span>{k}</span><span>{v}</span></div>)}
    </div>
  )
}

export const playerLabel = (p: Player) => p.name ?? p.position

type Spot = { x: number; y: number; text: string }
type Placed = { dx: number; dy: number; anchor: 'middle' | 'start' | 'end'; hide?: boolean }
/** Put each name below its dot, or above / beside it when that covers less of the dots and names already placed. */
export function placeLabels(spots: Spot[], r: number, size: number): Placed[] {
  const boxes: [number, number, number, number][] = spots.map(s => [s.x - r, s.y - r, s.x + r, s.y + r])   // the dots
  const overlap = (b: [number, number, number, number]) => boxes.reduce((sum, o) =>
    sum + Math.max(0, Math.min(b[2], o[2]) - Math.max(b[0], o[0])) * Math.max(0, Math.min(b[3], o[3]) - Math.max(b[1], o[1])), 0)
  return spots.map(s => {
    const w = s.text.length * size * 0.5, h = size
    const options: [Placed, [number, number, number, number]][] = [
      [{ dx: 0, dy: r + h * 1.5, anchor: 'middle' }, [s.x - w / 2, s.y + r + h * 0.6, s.x + w / 2, s.y + r + h * 1.6]],
      [{ dx: 0, dy: -r - h * 0.5, anchor: 'middle' }, [s.x - w / 2, s.y - r - h * 1.4, s.x + w / 2, s.y - r - h * 0.4]],
      [{ dx: r + 0.6, dy: h * 0.35, anchor: 'start' }, [s.x + r + 0.6, s.y - h / 2, s.x + r + 0.6 + w, s.y + h / 2]],
      [{ dx: -r - 0.6, dy: h * 0.35, anchor: 'end' }, [s.x - r - 0.6 - w, s.y - h / 2, s.x - r - 0.6, s.y + h / 2]],
    ]
    const [placed, box] = options.reduce((best, o) => overlap(o[1]) < overlap(best[1]) - 1e-6 ? o : best)   // least covered
    if (overlap(box) > 0.2 * w * h) return { ...placed, hide: true }   // no room: the tooltip still names him
    boxes.push(box)
    return placed
  })
}

/** Average positions. Each team attacks left to right unless both are shown (then the real halves). */
export function LineupPitch({ players, teams, flips, view, onPick }: {
  players: Player[]; teams: Team[]; flips: boolean[]; view: number; onPick: (p: Player) => void
}) {
  const [tip, setTip] = useState<Tip>(null)
  const [wrap, setWrap] = useState<HTMLDivElement | null>(null)
  const shown = players.filter(p => view === 2 || p.side === view)
  const r = view === 2 ? 2.1 : 2.6
  const xy = shown.map(p => view === 2 ? [p.x, p.y] : flipXY(flips[p.side], p.x, p.y))
  const labels = placeLabels(shown.map((p, i) => ({ x: xy[i][0], y: xy[i][1], text: playerLabel(p) })), r, 1.75)
  return (
    <div className="pitch-wrap" ref={setWrap} onMouseLeave={() => setTip(null)}>
      <PitchBase label={`Average positions, ${view === 2 ? 'both teams' : teams[view].name}`}>
        {shown.map((p, i) => {
          const [x, y] = xy[i], at = labels[i]
          const label = playerLabel(p)
          const show = (e: { currentTarget: Element }) => setTip(tipAt(e, wrap, `${label}${p.number != null ? ` · #${p.number}` : ''}`, [
            ['Team', teams[p.side].name], ['Position', p.position], ['Passes', `${p.stats.passes}/${p.stats.passes_attempted}`],
            ['Touches', String(p.stats.touches)], ['Distance', `${p.stats.distance_km} km`],
          ]))
          return (
            <g key={p.id} className="dot" transform={`translate(${x} ${y})`} tabIndex={0} role="button"
               aria-label={`${label}${p.number != null ? `, number ${p.number}` : ''}, ${teams[p.side].name}. Open player`}
               onClick={() => onPick(p)} onKeyDown={e => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), onPick(p))}
               onMouseEnter={show} onFocus={show} onBlur={() => setTip(null)}>
              <circle className="hit" r={r + 2.2} fill="transparent" />
              <circle r={r} fill={teamVar(p.side)} />
              <text className="dot-num" style={{ fill: `var(--on-team-${p.side})` }} y={r * 0.36} textAnchor="middle" fontSize={p.number != null ? r * 0.95 : r * 0.7}>
                {p.number ?? (p.role === 10 ? 'GK' : '')}
              </text>
              {!at.hide && <text className="dot-name" x={at.dx} y={at.dy} textAnchor={at.anchor} fontSize={1.75}>{label}</text>}
            </g>
          )
        })}
      </PitchBase>
      <Tooltip tip={tip} />
      {view !== 2 && <div className="dir">attacking direction →</div>}
    </div>
  )
}
