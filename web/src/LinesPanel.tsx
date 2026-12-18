import { useEffect, useMemo, useState } from 'react'
import { api, clock, type LineMetricsResponse, type Match } from './api'
import { teamVar } from './Pitch'

type Phase = 'all' | 'with_ball' | 'without_ball'
type MetricKey = 'def_mid' | 'mid_att' | 'def_att' | 'att_w' | 'def_w'

const METRIC_META: Record<MetricKey, { label: string; threshold?: number }> = {
  def_mid: { label: 'Defense ↔ Midfield', threshold: 15 },
  mid_att: { label: 'Midfield ↔ Attack', threshold: 18 },
  def_att: { label: 'Block length (D ↔ A)' },
  att_w: { label: 'Attack width' },
  def_w: { label: 'Defense width' },
}

const fmt = (v: number | null | undefined, unit = 'm') => (v == null ? '—' : `${v.toFixed(1)} ${unit}`)

export default function LinesPanel({ match: m, onWatch }: { match: Match; onWatch: (t: number) => void }) {
  const [f0, setF0] = useState('auto')
  const [f1, setF1] = useState('auto')
  const [phase, setPhase] = useState<Phase>('all')
  const [metric, setMetric] = useState<MetricKey>('def_mid')
  const [data, setData] = useState<LineMetricsResponse | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)

  useEffect(() => {
    let alive = true
    setErr(null)
    api.lines(m.id, f0, f1)
      .then(res => { if (alive) setData(res) })
      .catch(e => { if (alive) setErr(String(e?.message || e)) })
    return () => { alive = false }
  }, [m.id, f0, f1])

  const timeline = data?.timeline ?? []
  const maxVal = useMemo(() => {
    let mx = METRIC_META[metric].threshold ? METRIC_META[metric].threshold! + 8 : 30
    for (const pt of timeline) {
      const a = pt[`t0_${metric}` as keyof typeof pt] as number | undefined
      const b = pt[`t1_${metric}` as keyof typeof pt] as number | undefined
      if (a != null && a > mx) mx = a
      if (b != null && b > mx) mx = b
    }
    return Math.ceil(mx / 5) * 5
  }, [timeline, metric])

  if (err) return <p className="sub">Line distances unavailable: {err}</p>
  if (!data) return <p className="sub">Calculating line distances…</p>

  const t0 = data.teams['0'][phase]
  const t1 = data.teams['1'][phase]
  const forms = data.available_formations

  const svgW = 720, svgH = 150, padL = 34, padR = 12, padT = 12, padB = 22
  const pw = svgW - padL - padR, ph = svgH - padT - padB
  const maxT = timeline.length ? Math.max(timeline[timeline.length - 1].t, m.duration_min * 60, 1) : 1
  const toX = (t: number) => padL + (t / maxT) * pw
  const toY = (v: number) => padT + ph - (Math.min(v, maxVal) / maxVal) * ph

  const buildPath = (team: 0 | 1) => {
    const key = `t${team}_${metric}` as const
    let d = ''
    let penDown = false
    for (const pt of timeline) {
      const v = pt[key]
      if (v == null) { penDown = false; continue }
      d += `${penDown ? 'L' : 'M'}${toX(pt.t).toFixed(1)},${toY(v).toFixed(1)} `
      penDown = true
    }
    return d
  }

  const hoverPt = hoverIdx != null ? timeline[hoverIdx] : null
  const thresh = METRIC_META[metric].threshold

  const gapRow = (label: string, a: typeof t0.def_mid, b: typeof t1.def_mid, lim?: number) => (
    <tr key={label} style={{ borderBottom: '1px solid var(--line)' }}>
      <td style={{ padding: '7px 6px', color: 'var(--ink-2)', fontSize: 13 }}>{label}</td>
      <td style={{ padding: '7px 6px', textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}>
        <strong>{fmt(a.mean)}</strong>
        {a.p90 != null && <span className="sub" style={{ marginLeft: 6 }}>p90 {a.p90.toFixed(1)}</span>}
        {lim != null && a.gap_pct != null && (
          <span style={{ marginLeft: 8, fontSize: 11, color: a.gap_pct > 25 ? '#f59e0b' : 'var(--muted)' }}>
            ({a.gap_pct.toFixed(0)}% &gt;{lim}m)
          </span>
        )}
      </td>
      <td style={{ padding: '7px 6px', textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}>
        <strong>{fmt(b.mean)}</strong>
        {b.p90 != null && <span className="sub" style={{ marginLeft: 6 }}>p90 {b.p90.toFixed(1)}</span>}
        {lim != null && b.gap_pct != null && (
          <span style={{ marginLeft: 8, fontSize: 11, color: b.gap_pct > 25 ? '#f59e0b' : 'var(--muted)' }}>
            ({b.gap_pct.toFixed(0)}% &gt;{lim}m)
          </span>
        )}
      </td>
    </tr>
  )

  const lineRow = (label: string, key: 'attack' | 'midfield' | 'defense') => {
    const a = t0.lines[key], b = t1.lines[key]
    return (
      <tr key={key} style={{ borderBottom: '1px solid var(--line)' }}>
        <td style={{ padding: '7px 6px', color: 'var(--ink-2)', fontSize: 13 }}>{label}</td>
        <td style={{ padding: '7px 6px', textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}>
          <strong>{fmt(a.width_m)}</strong>
          <span className="sub" style={{ marginLeft: 6 }}>
            gap {fmt(a.avg_spacing_m)} / max {fmt(a.max_spacing_m)}
          </span>
        </td>
        <td style={{ padding: '7px 6px', textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}>
          <strong>{fmt(b.width_m)}</strong>
          <span className="sub" style={{ marginLeft: 6 }}>
            gap {fmt(b.avg_spacing_m)} / max {fmt(b.max_spacing_m)}
          </span>
        </td>
      </tr>
    )
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Controls */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center', justifyContent: 'space-between' }}>
        <div className="seg" role="tablist" aria-label="Possession phase">
          {([['all', 'All'], ['with_ball', 'With ball'], ['without_ball', 'Without ball']] as const).map(([k, lbl]) => (
            <button key={k} role="tab" aria-selected={phase === k} onClick={() => setPhase(k)}>{lbl}</button>
          ))}
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center', fontSize: 12 }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
            <i className="swatch" style={{ background: teamVar(0) }} />
            <span>{m.teams[0].name}:</span>
            <select value={f0} onChange={e => setF0(e.target.value)}
                    style={{ background: 'var(--bg-2, #111)', color: 'var(--ink)', border: '1px solid var(--line)', borderRadius: 6, padding: '3px 6px', fontSize: 12 }}>
              {forms.map(f => <option key={f} value={f}>{f === 'auto' ? 'Auto (3 lines)' : f}</option>)}
            </select>
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
            <i className="swatch" style={{ background: teamVar(1) }} />
            <span>{m.teams[1].name}:</span>
            <select value={f1} onChange={e => setF1(e.target.value)}
                    style={{ background: 'var(--bg-2, #111)', color: 'var(--ink)', border: '1px solid var(--line)', borderRadius: 6, padding: '3px 6px', fontSize: 12 }}>
              {forms.map(f => <option key={f} value={f}>{f === 'auto' ? 'Auto (3 lines)' : f}</option>)}
            </select>
          </label>
        </div>
      </div>

      {/* Summary table */}
      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
          <thead>
            <tr style={{ borderBottom: '1px solid var(--line)', color: 'var(--muted)', fontSize: 12 }}>
              <th style={{ textAlign: 'left', padding: '5px 6px', fontWeight: 500 }}>Metric</th>
              <th style={{ textAlign: 'right', padding: '5px 6px', fontWeight: 600 }}>
                <i className="swatch" style={{ background: teamVar(0), marginRight: 5 }} />{m.teams[0].name} ({t0.frames} fr)
              </th>
              <th style={{ textAlign: 'right', padding: '5px 6px', fontWeight: 600 }}>
                <i className="swatch" style={{ background: teamVar(1), marginRight: 5 }} />{m.teams[1].name} ({t1.frames} fr)
              </th>
            </tr>
          </thead>
          <tbody>
            {gapRow('Defense ↔ Midfield', t0.def_mid, t1.def_mid, data.thresholds.def_mid_m)}
            {gapRow('Midfield ↔ Attack', t0.mid_att, t1.mid_att, data.thresholds.mid_att_m)}
            {gapRow('Block length (D ↔ A)', t0.def_att, t1.def_att)}
            {lineRow('Attack line (width · neighbor gap)', 'attack')}
            {lineRow('Midfield line (width · neighbor gap)', 'midfield')}
            {lineRow('Defense line (width · neighbor gap)', 'defense')}
          </tbody>
        </table>
      </div>

      {/* Clickable timeline */}
      {timeline.length > 1 && (
        <div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
            <div className="seg" role="tablist" aria-label="Timeline metric">
              {(Object.keys(METRIC_META) as MetricKey[]).map(k => (
                <button key={k} role="tab" aria-selected={metric === k} onClick={() => setMetric(k)}>{METRIC_META[k].label}</button>
              ))}
            </div>
            <span className="sub">
              {hoverPt
                ? `${clock(hoverPt.t)} · ${m.teams[0].name}: ${fmt(hoverPt[`t0_${metric}`])} · ${m.teams[1].name}: ${fmt(hoverPt[`t1_${metric}`])}`
                : 'Click anywhere on the chart to jump video to that moment'}
            </span>
          </div>
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            style={{ width: '100%', height: 'auto', display: 'block', cursor: 'pointer', background: 'rgba(0,0,0,0.18)', borderRadius: 8 }}
            onMouseMove={e => {
              const rect = e.currentTarget.getBoundingClientRect()
              const rx = ((e.clientX - rect.left) / rect.width) * svgW
              const tGuess = Math.max(0, Math.min(maxT, ((rx - padL) / pw) * maxT))
              let best = 0, bestD = Infinity
              for (let i = 0; i < timeline.length; i++) {
                const d = Math.abs(timeline[i].t - tGuess)
                if (d < bestD) { bestD = d; best = i }
              }
              setHoverIdx(best)
            }}
            onMouseLeave={() => setHoverIdx(null)}
            onClick={() => { if (hoverPt) onWatch(hoverPt.t) }}
          >
            {[0, 0.5, 1].map(f => {
              const v = Math.round(maxVal * f), y = toY(v)
              return (
                <g key={f}>
                  <line x1={padL} x2={svgW - padR} y1={y} y2={y} stroke="var(--line)" strokeWidth={0.8} />
                  <text x={padL - 5} y={y + 3} textAnchor="end" fontSize={10} fill="var(--muted)">{v}m</text>
                </g>
              )
            })}
            {thresh != null && (
              <g>
                <line x1={padL} x2={svgW - padR} y1={toY(thresh)} y2={toY(thresh)} stroke="#f59e0b" strokeDasharray="4 4" strokeWidth={1.1} opacity={0.8} />
                <text x={svgW - padR - 4} y={toY(thresh) - 3} textAnchor="end" fontSize={9.5} fill="#f59e0b">gap {thresh}m</text>
              </g>
            )}
            <path d={buildPath(0)} fill="none" stroke={teamVar(0)} strokeWidth={1.8} opacity={0.9} />
            <path d={buildPath(1)} fill="none" stroke={teamVar(1)} strokeWidth={1.8} opacity={0.9} />
            {hoverPt && (
              <line x1={toX(hoverPt.t)} x2={toX(hoverPt.t)} y1={padT} y2={svgH - padB} stroke="var(--ink-2)" strokeDasharray="2 2" strokeWidth={1} />
            )}
            {[0, 0.25, 0.5, 0.75, 1].map(f => {
              const t = maxT * f
              return <text key={f} x={toX(t)} y={svgH - 6} textAnchor="middle" fontSize={10} fill="var(--muted)">{clock(t)}</text>
            })}
          </svg>
        </div>
      )}
    </div>
  )
}
