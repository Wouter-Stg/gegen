import { useEffect, useState } from 'react'
import { api, type Match, type MatchSummary } from './api'
import { teamVar } from './Pitch'

const ROWS: [string, string][] = [
  ['goals', 'Goals'], ['possession_pct', 'Possession %'], ['shots', 'Shots'], ['shots_on_target', 'Shots on target'],
  ['passes', 'Completed passes'], ['pass_completion_pct', 'Pass completion %'], ['final_third_entries', 'Passes into final third'],
  ['passes_into_box', 'Passes into the box'], ['turnovers', 'Ball lost'],
]
const sameTeams = (a: string[], b: string[]) => [...a].sort().join('|') === [...b].sort().join('|')

/** Other analyses of the same match (e.g. "· new ball detector"), stat by stat next to this one. */
export default function Compare({ m }: { m: Match }) {
  const [others, setOthers] = useState<MatchSummary[]>([])
  const [pick, setPick] = useState<number | null>(null)
  const [o, setO] = useState<Match | null>(null)
  useEffect(() => {
    api.matches().then(list => {
      const sib = list.filter(x => x.id !== m.id && sameTeams(x.teams.map(t => t.name), m.teams.map(t => t.name)))
      setOthers(sib); setPick(sib[0]?.id ?? null)
    }).catch(() => {})
  }, [m.id, m.teams])
  useEffect(() => { setO(null); if (pick !== null) api.match(pick).then(setO).catch(() => {}) }, [pick])
  if (!others.length) return null
  const other = (side: number) => o?.teams.find(t => t.name === m.teams[side].name)
  return (
    <div className="versions">
      <div className="map-head">
        <h2>Compare with another analysis</h2>
        <select value={pick ?? ''} onChange={e => setPick(Number(e.target.value))} aria-label="Analysis to compare with">
          {others.map(x => <option key={x.id} value={x.id}>{x.title}</option>)}
        </select>
      </div>
      {!o ? <p className="muted small">Loading…</p> : (
        <table>
          <thead>
            <tr><th />{m.teams.map(t => <th key={t.side} colSpan={2}><i className="swatch" style={{ background: teamVar(t.side) }} />{t.name}</th>)}</tr>
            <tr><th />{m.teams.map(t => [<th key={`a${t.side}`}>this</th>, <th key={`b${t.side}`}>other</th>])}</tr>
          </thead>
          <tbody>
            {ROWS.filter(([k]) => k in m.teams[0].stats).map(([k, label]) => (
              <tr key={k}>
                <td className="lbl">{label}</td>
                {m.teams.map(t => {
                  const a = t.stats[k], b = other(t.side)?.stats[k]
                  return [<td key={`a${t.side}`}>{String(a ?? '–')}</td>,
                          <td key={`b${t.side}`} className={String(a) !== String(b) ? 'diff' : 'ink-2'}>{String(b ?? '–')}</td>]
                })}
              </tr>
            ))}
            <tr>
              <td className="lbl">Shots you reviewed</td>
              {m.teams.map(t => {
                const n = (x: Match, side?: number) => x.shots.filter(s => s.side === side && s.review).length
                return [<td key={`a${t.side}`}>{n(m, t.side)}</td>, <td key={`b${t.side}`} className="ink-2">{n(o, other(t.side)?.side)}</td>]
              })}
            </tr>
          </tbody>
        </table>
      )}
      <p className="muted small" style={{ marginBottom: 0 }}>Highlighted: the other analysis differs. Open it from the match list to watch its video.</p>
    </div>
  )
}
