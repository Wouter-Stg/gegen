import { useState } from 'react'
import { api, clock, OUTCOMES, type Match, type Review, type Shot } from './api'

type Props = { match: Match; onChanged: () => void; onWatch: (t: number) => void; videoTime: () => number | null }
type Draft = { t: number; side: number; role: number; outcome: string }

function ShotForm({ m, draft, setDraft, videoTime, busy, label, onSave, onCancel }: {
  m: Match; draft: Draft; setDraft: (d: Draft) => void; videoTime: () => number | null; busy: boolean
  label: string; onSave: () => void; onCancel: () => void
}) {
  return (
    <form className="shot-form" onSubmit={e => { e.preventDefault(); onSave() }}>
      <label>Time
        <span className="time">
          <input className="num" value={clock(draft.t)} readOnly size={5} aria-describedby="time-help" />
          <button type="button" onClick={() => setDraft({ ...draft, t: Math.round(videoTime() ?? draft.t) })}>Use video time</button>
        </span>
      </label>
      <label>Team
        <select value={draft.side} onChange={e => setDraft({ ...draft, side: Number(e.target.value), role: -1 })}>
          {m.teams.map(t => <option key={t.side} value={t.side}>{t.name}</option>)}
        </select>
      </label>
      <label>Player
        <select value={draft.role} onChange={e => setDraft({ ...draft, role: Number(e.target.value) })}>
          <option value={-1}>Unknown player</option>
          {m.players.filter(p => p.side === draft.side).map(p =>
            <option key={p.id} value={p.role}>{(p.number != null ? `#${p.number} ` : '') + (p.name ?? p.position)}</option>)}
        </select>
      </label>
      <label>Outcome
        <select value={draft.outcome} onChange={e => setDraft({ ...draft, outcome: e.target.value })}>
          {OUTCOMES.map(o => <option key={o} value={o}>{o[0].toUpperCase() + o.slice(1)}</option>)}
        </select>
      </label>
      <button className="primary" disabled={busy}>{label}</button>
      <button type="button" className="ghost" onClick={onCancel}>Cancel</button>
      <span id="time-help" className="muted small" style={{ flexBasis: '100%' }}>Pause the video on the kick, then “Use video time”. Gegen finds where it was taken from, and the shooter if you leave it unknown.</span>
    </form>
  )
}

function Status({ s }: { s: Shot }) {
  if (s.review === 'confirmed') return <span className="status confirmed"><span className="ico" aria-hidden>✓</span>Confirmed</span>
  if (s.review === 'rejected') return <span className="status rejected"><span className="ico" aria-hidden>✕</span>Rejected</span>
  return <span className="status open"><span className="ico" aria-hidden />To review</span>
}

export default function ShotsPanel({ match: m, onChanged, onWatch, videoTime }: Props) {
  const [onlyOpen, setOnlyOpen] = useState(false)
  const [adding, setAdding] = useState<Draft | null>(null)
  const [editing, setEditing] = useState<{ id: number; draft: Draft } | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const who = (s: Shot) => {
    const p = m.players.find(p => p.side === s.side && p.role === s.role)
    return p ? (p.number != null ? `#${p.number} ` : '') + (p.name ?? p.position) : 'Unknown player'
  }
  const run = async (f: () => Promise<unknown>) => {
    setBusy(true); setError('')
    try { await f(); onChanged() } catch (e) { setError(e instanceof Error ? e.message : String(e)) } finally { setBusy(false) }
  }
  const review = (s: Shot, r: Review) => run(() => api.reviewShot(s.id, s.review === r ? null : r))   // click again to clear
  const reviewed = m.shots.filter(s => s.review !== null).length
  const shown = onlyOpen ? m.shots.filter(s => s.review === null) : m.shots

  return (
    <section aria-label="Shot review">
      <div className="review-bar">
        <div className="progress">
          <div className="meter" role="progressbar" aria-valuemin={0} aria-valuemax={m.shots.length} aria-valuenow={reviewed}
               aria-label="Shots reviewed"><i style={{ width: `${m.shots.length ? (100 * reviewed) / m.shots.length : 0}%` }} /></div>
          <span className="num">{reviewed} of {m.shots.length} reviewed</span>
        </div>
        <label className="small ink-2"><input type="checkbox" checked={onlyOpen} onChange={e => setOnlyOpen(e.target.checked)} /> Only unreviewed</label>
        <span className="spacer" />
        <button className="primary" disabled={busy || adding !== null}
                onClick={() => { setEditing(null); setAdding({ t: Math.round(videoTime() ?? 0), side: 0, role: -1, outcome: 'off target' }) }}>
          + Add missed shot
        </button>
      </div>
      <div className="hint">The detector finds most shots but not all. Watch each one, then confirm or reject it, or edit
        its time, player or outcome. Rejected shots leave the totals and the score.</div>
      {error && <p className="error small" role="alert" style={{ padding: '8px 16px', margin: 0 }}>{error}</p>}

      {adding && (
        <ShotForm m={m} draft={adding} setDraft={setAdding} videoTime={videoTime} busy={busy} label="Add shot"
                  onSave={() => run(async () => { await api.addShot(m.id, adding); setAdding(null) })} onCancel={() => setAdding(null)} />
      )}

      <div className="table-scroll">
      <table className="shots-table">
        <thead><tr><th>Time</th><th>Team</th><th>Player</th><th>Outcome</th><th>xG</th><th>Status</th><th><span className="sr-only">Actions</span></th></tr></thead>
        <tbody>
          {shown.map(s => editing?.id === s.id ? (
            <tr key={s.id}>
              <td colSpan={7} style={{ padding: 0 }}>
                <ShotForm m={m} draft={editing.draft} setDraft={d => setEditing({ id: s.id, draft: d })} videoTime={videoTime} busy={busy}
                          label="Save changes" onCancel={() => setEditing(null)}
                          onSave={() => run(async () => {
                            const d = editing.draft   // send only what changed, so an unchanged save isn't marked edited
                            const changed = Object.fromEntries(Object.entries(d).filter(([k, v]) => s[k as keyof Draft] !== v))
                            if (Object.keys(changed).length) await api.editShot(s.id, changed)
                            setEditing(null)
                          })} />
              </td>
            </tr>
          ) : (
            <tr key={s.id} className={s.review ?? 'open'}>
              <td className="num dim">{clock(s.t)}</td>
              <td className="dim"><span style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
                <i className="swatch" style={{ background: `var(--team-${s.side})` }} />{m.teams[s.side].name}</span></td>
              <td className="dim">{who(s)}{s.source === 'human' && <span className="tag">added</span>}{s.edited && <span className="tag">edited</span>}</td>
              <td className={`dim ${s.outcome === 'goal' ? 'outcome-goal' : ''}`}>{s.outcome === 'goal' ? 'Goal' : s.outcome[0].toUpperCase() + s.outcome.slice(1)}</td>
              <td className="num dim">{s.xg == null || s.edited || s.source === 'human' ? '–' : s.xg.toFixed(2)}</td>
              <td><Status s={s} /></td>
              <td>
                <div className="actions">
                  <button onClick={() => onWatch(s.t)}>▶ Watch</button>
                  <button className="icon ok" aria-pressed={s.review === 'confirmed'} aria-label={`Confirm shot at ${clock(s.t)}`} title="Real shot"
                          disabled={busy} onClick={() => review(s, 'confirmed')}>✓</button>
                  <button className="icon no" aria-pressed={s.review === 'rejected'} aria-label={`Reject shot at ${clock(s.t)}`} title="Not a shot"
                          disabled={busy} onClick={() => review(s, 'rejected')}>✕</button>
                  <button className="ghost" aria-label={`Edit shot at ${clock(s.t)}`} disabled={busy}
                          onClick={() => { setAdding(null); setEditing({ id: s.id, draft: { t: s.t, side: s.side, role: s.role, outcome: s.outcome } }) }}>Edit</button>
                  {s.edited &&
                    <button className="ghost" aria-label={`Undo edits of shot at ${clock(s.t)}`} title="Back to what the detector found" disabled={busy}
                            onClick={() => run(() => api.editShot(s.id, { reset: true }))}>Reset</button>}
                  {s.source === 'human' &&
                    <button className="ghost" aria-label={`Delete added shot at ${clock(s.t)}`} disabled={busy} onClick={() => run(() => api.deleteShot(s.id))}>Delete</button>}
                </div>
              </td>
            </tr>
          ))}
          {!shown.length && <tr><td colSpan={7} className="empty">{onlyOpen ? 'All shots reviewed.' : 'No shots detected.'}</td></tr>}
        </tbody>
      </table>
      </div>
    </section>
  )
}
