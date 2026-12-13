import { useCallback, useEffect, useRef, useState, type RefObject } from 'react'
import { api, clock, type Match } from './api'
import { teamVar } from './Pitch'

type Draft = { t: number; outcome: string; side: number | null; role: number }
const NEAR_S = 10   // an existing shot of the same team this close is probably the same one
const SHOT_OUTCOMES: [string, string][] = [['on target / unclear', 'On target'], ['saved', 'Saved'], ['blocked', 'Blocked'], ['off target', 'Off target']]

/** Tag a shot or goal at the video's current moment: one click pauses and asks only for the team. Keys: S, G, Esc. */
export default function VideoTagger({ match: m, video, onChanged, onOpen }: {
  match: Match; video: RefObject<HTMLVideoElement | null>; onChanged: () => void; onOpen?: (open: boolean) => void
}) {
  const [draft, setDraft] = useState<Draft | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [last, setLast] = useState<{ id: number; text: string } | null>(null)
  const openRef = useRef(false)
  useEffect(() => { openRef.current = draft !== null; onOpen?.(draft !== null) }, [draft, onOpen])
  useEffect(() => { if (!last) return; const id = window.setTimeout(() => setLast(null), 8000); return () => window.clearTimeout(id) }, [last])

  const start = useCallback((goal: boolean) => {
    const v = video.current
    if (!v) return
    v.pause()
    setError(''); setLast(null)
    setDraft({ t: Math.round(v.currentTime * 10) / 10, outcome: goal ? 'goal' : 'on target / unclear', side: null, role: -1 })
  }, [video])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement
      if (e.ctrlKey || e.metaKey || e.altKey || el.closest('input, select, textarea, dialog[open]')) return
      if (e.key === 'g' || e.key === 'G') { e.preventDefault(); start(true) }
      else if (e.key === 's' || e.key === 'S') { e.preventDefault(); start(false) }
      else if (e.key === 'Escape' && openRef.current) { e.stopImmediatePropagation(); setDraft(null) }   // Esc closes the panel only
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [start])

  const goal = draft?.outcome === 'goal'
  const twin = draft && draft.side !== null ? m.shots.find(s => s.side === draft.side && s.review !== 'rejected'
    && Math.abs(s.t - draft.t) <= NEAR_S && (!goal || s.outcome === 'goal')) : undefined
  const nudge = (d: number) => draft && setDraft({ ...draft, t: Math.max(0, Math.round((draft.t + d) * 10) / 10) })
  const seek = (t: number) => { if (video.current) video.current.currentTime = t }

  const save = async () => {
    if (!draft || draft.side === null) return
    setBusy(true); setError('')
    try {
      const shot = await api.addShot(m.id, { t: draft.t, side: draft.side, role: draft.role, outcome: draft.outcome })
      setLast({ id: shot.id, text: `${draft.outcome === 'goal' ? 'Goal' : 'Shot'} for ${m.teams[draft.side].name} added at ${clock(draft.t)}` })
      setDraft(null)
      onChanged()
    } catch (e) { setError(e instanceof Error ? e.message : String(e)) } finally { setBusy(false) }
  }
  const undo = async () => {
    if (!last) return
    setBusy(true)
    try { await api.deleteShot(last.id); setLast(null); onChanged() } catch (e) { setError(String(e)) } finally { setBusy(false) }
  }

  return (
    <>
      {!draft && (
        <div className="tag-buttons" aria-label="Tag this moment">
          <button onClick={() => start(false)} aria-keyshortcuts="S" title="Tag a shot at this moment (S)">+ Shot <kbd>S</kbd></button>
          <button onClick={() => start(true)} aria-keyshortcuts="G" title="Tag a goal at this moment (G)">+ Goal <kbd>G</kbd></button>
        </div>
      )}

      {draft && (
        <form className="tag-panel" onSubmit={e => { e.preventDefault(); save() }} aria-label={draft.outcome === 'goal' ? 'Add a goal' : 'Add a shot'}>
          <div className="tag-row">
            <b>{draft.outcome === 'goal' ? 'Goal' : 'Shot'} at</b>
            <span className="time-nudge">
              <button type="button" className="icon" onClick={() => nudge(-1)} aria-label="One second earlier">−1s</button>
              <button type="button" className="ghost num" onClick={() => seek(draft.t)} title="Show this moment in the video">{clock(draft.t)}</button>
              <button type="button" className="icon" onClick={() => nudge(1)} aria-label="One second later">+1s</button>
            </span>
            <span className="spacer" />
            <button type="button" className="ghost" onClick={() => setDraft(null)}>Cancel <kbd>Esc</kbd></button>
          </div>

          <div className="tag-row" role="group" aria-label="Team">
            <span className="tag-label">Team</span>
            {m.teams.map(t => (
              <button key={t.side} type="button" className="team-pick" aria-pressed={draft.side === t.side}
                      onClick={() => setDraft({ ...draft, side: t.side, role: -1 })}>
                <i className="swatch" style={{ background: teamVar(t.side) }} />{t.name}
              </button>
            ))}
          </div>

          {draft.outcome !== 'goal' && (
            <div className="tag-row" role="group" aria-label="Outcome">
              <span className="tag-label">Outcome</span>
              <div className="seg">
                {SHOT_OUTCOMES.map(([v, label]) => (
                  <button key={v} type="button" aria-pressed={draft.outcome === v} onClick={() => setDraft({ ...draft, outcome: v })}>{label}</button>
                ))}
              </div>
            </div>
          )}

          <div className="tag-row">
            <span className="tag-label">Player</span>
            <select value={draft.role} disabled={draft.side === null} aria-label="Player (optional)"
                    onChange={e => setDraft({ ...draft, role: Number(e.target.value) })}>
              <option value={-1}>{draft.side === null ? 'Pick a team first' : 'Unknown player (optional)'}</option>
              {draft.side !== null && m.players.filter(p => p.side === draft.side).map(p =>
                <option key={p.id} value={p.role}>{(p.number != null ? `#${p.number} ` : '') + (p.name ?? p.position)}</option>)}
            </select>
            <span className="spacer" />
            <button className="primary" disabled={busy || draft.side === null}>
              {busy ? 'Adding…' : `Add ${goal ? 'goal' : 'shot'}${twin ? ' anyway' : ''}`}
            </button>
          </div>
          {twin && (
            <p className="warn small" role="status">
              {m.teams[twin.side].name} already has a {twin.outcome === 'goal' ? 'goal' : 'shot'} at {clock(twin.t)}, so this may count it twice.{' '}
              <button type="button" className="ghost" onClick={() => seek(Math.max(0, twin.t - 5))}>Watch it</button>
              {twin.review !== 'confirmed' && <> or <button type="button" className="ghost"
                onClick={() => api.reviewShot(twin.id, 'confirmed').then(() => { setDraft(null); onChanged() }).catch(e => setError(String(e)))}>
                confirm that one instead</button></>}
            </p>
          )}
        </form>
      )}

      {error && <p className="tag-error small" role="alert">{error}</p>}
      {last && !draft && (
        <div className="toast" role="status">
          <span className="status confirmed"><span className="ico" aria-hidden>✓</span></span>{last.text}
          <button className="ghost" onClick={undo} disabled={busy}>Undo</button>
          <button className="ghost icon" onClick={() => setLast(null)} aria-label="Dismiss">×</button>
        </div>
      )}
    </>
  )
}
