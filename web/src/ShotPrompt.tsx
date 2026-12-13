import { useEffect, useRef, useState } from 'react'
import { api, clock, type Match, type Shot } from './api'
import { teamVar } from './Pitch'

/** Asks "real shot / goal?" over the video for a detected shot nobody has reviewed yet. Keys: Y yes, N no,
 *  R watch again, Esc later. Runs in the capture phase so its keys win over the player's own shortcuts. */
export default function ShotPrompt({ match: m, shot, onDone, onRewatch, onLater, onStopAsking }: {
  match: Match; shot: Shot; onDone: () => void; onRewatch: () => void; onLater: () => void; onStopAsking: () => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const goal = shot.outcome === 'goal'
  const p = m.players.find(x => x.side === shot.side && x.role === shot.role)
  const who = p ? (p.number != null ? `#${p.number} ` : '') + (p.name ?? p.position) : 'unknown player'

  const answer = async (review: 'confirmed' | 'rejected') => {
    setBusy(true); setError('')
    try { await api.reviewShot(shot.id, review); onDone() } catch (e) { setError(e instanceof Error ? e.message : String(e)); setBusy(false) }
  }
  const handlers = useRef({ answer, onRewatch, onLater })
  handlers.current = { answer, onRewatch, onLater }
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return
      if (e.target instanceof HTMLElement && e.target.closest('input, select, textarea, dialog[open]')) return
      const k = e.key.toLowerCase(), h = handlers.current
      if (k === 'y') h.answer('confirmed')
      else if (k === 'n') h.answer('rejected')
      else if (k === 'r') h.onRewatch()
      else if (k === 'escape') h.onLater()
      else return
      e.preventDefault(); e.stopImmediatePropagation()
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [])

  return (
    <div className="shot-prompt" role="alertdialog" aria-labelledby="sp-title" aria-describedby="sp-desc">
      <div className="sp-head">
        <i className="swatch" style={{ background: teamVar(shot.side) }} />
        <b id="sp-title">Was this a {goal ? 'goal' : 'shot'}?</b>
        <span className="sp-meta num">{clock(shot.t)}</span>
      </div>
      <p id="sp-desc" className="sp-desc">
        The detector found a {goal ? 'goal' : `shot (${shot.outcome})`} by {m.teams[shot.side].name}, {who}. Nobody has checked it yet.
      </p>
      <div className="sp-actions">
        <button className="sp-yes" disabled={busy} onClick={() => answer('confirmed')}>✓ Yes <kbd>Y</kbd></button>
        <button className="sp-no" disabled={busy} onClick={() => answer('rejected')}>✕ No <kbd>N</kbd></button>
        <button disabled={busy} onClick={onRewatch}>↺ Watch again <kbd>R</kbd></button>
        <button className="ghost" disabled={busy} onClick={onLater}>Later <kbd>Esc</kbd></button>
      </div>
      {error && <p className="sp-error" role="alert">{error}</p>}
      <button className="sp-stop" onClick={onStopAsking}>Stop asking while I watch</button>
    </div>
  )
}
