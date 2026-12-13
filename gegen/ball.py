"""Ball path: pick one candidate (or none) per frame by dynamic programming (Viterbi).

Costs: a detection costs -log(conf); "no ball" costs NONE; moving costs MOVE per player-height travelled;
jumps faster than MAX_SPEED_H player-heights per second are impossible; (re)appearing costs APPEAR.
A false ball that shows up for one frame (a head, a penalty spot) has to pay APPEAR and break the
smooth path, so the real ball wins whenever it is visible.
"""
import numpy as np
import pandas as pd

NONE = 1.6           # cost of "ball not visible" in a frame: a candidate below ~0.2 confidence (boots, heads, the
                     # ref) only wins by continuing a path; 2.5 let them in (labelled Sunday/Rangers: 62/56% -> 70/65% right)
MOVE = 0.15          # per player-height of movement between consecutive frames
MAX_SPEED_H = 25.0   # player-heights per second (~45 m/s): faster than any shot
APPEAR = 0.5         # cost of switching from "no ball" to a detection
NEAR_FEET = 1.0      # candidates within this many player-heights of someone's feet...
NEAR_BONUS = 0.0


def path(dets, players):
    cands = dets[dets.kind.isin(["ball_cand", "ball"])].copy()
    if cands.empty:
        return cands.assign(kind="ball", id=-1, x=[], y=[])
    cands["x"] = (cands.x0 + cands.x1) / 2
    cands["y"] = (cands.y0 + cands.y1) / 2
    h_frame = (players.y1 - players.y0).groupby(players.frame).median()
    h_ref = float(h_frame.median()) if len(h_frame) else 50.0
    t_of = dets.groupby("frame").t.first()
    feet = {f: (g.x.values, g.y1.values, (g.y1 - g.y0).values) for f, g in players.groupby("frame")}

    def near_feet(f, g):
        if f not in feet:
            return np.zeros(len(g), bool)
        px, py, ph = feet[f]
        d = np.hypot(g.x.values[:, None] - px[None], g.y1.values[:, None] - py[None]) / ph[None]
        return d.min(1) < NEAR_FEET
    frames = np.array(sorted(dets.frame.unique()))
    by_frame = {f: g for f, g in cands.groupby("frame")}

    # Viterbi over states = [candidates..., none]
    prev_xy, prev_cost, back, choices = np.zeros((0, 2)), np.array([0.0]), [], []
    prev_t = None
    for f in frames:
        g = by_frame.get(f)
        xy = g[["x", "y"]].values if g is not None else np.zeros((0, 2))
        emit = np.r_[(-np.log(np.clip(g.conf.values, 1e-3, 1)) - NEAR_BONUS * near_feet(f, g)) if g is not None else [], NONE]
        t = t_of[f]
        dt = (t - prev_t) if prev_t is not None else 1.0
        h = h_frame.get(f, h_ref)
        n_prev, n_cur = len(prev_xy), len(xy)
        trans = np.full((n_prev + 1, n_cur + 1), 0.0)
        if n_prev and n_cur:
            d = np.linalg.norm(prev_xy[:, None] - xy[None], axis=2) / h
            trans[:n_prev, :n_cur] = np.where(d > MAX_SPEED_H * dt, np.inf, MOVE * d)
        trans[n_prev, :n_cur] = APPEAR  # none → ball
        total = prev_cost[:, None] + trans + emit[None]
        best_prev = total.argmin(0)
        prev_cost = total[best_prev, np.arange(n_cur + 1)]
        back.append(best_prev)
        choices.append(g.index.values if g is not None else np.array([], dtype=int))
        prev_xy, prev_t = xy, t

    # backtrack
    state, picked = int(np.argmin(prev_cost)), []
    for i in range(len(frames) - 1, -1, -1):
        idx = choices[i]
        if state < len(idx):
            picked.append(idx[state])
        state = int(back[i][state])
    balls = cands.loc[picked].assign(kind="ball", id=-1)
    return balls.sort_values("frame")


DECOY_SHARE = 0.03      # a 1 m pitch cell holding a ball candidate in more than this share of the match's seconds
                        # is a fixed object (spare ball behind the goal, penalty spot, advertising board)...
DECOY_KEEP_CONF = 0.5   # ...unless the detector is confident there
OFF_PITCH_M = 3.0       # candidates further outside the pitch than this...
OFF_STILL_S = 4         # ...sitting in one 1 m cell in this many seconds of a 10 s window are a spare ball; moving ones are the match
                        # ball in the air or in the net (a high ball lands 10-100 m out on the grass): dropping every
                        # off-pitch candidate lost the ball at shots (labelled Sunday/Rangers right 45/42% -> 82/74%)


def drop_decoys(dets, cam_df, C):
    """Remove ball candidates sitting on fixed pitch spots that look like a ball all match, and far off-pitch ones."""
    from .pitch import L, W, to_metres
    isb = dets.kind.isin(["ball_cand", "ball"]).values
    b = dets[isb]
    xy = to_metres(b.t.values, ((b.x0 + b.x1) / 2).values, ((b.y0 + b.y1) / 2).values, cam_df, C)
    c = pd.DataFrame(dict(cx=np.floor(xy[:, 0]), cy=np.floor(xy[:, 1]), sec=np.floor(b.t.values)), index=b.index).dropna()
    secs = c.groupby(["cx", "cy"]).sec.nunique()
    decoy = {(x + dx, y + dy) for x, y in secs[secs > DECOY_SHARE * (b.t.max() + 1)].index for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    on_decoy = pd.Series([k in decoy for k in zip(c.cx, c.cy)], index=c.index, dtype=bool).reindex(b.index, fill_value=False).values
    off = (xy[:, 0] < -OFF_PITCH_M) | (xy[:, 0] > L + OFF_PITCH_M) | (xy[:, 1] < -OFF_PITCH_M) | (xy[:, 1] > W + OFF_PITCH_M)
    cell_secs = c.groupby(["cx", "cy", c.sec // 10]).sec.transform("nunique").reindex(b.index, fill_value=0).values
    bad = (on_decoy & (b.conf.values < DECOY_KEEP_CONF)) | (off & (cell_secs >= OFF_STILL_S))
    return dets.drop(b.index[bad])
