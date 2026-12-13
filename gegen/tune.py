"""Fast tuning loop: load cached detections + tracks once, re-run the cheap stages with different settings,
score each against StatsBomb in a time window. No GPU, no video decoding.

Usage: python -m gegen.tune RUN_DIR STATSBOMB.json --offset 6.75 [--from-min 0 --to-min 20]
Edit GRID below to sweep settings.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import ball, benchmark as B, events as E, goals as G


POSS_DEAD = True
KEEP_IN_POSS = True
_CAM = None   # (camera track, centre) when the run folder has a pitch calibration


def prepare(run):
    global _CAM
    _CAM = (pd.read_parquet(run / "camera.parquet"), np.load(run / "camera_C.npy")) if (run / "camera.parquet").exists() else None
    dets = pd.read_parquet(run / "detections.parquet")
    players = pd.read_parquet(run / "players_tracked.parquet").assign(kind="player")
    players, centers = E.assign_teams(players)
    players = E.stitch(players)
    return dets, players, centers


def with_ball(dets, players):
    df = pd.concat([players, ball.path(dets, players)], ignore_index=True).sort_values(["frame", "kind"]).reset_index(drop=True)
    df["team"] = df.team.fillna(-1).astype(int)
    df = E.assign_keepers(df)
    if _CAM is not None:
        from . import pitch as P
        df = P.add_pitch(df, *_CAM)
    return df


def score(df, centers, sb, offset, lo, hi, light="France", dark="Spain"):
    sb_pass, sb_shot, sb_pos, sb_turn = sb
    import cv2
    lum = [cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_Lab2BGR)[0, 0].mean() for c in centers]
    name = {int(np.argmax(lum)): light, int(np.argmin(lum)): dark}
    segs = E.touches(df)
    goals = G.goals(G.kickoffs(df), segs, df)
    segs = E.live(segs, goals, df)
    ev = E.events(segs)
    dead = E.dead_intervals(goals, df) if POSS_DEAD else ()
    poss = E.possession_by_shape(df, dead) if "px" in df else E.possession_timeline(segs, df.t.max(), dead)
    if "px" in df and KEEP_IN_POSS:
        ev = E.keep_in_possession(ev, df)
    win = lambda d, col="t": d[(d[col] >= lo) & (d[col] < hi)]
    sbp, sbt, sbg = win(sb_pass), win(sb_turn), win(sb_shot[sb_shot.outcome == "Goal"])
    off_at = B.fit_offsets(ev[ev.kind == "pass"].t.values, sb_pass[sb_pass.complete].t.values) if offset is None else (lambda t: offset)
    ev = win(ev.assign(mt=ev.t - off_at(ev.t.values), tn=ev.team.map(name)), "mt")
    out = {}
    for team in (dark, light):
        ours = ev[(ev.kind == "pass") & (ev.tn == team)]
        truth = sbp[sbp.complete & (sbp.team == team)]
        lost = ev[(ev.kind == "turnover") & (ev.tn == team)]
        out[f"passes_{team}"] = (len(ours), len(truth))
        out[f"compl_{team}"] = (round(100 * len(ours) / max(len(ours) + len(lost), 1)), round(100 * sbp[sbp.team == team].complete.mean()))
    allp = ev[ev.kind == "pass"]
    hits = B.match(allp.mt.values, sbp[sbp.complete], B.PASS_TOL_S)
    out["pass_P"], out["pass_R"] = B.pr(hits, len(allp), int(sbp.complete.sum()))
    tv = ev[ev.kind == "turnover"]
    th = B.match(tv.mt.values, sbt, B.PASS_TOL_S * 2)
    out["turn_P"], out["turn_R"] = B.pr(th, len(tv), len(sbt))
    p = poss.assign(t0=poss.t0 - off_at(poss.t0.values), t1=poss.t1 - off_at(poss.t0.values))
    p = p.assign(d=(p.t1.clip(upper=hi) - p.t0.clip(lower=lo)).clip(lower=0))
    ps = p.groupby(p.team.map(name)).d.sum()
    sp = win(sb_pos).groupby("team").dt.sum()
    out["poss_" + dark] = (round(100 * ps.get(dark, 0) / max(ps.sum(), 1e-9)), round(100 * sp.get(dark, 0) / max(sp.sum(), 1e-9)))
    gm = pd.DataFrame(dict(t=[g["t"] - float(off_at([g["t"]])[0]) for g in goals]))
    gm = win(gm)
    out["goals"] = (B.match(gm.t.values, sbg, B.GOAL_TOL_S), len(gm), len(sbg))
    return out


BALL_GRID = dict(
    NONE=[1.6, 2.5],
    APPEAR=[0.5],
    NEAR_BONUS=[1.0],
)
GRID = dict(
    KINK_R=[1.0],
    MIN_PASS_H=[3.0],
    OCC=[False, True],
    OCC_R=[1.5],
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("events", type=Path)
    ap.add_argument("--offset", type=float, default=None, help="fixed offset; default: piecewise fit per 5 min")
    ap.add_argument("--from-min", type=float, default=0)
    ap.add_argument("--to-min", type=float, default=20)
    a = ap.parse_args()
    sb = B.load_statsbomb(a.events, 1)
    dets, players, centers = prepare(a.run)
    for bvals in itertools.product(*BALL_GRID.values()):
        for k, v in zip(BALL_GRID, bvals):
            setattr(ball, k, v)
        df = with_ball(dets, players)
        for vals in itertools.product(*GRID.values()):
            for k, v in zip(GRID, vals):
                setattr(E, k, v)
            r = score(df, centers, sb, a.offset, a.from_min * 60, a.to_min * 60)
            print(dict(zip(BALL_GRID, bvals)) | dict(zip(GRID, vals)), json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
