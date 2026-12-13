"""Per-player benchmark: match our formation roles to StatsBomb players by average position, compare passes.

Usage: python -m gegen.bench_players RUN_DIR STATSBOMB.json [--to-min 40]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import benchmark as B
from .pitch import L, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("events", type=Path)
    ap.add_argument("--to-min", type=float, default=40)
    ap.add_argument("--light", default="France")
    ap.add_argument("--dark", default="Spain")
    ap.add_argument("--per-track", action="store_true", help="credit by each tracker fragment's majority role instead")
    a = ap.parse_args()
    raw = [e for e in json.loads(a.events.read_text()) if e["period"] == 1 and e["minute"] < a.to_min]
    stats = json.loads((a.run / "stats.json").read_text())
    name = B.team_names(stats, (a.light, a.dark))
    df = pd.read_parquet(a.run / "tracks.parquet")
    ev = pd.read_csv(a.run / "events.csv")
    p = df[(df.kind == "player") & (df.player >= 0) & df.px.notna() & (df.role < 10)]
    from . import events as E
    segs = E.touches(df)
    from .goals import own_goals
    sides = own_goals(df)
    rows = []
    for team, tp in p.groupby("team"):
        tname = name[team]
        attack = 1 if sides(tp.t.median()).get(team, 0.0) == 0.0 else -1
        # where each role touched the ball (StatsBomb locations are on-ball too; off-ball positions are more central)
        id_role = tp.groupby("id").role.first()
        col = "role_frame" if not a.per_track and "role_frame" in tp else "role"
        rf = tp.sort_values("t")[["id", "t", col]]
        def role_at(pid, t):
            q = rf[rf.id == pid]
            if q.empty:
                return -1
            i = min(np.searchsorted(q.t.values, t), len(q) - 1)
            return int(q[col].values[i])
        tt = pd.DataFrame([dict(role=role_at(s["id"], s["t0"]), px=s["mx0"], py=s["my0"]) for s in segs
                           if s["id"] in id_role.index and np.isfinite(s["mx0"])])
        tt = tt[(tt.role >= 0) & (tt.role < 10)]
        ours = tt.groupby("role")[["px", "py"]].median().reindex(sorted(id_role.unique())).fillna(tp.groupby("role")[["px", "py"]].median())
        if attack < 0:   # rotate so this team attacks left -> right, like StatsBomb
            ours = pd.DataFrame({"px": L - ours.px, "py": W - ours.py}, index=ours.index)
        sb = pd.DataFrame([dict(player=e["player"]["name"], x=e["location"][0] * L / 120, y=e["location"][1] * W / 80,
                                pos=e.get("position", {}).get("name", ""))
                           for e in raw if e["team"]["name"] == tname and "location" in e and "player" in e])
        sb = sb[~sb.pos.str.contains("Goalkeeper")]
        top = sb.player.value_counts().index[:len(ours)]
        sbm = sb[sb.player.isin(top)].groupby("player").agg(x=("x", "median"), y=("y", "median"), pos=("pos", "first"))
        # shapes, not absolute places: compare positions relative to each side's centre
        A = ours.values - ours.values.mean(0)
        Bm = sbm[["x", "y"]].values - sbm[["x", "y"]].values.mean(0)
        r, c = linear_sum_assignment(np.linalg.norm(A[:, None] - Bm[None], axis=2))
        sb_pass = pd.Series([e["player"]["name"] for e in raw if e["type"]["name"] == "Pass" and e["team"]["name"] == tname
                             and "outcome" not in e.get("pass", {})]).value_counts()
        for i, j in zip(r, c):
            role = ours.index[i]
            ids = set(tp[tp.role == role].id)
            pas = ev[(ev.kind == "pass") & ev.frm.isin(id_role.index)]
            n_pass = sum(role_at(f, t) == role for f, t in zip(pas.frm, pas.t)) if not a.per_track else int(((ev.kind == "pass") & ev.frm.isin(ids)).sum())
            rows.append(dict(team=tname, role=int(role), player=sbm.index[j], position=sbm.pos.iloc[j],
                             our_passes=int(n_pass),
                             real_passes=int(sb_pass.get(sbm.index[j], 0)),
                             dist_m=round(float(np.linalg.norm(A[i] - Bm[j])), 1)))
    out = pd.DataFrame(rows)
    print(out.to_markdown(index=False))
    for t, g in out.groupby("team"):
        print(t, "rank correlation of passes per player:", round(g.our_passes.corr(g.real_passes, method="spearman"), 2))


if __name__ == "__main__":
    main()
