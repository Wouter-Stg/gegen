"""Merge two camera tracks into one homography track (h0..h7, cost), choosing per moment the camera that puts the
players on the pitch.

Sources: the line follower (pitch.calibrate_video) and the keypoint camera (gegen.follow, fixed position). For each
moment, each source is checked:
- the camera stays in one place: a follower homography implying it moved more than MAX_MOVE_M is wrong;
- players must stand on the pitch: project every detected player's feet; if fewer than MIN_ON_PITCH of them land
  inside the pitch (+ MARGIN_M), that camera is wrong at this moment.
The passing source with the most players on the pitch wins; if none passes, the moment is marked lost (no positions
rather than wrong ones). Short dropouts between good moments are bridged.
Usage: python -m gegen.follow_merge FOLLOWER_RUN KEYPOINT_RUN OUT_RUN  (OUT_RUN must hold players_tracked.parquet)"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import pitch as P

MAX_MOVE_M = 8.0
BRIDGE_S = 2.0
MIN_ON_PITCH = 0.8
MARGIN_M = 3.0
MIN_PLAYERS = 4


def on_pitch_share(H, feet, L, W):
    """Share of image points (feet) that land inside the pitch for pitch->image homography H."""
    try:
        q = np.c_[feet, np.ones(len(feet))] @ np.linalg.inv(H).T
    except np.linalg.LinAlgError:
        return 0.0
    ok = np.abs(q[:, 2]) > 1e-9
    xy = q[ok, :2] / q[ok, 2:]
    inside = (xy[:, 0] > -MARGIN_M) & (xy[:, 0] < L + MARGIN_M) & (xy[:, 1] > -MARGIN_M) & (xy[:, 1] < W + MARGIN_M)
    return float(inside.sum() / max(len(feet), 1))


def main():
    a, b, out = (Path(x) for x in sys.argv[1:4])
    fa = pd.read_parquet(a / "camera.parquet").drop_duplicates("t").sort_values("t")
    fb = pd.read_parquet(b / "camera.parquet").drop_duplicates("t").sort_values("t")
    cam = P.Camera(np.load(b / "camera_C.npy"))
    pz = json.load(open(a / "pitch.json"))
    L, W = pz["L"], pz["W"]
    pl = pd.read_parquet(out / "players_tracked.parquet")
    pl = pl[(pl.kind == "player") & (pl.conf > 0.5)]
    feet_t = pl.t.values
    feet = np.c_[(pl.x0 + pl.x1).values / 2, pl.y1.values]
    order = np.argsort(feet_t)
    feet_t, feet = feet_t[order], feet[order]
    hcols = [f"h{i}" for i in range(8)]
    tb = fb.t.values
    rows = []
    stats = dict(follower=0, keypoints=0, rejected_moved=0, rejected_off_pitch=0, no_players=0)
    for r in fa.itertuples(index=False):
        cands = []
        if r.cost <= P.RELOC_COST:
            Ha = np.r_[[getattr(r, c) for c in hcols], 1.0].reshape(3, 3)
            try:
                c1, _ = P.from_homography(Ha)
                moved = not np.isfinite(c1.C).all() or np.linalg.norm(c1.C - cam.C) > MAX_MOVE_M
            except Exception:
                moved = True
            if moved:
                stats["rejected_moved"] += 1
            else:
                cands.append(("follower", Ha, r.cost))
        j = int(np.argmin(np.abs(tb - r.t)))
        if abs(tb[j] - r.t) <= 0.3 and fb.cost.iloc[j] <= P.RELOC_COST:
            Hb = cam.H(fb[["rx", "ry", "rz", "f"]].iloc[j].values.astype(float))
            cands.append(("keypoints", Hb / Hb[2, 2], 10.0))
        lo, hi = np.searchsorted(feet_t, r.t - 0.07), np.searchsorted(feet_t, r.t + 0.07)
        f = feet[lo:hi]
        best = None
        for name, H, cost in cands:
            if len(f) >= MIN_PLAYERS:
                share = on_pitch_share(H, f, L, W)
                if share < MIN_ON_PITCH:
                    continue
            else:
                share = 0.0
            if best is None or share > best[3] or (share == best[3] and cost < best[2]):
                best = (name, H, cost, share)
        if cands and best is None:
            stats["rejected_off_pitch"] += 1
        if best is not None and len(f) < MIN_PLAYERS:
            stats["no_players"] += 1
        if best is None:
            rows.append([r.t] + [getattr(r, c) for c in hcols] + [max(r.cost, P.RELOC_COST + 1)])
        else:
            stats[best[0]] += 1
            rows.append([r.t] + list(P._h_norm(best[1] / best[1][2, 2])) + [best[2]])
    m = pd.DataFrame(rows, columns=["t"] + hcols + ["cost"])
    # bridge short dropouts between good samples (flicker in the tactical view otherwise)
    good = m.cost.values <= P.RELOC_COST
    tg = m.t.values[good]
    bridged = 0
    if good.sum() > 2:
        idx = np.searchsorted(tg, m.t.values)
        lo_t = tg[np.clip(idx - 1, 0, len(tg) - 1)]
        hi_t = tg[np.clip(idx, 0, len(tg) - 1)]
        fill = ~good & (m.t.values > tg[0]) & (m.t.values < tg[-1]) & (hi_t - lo_t <= BRIDGE_S)
        for c in hcols:
            m.loc[fill, c] = np.interp(m.t.values[fill], tg, m[c].values[good])
        m.loc[fill, "cost"] = P.RELOC_COST - 0.5
        bridged = int(fill.sum())
    m.to_parquet(out / "camera.parquet")
    np.save(out / "camera_C.npy", np.zeros(3))
    shutil.copy(a / "pitch.json", out / "pitch.json")
    print(f"mapped {(m.cost <= P.RELOC_COST).mean():.1%} of the match | " + ", ".join(f"{k} {v}" for k, v in stats.items())
          + f", bridged {bridged}", flush=True)


if __name__ == "__main__":
    main()
