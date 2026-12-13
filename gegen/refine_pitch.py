"""Refine the pitch fit using the whole followed match (camera that stays in one place).

Picks N frames spread over the match from the steady follower's track (RUN/camera.parquet), with clear painted lines.
Alternates: (a) per frame, rotation + zoom fitted to the lines (pitch.fit, camera position fixed);
(b) shared camera position (x, y, height) + pitch length/width fitted to all frames' lines together (summed chamfer).
Standard markings are kept for 11-a-side sized pitches; small pitches keep the fitted markings.
Writes OUT.pkl in the autofit format (metres, s = 1) for gegen.steady.
Usage: python -m gegen.refine_pitch AUTOFIT.pkl RUN_DIR VIDEO OUT.pkl [n_frames]
"""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import pitch as P

ROUNDS = 3


def set_q(q):
    P.set_pitch(q[0], q[1], dict(box_d=q[5], box_w=q[6], gbox_d=q[3], gbox_w=q[4], circle_r=q[7], spot=q[5] * 11 / 16.5, goal_w=q[2]))


def frames(run, video, n, players):
    cam = pd.read_parquet(Path(run) / "camera.parquet").drop_duplicates("t")
    cam = cam[cam.cost <= P.RELOC_COST]
    cap = cv2.VideoCapture(video)
    out = []
    for t in cam.t.values[np.linspace(0, len(cam) - 1, 4 * n).astype(int)]:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        g = players[(players.t - t).abs() < 0.05]
        m = P.line_mask(img, g[["x0", "y0", "x1", "y1"]].values)
        if m.sum() < 400:
            continue
        dt = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
        ys, xs = np.nonzero(m)
        sel = np.random.default_rng(0).choice(len(xs), min(len(xs), 1500), replace=False)
        p = cam[cam.t == t][["rx", "ry", "rz", "f"]].values[0].astype(float)
        out.append(dict(t=float(t), mask=m, dt=dt, mp=np.c_[xs[sel], ys[sel]], p=p))
    # keep the n frames with the most line pixels, spread in time
    out.sort(key=lambda d: -d["mask"].sum())
    out = sorted(out[:n], key=lambda d: d["t"])
    return out


def total(C, q, fr, size):
    set_q(q)
    cam = P.Camera(C, size)
    return float(np.mean([P.chamfer(cam, d["p"], d["dt"], d["mp"]) for d in fr]))


def main():
    fit_path, run, video, out = sys.argv[1:5]
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 30
    r = pickle.load(open(fit_path, "rb"))
    s = r["s"] or 1.0
    q = np.asarray(r["q"], float) * s
    C = np.asarray(r["C"], float) * s
    standard = q[0] >= 80
    if standard:
        q[2:] = [7.32, 5.5, 18.32, 16.5, 40.32, 9.15]
    cap = cv2.VideoCapture(video)
    size = (int(cap.get(3)), int(cap.get(4)))
    players = pd.read_parquet(Path(run) / "players_tracked.parquet")
    players = players[players.kind == "player"]
    fr = frames(run, video, n, players)
    print(f"{len(fr)} frames; start: cost {total(C, q, fr, size):.2f}, pitch {q[0]:.1f} x {q[1]:.1f}, camera {np.round(C, 1)}", flush=True)
    for k in range(ROUNDS):
        set_q(q)
        cam = P.Camera(C, size)
        for d in fr:   # (a) per frame
            d["p"], _ = P.fit(cam, d["p"], d["mask"], iters=150)
        # (b) shared: camera x, y, height; pitch L, W (markings fixed)
        z0 = np.r_[C, q[0], q[1]]
        sc = np.r_[1.0, 1.0, 0.3, 1.0, 1.0]

        def obj(z):
            zz = z0 + z * sc
            qq = q.copy()
            qq[0], qq[1] = zz[3], zz[4]
            if not 1.2 <= qq[0] / qq[1] <= 2.0:
                return 1e3
            return total(zz[:3], qq, fr, size)

        res = minimize(obj, np.zeros(5), method="Powell", options=dict(maxiter=600, xtol=1e-2, ftol=1e-3))
        zz = z0 + res.x * sc
        C = zz[:3]
        q[0], q[1] = zz[3], zz[4]
        print(f"round {k}: cost {res.fun:.2f}, pitch {q[0]:.1f} x {q[1]:.1f}, camera {np.round(C, 1)}", flush=True)
    per = []
    set_q(q)
    cam = P.Camera(C, size)
    for d in fr:
        p, c = P.fit(cam, d["p"], d["mask"], iters=150)
        per.append((float(c), d["t"], P._h_norm(cam.H(p) / cam.H(p)[2, 2])))
        d["p"] = p
    pickle.dump(dict(q=q, C=C, s=1.0, ps=[d["p"] for d in fr], t=[d["t"] for d in fr], per_frame=per,
                     tag="refined", judge=float(np.median([c for c, _, _ in per]))), open(out, "wb"))
    print(f"refined: pitch {q[0]:.1f} x {q[1]:.1f} m, camera {np.round(C, 1)}, median line cost {np.median([c for c, _, _ in per]):.2f}", flush=True)


if __name__ == "__main__":
    main()
