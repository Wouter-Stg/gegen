"""Follow the camera through the whole match from the automatic pitch fit, without frame-to-frame drift.

autofit gives one fixed camera position (Veo / tripod) and the pitch size. Here every probed second's named pitch
keypoints give that second's camera rotation + zoom directly (4 numbers, position held fixed), so errors can't pile
up the way chained frame-to-frame tracking does on faint lines. Seconds without enough keypoints are filled by
interpolating between neighbours (up to MAX_GAP_S); longer gaps are marked lost.

Writes RUN/camera.parquet (t, rx, ry, rz, f, cost), RUN/camera_C.npy and RUN/pitch.json, the format run.py reads.
Usage: python -m gegen.follow AUTOFIT.pkl KP.pkl VIDEO RUN_DIR
"""
import json
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import anysize as A, pitch as P

STEP_S = 0.2
MAX_GAP_S = 6.0
MAX_ERR_PX = float(os.environ.get("GEGEN_FOLLOW_MAX_ERR", 20.0))
MIN_PTS = int(os.environ.get("GEGEN_FOLLOW_MIN_PTS", 4))
FAR_ONLY = os.environ.get("GEGEN_FOLLOW_FAR", "0") == "1"
KEYPOINTS_ONLY = os.environ.get("GEGEN_FOLLOW_KP_ONLY") == "1"
LINE_CHECK = os.environ.get("GEGEN_FOLLOW_CHECK", "0") == "1"   # on OFFSIDE it cut coverage without removing the wrong frames (those come from the line follower)
LINE_OK = 9.0   # line-fit cost (half-res px) at or below which a second counts as followed


def solve(cam, X, U, p0):
    def res(p):
        uv, ok = cam.project(p, X)
        return np.where(ok[:, None], uv - U, 200).ravel()
    r = least_squares(res, p0, loss="soft_l1", f_scale=6.0, max_nfev=200)
    e = np.linalg.norm(r.fun.reshape(-1, 2), axis=1)
    return r.x, e


def pnp_inits(X, U, size):
    """Rotation + focal starting points from planar PnP at a few focal lengths (position solved freely here; the
    caller then refits with the fixed camera position)."""
    w, h = size
    X3 = np.c_[X, np.zeros(len(X))]
    out = []
    for f in (700, 1000, 1400, 2000, 2800, 4000):
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        ok, rv, tv = cv2.solvePnP(X3, U, K, None, flags=cv2.SOLVEPNP_IPPE)
        if ok:
            out.append(np.r_[rv.ravel(), f])
    return out


def main():
    fit_path, kp_path, video, run = sys.argv[1:5]
    run = Path(run)
    r = pickle.load(open(fit_path, "rb"))
    s = r["s"] or 1.0
    q = r["q"] * s                        # metres
    C = np.asarray(r["C"]) * s
    cap = cv2.VideoCapture(video)
    size = (int(cap.get(3)), int(cap.get(4)))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cam = P.Camera(C, size)
    probes = pickle.load(open(kp_path, "rb"))
    fit_t = np.array(r["t"])
    P.set_pitch(q[0], q[1], dict(box_d=q[5], box_w=q[6], gbox_d=q[3], gbox_w=q[4], circle_r=q[7], spot=q[5] * 11 / 16.5, goal_w=q[2]))
    P.find_static(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    kp_at = {round(t, 1): kps for t, kps in probes}
    rows, prev = [], None
    for t in sorted(kp_at):
        if not KEYPOINTS_ONLY and False:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, img = cap.read()
            if not ok:
                continue
        starts = []
        kps = kp_at[t]
        if FAR_ONLY:   # near-side points are mostly mislabelled for a camera on the near touchline
            kps = {k: v for k, v in kps.items() if k <= 57 and A._KP[k - 1][1] <= 35.0}
        obs = A._obs(kps)
        if len(obs) >= MIN_PTS:   # this second's own keypoints
            X = np.array([f(q) for f, _, _ in obs], float)
            U = np.array([np.array(u) for _, u, _ in obs], float)
            inits = ([prev] if prev is not None else []) + [r["ps"][int(np.argmin(np.abs(fit_t - t)))]] + pnp_inits(X, U, size)
            best = None
            for p0 in inits:
                p0 = np.asarray(p0, float)
                if not np.isfinite(p0).all():
                    continue
                try:
                    p_, e_ = solve(cam, X, U, p0)
                except ValueError:
                    continue
                if best is None or np.median(e_) < np.median(best[1]):
                    best = (p_, e_)
            p, e = best
            keep = e < 3 * max(np.median(e), 2.0)
            if keep.sum() >= MIN_PTS and keep.sum() < len(keep):
                p, e = solve(cam, X[keep], U[keep], p)
            if np.median(e) <= MAX_ERR_PX and 100 < p[3] < 20000:
                starts.append(p)
        if KEYPOINTS_ONLY:
            if starts:
                c = 10.0
                if LINE_CHECK:   # does this second's camera put the pitch on the painted lines?
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                    ok, img = cap.read()
                    if ok:
                        from .autofit import pitch_only
                        mask = pitch_only(P.line_mask(img), cam.H(starts[0]), q)
                        dt = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
                        ys, xs = np.nonzero(mask)
                        sel = np.random.default_rng(0).choice(len(xs), min(len(xs), 2000), replace=False) if len(xs) else []
                        mp = np.c_[xs[sel], ys[sel]] if len(xs) else np.zeros((0, 2), int)
                        c = float(P.chamfer(cam, starts[0], dt, mp))
                if c <= P.RELOC_COST:
                    rows.append((t, *starts[0], c))
                prev = starts[0]
            continue
        if prev is not None:
            starts.append(prev)   # the previous second's camera
        if not starts:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, img = cap.read()
        if not ok:
            continue
        mask = P.line_mask(img)
        best = None
        for p0 in starts:   # snap to the painted lines: rotation + zoom only, position fixed
            p, c = P.fit(cam, np.asarray(p0, float), mask)
            if best is None or c < best[1]:
                best = (p, c)
        p, c = best
        if c <= LINE_OK:
            rows.append((t, *p, c))
            prev = p
        elif starts and len(obs) >= MIN_PTS:
            prev = starts[0]   # keep following from the keypoints even if the lines are weak here
    if len(rows) < 5:
        print("too few followed seconds", flush=True)
        return
    k = pd.DataFrame(rows, columns=["t", "rx", "ry", "rz", "f", "err"]).sort_values("t")   # err = line-fit cost
    grid = np.arange(0, dur, STEP_S)
    out = pd.DataFrame({"t": grid})
    for c in ("rx", "ry", "rz", "f", "err"):
        out[c] = np.interp(grid, k.t, k[c])
    # distance to the nearest followed second: interpolation only bridges short gaps
    near = np.abs(grid[:, None] - k.t.values[None]).min(1)
    gap = np.zeros(len(grid))
    idx = np.searchsorted(k.t.values, grid)
    lo = k.t.values[np.clip(idx - 1, 0, len(k) - 1)]
    hi = k.t.values[np.clip(idx, 0, len(k) - 1)]
    gap = np.where((grid >= k.t.values[0]) & (grid <= k.t.values[-1]), hi - lo, np.inf)
    out["cost"] = np.where((gap <= MAX_GAP_S) | (near <= 0.6), out.err, 99.0)
    out[["t", "rx", "ry", "rz", "f", "cost"]].to_parquet(run / "camera.parquet")
    np.save(run / "camera_C.npy", C)
    marks = dict(box_d=float(q[5]), box_w=float(q[6]), gbox_d=float(q[3]), gbox_w=float(q[4]), circle_r=float(q[7]),
                 spot=float(q[5]) * 11 / 16.5, goal_w=float(q[2]))
    json.dump(dict(L=float(q[0]), W=float(q[1]), marks=marks), open(run / "pitch.json", "w"))
    print(f"followed {len(k)} seconds of {len(probes)} probed; lost share {(out.cost > P.RELOC_COST).mean():.1%}; "
          f"median line-fit cost {k.err.median():.1f}", flush=True)


if __name__ == "__main__":
    main()
