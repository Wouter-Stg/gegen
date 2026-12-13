"""Correct a follower camera track against the paint, once per second, and drop seconds that can't be made to match.

A follower drifts slowly (pan off by 3-6 deg). Each second: re-fit the lines starting from the follower's camera and
from a few nearby pan/tilt angles, and score each result by paint agreement (share of drawn line points on grass that
sit on detected white paint; the Sunday reference has a median of 0.58, and drifted moments score about 0.1).
Keep the best if it scores >= ACCEPT. The correction is interpolated between kept seconds over the follower's smooth
motion; samples more than NEAR_S from a kept second are marked lost (cost 99).
Usage: python -m gegen.paint_polish RUN_DIR VIDEO [T0 T1]   (keeps the input as camera_prepolish.parquet)"""
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import pitch as P

ACCEPT = 0.35
NEAR_S = 0.6
NEAR_PX = 3          # half-res px: a drawn point "on paint"
OFFSETS = [(0, 0), (0, -0.05), (0, 0.05), (0, -0.1), (0, 0.1), (-0.025, 0), (0.025, 0)]   # (tilt, pan) radians
WORKERS = 6

_G = {}


def paint_score(cam, prm, mask, grass):
    dt = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    h, w = dt.shape
    uv, v = cam.project(prm, P.PTS)
    uv = uv * P.SCALE
    v = v & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    u = uv[v].astype(int)
    u = u[grass[u[:, 1], u[:, 0]] > 0]
    return float((dt[u[:, 1], u[:, 0]] <= NEAR_PX).mean()) if len(u) > 30 else 0.0


def grass_mask(img):
    f = cv2.resize(img, None, fx=P.SCALE, fy=P.SCALE)
    g = cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), P.GRASS_LO, P.GRASS_HI)
    return cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


def _init(run, video):
    pz = json.load(open(Path(run) / "pitch.json"))
    P.set_pitch(pz["L"], pz["W"], pz.get("marks"))
    _G["cam"] = P.Camera(np.load(Path(run) / "camera_C.npy"))
    _G["cap"] = cv2.VideoCapture(video)


def _polish(job):
    s, p0 = job
    cap, cam = _G["cap"], _G["cam"]
    cap.set(cv2.CAP_PROP_POS_MSEC, s * 1000)
    ok, img = cap.read()
    if not ok:
        return s, 0.0, 0.0, p0
    mask, grass = P.line_mask(img), grass_mask(img)
    s0 = paint_score(cam, p0, mask, grass)
    best = (s0, p0)
    for dtilt, dpan in OFFSETS:
        p1, _ = P.fit(cam, p0 + np.r_[dtilt, dpan, 0, 0], mask, iters=300)
        sc = paint_score(cam, p1, mask, grass)
        if sc > best[0]:
            best = (sc, p1)
        if best[0] >= 0.6:   # clearly on the paint: stop early
            break
    return s, s0, best[0], best[1]


def main():
    run, video = Path(sys.argv[1]), sys.argv[2]
    src = run / "camera_raw.parquet" if (run / "camera_raw.parquet").exists() else run / "camera.parquet"
    if not (run / "camera_prepolish.parquet").exists():
        shutil.copy(run / "camera.parquet", run / "camera_prepolish.parquet")
    cam = pd.read_parquet(src).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    cols = ["rx", "ry", "rz", "f"]
    good = cam.cost.values <= P.RELOC_COST
    t = cam.t.values
    t0, t1 = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (t[0], t[-1])
    secs = np.arange(np.ceil(t0), np.floor(t1) + 1)
    gi = np.flatnonzero(good)
    near = np.abs(t[gi][np.searchsorted(t[gi], secs).clip(0, len(gi) - 1)] - secs) < 0.25
    secs = secs[near]
    jobs = [(s, np.array([np.interp(s, t[gi], cam[c].values[gi]) for c in cols])) for s in secs]
    print(f"{run.name}: polishing {len(jobs)} seconds on {WORKERS} workers", flush=True)
    with Pool(WORKERS, _init, (str(run), video)) as pool:
        res = sorted(pool.imap_unordered(_polish, jobs, chunksize=4))
    out = pd.DataFrame([(s, a, b, *p) for s, a, b, p in res], columns=["t", "before", "after"] + cols)
    out.to_csv(run / "paint_polish.csv", index=False)
    kept = out[out.after >= ACCEPT]
    print(f"paint before {out.before.median():.2f} after {out.after.median():.2f}; kept {len(kept)}/{len(out)} seconds", flush=True)
    # apply: interpolate the per-second correction over the follower track
    sel = (t >= t0) & (t <= t1)
    base = {c: np.array([np.interp(s, t[gi], cam[c].values[gi]) for s in kept.t]) for c in cols}
    for c in cols:
        d = kept[c].values - base[c]
        cam.loc[sel, c] = cam.loc[sel, c].values + np.interp(t[sel], kept.t.values, d)
    ks = kept.t.values
    dist = np.abs(ks[np.searchsorted(ks, t).clip(0, len(ks) - 1)] - t)
    dist = np.minimum(dist, np.abs(ks[(np.searchsorted(ks, t) - 1).clip(0, len(ks) - 1)] - t))
    lost = sel & ((dist > NEAR_S) | ~good)
    cam.loc[lost, "cost"] = 99.0
    cam.loc[sel & ~lost, "cost"] = np.minimum(cam.loc[sel & ~lost, "cost"], P.RELOC_COST)
    cam.to_parquet(run / "camera.parquet")
    print(f"{run.name}: mapped {(cam.cost <= P.RELOC_COST).mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
