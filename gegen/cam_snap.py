"""Snap a match's camera onto the painted lines, frame by frame.

The camera track (RUN/camera.parquet) is the stitch's turns times one whole-match fit, so wherever a frame's turn is
a little off (a fraction of a degree is metres far away) the pitch slides off the paint there, and players and the
ball land in the wrong place. Every STEP seconds: the pitch gegen has (with the user's pitch-check dots) is laid on
gegen's line detector by searching that frame's turn (up to ~3 deg) and zoom (~8%), then a robust fit. The nudges are smoothed over time and applied to every camera sample in between.
Keeps the unsnapped track in RUN/camera_presnap.parquet; re-running starts from that.

Usage: python -m gegen.cam_snap RUN [--step 1.0]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from . import kp_clean as KC
from . import pitch as P

MIN_GAIN = 0.03   # share of line points on paint the nudge must add to be trusted
SMOOTH = 5        # samples in the rolling median of the nudges


def _px(cam, prm, ground):
    q = np.c_[ground, np.ones(len(ground))] @ cam.H(prm).T
    ok = q[:, 2] > 1e-6
    uv = q[:, :2] / np.where(ok, q[:, 2], 1)[:, None] * 0.5   # 960x540, like the paint distance map
    uv[~ok] = np.nan
    return uv


def nudged(prm, z):
    R = cv2.Rodrigues(np.asarray(z[:3], float))[0] @ cv2.Rodrigues(np.asarray(prm[:3], float))[0]
    return np.r_[cv2.Rodrigues(R)[0].ravel(), prm[3] * np.exp(z[3])]


def share(cam, prm, ground, dt):
    return KC.on_share(_px(cam, prm, ground), dt)


def _score(uv, dt, sig):
    ok = KC.inside(uv)
    if ok.sum() < 30:
        return -1.0
    d = map_coordinates(dt, [uv[ok, 1], uv[ok, 0]], order=1)
    return float(np.exp(-d * d / (2 * sig * sig)).sum() / max(ok.sum(), 150))   # no reward for pushing lines off-frame


GRID = [np.radians([p, y, r]).tolist() + [z] for r in (-1, 0, 1) for z in (-0.08, -0.04, 0, 0.04, 0.08)
        for y in np.arange(-3, 3.01, 0.3) for p in np.arange(-1.5, 1.51, 0.15)]


def snap_one(cam, prm, ground, dt, top=5):
    """Nudge z = (turn vector in the camera's axes, log zoom) laying the ground line points on paint: a grid of turns
    (+-3 deg across, +-1.5 up/down, +-1 roll, +-8% zoom) scored on paint, then a robust fit from the best few. Single
    frames can lock onto the wrong marks; snap_run's median over time keeps only the steady part."""
    coarse = ground[::3]   # the grid only ranks starts: a third of the points is plenty and 3x faster
    cands = sorted(GRID, key=lambda z: -_score(_px(cam, nudged(prm, z), coarse), dt, 6.0))[:top]
    best = None
    for z in cands:
        z = np.array(z, float)
        for c in (10.0, 5.0):
            dtc = np.minimum(dt, c)
            def res(zz):
                uv = _px(cam, nudged(prm, zz), ground)
                ok = KC.inside(uv)
                d = np.full(len(uv), c)
                d[ok] = map_coordinates(dtc, [uv[ok, 1], uv[ok, 0]], order=1)
                return d
            z = least_squares(res, z, loss="soft_l1", f_scale=c / 3, x_scale=[0.003, 0.003, 0.003, 0.02]).x
        sc = _score(_px(cam, nudged(prm, z), ground), dt, 4.0)
        if best is None or sc > best[0]:
            best = (sc, z)
    return best[1]


def ground_lines(run):
    """The pitch's markings on the ground (metres, through the camera): gegen's pitch with the user's dots undone."""
    from .panofit import unbend_for
    from .review import lines_metres
    pz = json.loads((run / "pitch.json").read_text())
    P.set_pitch(pz["L"], pz["W"], pz.get("marks"))
    un = unbend_for(run)
    P.set_pitch(pz["L"], pz["W"], pz.get("marks"))   # unbend_for restores the pitch it found; be sure
    pts = np.concatenate([un(l) if un else l for l in lines_metres()])
    return pts[::2]   # every metre is plenty


def smooth_nudges(ts, Z, ok, t_all):
    """Trusted nudges (rows of Z where ok) smoothed over time, interpolated to t_all; 0 far from any trusted one."""
    if ok.sum() < 2:
        return np.zeros((len(t_all), 4))
    s = pd.DataFrame(Z[ok], index=ts[ok]).rolling(SMOOTH, center=True, min_periods=1).median()
    out = np.stack([np.interp(t_all, s.index.values, s[c].values) for c in s.columns], 1)
    gap = np.min(np.abs(t_all[:, None] - ts[ok][None, :]), axis=1) if len(t_all) * ok.sum() < 5e7 else np.zeros(len(t_all))
    out[gap > 5.0] = 0   # far from any trusted snap: leave the camera as it was
    return out


def snap_run(run, video, step=1.0, log=print):
    run = Path(run)
    log = log or (lambda *a: None)
    pre = run / "camera_presnap.parquet"
    if not pre.exists():
        pd.read_parquet(run / "camera.parquet").to_parquet(pre)
    cam_df = pd.read_parquet(pre).sort_values("t").reset_index(drop=True)
    C = np.load(run / "camera_C.npy")
    cam = P.Camera(C)
    ground = ground_lines(run)
    good = cam_df[cam_df.cost <= P.RELOC_COST]
    want = good.iloc[np.unique(np.searchsorted(good.t.values, np.arange(good.t.min(), good.t.max(), step)).clip(0, len(good) - 1))]
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    ts, Z, before, after = [], [], [], []
    frame_no = -1
    for i, r in enumerate(want.itertuples()):
        target = int(round(r.t * fps))
        if target < frame_no:
            continue
        while frame_no < target - 1:   # sequential grabs: cheaper than seeking in long videos
            cap.grab(); frame_no += 1
        ok, img = cap.read(); frame_no += 1
        if not ok:
            break
        if img.shape[:2] != (1080, 1920):
            img = cv2.resize(img, (1920, 1080))
        dt = KC.dist_to_paint(img)
        prm = np.array([r.rx, r.ry, r.rz, r.f])
        s0 = share(cam, prm, ground, dt)
        z = snap_one(cam, prm, ground, dt)
        s1 = share(cam, nudged(prm, z), ground, dt)
        ts.append(r.t); Z.append(z); before.append(s0); after.append(s1)
        if i % 100 == 0:
            log(f"  {r.t:.0f}s: lines on paint {s0:.0%} -> {s1:.0%}")
    cap.release()
    ts, Z, b, a = np.array(ts), np.array(Z), np.array(before, float), np.array(after, float)
    trusted = np.isfinite(a) & np.isfinite(b) & (a >= b + MIN_GAIN)
    zz = smooth_nudges(ts, Z, trusted, cam_df.t.values)
    out = cam_df.copy()
    out[["rx", "ry", "rz", "f"]] = np.array([nudged(p, z) for p, z in zip(cam_df[["rx", "ry", "rz", "f"]].values, zz)])
    out.to_parquet(run / "camera.parquet")
    # what the smoothed track gives at the checked frames (what the match now uses)
    log(f"snapped {trusted.sum()}/{len(ts)} checked frames; lines on paint median {np.nanmedian(b):.0%} -> {np.nanmedian(a):.0%} (single-frame snaps)")
    (run / "cam_snap.json").write_text(json.dumps(dict(step=step, checked=len(ts), trusted=int(trusted.sum()),
                                                       before=float(np.nanmedian(b)), after=float(np.nanmedian(a)))))
    return out


if __name__ == "__main__":
    # self-check: smoothing keeps trusted nudges and zeroes times far from any
    zz = smooth_nudges(np.array([0.0, 1, 2, 30]), np.ones((4, 4)) * 0.01, np.array([True, True, True, False]), np.array([1.0, 20.0]))
    assert np.allclose(zz[0], 0.01) and np.allclose(zz[1], 0), zz
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--step", type=float, default=1.0)
    a = ap.parse_args()
    from . import db
    from sqlalchemy.orm import Session
    with Session(db.engine) as s:
        m = s.query(db.Match).filter(db.Match.run_dir == str(a.run.resolve())).first()
        video = m.video if m else json.loads((a.run / "meta.json").read_text())["video"]
    snap_run(a.run, video, a.step)
