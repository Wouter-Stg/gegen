"""Automatic pitch mapping for a camera in one place (supported setups), no clicks.

1. Whole-match map (gegen.mosaic) + pitch keypoints per frame (gegen.kp_probe).
2. The middle of the pitch (centre circle, halfway line, centre spot) placed on the map from the keypoints' agreed
   positions: the part every model gets right.
3. Pitch length and width scanned; each size is judged on real frames by the per-frame line fit
   (gegen.frame_judge: the camera may adjust per frame, the pitch may not). Coarse grid, then fine.
4. The best frames' fitted pitch become anchor frames (landmarks) for the camera follower (pitch.calibrate_video).

Usage: python -m gegen.automap MOSAIC_PREFIX KP.pkl PLAYERS.parquet VIDEO OUT_LANDMARKS.json [--report OUT_PREFIX]
"""
import argparse
import json
import pickle

import cv2
import numpy as np
import pandas as pd

from . import anysize as A, frame_judge as FJ, pitch as P, pitchmap as PM
from .mosaic import SCALE

MIDDLE_IDS = (2, 29, 32, 35, 48, 49, 50, 51, 52, 53, 54)
MAX_COST = 7.5   # median per-frame line-fit cost above this = not confident: ask for spots


def middle_h(pts, L, W):
    q = np.array([L, W, 7.32, 5.5, 18.32, 16.5, 40.32, 9.15], float)
    ids = [k for k in MIDDLE_IDS if k in pts]
    if len(ids) < 4:
        return None, q
    X = np.array([A.world_fn(k)(q) for k in ids], float)
    U = np.array([pts[k][0] for k in ids])
    H, _ = cv2.findHomography(X, U, 0)
    return (H / H[2, 2] if H is not None else None), q


def scan(pts, mos, frames, Ls, Ws, iters=40, log=print):
    res = []
    for L in Ls:
        for W in Ws:
            if not 1.25 <= L / W <= 1.95:
                continue
            H, q = middle_h(pts, L, W)
            if H is None:
                continue
            m, _ = FJ.score(dict(q=q, H=H), mos, frames, iters=iters)
            res.append((m, L, W))
            log(f"  {L:.0f} x {W:.0f}: {m:.2f}")
    return sorted(res)


def landmarks(best, mos, video, players, n=8):
    """Anchor frames: refine the chosen pitch in n frames; keep the clean ones as [x, y, u, v] landmarks."""
    m, L, W = best
    H, q = middle_h(PM_pts, L, W)
    P.set_pitch(L, W)   # standard 11-a-side markings at this size
    S = np.diag([SCALE, SCALE, 1.0])
    frames = FJ.frames_for(mos, video, players, n=n)
    snap = np.array([[0, 0], [L, 0], [L, W], [0, W], [L / 2, 0], [L / 2, W], [L / 2, W / 2],
                     [16.5, W / 2 - 20.16], [16.5, W / 2 + 20.16], [L - 16.5, W / 2 - 20.16], [L - 16.5, W / 2 + 20.16],
                     [0, W / 2 - 20.16], [0, W / 2 + 20.16], [L, W / 2 - 20.16], [L, W / 2 + 20.16],
                     [L / 2, W / 2 - 9.15], [L / 2, W / 2 + 9.15]], float)
    out = []
    for i, mask in frames:
        Hf = np.linalg.inv(mos["T"] @ mos["H"][i] @ S) @ H
        p, c = P.fit_h(P._h_norm(Hf / Hf[2, 2]), mask)
        if c > MAX_COST:
            continue
        Hr = P.HomographyCam.H(p)
        uv = np.c_[snap, np.ones(len(snap))] @ Hr.T
        ok = uv[:, 2] > 1e-6
        uv = uv[:, :2] / np.where(ok, uv[:, 2], 1)[:, None]
        h, w = mask.shape[0] / SCALE, mask.shape[1] / SCALE
        ok &= (uv[:, 0] > 0.03 * w) & (uv[:, 0] < 0.97 * w) & (uv[:, 1] > 0.03 * h) & (uv[:, 1] < 0.97 * h)
        if ok.sum() >= 4:
            out.append(dict(t=float(mos["t"][i]), points=np.c_[snap[ok], uv[ok]].round(2).tolist(), cost=round(float(c), 2)))
    return out


PM_pts = None


def main():
    global PM_pts
    ap = argparse.ArgumentParser()
    ap.add_argument("mosaic")
    ap.add_argument("kp")
    ap.add_argument("players")
    ap.add_argument("video")
    ap.add_argument("out")
    a = ap.parse_args()
    mos = dict(np.load(a.mosaic + ".npz"))
    players = pd.read_parquet(a.players)
    PM_pts = PM.robust_points(PM.sightings(mos, pickle.load(open(a.kp, "rb"))))
    print(f"middle points: {[k for k in MIDDLE_IDS if k in PM_pts]}", flush=True)
    frames = FJ.frames_for(mos, a.video, players, n=4)
    coarse = scan(PM_pts, mos, frames, range(70, 116, 10), range(40, 76, 10))
    if not coarse:
        print("NO FIT: middle of the pitch not found", flush=True)
        return
    _, L0, W0 = coarse[0]
    fine = scan(PM_pts, mos, frames, np.arange(L0 - 8, L0 + 9, 4), np.arange(W0 - 6, W0 + 7, 3))
    best = (fine or coarse)[0]
    print(f"best size {best[1]:.0f} x {best[2]:.0f}, cost {best[0]:.2f}", flush=True)
    if best[0] > MAX_COST:
        print("not confident: ask for spots", flush=True)
    lm = landmarks(best, mos, a.video, players)
    json.dump(dict(pitch=f"{best[1]:g}x{best[2]:g}", auto="automap", cost=best[0], frames=lm), open(a.out, "w"), indent=1)
    print(f"{len(lm)} anchor frames -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
