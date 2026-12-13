"""Verified training frames from real Veo matches: only frames where the fitted pitch provably sits on the paint.

For each sampled moment of an analysed run (camera.parquet + pitch.json): draw the pitch with that moment's camera and
measure paint agreement (share of drawn line points on grass that lie on detected white paint, within 3 half-res px).
Keep the frame only if BOTH the outline + halfway and all markings score >= KEEP (Sunday's correct calibration has a
median of 0.58; drifted moments score ~0.1). A frame that fails gets one local re-fit and a stricter bar (KEEP_REFIT).
Labels are the 57 keypoints of this pitch's own geometry (pitch.json marks; NaN where a marking doesn't exist).
Usage: python -m gegen.kp_veo RUN VIDEO OUT_DIR TAG [every_s]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import pitch as P
from .kp_synth import H_IMG, N_KP, W_IMG, keypoints_world
from .paint_polish import grass_mask

KEEP, KEEP_REFIT = 0.5, 0.55
NEAR_PX = 3


def score(H, pts, mask, grass):
    """Paint agreement of world points pts drawn with pitch->image homography H (full-res)."""
    dt = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    h, w = dt.shape
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    ok = q[:, 2] > 1e-6
    uv = q[:, :2] / np.where(ok, q[:, 2], 1)[:, None] * P.SCALE
    v = ok & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    u = uv[v].astype(int)
    u = u[grass[u[:, 1], u[:, 0]] > 0]
    return float((dt[u[:, 1], u[:, 0]] <= NEAR_PX).mean()) if len(u) > 60 else 0.0


def template(pz):
    m = pz["marks"]
    return np.array([pz["L"], pz["W"], m["goal_w"], m["gbox_d"], m["gbox_w"], m["box_d"], m["box_w"], m["circle_r"],
                     m["spot"], float(m["gbox_d"] > 0.5), 1.0])


def main():
    run, video, out, tag = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    every = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
    out.mkdir(parents=True, exist_ok=True)
    pz = json.load(open(run / "pitch.json"))
    P.set_pitch(pz["L"], pz["W"], pz["marks"])
    pts_all, pts_out = P._sample(P.LINES), P._sample(P.LINES[:2])
    q = template(pz)
    kw = keypoints_world(q)
    has = np.isfinite(kw[:, 0])
    cam = pd.read_parquet(run / "camera.parquet").drop_duplicates("t").sort_values("t")
    hom = "h0" in cam
    c = P.HomographyCam() if hom else P.Camera(np.load(run / "camera_C.npy"))
    cols = [f"h{i}" for i in range(8)] if hom else ["rx", "ry", "rz", "f"]
    cap = cv2.VideoCapture(video)
    last, kept, seen = -1e9, 0, 0
    for r in cam.itertuples():
        if r.t - last < every or r.cost > P.RELOC_COST:
            continue
        last = r.t
        cap.set(cv2.CAP_PROP_POS_MSEC, r.t * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        seen += 1
        mask, grass = P.line_mask(img), grass_mask(img)
        prm = np.array([getattr(r, k) for k in cols], float)
        H = c.H(prm)
        s_all, s_out = score(H, pts_all, mask, grass), score(H, pts_out, mask, grass)
        if min(s_all, s_out) < KEEP and not hom:   # one local re-fit, then a stricter bar
            p1, _ = P.fit(c, prm, mask, iters=200)
            H1 = c.H(p1)
            a1, o1 = score(H1, pts_all, mask, grass), score(H1, pts_out, mask, grass)
            if min(a1, o1) >= KEEP_REFIT:
                H, s_all, s_out = H1, a1, o1
        if min(s_all, s_out) < KEEP:
            continue
        h, w = img.shape[:2]
        S = np.diag([W_IMG / w, H_IMG / h, 1.0])
        qq = np.c_[np.nan_to_num(kw), np.ones(N_KP)] @ (S @ H).T
        okp = has & (qq[:, 2] > 1e-6)
        uv = qq[:, :2] / np.where(okp, qq[:, 2], 1)[:, None]
        inside = okp & (uv[:, 0] >= 0) & (uv[:, 0] < W_IMG) & (uv[:, 1] >= 0) & (uv[:, 1] < H_IMG)
        if inside.sum() < 4:
            continue
        uv[~inside] = -1
        name = f"{tag}_{int(r.t * 10):06d}"
        cv2.imwrite(str(out / f"{name}.jpg"), cv2.resize(img, (W_IMG, H_IMG), interpolation=cv2.INTER_AREA))
        json.dump(dict(kp=uv.round(1).tolist(), exists=has.tolist(), q=q.round(2).tolist(),
                       paint=[round(s_all, 3), round(s_out, 3)]), open(out / f"{name}.json", "w"))
        kept += 1
    print(f"{tag}: kept {kept}/{seen} verified frames", flush=True)


if __name__ == "__main__":
    main()
