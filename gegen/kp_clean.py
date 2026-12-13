"""Snap exported pitch-label frames onto the paint they show (gegen.pitchlabel export output), drop the ones that won't.

The user's points are clicked on the stitched picture; each frame gets them through that frame's stitch camera, and
wherever that camera is a little off (a fraction of a degree is several px) the labels slide off the lines. Per
frame: the labelled pitch's lines (same template and rays as the labels) are fitted onto gegen's line detector
(pitch.line_mask) by nudging the frame's turn (at most ~1.5 deg) and zoom (~10%), robustly. The labels are then
re-projected with the nudged camera. Frames whose lines still don't sit on paint go to DIR/_rejected (kept for a
look, not trained or scored on).

Usage: python -m gegen.kp_clean EXPORT_DIR [--min 0.4] [--dry] [--sheet OUT.jpg]
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from . import pitch as P
from . import pitchlabel as PL
from .kp_synth import keypoints_world, lines_world

CLIP = 12.0      # px (960 wide): a line point further than this from paint counts as "missing", not "far off"
NEAR = 3.0       # px: a line point this close to paint is "on paint"
MAX_TURN = np.radians(1.5)


def paint_ridges(img, thr=6.0, min_len=25, scales=(1.2, 2.0)):
    """Line paint as bright thin ridges (Hessian, two scales) on grass, whiter than the grass around them; long strokes
    only. Finds about twice the real line paint of pitch.line_mask (faint far lines) at the same precision
    (measured on the user's frame labels)."""
    img = cv2.resize(img, (1920, 1080)) if img.shape[:2] != (1080, 1920) else img
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    best = np.zeros_like(L)
    for s in scales:
        g = cv2.GaussianBlur(L, (0, 0), s)
        xx, yy, xy = cv2.Sobel(g, cv2.CV_32F, 2, 0), cv2.Sobel(g, cv2.CV_32F, 0, 2), cv2.Sobel(g, cv2.CV_32F, 1, 1)
        tr, root = xx + yy, np.sqrt(np.maximum((xx - yy) ** 2 / 4 + xy * xy, 0))
        lam, lam2 = tr / 2 - root, tr / 2 + root   # strongest (negative) and weakest curvature
        best = np.maximum(best, np.where(lam < 0, -lam - np.abs(lam2), 0) * s * s)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    grass = cv2.morphologyEx(cv2.inRange(hsv, P.GRASS_LO, P.GRASS_HI), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    m = ((best > thr) & (sat < np.minimum(0.8 * cv2.blur(sat, (61, 61)) + 10, 120)) & (grass > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= min_len
    keep[0] = False
    return keep[lab].astype(np.uint8)


def dist_to_paint(img):
    """Distance (px, 960x540) from every pixel to the nearest detected line paint."""
    m = (cv2.resize(paint_ridges(img).astype(np.float32), (960, 540), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    return cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 3)


def project(X, R, f):
    c = X @ R.T
    front = c[:, 2] > 1e-6
    uv = c[:, :2] / np.where(front, c[:, 2], 1)[:, None] * f * PL.S + [480, 270]
    uv[~front] = np.nan
    return uv


def inside(uv):
    return np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < 960) & (uv[:, 1] >= 0) & (uv[:, 1] < 540)


def on_share(uv, dt):
    ok = inside(uv)
    if ok.sum() < 30:
        return np.nan
    d = map_coordinates(dt, [uv[ok, 1], uv[ok, 0]], order=1)
    return float((d <= NEAR).mean())


def snap(Xl, R, f, dt):
    """Nudged (R, f) that lays the line rays Xl on the paint (distance map dt)."""
    def res(z):
        Rz = cv2.Rodrigues(np.asarray(z[:3], float))[0] @ R
        uv = project(Xl, Rz, f * np.exp(z[3]))
        ok = inside(uv)
        d = np.full(len(uv), CLIP)
        if ok.any():
            d[ok] = np.minimum(map_coordinates(dt, [uv[ok, 1], uv[ok, 0]], order=1), CLIP)
        return np.r_[d, 30 * np.asarray(z[:3]) / MAX_TURN, 30 * z[3] / 0.1]
    best = None
    for z0 in ([0, 0, 0, 0], [0, 0.004, 0, 0], [0, -0.004, 0, 0], [0.004, 0, 0, 0], [-0.004, 0, 0, 0]):   # a few starts: ~0.25 deg
        r = least_squares(res, np.array(z0, float), loss="soft_l1", f_scale=3.0, x_scale=[0.003, 0.003, 0.003, 0.02])
        if best is None or r.cost < best.cost:
            best = r
    z = best.x
    return cv2.Rodrigues(z[:3])[0] @ R, f * np.exp(z[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--min", type=float, default=0.4, help="share of the in-view line points on paint after snapping")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--sheet", default=None, help="draw before (red) / after (yellow) for one frame per pitch")
    a = ap.parse_args()
    labs = PL.load()
    tiles = []
    for d in sorted(p for p in a.dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        f = PL.trusted_fit(d.name, labs[d.name])
        cam = pd.read_parquet(PL.DIR / d.name / "pitchmap_camera.parquet")
        def rays(pts):
            X = np.c_[np.nan_to_num(pts), np.ones(len(pts))] @ f["H"].T
            return X / (np.linalg.norm(X, axis=1, keepdims=True) * np.sign(X[:, 2:]))
        before, after, kept = [], [], 0
        jss = sorted(d.glob("*.json"))
        for i, js in enumerate(jss):
            meta = json.loads(js.read_text())
            t = int(js.stem.rsplit("_", 1)[1]) / 10
            row = cam.iloc[(cam.t - t).abs().argmin()]
            R0 = cv2.Rodrigues(np.array([row.rx, row.ry, row.rz]))[0]
            Xl = rays(np.concatenate([np.concatenate([np.linspace(p, q, 25) for p, q in zip(l[:-1], l[1:])]) for l in lines_world(meta["q"])]))
            img = cv2.imread(str(js.with_suffix(".jpg")))
            dt = dist_to_paint(img)
            s0 = on_share(project(Xl, R0, row.f), dt)
            R1, f1 = snap(Xl, R0, row.f, dt)
            s1 = on_share(project(Xl, R1, f1), dt)
            if not s1 >= s0:   # snapping made it worse (or found nothing): keep the original camera
                R1, f1, s1 = R0, row.f, s0
            before.append(s0); after.append(s1)
            good = s1 == s1 and s1 >= a.min
            kept += good
            if a.sheet and i == len(jss) // 2:
                v = img.copy()
                for R_, f_, col in ((R0, row.f, (0, 0, 255)), (R1, f1, (0, 255, 255))):
                    uv = project(Xl, R_, f_)
                    for p in uv[inside(uv)].astype(int):
                        cv2.circle(v, (int(p[0]), int(p[1])), 1, col, -1)
                cv2.putText(v, f"{d.name}: {s0:.0%} -> {s1:.0%} on paint", (10, 30), 0, 0.8, (255, 255, 255), 2)
                tiles.append(v)
            if a.dry:
                continue
            if good:
                kw = keypoints_world(meta["q"]); has = np.isfinite(kw[:, 0])
                uv = project(rays(kw), R1, f1)
                ok = has & inside(uv)
                uv[~ok] = -1
                meta["kp"] = np.round(uv, 1).tolist(); meta["snapped"] = True
                js.write_text(json.dumps(meta))
            else:
                rej = a.dir / "_rejected" / d.name; rej.mkdir(parents=True, exist_ok=True)
                for ext in (".jpg", ".json"):
                    shutil.move(str(js.with_suffix(ext)), rej / js.with_suffix(ext).name)
        b, c = np.array(before, float), np.array(after, float)
        print(f"{d.name}: kept {kept}/{len(c)}, lines on paint median {np.nanmedian(b):.0%} -> {np.nanmedian(c):.0%}", flush=True)
    if a.sheet and tiles:
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack([cv2.resize(t_, (640, 360)) for t_ in tiles[k:k + 3]]) for k in range(0, len(tiles), 3)]
        cv2.imwrite(a.sheet, np.vstack(rows))


if __name__ == "__main__":
    # self-check: a camera turned 0.5 deg off is snapped back onto a painted line
    m = np.ones((540, 960), np.uint8); m[300, :] = 0
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    X = np.c_[np.linspace(-0.5, 0.5, 200), np.full(200, 30 / (1600 * PL.S)), np.ones(200)]
    off = cv2.Rodrigues(np.array([np.radians(0.5), 0, 0]))[0]
    R1, f1 = snap(X, off, 1600.0, dt)
    assert on_share(project(X, R1, f1), dt) > 0.9, on_share(project(X, R1, f1), dt)
    main()
