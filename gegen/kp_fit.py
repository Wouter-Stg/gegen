"""How well a pitch keypoint model fits the pitch on held-out labelled frames (gegen.pitchlabel export folders).

Per frame: the model's points -> one homography (standard pitch template -> image, RANSAC) -> the labelled points'
template positions projected through it, compared with where the user's labels put them (960x540 px).
Scores per model: frames with a fit, median error, share of frames within 15 px (about 1-2 m mid-pitch).
Also draws a sheet: per model a row of frames with the fitted pitch (yellow) and the labelled points (green).

Usage: python -m gegen.kp_fit OUT.jpg --val DIR [DIR ...] --weights W [W ...] [--per-dir 3]
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch

from .anysize import _KP
from .kp_eval import detect
from .kp_train import SKIP, model

WORLD = np.array(_KP, float)   # 57 template points (metres, 105 x 68)
GOOD_PX = 15.0


def template_lines():
    from . import pitch as P
    P.set_pitch(105, 68)
    return P.model_lines()


def fit_one(det, truth):
    """(homography or None, error px per labelled point) for one frame."""
    ks = [k for k in det if (k - 1) not in SKIP]
    if len(ks) < 4:
        return None, None
    src = WORLD[[k - 1 for k in ks]]
    dst = np.array([det[k] for k in ks], float)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
    if H is None or inl.sum() < 4:
        return None, None
    vis = [k for k in range(len(truth)) if truth[k][0] >= 0 and k not in SKIP]
    p = cv2.perspectiveTransform(WORLD[vis].reshape(-1, 1, 2), H).reshape(-1, 2)
    return H, np.hypot(*(p - np.array(truth)[vis]).T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--per-dir", type=int, default=3)
    a = ap.parse_args()
    files = {d: sorted(glob.glob(os.path.join(d, "*.jpg"))) for d in a.val}
    show = [f for d, fs in files.items() for f in (fs[len(fs) // (a.per_dir + 1)::max(1, len(fs) // (a.per_dir + 1))][:a.per_dir] if fs else [])]
    lines = template_lines()
    rows = []
    for w in a.weights:
        m = model(w, "cuda:0").eval()
        name = w.replace("\\", "/").split("/")[-2]
        errs, fitted, total, good = [], 0, 0, 0
        for d, fs in files.items():
            de, dg, dn = [], 0, 0
            for f in fs:
                img = cv2.imread(f); truth = json.load(open(f[:-4] + ".json"))["kp"]
                H, e = fit_one(detect(m, [img])[0], truth)
                total += 1; dn += 1
                if e is not None and len(e):
                    fitted += 1; med = float(np.median(e)); errs.append(med); de.append(med)
                    good += med <= GOOD_PX; dg += med <= GOOD_PX
            print(f"  {name} {os.path.basename(d.rstrip('/').rstrip(chr(92)))}: fitted {len(de)}/{dn}, good {dg}/{dn}, "
                  f"median {np.median(de) if de else float('nan'):.1f} px", flush=True)
        print(f"{name}: frames fitted {fitted}/{total} ({fitted / max(1, total):.0%}), median error {np.median(errs) if errs else float('nan'):.1f} px, "
              f"good fits (<= {GOOD_PX:.0f} px) {good}/{total} ({good / max(1, total):.0%})", flush=True)
        tiles = []
        for f in show:
            img = cv2.imread(f); truth = json.load(open(f[:-4] + ".json"))["kp"]
            H, e = fit_one(detect(m, [img])[0], truth)
            for x, y in truth:
                if x >= 0:
                    cv2.circle(img, (int(x), int(y)), 5, (0, 220, 0), -1)
            if H is not None:
                for l in lines:
                    p = cv2.perspectiveTransform(np.asarray(l, float).reshape(-1, 1, 2), H).reshape(-1, 2)
                    cv2.polylines(img, [np.round(p).astype(np.int32)], False, (0, 230, 255), 2)
            txt = f"{name}: " + (f"{np.median(e):.0f} px off" if e is not None and len(e) else "no fit")
            cv2.putText(img, txt, (10, 30), 0, 0.9, (0, 0, 0), 4); cv2.putText(img, txt, (10, 30), 0, 0.9, (255, 255, 255), 2)
            tiles.append(cv2.resize(img, (480, 270)))
        rows.append(np.hstack(tiles) if tiles else np.zeros((270, 480, 3), np.uint8))
        del m; torch.cuda.empty_cache()
    cv2.imwrite(a.out, np.vstack(rows))


if __name__ == "__main__":
    H, e = fit_one({k + 1: tuple(WORLD[k] * 5 + 10) for k in range(57) if k not in SKIP},
                   [list(WORLD[k] * 5 + 10) if k < 10 else [-1, -1] for k in range(57)])
    assert H is not None and np.max(e) < 1e-3, e   # self-check: a perfect scaled pitch fits exactly
    main()
