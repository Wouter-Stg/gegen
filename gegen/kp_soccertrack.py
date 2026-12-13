"""Real amateur training views for the pitch keypoint model, cut from SoccerTrack v2 panoramas.

SoccerTrack v2 (CC BY 4.0, huggingface.co/datasets/atomscott/soccertrack-v2): university-level amateur matches
filmed by one fixed panoramic camera, calibrated per match (fisheye model: K, D, rvec, tvec; 65 hand-marked
points). Users don't upload panoramas, so we never train on them directly: each sampled panorama frame is
re-filmed as ordinary flat (pinhole) views from the *same* camera position (so players and posts stay physically
right), aimed at random parts of the pitch with phone-to-Veo lens angles. Labels = the standard 105 x 68 keypoints
projected into each view.

Usage: python -m gegen.kp_soccertrack data/soccertrack MATCH_ID OUT_DIR [--every 2.5] [--views 3]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .kp_synth import W_IMG, H_IMG, keypoints_world

STD_Q = np.array([105, 68, 7.32, 5.5, 18.32, 16.5, 40.32, 9.15, 11.0, 1.0, 1.0])
MAX_BLACK = 0.03    # views must lie inside the panorama (a black band never appears in real footage)


def calib(root, m):
    d = np.load(Path(root) / f"raw/{m}/{m}_camera_intrinsics.npz", allow_pickle=True)
    rv = np.array(d["rvecs"][0], float).reshape(3, 1)
    tv = np.array(d["tvecs"][0], float).reshape(3, 1)
    R = cv2.Rodrigues(rv)[0]
    return d["K"].astype(float), d["D"].astype(float), rv, tv, R, (-R.T @ tv).ravel()


def view(C, rng):
    """A flat virtual camera at C aimed at a random point of the pitch: K, R (world -> camera)."""
    target = np.array([rng.uniform(-3, 108), rng.uniform(-3, 71), 0.0])
    z = target - C
    z /= np.linalg.norm(z)
    down = np.array([0, 0, 1.0])                 # world z points down (camera height is negative z)
    y = down - z * (down @ z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    roll = np.radians(rng.normal(0, 1.5))
    x, y = np.cos(roll) * x + np.sin(roll) * y, -np.sin(roll) * x + np.cos(roll) * y
    f = (W_IMG / 2) / np.tan(np.radians(rng.uniform(30, 85)) / 2)
    return np.array([[f, 0, W_IMG / 2], [0, f, H_IMG / 2], [0, 0, 1.0]]), np.stack([x, y, z])


def remap_maps(Kv, Rv, C, K, D, rv, tv, R):
    """Per output pixel: where to sample the panorama."""
    step = 8   # the mapping is smooth: compute it on a coarse grid and scale it up (~60x fewer projections)
    gw, gh = W_IMG // step + 1, H_IMG // step + 1
    u, v = np.meshgrid(np.linspace(0, W_IMG - 1, gw), np.linspace(0, H_IMG - 1, gh))
    rays = np.stack([(u - Kv[0, 2]) / Kv[0, 0], (v - Kv[1, 2]) / Kv[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    P = C + (rays @ Rv) * 50.0                    # points along each viewing ray, in the world
    cam = P @ R.T + tv.ravel()
    ok = cam[:, 2] > 0.2 * np.linalg.norm(cam, axis=1)   # in front of the real camera's lens
    uv = cv2.fisheye.projectPoints(P[:, None].astype(np.float64), rv, tv, K, D)[0].reshape(-1, 2)
    uv[~ok] = -1e4
    size = (W_IMG, H_IMG)
    return (cv2.resize(uv[:, 0].reshape(gh, gw).astype(np.float32), size, interpolation=cv2.INTER_LINEAR),
            cv2.resize(uv[:, 1].reshape(gh, gw).astype(np.float32), size, interpolation=cv2.INTER_LINEAR))


def labels(Kv, Rv, C):
    kw = keypoints_world(STD_Q)
    Xc = (np.c_[kw, np.zeros(len(kw))] - C) @ Rv.T
    ok = Xc[:, 2] > 0.5
    uv = Xc[:, :2] / np.where(ok, Xc[:, 2], 1)[:, None] * Kv[0, 0] + Kv[:2, 2]
    inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < W_IMG) & (uv[:, 1] >= 0) & (uv[:, 1] < H_IMG)
    uv[~inside] = -1
    return uv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("match")
    ap.add_argument("out", type=Path)
    ap.add_argument("--every", type=float, default=2.5)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib-from", default=None, help="use another match's calibration (same camera and framing)")
    a = ap.parse_args()
    # the per-match calibrations can't tell a high camera + narrow lens from a low one + wide lens (all marked points
    # are on the far-away ground): 118575 comes out 0.2 m high. All four matches are the same mast and framing (marked
    # points agree within ~8 px), so the 7 m calibration of 117093 serves for all (~10 px on their own points).
    K, D, rv, tv, R, C = calib(a.root, a.calib_from or a.match)
    video = Path(a.root) / f"videos/{a.match}/{a.match}_panorama_1st_half.mp4"
    cap = cv2.VideoCapture(str(video))
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed + int(a.match))
    step = max(1, int(round(a.every * fps)))
    kept = 0
    for i in range(0, int(n)):
        if not cap.grab():   # decode in order: seeking in 4K video is slow
            break
        if i % step:
            continue
        ok, pano = cap.retrieve()
        if not ok:
            break
        for k in range(a.views):
            img = None
            for _ in range(25):   # retry until the view shows the pitch and lies inside the panorama
                Kv, Rv = view(C, rng)
                kp = labels(Kv, Rv, C)
                if (kp[:, 0] >= 0).sum() < 4:
                    continue
                mx, my = remap_maps(Kv, Rv, C, K, D, rv, tv, R)
                outside = (mx < 0) | (my < 0) | (mx >= pano.shape[1] - 1) | (my >= pano.shape[0] - 1)
                if outside.mean() <= MAX_BLACK:
                    img = cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    break
            if img is None:
                continue
            name = f"st{a.match}_{i:06d}_{k}"
            cv2.imwrite(str(a.out / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            json.dump(dict(kp=kp.round(1).tolist(), exists=[True] * len(kp), q=STD_Q.tolist()), open(a.out / f"{name}.json", "w"))
            kept += 1
        if i % (step * 50) == 0:
            print(f"{a.match}: frame {i}/{int(n)}, {kept} views", flush=True)
    print(f"{a.match}: {kept} views", flush=True)


if __name__ == "__main__":
    main()
