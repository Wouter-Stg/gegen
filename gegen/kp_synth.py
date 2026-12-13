"""Training data for the pitch keypoint model on amateur pitches (any size / format).

Each sample: a 960x540 image + the image positions of PnLCalib's 57 pitch keypoints for *that* pitch's own geometry
(length, width, box sizes, goal width, centre circle), NaN where the point is out of view or the marking doesn't exist.

Sources:
- synth(): rendered pitches of every format (5v5 ... 11v11) seen from tripod / Veo-like cameras, with grass stripes,
  worn paint, other-sport lines in other colours, sky/fence/trees, player-like clutter, lighting and night looks.
- from_run(): frames of an analysed match whose calibration is right (camera.parquet + pitch size): real images.

Usage: python -m gegen.kp_synth OUT_DIR --synth 6000 [--run runs/sunday --video data/raw/x.mp4 --every 1.0 --pitch 90x55]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .anysize import _KP

W_IMG, H_IMG = 960, 540
N_KP = 57


def keypoints_world(q):
    """All 57 keypoints (metres) for template q = (L, W, goal_w, d1, w1, d2, w2, r_circle, spot, has_six, has_circle).
    NaN where that marking doesn't exist on this pitch."""
    L, W, g, d1, w1, d2, w2, r, spot, six, circ = q
    nan = (np.nan, np.nan)
    X = {0: 0, 5.5: d1, 16.5: d2, 52.5: L / 2, 88.5: L - d2, 99.5: L - d1, 105: L}
    Y = {0: 0, 13.84: W / 2 - w2 / 2, 24.84: W / 2 - w1 / 2, 30.34: W / 2 - g / 2, 37.66: W / 2 + g / 2,
         43.16: W / 2 + w1 / 2, 54.16: W / 2 + w2 / 2, 68: W, 34: W / 2}
    pts = []
    for k, (x, y) in enumerate(_KP, start=1):
        kx, ky = round(x, 2), round(y, 2)
        if kx in X and ky in Y:
            p = (X[kx], Y[ky])
            if not six and (kx in (5.5, 99.5) or ky in (24.84, 43.16)):
                p = nan
        elif kx == 52.5 or (kx in (43.35, 61.5, 46.03, 58.97, 43.68, 61.31)):   # centre-circle points
            a = np.arctan2(y - 34, x - 52.5)
            p = (L / 2 + r * np.cos(a), W / 2 + r * np.sin(a)) if circ else nan
        else:   # penalty spot, box-front centre, arc points: relative to the nearer goal line
            left = x < 52.5
            gx = 0 if left else L
            sgn = 1 if left else -1
            dx = x if left else 105 - x
            if abs(dx - 11) < 1e-6:
                p = (gx + sgn * spot, W / 2)
            elif abs(dx - 16.5) < 1e-6 and abs(y - 34) < 1e-6:
                p = (gx + sgn * d2, W / 2)
            else:   # on the penalty arc (radius 9.15 about the spot in 11v11): keep the angle, use this pitch's arc
                a = np.arctan2(y - 34, dx - 11)
                ra = r
                ok = circ and spot + ra > d2
                px, py = spot + ra * np.cos(a), W / 2 + ra * np.sin(a)
                if abs(dx - 16.5) < 1e-6:   # box front ∩ arc
                    h = ra ** 2 - (d2 - spot) ** 2
                    ok = ok and h > 0
                    px, py = d2, W / 2 + np.sign(y - 34) * np.sqrt(max(h, 0))
                p = (gx + sgn * px, py) if ok else nan
        pts.append(p)
    return np.array(pts, float)


def random_pitch(rng):
    fmt = rng.choice(["11", "9", "7", "5"], p=[0.35, 0.25, 0.22, 0.18])
    if fmt == "11":
        L = rng.uniform(85, 110); W = L / rng.uniform(1.35, 1.75)
        g, d1, w1, d2, w2, r, spot, six = 7.32, 5.5, 18.32, 16.5, 40.32, 9.15, 11.0, True
    elif fmt == "9":
        L = rng.uniform(60, 82); W = L / rng.uniform(1.4, 1.75)
        g = 4.88; d2 = rng.uniform(8, 14); w2 = rng.uniform(14, 32); r = rng.uniform(5.5, 8); spot = 0.67 * d2
        six = rng.random() < 0.5; d1, w1 = rng.uniform(3, 5), rng.uniform(8, 13)
    elif fmt == "7":
        L = rng.uniform(45, 62); W = L / rng.uniform(1.35, 1.7)
        g = 3.66; d2 = rng.uniform(7, 10); w2 = rng.uniform(12, 20); r = rng.uniform(4, 6.5); spot = 0.75 * d2
        six = False; d1, w1 = 3.0, 8.0
    else:
        L = rng.uniform(30, 42); W = L / rng.uniform(1.3, 1.6)
        g = 3.66; d2 = rng.uniform(5, 8); w2 = rng.uniform(10, 16); r = rng.uniform(3, 5); spot = 0.8 * d2
        six = False; d1, w1 = 2.0, 6.0
    w2 = min(w2, W - 4); w1 = min(w1, w2 - 2); g = min(g, w1 - 1 if six else w2 - 2)
    circ = rng.random() < 0.9
    return np.array([L, W, g, d1, w1, d2, w2, r, spot, float(six), float(circ)])


def lines_world(q):
    """Pitch markings as polylines (metres) for template q."""
    L, W, g, d1, w1, d2, w2, r, spot, six, circ = q
    def arc(cx, cy, rr, a0, a1, n=64):
        a = np.linspace(a0, a1, n)
        return np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a)]
    def box(x0, d, w, s):
        return np.array([[x0, W / 2 - w / 2], [x0 + s * d, W / 2 - w / 2], [x0 + s * d, W / 2 + w / 2], [x0, W / 2 + w / 2]])
    out = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]]), np.array([[L / 2, 0], [L / 2, W]])]
    if circ:
        out.append(arc(L / 2, W / 2, r, 0, 2 * np.pi, 128))
    for x0, s in ((0, 1), (L, -1)):
        out.append(box(x0, d2, w2, s))
        if six:
            out.append(box(x0, d1, w1, s))
        if circ and spot + r > d2:
            a = np.arccos((d2 - spot) / r)
            out.append(arc(x0 + s * spot, W / 2, r, -a, a) if s == 1 else arc(x0 + s * spot, W / 2, r, np.pi - a, np.pi + a))
    return out


def camera(q, rng):
    """A tripod / Veo-like camera beside the near touchline, aimed at a random point of the pitch."""
    L, W = q[0], q[1]
    # Veo / tripod spots: anywhere along the near touchline out to beyond the corners, 1.5 m (short stand) to 14 m
    C = np.array([rng.uniform(-0.15, 1.15) * L, W + rng.uniform(0.5, 12), -rng.uniform(1.5, 14)])
    if rng.random() < 0.15:   # behind a goal
        C[:2] = [rng.choice([-rng.uniform(2, 10), L + rng.uniform(2, 10)]), rng.uniform(0, W)]
    target = np.array([rng.uniform(0.05, 0.95) * L, rng.uniform(0.05, 0.85) * W, 0.0])
    z = target - C; z /= np.linalg.norm(z)
    down = np.array([0, 0, 1.0])                   # world z points down (camera height is negative z)
    y = down - z * (down @ z); y /= np.linalg.norm(y)   # image down
    x = np.cross(y, z)                             # image right (x, y, z right-handed)
    roll = np.radians(rng.normal(0, 1.5))
    x, y = np.cos(roll) * x + np.sin(roll) * y, -np.sin(roll) * x + np.cos(roll) * y
    R = np.stack([x, y, z])
    fov = np.radians(rng.uniform(35, 95))
    f = (W_IMG / 2) / np.tan(fov / 2)
    K = np.array([[f, 0, W_IMG / 2], [0, f, H_IMG / 2], [0, 0, 1.0]])
    return K, R, C


def project(K, R, C, pts):
    Xc = (np.c_[pts, np.zeros(len(pts))] - C) @ R.T
    ok = Xc[:, 2] > 0.5
    uv = (Xc[:, :2] / np.where(ok, Xc[:, 2], 1)[:, None]) * K[0, 0] + K[:2, 2]
    return uv, ok


def ground_h(K, R, C):
    """Ground plane (x, y metres) -> image homography."""
    t = -R @ C
    return K @ np.c_[R[:, 0], R[:, 1], t]


def render(q, K, R, C, rng):
    L, W = q[0], q[1]
    ppm, m = 20, 25            # top-down canvas: px per metre, margin (m) around the pitch
    cw, ch = int((L + 2 * m) * ppm), int((W + 2 * m) * ppm)
    night = rng.random() < 0.2
    base = np.array(rng.choice([[40, 110, 50], [45, 120, 70], [60, 130, 110], [35, 95, 60], [70, 120, 120]]), float)
    if night:
        base *= 0.6
    can = np.empty((ch, cw, 3), np.float32); can[:] = base
    band = rng.uniform(4, 9) * ppm   # mowing stripes along the pitch
    xs = np.arange(cw)
    stripe = ((xs // band) % 2)[None, :, None] * rng.uniform(-14, 14)
    can += stripe
    noise = cv2.resize(rng.normal(0, 10, (ch // 10 + 1, cw // 10 + 1)).astype(np.float32), (cw, ch))
    can += noise[..., None] + rng.normal(0, 6, (ch, cw, 1)).astype(np.float32)
    if rng.random() < 0.3:   # dry / patchy grass: straw-coloured patches (summer park pitches)
        straw = np.array(rng.choice([[90, 150, 170], [80, 140, 150], [100, 160, 180]]), float) * (0.6 if night else 1)
        pm = cv2.resize(rng.random((ch // 60 + 2, cw // 60 + 2)).astype(np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC)
        a = np.clip((pm - rng.uniform(0.2, 0.6)) * 2.5, 0, 1)[..., None] * rng.uniform(0.5, 1.0)
        can = can * (1 - a) + straw * a
    T = np.array([[ppm, 0, m * ppm], [0, ppm, m * ppm], [0, 0, 1.0]])   # metres -> canvas px
    # other-sport lines (yellow / red / blue / orange), never white
    for _ in range(rng.integers(0, 6)):
        col = rng.choice([[0, 220, 230], [40, 40, 210], [200, 90, 30], [0, 140, 255]]) * (0.6 if night else 1)
        if rng.random() < 0.6:
            a, b = rng.uniform([-5, -5], [L + 5, W + 5]), rng.uniform([-5, -5], [L + 5, W + 5])
            if rng.random() < 0.7:   # mostly axis-aligned like real markings
                if rng.random() < 0.5:
                    b[1] = a[1]
                else:
                    b[0] = a[0]
            pl = np.array([a, b])
        else:
            c = rng.uniform([0, 0], [L, W]); rr = rng.uniform(3, 12)
            pl = np.c_[c[0] + rr * np.cos(np.linspace(0, 2 * np.pi, 80)), c[1] + rr * np.sin(np.linspace(0, 2 * np.pi, 80))]
        cv2.polylines(can, [(np.c_[pl, np.ones(len(pl))] @ T.T)[:, :2].astype(np.int32)], False, col.tolist(), int(ppm * 0.1) + 1)
    # the pitch's white lines, worn in places
    wcol = [rng.uniform(190, 250)] * 3
    if night:
        wcol = [v * 0.85 for v in wcol]
    # faint paint (old, washed out, low contrast on pale grass): blend the white toward the grass colour
    if rng.random() < 0.35:
        fa = rng.uniform(0.25, 0.7)
        wcol = list(np.array(wcol) * fa + base * (1 - fa))
    wear_max = 0.6 if rng.random() < 0.3 else 0.15
    lw = max(1, int(ppm * rng.uniform(0.08, 0.14)))
    for pl in lines_world(q):
        dense = np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) * 2)))[:, None] for a, b in zip(pl[:-1], pl[1:])])
        worn = rng.random(len(dense)) < rng.uniform(0, wear_max)   # paint missing here and there (heavily on some pitches)
        start = 0
        for i in np.r_[np.flatnonzero(np.diff(worn.astype(int)) != 0) + 1, len(dense)]:
            seg = dense[start:i]
            if len(seg) > 1 and not worn[start]:
                cv2.polylines(can, [(np.c_[seg, np.ones(len(seg))] @ T.T)[:, :2].astype(np.int32)], False, wcol, lw)
            start = i
    can = np.clip(can, 0, 255).astype(np.uint8)
    # canvas -> image through the camera
    Hc = ground_h(K, R, C) @ np.linalg.inv(T)
    img = cv2.warpPerspective(can, Hc, (W_IMG, H_IMG), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    # beyond the canvas: surround (run-off, fence, trees, sky)
    valid = cv2.warpPerspective(np.ones((ch, cw), np.uint8), Hc, (W_IMG, H_IMG)) > 0
    # horizon row (ground point far ahead)
    far = C[:2] + 1e4 * (R[2, :2] / (np.linalg.norm(R[2, :2]) + 1e-9))
    hz, ok = project(K, R, C, far[None])
    hy = int(np.clip(hz[0, 1], -H_IMG, 2 * H_IMG)) if ok[0] else -1
    sky = np.array(rng.choice([[220, 200, 180], [200, 200, 200], [150, 120, 90], [40, 30, 20]]) if not night else [20, 15, 10], float)
    bg = np.empty((H_IMG, W_IMG, 3), np.float32)
    rows = np.arange(H_IMG)[:, None]
    bg[:] = sky
    green2 = base * rng.uniform(0.7, 1.0)
    bg[(rows >= hy).repeat(W_IMG, 1)] = green2
    tree_h = int(rng.uniform(10, 70))
    trees = (rows >= hy - tree_h) & (rows < hy + 2)
    bg[trees.repeat(W_IMG, 1)] = np.array(rng.choice([[30, 50, 40], [40, 60, 70], [20, 30, 30]]), float) * (0.5 if night else 1)
    bg += cv2.resize(rng.normal(0, 15, (H_IMG // 8, W_IMG // 8)).astype(np.float32), (W_IMG, H_IMG))[..., None]
    img = np.where(valid[..., None], img, np.clip(bg, 0, 255).astype(np.uint8))
    # people: dark/coloured blobs standing on the pitch, size from distance
    for _ in range(rng.integers(4, 26)):
        p = np.array([rng.uniform(0, L), rng.uniform(0, W)])
        uv, okp = project(K, R, C, p[None])
        top, okt = (None, False)
        if okp[0]:
            Xc = (np.r_[p, -1.8] - C) @ R.T
            if Xc[2] > 0.5:
                tuv = Xc[:2] / Xc[2] * K[0, 0] + K[:2, 2]
                hpx = uv[0, 1] - tuv[1]
                if 4 < hpx < 400 and 0 <= uv[0, 0] < W_IMG and 0 <= uv[0, 1] < H_IMG + hpx:
                    col = rng.choice([[30, 30, 30], [0, 90, 230], [200, 60, 20], [20, 20, 160], [230, 230, 230], [0, 200, 230]])
                    w_ = max(2, int(hpx * 0.28))
                    cv2.ellipse(img, (int(uv[0, 0]), int(uv[0, 1] - hpx / 2)), (w_ // 2, int(hpx / 2)), 0, 0, 360, col.tolist(), -1)
    # photometric
    img = img.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)
    if not night and rng.random() < 0.3:   # long shadows (trees, stands, low sun) across the pitch
        sh = np.zeros((H_IMG, W_IMG), np.float32)
        for _ in range(rng.integers(1, 4)):
            x0 = rng.uniform(-0.3, 1.0) * W_IMG; wdt = rng.uniform(0.1, 0.5) * W_IMG; sk = rng.uniform(-0.8, 0.8) * W_IMG
            poly = np.array([[x0, 0], [x0 + wdt, 0], [x0 + wdt + sk, H_IMG], [x0 + sk, H_IMG]], np.int32)
            cv2.fillPoly(sh, [poly], 1.0)
        sh = cv2.GaussianBlur(sh, (0, 0), rng.uniform(3, 15))
        img *= (1 - sh * rng.uniform(0.3, 0.55))[..., None]
    if night:   # floodlight pool
        cy, cx = rng.uniform(0, H_IMG), rng.uniform(0, W_IMG)
        yy, xx = np.mgrid[:H_IMG, :W_IMG]
        img *= (0.6 + 0.6 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (W_IMG * 0.5) ** 2)))[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.2))
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(45, 95))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def labels(q, K, R, C):
    kw = keypoints_world(q)
    uv = np.full((N_KP, 2), np.nan)
    has = np.isfinite(kw[:, 0])
    p, ok = project(K, R, C, np.nan_to_num(kw))
    inside = has & ok & (p[:, 0] >= 0) & (p[:, 0] < W_IMG) & (p[:, 1] >= 0) & (p[:, 1] < H_IMG)
    uv[inside] = p[inside]
    return uv, has


def synth(out, n, seed=0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    k = 0
    while k < n:
        q = random_pitch(rng)
        K, R, C = camera(q, rng)
        uv, has = labels(q, K, R, C)
        if np.isfinite(uv[:, 0]).sum() < 4:   # need some pitch points in view
            continue
        img = render(q, K, R, C, rng)
        cv2.imwrite(str(out / f"s{seed}_{k:06d}.jpg"), img)
        json.dump(dict(kp=np.where(np.isfinite(uv), uv, -1).round(1).tolist(), exists=has.tolist(), q=q.round(2).tolist()),
                  open(out / f"s{seed}_{k:06d}.json", "w"))
        k += 1


def from_run(out, run, video, every=1.0, pitch="105x68", tag="r"):
    """Real frames from a match whose calibration is right (homography per frame in camera.parquet)."""
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    L, W = (float(v) for v in pitch.split("x"))
    q = np.array([L, W, 7.32, 5.5, 18.32, 16.5, 40.32, 9.15, 11.0, 1.0, 1.0])
    kw = keypoints_world(q)
    cam = pd.read_parquet(Path(run) / "camera.parquet").drop_duplicates("t")
    cap = cv2.VideoCapture(str(video))
    last = -1e9
    for r in cam.itertuples():
        if r.t - last < every or getattr(r, "cost", 0) > 10:
            continue
        last = r.t
        if hasattr(r, "h0"):
            H = np.r_[[getattr(r, f"h{i}") for i in range(8)], 1.0].reshape(3, 3)
        else:
            from . import pitch as P
            H = P.Camera(np.load(Path(run) / "camera_C.npy"), (1920, 1080)).H(np.array([r.rx, r.ry, r.rz, r.f]))
        cap.set(cv2.CAP_PROP_POS_MSEC, r.t * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        S = np.diag([W_IMG / w, H_IMG / h, 1.0])
        q_ = np.c_[kw, np.ones(len(kw))] @ (S @ H).T
        front = np.sign(np.linalg.solve(H, [w / 2, 0.9 * h, 1.0])[2]) or 1.0
        okp = q_[:, 2] * front > 1e-6
        uv = q_[:, :2] / np.where(okp, q_[:, 2], 1)[:, None]
        inside = okp & (uv[:, 0] >= 0) & (uv[:, 0] < W_IMG) & (uv[:, 1] >= 0) & (uv[:, 1] < H_IMG)
        uv[~inside] = -1
        name = f"{tag}_{int(r.t * 10):06d}"
        cv2.imwrite(str(out / f"{name}.jpg"), cv2.resize(img, (W_IMG, H_IMG), interpolation=cv2.INTER_AREA))
        json.dump(dict(kp=uv.round(1).tolist(), exists=[True] * N_KP, q=q.tolist()), open(out / f"{name}.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--synth", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run")
    ap.add_argument("--video")
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--pitch", default="105x68")
    ap.add_argument("--tag", default="r")
    a = ap.parse_args()
    if a.synth:
        synth(a.out, a.synth, a.seed)
    if a.run:
        from_run(a.out, a.run, a.video, a.every, a.pitch, a.tag)
