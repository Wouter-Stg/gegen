"""Pitch-line labels: one stitched whole-pitch picture per venue, on which the user clicks the named pitch points.

stitch: a few minutes of a fixed-spot pan/zoom recording -> each frame's turn and zoom from the pictures alone
        (SIFT matches between frames; the camera only turns, so every match is one ray seen twice), no pitch or
        detector needed. Written as a gegen camera track, so gegen.panofit.build_map stitches pitchmap.jpg from it.
        Gravity: the camera pans about the vertical, so "up" is the direction all frames' x-axes are square to.
label:  the dashboard's "Label pitches" page (#/pitches) puts the user's points in data/pitches/labels.json:
        {pitch: {name: [u, v] in pitchmap.jpg px}} with names from gegen.panofit.handles().
export: per pitch, the clicked rays fix a pitch template (length, width, standard marks) and the ground plane;
        every labelled frame then gets all 57 keypoints (gegen.kp_synth format: 960x540 jpg + json, -1 = not in view).

Usage: python -m gegen.pitchlabel stitch VIDEO NAME [--start S] [--dur S]
       python -m gegen.pitchlabel export OUT_DIR [--every 2]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from . import db

DIR = db.ROOT / "data" / "pitches"
LABELS = DIR / "labels.json"
S = 0.5            # work at 960x540
F0 = 1600.0        # first guess of the focal length (1920 px wide); the solve finds it (checked on Sunday against box vanishing points)
STEP = 1.0         # seconds between frames tracked


def _rays(uv, f):
    d = np.c_[(uv - [480, 270]) / (f * S), np.ones(len(uv))]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _match(fa, fb, flann):
    if fa[1] is None or fb[1] is None or len(fa[0]) < 30 or len(fb[0]) < 30:
        return None
    m = [a for a, b in (x for x in flann.knnMatch(fa[1], fb[1], k=2) if len(x) == 2) if a.distance < 0.75 * b.distance]
    if len(m) < 30:
        return None
    a = fa[0][[x.queryIdx for x in m]]; b = fb[0][[x.trainIdx for x in m]]
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if H is None or inl.sum() < 30:
        return None
    inl = inl.ravel() > 0
    a, b = a[inl], b[inl]
    if np.median(np.linalg.norm(a - b, axis=1)) > 2:   # frames apart: drop static overlay points (logo, score)
        keep = np.linalg.norm(a - b, axis=1) > 1
        a, b = a[keep], b[keep]
    k = np.random.default_rng(0).permutation(len(a))[:40]
    return a[k], b[k]


def _rodrigues(r):
    th = np.linalg.norm(r, axis=1)[:, None, None] + 1e-12
    k = r / th[:, :, 0]
    Kx = np.zeros((len(r), 3, 3))
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    Kx -= Kx.transpose(0, 2, 1)
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def _solve(n, pairs, r0, lf0, fprior=0.0):
    """Turn (world->camera rotation vector) and log focal per frame: every matched point is one ray seen by two frames."""
    I = np.concatenate([np.full(len(a), i) for i, _, a, _ in pairs]); Jf = np.concatenate([np.full(len(a), j) for _, j, a, _ in pairs])
    A = np.concatenate([a for _, _, a, _ in pairs]) - [480, 270]; B = np.concatenate([b for _, _, _, b in pairs]) - [480, 270]
    def world(uv, f, R):
        d = np.c_[uv / (f * S)[:, None], np.ones(len(uv))]
        return np.einsum("nk,nkl->nl", d / np.linalg.norm(d, axis=1, keepdims=True), R)
    def res(x):
        r, lf = x[:3 * n].reshape(n, 3), x[3 * n:]
        R, f = _rodrigues(r), np.exp(lf)
        return np.concatenate([(world(A, f[I], R[I]) - world(B, f[Jf], R[Jf])).ravel(), 10 * r[0], 0.01 * np.diff(lf), fprior * (lf - np.log(F0))])   # fprior: hold the zoom (a camera that hardly turns can't tell it)
    m = len(I)
    J = lil_matrix((3 * m + 3 + n - 1 + n, 4 * n), dtype=int)
    rows = np.arange(3 * m)
    for fr in (np.repeat(I, 3), np.repeat(Jf, 3)):
        for c in range(3):
            J[rows, 3 * fr + c] = 1
        J[rows, 3 * n + fr] = 1
    J[3 * m:3 * m + 3, 0:3] = 1
    k = np.arange(n - 1)
    J[3 * m + 3 + k, 3 * n + k] = 1; J[3 * m + 3 + k, 3 * n + k + 1] = 1
    J[3 * m + 3 + n - 1 + np.arange(n), 3 * n + np.arange(n)] = 1
    x = least_squares(res, np.r_[r0.ravel(), lf0], jac_sparsity=J, loss="soft_l1", f_scale=0.003, x_scale="jac", max_nfev=60).x
    return x[:3 * n].reshape(n, 3), x[3 * n:], res(x)


def stitch(video, name, start=0.0, dur=240.0, log=print):
    out = DIR / name; out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    sift = cv2.SIFT_create(nfeatures=2000)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=40))
    ts, feats = [], []
    t_end = min(start + dur, cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1))
    for t in np.arange(start, t_end, STEP):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(g, None)
        ts.append(t); feats.append((np.float32([p.pt for p in kp]), des))
    n = len(ts)
    import time
    t0 = time.time()
    log(f"{name}: {n} frames")
    # chain: neighbours 1 and 2 steps apart; frames that match nothing before them start a new piece (dropped later)
    pairs, r0, lf0 = [], np.zeros((n, 3)), np.full(n, np.log(F0))
    linked = np.zeros(n, bool); linked[0] = True
    for i in range(1, n):
        for d in (1, 2, 4):
            if i - d >= 0:
                m = _match(feats[i - d], feats[i], flann)
                if m is not None:
                    pairs.append((i - d, i, *m))
                    if not linked[i] and linked[i - d]:
                        M = np.linalg.inv(cv2.findHomography(m[0], m[1])[0])   # frame i -> frame i-d
                        K = np.diag([F0 * S, F0 * S, 1.0]); K[:2, 2] = [480, 270]
                        A = np.linalg.inv(K) @ M @ K   # ~ R_rel^T: rays of frame i in frame i-d's axes
                        A *= np.sign(np.linalg.det(A))
                        U, _, Vt = np.linalg.svd(A)
                        Rrel = U @ Vt
                        r0[i] = cv2.Rodrigues(Rrel.T @ cv2.Rodrigues(r0[i - d])[0])[0].ravel()
                        linked[i] = True
        if not linked[i]:
            r0[i] = r0[i - 1]
    log(f"{name}: chain matched {time.time() - t0:.0f}s"); t0 = time.time()
    r, lf, _ = _solve(n, pairs, r0, lf0)
    log(f"{name}: first solve {time.time() - t0:.0f}s"); t0 = time.time()
    # loop closures: frames far apart in time looking the same way
    Rs = [cv2.Rodrigues(v)[0] for v in r]
    look = np.array([R[2] for R in Rs])
    have = {(i, j) for i, j, _, _ in pairs}
    for i in range(n):
        near = np.where((look @ look[i] > np.cos(np.radians(8))) & (np.arange(n) > i + 8 / STEP))[0]
        for j in near[::max(1, len(near) // 3)][:3]:
            if (i, j) not in have and linked[i] and linked[j]:
                m = _match(feats[i], feats[j], flann)
                if m is not None:
                    pairs.append((i, j, *m))
    log(f"{name}: loops matched {time.time() - t0:.0f}s"); t0 = time.time()
    r, lf, rr = _solve(n, pairs, r, lf)
    if not 0.2 < np.exp(np.median(lf)) / F0 < 5:   # zoom ran away: the camera hardly turns; hold it at the usual value
        log(f"{name}: zoom unknown (focal {np.exp(np.median(lf)):.0f}), held at {F0:.0f}")
        r, lf, rr = _solve(n, pairs, r0, np.full(n, np.log(F0)), fprior=1.0)
    log(f"{name}: second solve {time.time() - t0:.0f}s"); t0 = time.time()
    # per-frame fit: median angle error of its matches (degrees)
    err = np.full(n, np.inf)
    k, per = 0, [[] for _ in range(n)]
    for i, j, a, _ in pairs:
        e = np.degrees(np.linalg.norm(rr[k:k + 3 * len(a)].reshape(-1, 3), axis=1)); k += 3 * len(a)
        per[i].append(e); per[j].append(e)
    for i in range(n):
        if per[i]:
            err[i] = np.median(np.concatenate(per[i]))
    good = err < 0.2
    # gravity: x-axes (camera right) of all frames lie in the horizontal plane; z down = camera's mean down side
    Rs = np.array([cv2.Rodrigues(v)[0] for v in r])
    X = Rs[good, 0, :]
    ev, vec = np.linalg.eigh(X.T @ X)
    up = vec[:, 0]
    down = up if (Rs[good, 1, :] @ up).mean() > 0 else -up   # camera y points down in the picture
    if ev[1] < 0.03 * len(X):   # hardly turns: the pan axis is unknown; assume level, looking ~15 deg down
        t = np.radians(15)
        down = (np.cos(t) * Rs[good, 1, :] + np.sin(t) * Rs[good, 2, :]).mean(0); down /= np.linalg.norm(down)
    fwd = Rs[good, 2, :].mean(0); fwd -= down * (fwd @ down); fwd /= np.linalg.norm(fwd)
    W = np.stack([fwd, np.cross(down, fwd), down])   # old world -> new world (x forward, y right, z down)
    cam = []
    for t, R, l, e, g in zip(ts, Rs, lf, err, good):
        cam.append(dict(t=t, **dict(zip(("rx", "ry", "rz"), cv2.Rodrigues(R @ W.T)[0].ravel())), f=float(np.exp(l)),
                        cost=1.0 if g else 99.0))
    cam = pd.DataFrame(cam)
    cam.to_parquet(out / "pitchmap_camera_all.parquet")
    np.save(out / "camera_C.npy", np.zeros(3))
    from . import panofit
    panofit.build_map(out, video, step=2.0)
    log(f"{name}: picture {time.time() - t0:.0f}s")
    url = f"https://www.youtube.com/watch?v={name[3:]}" if name.startswith("pl_") else None   # downloaded clips: pl_<youtube id>
    (out / "source.json").write_text(json.dumps(dict(video=str(video), url=url, start=start, dur=dur, frames=n,
                                                     good=int(good.sum()), err_med=float(np.median(err[good])) if good.any() else None)))
    log(f"{name}: {good.sum()}/{n} frames placed, median error {np.median(err[good]):.3f} deg")
    try:
        auto(name, log)
    except Exception as e:   # the page then starts from an empty pitch
        log(f"{name}: no automatic pitch ({e})")
    return out


# ---------------- labels -----------------

def load():
    return json.loads(LABELS.read_text()) if LABELS.exists() else {}


def save(labels):
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = LABELS.with_suffix(".tmp")
    tmp.write_text(json.dumps(labels, indent=1))
    tmp.replace(LABELS)


# order the page asks for the points: outline, halfway and circle, then each box from the goal line out
ORDER = ["corner_far_left", "halfway_far", "corner_far_right", "corner_near_right", "halfway_near", "corner_near_left",
         "circle_far", "circle_near",
         "boxline_left_far", "box_left_far", "box_left_near", "boxline_left_near",
         "sixline_left_far", "six_left_far", "six_left_near", "sixline_left_near",
         "boxline_right_far", "box_right_far", "box_right_near", "boxline_right_near",
         "sixline_right_far", "six_right_far", "six_right_near", "sixline_right_near"]
STD = np.array([105, 68, 16.5, 40.32, 5.5, 18.32, 9.15])   # L, W, box depth/width, six depth/width, circle radius


def _metres(m):
    """Named points (gegen.panofit.handles names) for marks m = (L, W, d2, w2, d1, w1, r)."""
    L, W, d2, w2, d1, w1, r = m
    out = {"circle_far": (L / 2, W / 2 - r), "circle_near": (L / 2, W / 2 + r), "halfway_far": (L / 2, 0), "halfway_near": (L / 2, W),
           "corner_far_left": (0, 0), "corner_far_right": (L, 0), "corner_near_left": (0, W), "corner_near_right": (L, W)}
    for side, x0, s in (("left", 0, 1), ("right", L, -1)):
        for end, sg in (("far", -1), ("near", 1)):
            out[f"box_{side}_{end}"] = (x0 + s * d2, W / 2 + sg * w2 / 2); out[f"boxline_{side}_{end}"] = (x0, W / 2 + sg * w2 / 2)
            out[f"six_{side}_{end}"] = (x0 + s * d1, W / 2 + sg * w1 / 2); out[f"sixline_{side}_{end}"] = (x0, W / 2 + sg * w1 / 2)
    return out


STD_NAMES = set(_metres(STD))


def _view(name):
    pn = np.load(DIR / name / "pitchmap.npz")
    return float(pn["az0"]), float(pn["el0"]), [int(v) for v in pn["crop"]]


def _general(X):
    """Some 4 of the points have no 3 on one line (else the pitch plane isn't fixed)."""
    from itertools import combinations
    def area(a, b, c):
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return any(all(area(*t) > 1 for t in combinations(q, 3)) for q in combinations(X, 4))


def fit(name, points, weight=None):
    """Pitch template + ground plane from the clicked points. points {name: [u, v] in pitchmap.jpg px or None}.
    The camera only turns, so pitch metres -> view rays is one homography H. Length fixed at 105 (proportions are all
    a picture shows); marks pulled weakly to standard proportions so points not clicked still have a place.
    weight {name: w}: a weighted plain least squares instead (the user's dots pulling the automatic guess along,
    which the outlier-proof loss would otherwise ignore).
    Returns dict(H, marks, err_deg) or None without 4 points in general position."""
    from .panofit import pix_to_rays
    pts = {k: v for k, v in points.items() if v is not None and k in STD_NAMES}
    if len(pts) < 4:
        return None
    az0, el0, crop = _view(name)
    names = list(pts)
    rays = pix_to_rays(np.array([pts[k][0] + crop[0] for k in names]), np.array([pts[k][1] + crop[1] for k in names]), az0, el0)
    g = rays[:, :2] / rays[:, 2:]   # rays below the horizon on the plane z = 1
    m0 = _metres(STD)
    X = np.array([m0[k] for k in names], float)
    if not _general(X):   # e.g. only touchline + halfway points: many pitches fit them
        return None
    H0, _ = cv2.findHomography(X, g) if len(names) > 4 else (cv2.getPerspectiveTransform(X.astype(np.float32), g.astype(np.float32)), None)
    if H0 is None:
        return None
    H0 = np.linalg.inv(np.diag([1, 1, 1.0])) @ H0
    H0 /= np.linalg.norm(H0)
    wt = np.repeat([(weight or {}).get(k, 1.0) for k in names], 3)
    loss = dict(loss="linear") if weight else dict(loss="soft_l1", f_scale=0.002)
    def res(x):
        H, m = x[:9].reshape(3, 3), np.r_[105, x[9:]]
        mm = _metres(m)
        p = np.c_[[mm[k] for k in names], np.ones(len(names))] @ H.T
        p /= np.linalg.norm(p, axis=1, keepdims=True) * np.sign(p[:, 2:])
        return np.r_[wt * (p - rays).ravel(), 1e-3 * (m[1:] / STD[1:] - 1), np.linalg.norm(H) - 1]
    def res_h(h):   # stage 1: standard proportions, place the pitch only
        return res(np.r_[h, STD[1:]])[:3 * len(names)]
    h = least_squares(res_h, H0.ravel(), **loss).x
    x = least_squares(res, np.r_[h, STD[1:]], **loss).x
    r = res(x)[:3 * len(names)].reshape(-1, 3) / wt.reshape(-1, 3)
    return dict(H=x[:9].reshape(3, 3), marks=np.r_[105, x[9:]], err_deg={k: float(np.degrees(np.linalg.norm(e))) for k, e in zip(names, r)})


def overlay(name, f):
    """The fitted pitch's lines in pitchmap.jpg px (for drawing on the labelling page)."""
    from .panofit import rays_to_pix
    from .kp_synth import lines_world
    az0, el0, crop = _view(name)
    L, W, d2, w2, d1, w1, r = f["marks"]
    out = []
    for ln in lines_world((L, W, 7.32 * w1 / 18.32, d1, w1, d2, w2, r, 11 * d2 / 16.5, 1, 1)):
        ln = np.concatenate([np.linspace(a, b, 20) for a, b in zip(ln[:-1], ln[1:])])   # straight in metres, curved in the picture
        p = np.c_[ln, np.ones(len(ln))] @ f["H"].T
        p /= np.linalg.norm(p, axis=1, keepdims=True) * np.sign(p[:, 2:])
        x, y, el = rays_to_pix(p, az0, el0)
        seg = []
        for a, b, e in zip(x - crop[0], y - crop[1], el):   # break where the line goes over the horizon or jumps
            if e <= 0 or (seg and np.hypot(a - seg[-1][0], b - seg[-1][1]) > 300):
                if len(seg) > 1:
                    out.append(seg)
                seg = []
            if e > 0:
                seg.append([round(float(a), 1), round(float(b), 1)])
        if len(seg) > 1:
            out.append(seg)
    return out


def fitted_points(name, f):
    """The named points of a fitted pitch, in pitchmap.jpg px (None where off the picture)."""
    from .panofit import rays_to_pix
    az0, el0, crop = _view(name)
    mm = _metres(f["marks"])
    X = np.c_[[mm[k] for k in ORDER], np.ones(len(ORDER))] @ f["H"].T
    X /= np.linalg.norm(X, axis=1, keepdims=True) * np.sign(X[:, 2:])
    x, y, el = rays_to_pix(X, az0, el0)
    x, y = x - crop[0], y - crop[1]
    w, h = crop[2] - crop[0], crop[3] - crop[1]
    return {k: ([round(float(a), 1), round(float(b), 1)] if e > 0 and 0 <= a <= w and 0 <= b <= h else None)
            for k, a, b, e in zip(ORDER, x, y, el)}


def _follow(pts, moves, width):
    """Points shifted by the user's drags: each by a blend of the drags, fading with distance (no refit, so one drag
    can't throw the whole pitch)."""
    if not moves:
        return pts
    A = np.array([m[0] for m in moves]); D = np.array([m[1] for m in moves])
    sig = 0.25 * width
    def shift(p):
        w = np.exp(-((A - p) ** 2).sum(1) / (2 * sig ** 2))
        return p + (w[:, None] * D).sum(0) / max(w.sum(), 1.0)
    return {k: (None if v is None else [round(float(c), 1) for c in shift(np.array(v, float))]) for k, v in pts.items()}


USER_PULL = 10.0   # under 4 dots of the user's, each counts this many guessed dots


def moved(lab):
    """Names of the dots the user set by hand (the rest of a confirmed pitch's dots are accepted guesses)."""
    return set(lab.get("moved", lab.get("points", {})))


def trusted_fit(name, lab):
    """The pitch through the user's own dots (4+), else through all saved dots with the user's counting USER_PULL x."""
    pts = {k: v for k, v in lab.get("points", {}).items() if v}
    mine = {k: pts[k] for k in moved(lab) if k in pts}
    return fit(name, mine) or (fit(name, pts, weight={k: USER_PULL for k in mine}) if mine else fit(name, pts))


def shown(name, lab):
    """What the page draws: the user's points; the rest from a pitch through them once 4+ fix it, else the automatic
    guess (auto.json) following the user's drags. A confirmed pitch shows its saved dots.
    Returns (points, which are the user's, lines)."""
    if set(lab.get("points", {})) - moved(lab):   # confirmed: saved dots, partly accepted guesses
        f = trusted_fit(name, lab)
        return {k: lab["points"].get(k) for k in ORDER}, moved(lab), overlay(name, f) if f else []
    user = lab.get("points", {})
    fu = fit(name, user)
    if fu:
        base = fitted_points(name, fu)
        return {k: user[k] if k in user else base.get(k) for k in ORDER}, set(user), overlay(name, fu)
    a = DIR / name / "auto.json"
    guess = json.loads(a.read_text())["points"] if a.exists() else {}
    fa = fit(name, guess)
    _, _, crop = _view(name)
    moves = [(guess[k], np.subtract(user[k], guess[k])) for k in user if user[k] and guess.get(k)]
    base = _follow(guess, moves, crop[2] - crop[0])
    lines = [[_follow({"p": q}, moves, crop[2] - crop[0])["p"] for q in l] for l in overlay(name, fa)] if fa else []
    return {k: user[k] if k in user else base.get(k) for k in ORDER}, set(user), lines


def pitches():
    return sorted(p.name for p in DIR.iterdir() if (p / "pitchmap.jpg").exists()) if DIR.exists() else []


def export(out, every=2.0, log=print):
    """Labelled pitches -> gegen.kp_synth samples (960x540 jpg + json: 57 keypoints, -1 = not in view), one folder per
    pitch (hold whole pitches out for validation). Every `every` s of the clip's placed frames."""
    from .kp_synth import keypoints_world, N_KP
    out = Path(out)
    n_all = 0
    for name, lab in load().items():
        f = trusted_fit(name, lab) if lab.get("confirmed") and not lab.get("bad") else None
        if f is None:
            continue
        pts = lab["points"]
        L, W, d2, w2, d1, w1, r = f["marks"]
        def absent(pre):   # answered "not there" for all, placed none: the pitch hasn't that marking
            ks = [k for k in ORDER if k.startswith(pre)]
            return any(k in pts for k in ks) and not any(pts.get(k) for k in ks)
        q = (L, W, 7.32 * w1 / 18.32, d1, w1, d2, w2, r, 11 * d2 / 16.5, 0 if absent("six") else 1, 0 if absent("circle") else 1)
        kw = keypoints_world(q)
        has = np.isfinite(kw[:, 0])
        X = np.c_[np.nan_to_num(kw), np.ones(N_KP)] @ f["H"].T
        X /= np.linalg.norm(X, axis=1, keepdims=True) * np.sign(X[:, 2:])   # world rays of the 57 points
        cam = pd.read_parquet(DIR / name / "pitchmap_camera.parquet")
        video = json.loads((DIR / name / "source.json").read_text())["video"]
        cap = cv2.VideoCapture(str(video))
        d = out / name; d.mkdir(parents=True, exist_ok=True)
        last, n = -1e9, 0
        for row in cam.itertuples():
            if row.t - last < every:
                continue
            last = row.t
            R = cv2.Rodrigues(np.array([row.rx, row.ry, row.rz]))[0]
            c = X @ R.T
            uv = c[:, :2] / np.where(c[:, 2:] > 1e-6, c[:, 2:], 1) * row.f * S + [480, 270]
            ok = has & (c[:, 2] > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] < 960) & (uv[:, 1] >= 0) & (uv[:, 1] < 540)
            if ok.sum() < 4:
                continue
            cap.set(cv2.CAP_PROP_POS_MSEC, row.t * 1000); good, img = cap.read()
            if not good:
                continue
            uv[~ok] = -1
            stem = f"{name}_{int(row.t * 10):05d}"
            cv2.imwrite(str(d / f"{stem}.jpg"), cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA))
            (d / f"{stem}.json").write_text(json.dumps(dict(kp=uv.round(1).tolist(), exists=has.tolist(), q=np.round(q, 2).tolist())))
            n += 1
        log(f"{name}: {n} frames, fit error max {max(f['err_deg'].values()):.2f} deg")
        n_all += n
    return n_all


# ---------------- automatic first guess -----------------

M = np.array([[0, 1.0, 0], [-1, 0, 0], [0, 0, 1]])   # stitch axes (x = mean view, y right, z down) -> pitch axes (camera looks to -y)


def _fitter_cls():
    from . import panofit

    class StitchFitter(panofit.Fitter):
        """panofit's whole-match fit on a stitch: no players (the standard circle and boxes set the scale), and the
        pitch's direction is searched (the stitch only knows the mean view, not the halfway line's direction)."""
        def _players(self):
            self.box_h = 1.86
            self.pl = self.all_players = pd.DataFrame(columns=["x", "y0", "y1", "f", "id", "t"])
            self.plR = np.zeros((0, 3, 3))

        def residuals(self, z, W):
            # mean paint distance (the sum favours small pitches: fewer sample points); tilt/roll held, direction free
            k = min(self.N, len(self._marks(z[0], W)[0]))
            return np.r_[self.res_lines(z, W) * np.sqrt(self.N / k),
                         3 * panofit.CLIP * np.asarray(z[3:5]) / panofit.ROT_SIG / np.sqrt(self.N / 300)]

        def _marks(self, L, W=None):
            from . import pitch as P
            pts, wts = panofit.Fitter._marks(self, L, W)
            q = P._sample([P.LINES[0]], 0.5)   # with the outline: on park pitches the touchlines are often the clearest paint
            return np.vstack([pts, q]), np.r_[wts, np.ones(len(q))]

        def res_lines(self, z, W):
            # as panofit's, but a line put where nothing was filmed costs as much as one far from paint: without the
            # players' size, the half price lets a pitch hide off the picture
            X, w = self._marks(z[0], W)
            x, y = self.to_pix(z, W, X)
            H_, W_ = self.dt.shape
            ok = (x >= 0) & (x < W_ - 1) & (y >= 0) & (y < H_ - 1)
            ok[ok] = self.seen[y[ok].astype(int), x[ok].astype(int)] >= 3
            v = np.full(len(x), panofit.CLIP, np.float32)
            if ok.any():   # a trial pitch can fall wholly off the picture
                v[ok] = cv2.remap(self.dt, x[ok].astype(np.float32)[:, None], y[ok].astype(np.float32)[:, None], cv2.INTER_LINEAR)[:, 0]
            r = np.zeros(self.N, np.float32); k = min(self.N, len(v)); r[:k] = (v * w)[:k]
            return r

        def player_size(self, z, W):
            return np.nan

        def geom(self, z, W):
            C, Q = panofit.Fitter.geom(z, W)
            return C, M.T @ Q

        def bounds(self, Y0):
            lo, hi = panofit.Fitter.bounds(self, Y0)
            lo[5], hi[5] = -0.7, 0.7   # pitch direction: +-40 deg
            return lo, hi

    return StitchFitter


def auto(name, log=print):
    """Pitch drawn through the stitch's paint (panofit.Fitter.auto), as named points in pitchmap.jpg px -> auto.json."""
    from . import panofit
    d = DIR / name
    np.save(d / "pitchmap_C.npy", np.zeros(3))   # Fitter reads it (centred lens)
    F = _fitter_cls()(d)
    lo, hi = F.bounds(30.0)
    lo[1], hi[1] = 15, 120   # Y: camera distance from the pitch's long axis
    cost = lambda z: 0.5 * np.sum(F.residuals(z, 0.65 * z[0]) ** 2)
    # direction candidates: the halfway line runs straight away from a camera on it: a vertical stroke in the picture
    paint = (F.dt < 1).astype(np.uint8) * (F.seen >= 3)
    col = cv2.morphologyEx(paint, cv2.MORPH_OPEN, np.ones((60, 1), np.uint8)).sum(0).astype(float)
    col = np.convolve(col, np.ones(25), "same")
    peaks = []
    for _ in range(3):
        i = int(np.argmax(col))
        if col[i] <= 0:
            break
        peaks.append(i); col[max(0, i - 150):i + 150] = 0
    az = [F.az0 + i * panofit.RES for i in peaks]   # degrees, stitch axes (0 = the mean view)
    yaws = sorted({0.0, *np.radians(az), *(-np.radians(az))})
    scan = []   # coarse: size x camera height x distance behind the touchline x direction
    for L in np.geomspace(45, 115, 14):
        for h in (3.0, 5.0, 8.0, 12.0):
            for back in (1.0, 5.0, 12.0):
                for yaw in yaws:
                    z = np.r_[L, 0.325 * L + back, h, 0, 0, yaw]
                    scan.append((cost(np.clip(z, lo + 1e-3, hi - 1e-3)), tuple(z)))
    scan.sort(key=lambda c: c[0])
    best = None
    for _, z0 in scan[:6]:
        r = least_squares(lambda z: F.residuals(z, 0.65 * z[0]), np.clip(z0, lo + 1e-3, hi - 1e-3), loss="soft_l1", f_scale=5,
                          bounds=(lo, hi), x_scale=[3, 3, 1, .005, .005, .02], diff_step=1e-3, max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
    z = best.x
    st = F.state(z, 0.65 * z[0])
    hs = {h["name"]: [h["u"], h["v"]] for h in F.drawing(st)["handles"] if h["name"] in ORDER}
    w, h_ = F.crop[2] - F.crop[0], F.crop[3] - F.crop[1]
    pts = {k: (v if 0 <= v[0] <= w and 0 <= v[1] <= h_ else None) for k, v in hs.items()}
    out = dict(points={k: pts.get(k) for k in ORDER}, cost=float(best.cost), pitch=[round(st["L"], 1), round(st["W"], 1)])
    (d / "auto.json").write_text(json.dumps(out))
    log(f"{name}: auto pitch {out['pitch']} cost {best.cost:.0f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["stitch", "export", "auto"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=240.0)
    ap.add_argument("--every", type=float, default=2.0)
    a = ap.parse_args()
    if a.what == "stitch":
        stitch(a.args[0], a.args[1], a.start, a.dur)
    elif a.what == "auto":
        for n in a.args or pitches():
            auto(n)
    else:
        print(export(a.args[0], a.every), "frames")
