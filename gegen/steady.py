"""Steady camera follower for a camera that stays in one place (supported setups), seeded by gegen.autofit.

The camera position is fixed (from autofit); per frame only rotation + zoom (4 numbers) change. Three signals:
1. grass motion: frame-to-frame image homography from ORB matches on the grass (works without visible lines);
2. pitch keypoints every probed second: an absolute camera estimate that stops drift building up;
3. painted lines: a small refinement when they're clearly visible.
Guards: a step the camera can't physically make (jump in angle / zoom) is refused, and the players-on-the-pitch check
(gegen.follow_merge.on_pitch_share) decides whether a frame counts as mapped.

Writes RUN/camera.parquet (t, rx, ry, rz, f, cost), RUN/camera_C.npy, RUN/pitch.json.
Usage: python -m gegen.steady AUTOFIT.pkl KP.pkl VIDEO RUN_DIR
"""
import json
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import anysize as A, pitch as P
from .follow import pnp_inits, solve
from .follow_merge import on_pitch_share

STEP_S = 0.2
MAX_STEP_DEG = 4.0          # largest believable turn between two frames 0.2 s apart
MAX_ZOOM_STEP = 0.12        # largest believable zoom change between two frames (fraction)
KP_AGREE_PX = 40.0          # keypoint camera within this many px of the prediction (pitch grid) -> blend
KP_RESET_S = 3.0            # if keypoints keep disagreeing this long, trust them (prediction drifted)
KP_MAX_ERR = 20.0
LINE_ACCEPT = 9.0           # line refinement kept if its cost is at or below this...
LINE_GAIN = 0.85
LINE_GOOD = 7.0             # a line fit this good means the paint is crisp here...
LINE_TRUST_S = 5.0          # ...so for this long, keypoints may nudge (weight KP_W_LINES) but never override it
KP_W_LINES = 0.2            # ...or if it improves the current camera's line cost by 15%+
MIN_ON_PITCH = 0.8
GOOD_COST, BAD_COST = 6.0, 99.0


def grid_px(cam, p, q):
    g = np.array([[x, y] for x in np.linspace(0, q[0], 9) for y in np.linspace(0, q[1], 5)])
    uv, ok = cam.project(p, g)
    return uv, ok


def grid_dist(cam, p1, p2, q, size):
    a, oa = grid_px(cam, p1, q)
    b, ob = grid_px(cam, p2, q)
    w, h = size
    vis = oa & ob & (a[:, 0] > -0.5 * w) & (a[:, 0] < 1.5 * w) & (a[:, 1] > -0.5 * h) & (a[:, 1] < 1.5 * h)
    return float(np.median(np.linalg.norm(a[vis] - b[vis], axis=1))) if vis.sum() >= 4 else 1e9


def plausible_step(p_old, p_new):
    R1, R2 = cv2.Rodrigues(np.asarray(p_old[:3], float))[0], cv2.Rodrigues(np.asarray(p_new[:3], float))[0]
    ang = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))
    zoom = abs(p_new[3] / p_old[3] - 1)
    return ang <= MAX_STEP_DEG and zoom <= MAX_ZOOM_STEP


# Anchors-only mode (the user's "players + a few landmarks" design): only distinctive landmarks correct the camera -
# halfway line (ends, circle crossings, centre spot), centre circle, goal-post bases. No other lines are read.
ANCHORS = os.environ.get("GEGEN_ANCHORS", "0") == "1"
ANCHOR_IDS = {2, 29, 32, 35, 51, 38, 39, 42, 43, 48, 49, 50, 52, 53, 54, 13, 14, 17, 18}
ANCHOR_MAX_ERR = 12.0   # px, median reprojection error of the anchor points after the solve


def anchor_camera(cam, q, kps, p_guess):
    """Pan (+ zoom when the anchors are spread out) from the anchor points alone; tilt / roll stay locked."""
    from scipy.optimize import least_squares
    obs = [o for o in A._obs({k: v for k, v in kps.items() if k in ANCHOR_IDS})]
    if not obs:
        return None
    X = np.array([f(q) for f, _, _ in obs], float)
    U = np.array([np.array(u) for _, u, _ in obs], float)
    (a0, t0), f0 = pan_of(p_guess), p_guess[3]
    zoom = len(obs) >= 2 and np.ptp(U[:, 0]) + np.ptp(U[:, 1]) > 150
    def res(z):
        p = from_pan(a0 + z[0], f0 * (1 + (z[1] if zoom else 0.0)), t0)
        uv, ok = cam.project(p, X)
        return np.where(ok[:, None], uv - U, 1e3).ravel()
    best = None
    for da in (0.0, -0.1, 0.1, -0.2, 0.2):   # a few starts: the drift can be several degrees
        r = least_squares(res, [da, 0.0] if zoom else [da], loss="soft_l1", f_scale=10.0)
        e = np.median(np.linalg.norm(r.fun.reshape(-1, 2), axis=1))
        if best is None or e < best[0]:
            best = (e, r.x)
    if best[0] > ANCHOR_MAX_ERR:
        return None
    z = best[1]
    return from_pan(a0 + z[0], f0 * (1 + (z[1] if zoom else 0.0)), t0)


# The user's idea: players are ~1.8 m tall, so box height grows linearly with the foot row below the horizon:
# height_px = k * (foot_row - horizon_row). A regression over the players of the last few seconds gives the horizon,
# which fixes the camera's tilt (needs LOCK 2: pan + tilt + zoom; anchors / lines then fix pan + zoom).
PLAYER_TILT = os.environ.get("GEGEN_PLAYER_TILT", "0") == "1"
# goal anchor: GEGEN_GOALS=parquet of goal boxes (t, x0, y0, x1, y1, score); a matched goal fixes pan + zoom
GOALS = os.environ.get("GEGEN_GOALS")
GOAL_W = float(os.environ.get("GEGEN_GOAL_W", "0")) or None
GOAL_BLEND = float(os.environ.get("GEGEN_GOAL_BLEND", "0.8"))
NO_KP = os.environ.get("GEGEN_NO_KP") == "1"
NO_LINES = os.environ.get("GEGEN_NO_LINES") == "1"
# spread each goal correction back over the frames since the previous one (drift grows gradually, so the frames
# before a snap were already off by part of it)
SPREAD = os.environ.get("GEGEN_SPREAD") == "1"
# keyframe relocalisation (gegen.keyframes): once a second match the frame to autofit's stored views
KEYFRAMES = os.environ.get("GEGEN_KEYFRAMES") == "1"
KF_BLEND = float(os.environ.get("GEGEN_KF_BLEND", "0.8"))
KF_LOST_S = 3.0   # no stored view matched this long: search them all
KF_EVERY_S = float(os.environ.get("GEGEN_KF_EVERY", "0.4"))
# grow the stored views while running: a confirmed frame (crisp line fit, or a very strong stored-view match) with the
# players on the pitch, pointing where no stored view points yet, becomes a stored view itself
KF_GROW = os.environ.get("GEGEN_KF_GROW") == "1"
KF_GROW_INLIERS = 400


def spread(rows, i0, jumps):
    """rows[i0:] are one pass in processing order; jumps = [(row index, d_pan, d_tilt, zoom ratio)]."""
    prev = i0 - 1
    for k, da, dt, zr in jumps:
        n = k - prev
        for i in range(prev + 1, k):
            w = (i - prev) / n
            t, *p, c = rows[i]
            a, tl = pan_of(p)
            rows[i] = (t, *from_pan(a + w * da, p[3] * (1 + w * (zr - 1)), tl + w * dt), c)
        prev = k
PT_WINDOW_S = 3.0


def horizon_row(cam, p):
    l = np.linalg.inv(cam.H(p)).T @ np.r_[0, 0, 1.0]   # image of the ground's line at infinity
    return -(l[0] * cam.pp[0] + l[2]) / l[1]


def player_horizon(yf, hp):
    if len(yf) < 15 or np.ptp(yf) < 150:
        return None
    k, b = np.polyfit(yf, hp, 1)
    return -b / k if k > 0.02 else None


def set_tilt(cam, p, yh):
    """Change only the tilt of p (pan / zoom kept) so its horizon sits at image row yh."""
    from scipy.optimize import brentq
    a, t0 = pan_of(p)
    g = lambda tl: horizon_row(cam, from_pan(a, p[3], tl)) - yh
    try:
        tl = brentq(g, t0 - 0.15, t0 + 0.15)
    except ValueError:
        return p
    return from_pan(a, p[3], tl)


def kp_camera(cam, q, kps, p_guess, size):
    obs = A._obs(kps)
    if len(obs) < 4:
        return None
    X = np.array([f(q) for f, _, _ in obs], float)
    U = np.array([np.array(u) for _, u, _ in obs], float)
    best = None
    for p0 in [p_guess] + pnp_inits(X, U, size):
        p0 = np.asarray(p0, float)
        if not np.isfinite(p0).all():
            continue
        try:
            p, e = solve(cam, X, U, p0)
        except ValueError:
            continue
        keep = e < 3 * max(np.median(e), 2.0)
        if keep.sum() >= 4 and keep.sum() < len(keep):
            p, e = solve(cam, X[keep], U[keep], p)
        if best is None or np.median(e) < best[1]:
            best = (p, float(np.median(e)))
    if best is None or best[1] > KP_MAX_ERR or not 100 < best[0][3] < 20000:
        return None
    return best[0]


OUTLINE_FIRST = os.environ.get("GEGEN_OUTLINE_FIRST", "1") == "1"
# The user's rule: the camera sits on a pole and only turns left/right (+ zoom). Lock tilt and roll to the start
# frame's, so every update only solves pan + zoom (fewer free numbers -> errors can't leak into a warped pitch).
LOCK = os.environ.get("GEGEN_LOCK", "0")   # "1": pan + zoom only; "2": pan + tilt + zoom (roll locked; Veo tilts a bit)
LOCK = None if LOCK == "0" else int(LOCK)
T_RANGE = [float(x) for x in os.environ["GEGEN_T_RANGE"].split(",")] if os.environ.get("GEGEN_T_RANGE") else None
_R_BASE = None


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot(a, tl):
    return _rx(tl) @ _R_BASE @ _rz(a)   # tilt about the camera's own horizontal axis, pan about the world vertical


def pan_of(p):
    """(pan, tilt) of p relative to the locked base rotation; tilt is always 0 with LOCK 1."""
    R = cv2.Rodrigues(np.asarray(p[:3], float))[0]
    M = _R_BASE.T @ R
    a = np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1])
    if LOCK != 2:
        return a, 0.0
    from scipy.optimize import least_squares
    z = least_squares(lambda v: (_rot(v[0], v[1]) - R).ravel(), [a, 0.0]).x
    return z[0], z[1]


def from_pan(a, f, tl=0.0):
    return np.r_[cv2.Rodrigues(_rot(a, tl))[0].ravel(), f]


def lock(p):
    if not LOCK:
        return p
    a, tl = pan_of(p)
    return from_pan(a, p[3], tl)


def fit(cam, p0, mask, iters=120):
    """pitch.fit, or with LOCK only pan + zoom."""
    if not LOCK:
        return P.fit(cam, p0, mask, iters=iters)
    from scipy.optimize import minimize
    dt = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    ys, xs = np.nonzero(mask)
    sel = np.random.default_rng(0).choice(len(xs), min(len(xs), 3000), replace=False) if len(xs) else []
    mp = np.c_[xs[sel], ys[sel]] if len(xs) else np.zeros((0, 2), int)
    (a0, t0), f0 = pan_of(p0), p0[3]
    n = 3 if LOCK == 2 else 2
    par = lambda z: from_pan(a0 + z[0] * 0.01, f0 * (1 + z[1] * 0.02), t0 + (z[2] * 0.01 if n == 3 else 0.0))
    r = minimize(lambda z: P.chamfer(cam, par(z), dt, mp), np.zeros(n),
                 method="Powell", options=dict(maxiter=iters, xtol=1e-3, ftol=1e-4))
    return par(r.x), r.fun


def outline_fit(cam, pp, mask, q):
    """The user's rule: the outline (touchlines, goal lines) and halfway line define the pitch; circle and boxes are
    optional. Fit rotation + zoom to outline + halfway only (paint far from them is ignored), then keep the circle /
    boxes fit only if it agrees."""
    full_lines, full_pts = P.LINES, P.PTS
    try:
        P.LINES = P.LINES[:2]                    # outline polygon + halfway line
        P.PTS = P._sample(P.LINES)
        # ignore paint that isn't near the outline / halfway (circle, boxes, other markings)
        model = np.zeros_like(mask)
        for pl in P.LINES:
            uv, ok = cam.project(pp, pl)
            if ok.all():
                cv2.polylines(model, [np.round(uv * P.SCALE).astype(np.int32)], False, 1, 2)
        near = cv2.dilate(model, np.ones((41, 41), np.uint8))
        m_out = mask & near
        if m_out.sum() < 150:
            return None
        p1, c1 = fit(cam, pp, m_out, iters=120)
    finally:
        P.LINES, P.PTS = full_lines, full_pts
    return p1, c1


def main():
    fit_path, kp_path, video, run = sys.argv[1:5]
    run = Path(run)
    r = pickle.load(open(fit_path, "rb"))
    s = r["s"] or 1.0
    q = np.asarray(r["q"]) * s
    C = np.asarray(r["C"]) * s
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(3)), int(cap.get(4)))
    cam = P.Camera(C, size)
    P.set_pitch(q[0], q[1], dict(box_d=q[5], box_w=q[6], gbox_d=q[3], gbox_w=q[4], circle_r=q[7], spot=q[5] * 11 / 16.5, goal_w=q[2]))
    P.find_static(video)
    kp_at = {round(t, 1): k for t, k in pickle.load(open(kp_path, "rb"))}
    kp_times = np.array(sorted(kp_at))
    pl = pd.read_parquet(run / "players_tracked.parquet")
    pl = pl[(pl.kind == "player") & (pl.conf > 0.5)]
    order = np.argsort(pl.t.values)
    ft = pl.t.values[order]
    feet = np.c_[(pl.x0 + pl.x1).values / 2, pl.y1.values][order]
    pl_boxes = pl[["x0", "y0", "x1", "y1"]].values[order]

    # start from the autofit frame with the best judged line fit
    per = sorted(r.get("per_frame", []))
    if T_RANGE:   # start inside the requested window
        per = [x for x in per if T_RANGE[0] <= x[1] <= T_RANGE[1]] or per
    t_start = per[0][1] if per else r["t"][0]
    p = np.asarray(r["ps"][int(np.argmin(np.abs(np.array(r["t"]) - t_start)))], float)
    global _R_BASE
    _R_BASE = cv2.Rodrigues(p[:3])[0]

    if KEYFRAMES:
        from .keyframes import Keyframes
        def boxes_at(t_):
            lo_, hi_ = np.searchsorted(ft, t_ - 0.07), np.searchsorted(ft, t_ + 0.07)
            return pl_boxes[lo_:hi_]
        kfs = Keyframes(video, r["t"], r["ps"], boxes_at)
        print(f"{len(kfs.kf)} keyframes", flush=True)
    if GOALS:
        from . import goal_anchor as GA
        gdf = pd.read_parquet(GOALS)
        g_t = np.sort(gdf.t.unique())
        g_at = {t_: g[["x0", "y0", "x1", "y1", "score"]].values for t_, g in gdf.groupby("t")}
    step = max(1, int(round(STEP_S * fps)))
    rows = []
    stats = dict(kp_blend=0, kp_reset=0, kp_ignored=0, line=0, motion_lost=0, refused=0)
    for direction in (+1, -1):   # forward from the start frame, then backward
        n0 = int(t_start * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, n0)
        n, prev, pp = n0, None, p.copy()
        disagree_since = None
        last_kp = None
        last_line_ok = None
        i0, jumps = len(rows), []
        kf_last, kf_try = t_start, -1e9
        while True:
            if direction < 0:
                n -= step
                if n < 0:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, f = cap.read()
            if not ok:
                break
            if direction > 0:
                for _ in range(step - 1):   # skip ahead without decoding
                    cap.grab()
            t = n / fps
            if T_RANGE and not T_RANGE[0] <= t <= T_RANGE[1]:
                break
            small = cv2.resize(f, None, fx=P.SCALE, fy=P.SCALE)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            grass = P._grass(small)
            # 1. grass motion
            if prev is not None:
                Hm = P.frame_motion(prev[0], gray, prev[1], grass)
                if Hm is None:   # grass alone too plain (long shadows, faded turf): the camera only rotates, so the
                    Hm = P.frame_motion(prev[0], gray)   # whole picture (trees, stands) moves by the same homography
                    if Hm is not None:
                        stats["motion_full"] = stats.get("motion_full", 0) + 1
                if Hm is not None:
                    cand = P.predict(cam, pp, Hm)
                    if plausible_step(pp, cand):
                        pp = lock(cand)
                    else:
                        stats["refused"] += 1
                else:
                    stats["motion_lost"] += 1
            prev = (gray, grass)
            # 2. keypoints (once per probed second)
            j = int(np.argmin(np.abs(kp_times - t)))
            if not NO_KP and abs(kp_times[j] - t) < STEP_S / 2 and kp_times[j] != last_kp:
                last_kp = kp_times[j]
                pk = anchor_camera(cam, q, kp_at[kp_times[j]], pp) if ANCHORS else kp_camera(cam, q, kp_at[kp_times[j]], pp, size)
                if pk is not None:
                    d = grid_dist(cam, pp, pk, q, size)
                    lines_recent = last_line_ok is not None and abs(t - last_line_ok) < LINE_TRUST_S
                    if d <= KP_AGREE_PX:
                        w = 1.0 if ANCHORS else (KP_W_LINES if lines_recent else 0.5)   # anchors are exact; crisp lines recently confirmed: trust them more
                        pp = lock((1 - w) * pp + w * lock(pk))
                        stats["kp_blend"] += 1
                        disagree_since = None
                    else:
                        disagree_since = disagree_since if disagree_since is not None else t
                        if abs(t - disagree_since) >= KP_RESET_S and not lines_recent:
                            pp = lock(pk)
                            stats["kp_reset"] += 1
                            disagree_since = None
                        else:
                            stats["kp_ignored"] += 1
            confirmed = False
            # 2a. keyframe relocalisation, once a second
            if KEYFRAMES and abs(t - kf_try) >= KF_EVERY_S - 1e-6:
                kf_try = t
                lo_, hi_ = np.searchsorted(ft, t - 0.07), np.searchsorted(ft, t + 0.07)
                lost = kf_last is None or abs(t - kf_last) > KF_LOST_S
                got = kfs.locate(cam, gray, pl_boxes[lo_:hi_], pp, pan_of, search_all=lost)
                if got is not None and 100 < got[0][3] < 20000:
                    confirmed = confirmed or got[1] >= KF_GROW_INLIERS
                    pb = pp
                    pp = lock((1 - KF_BLEND) * pp + KF_BLEND * lock(got[0]))
                    if SPREAD:
                        (a1, t1), (a2, t2) = pan_of(pb), pan_of(pp)
                        jumps.append((len(rows), a2 - a1, t2 - t1, pp[3] / pb[3]))
                    stats["kf"] = stats.get("kf", 0) + 1
                    kf_last = t
                elif got is None:
                    stats["kf_miss"] = stats.get("kf_miss", 0) + 1
            # 2b. goal anchor
            if GOALS and len(g_t):
                k = int(np.argmin(np.abs(g_t - t)))
                if abs(g_t[k] - t) < STEP_S / 2:
                    boxes = g_at[g_t[k]]
                    pg = GA.anchor(cam, pp, boxes, q[0], q[1], size, pan_of, from_pan, GOAL_W)
                    if pg is not None:
                        pb = pp
                        pp = lock((1 - GOAL_BLEND) * pp + GOAL_BLEND * lock(pg))
                        if SPREAD:
                            (a1, t1), (a2, t2) = pan_of(pb), pan_of(pp)
                            jumps.append((len(rows), a2 - a1, t2 - t1, pp[3] / pb[3]))
                        stats["goal"] = stats.get("goal", 0) + 1
                    elif len(boxes):
                        stats["goal_rejected"] = stats.get("goal_rejected", 0) + 1
            # 3. lines, once per second when clearly visible
            cost = np.nan
            if not ANCHORS and not NO_LINES and abs(t * 2 - round(t * 2)) < STEP_S:   # twice a second
                lo_, hi_ = np.searchsorted(ft, t - 0.07), np.searchsorted(ft, t + 0.07)
                mask = P.line_mask(f, pl_boxes[lo_:hi_])
                if mask.sum() > 300:
                    dt = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
                    ys, xs = np.nonzero(mask)
                    sel = np.random.default_rng(0).choice(len(xs), min(len(xs), 2000), replace=False)
                    c0 = P.chamfer(cam, pp, dt, np.c_[xs[sel], ys[sel]])
                    r_o = outline_fit(cam, pp, mask, q) if OUTLINE_FIRST else None
                    if r_o is not None:
                        stats["outline_tried"] = stats.get("outline_tried", 0) + 1
                        p_l = r_o[0]
                        c = P.chamfer(cam, p_l, dt, np.c_[xs[sel], ys[sel]])   # judged on all paint, like c0
                    else:
                        p_l, c = fit(cam, pp, mask, iters=120)
                    # faint lines never reach an absolute bar: accept a clear improvement over the current camera
                    if (c <= LINE_ACCEPT or c <= LINE_GAIN * c0) and plausible_step(pp, p_l):
                        pp, cost = p_l, c
                        stats["line"] += 1
                        if c <= LINE_GOOD:
                            last_line_ok = t
                            confirmed = True
            # tilt from player heights, once a second
            # NOTE: this whole-second test rarely fires in the backward pass (t = start - 0.2k, start at x.5); applying
            # the tilt every second there made Sunday worse (10 m median vs 4 m), so the player tilt is not proven
            if PLAYER_TILT and LOCK == 2 and abs(t - round(t)) < STEP_S / 2:
                lo_, hi_ = np.searchsorted(ft, t - PT_WINDOW_S), np.searchsorted(ft, t + 0.07)
                bx = pl_boxes[lo_:hi_]
                yh = player_horizon(bx[:, 3], bx[:, 3] - bx[:, 1]) if len(bx) else None
                if yh is not None:
                    pp = set_tilt(cam, pp, 0.5 * yh + 0.5 * horizon_row(cam, pp))   # move halfway: smooth
                    stats["tilt"] = stats.get("tilt", 0) + 1
            # mapped? players must stand on the pitch
            lo, hi = np.searchsorted(ft, t - 0.07), np.searchsorted(ft, t + 0.07)
            fe = feet[lo:hi]
            share = on_pitch_share(cam.H(pp), fe, q[0], q[1]) if len(fe) >= 4 else 1.0
            c_out = (cost if np.isfinite(cost) else GOOD_COST) if share >= MIN_ON_PITCH else BAD_COST
            if KEYFRAMES and KF_GROW and confirmed and share >= 0.9 and kfs.novel(pp, pan_of):
                kfs.add(t, pp, gray, pl_boxes[lo:hi])
                stats["kf_grown"] = stats.get("kf_grown", 0) + 1
            rows.append((t, *pp, c_out))
            if direction > 0:
                n += step
        if SPREAD and jumps:
            spread(rows, i0, jumps)
    cam_df = pd.DataFrame(rows, columns=["t", "rx", "ry", "rz", "f", "cost"]).sort_values("t").drop_duplicates("t")
    cam_df.to_parquet(run / "camera.parquet")
    np.save(run / "camera_C.npy", C)
    marks = dict(box_d=float(q[5]), box_w=float(q[6]), gbox_d=float(q[3]), gbox_w=float(q[4]), circle_r=float(q[7]),
                 spot=float(q[5]) * 11 / 16.5, goal_w=float(q[2]))
    json.dump(dict(L=float(q[0]), W=float(q[1]), marks=marks), open(run / "pitch.json", "w"))
    print(f"mapped {(cam_df.cost <= P.RELOC_COST).mean():.1%} | " + ", ".join(f"{k} {v}" for k, v in stats.items()), flush=True)


if __name__ == "__main__":
    main()
