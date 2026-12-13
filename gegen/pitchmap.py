"""Find the pitch once per match on the whole-match map (gegen.mosaic), for cameras that stay in one place.

1. Every frame's pitch keypoints (gegen.kp_probe) are moved onto the map with that frame's homography. Each named
   point then has hundreds of sightings; their median is one robust position for the whole match (wrong detections
   are outvoted).
2. One homography pitch -> map is fitted together with every pitch size (length, width, boxes, goal, circle) to
   those points, in the template units of gegen.anysize; one sighting cluster per point.
3. Metres: player heights in the frames (the map's homography gives each frame's camera).
Writes the result and overlay images (on the map and on frames).

Usage: python -m gegen.pitchmap MOSAIC_PREFIX KP.pkl PLAYERS.parquet VIDEO OUT_PREFIX
"""
import pickle
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import anysize as A, pitch as P
from .mosaic import SCALE

MIN_SIGHTINGS = 4      # a named point must be seen this often to count
MAX_SPREAD_PX = 25.0   # ...and its sightings on the map must agree this well (median distance, half-res px)


def sightings(mos, probes):
    """Named keypoint id -> list of map positions (half-res map px)."""
    H, ts, T = mos["H"], mos["t"], mos["T"]
    S = np.diag([SCALE, SCALE, 1.0])
    out = {}
    for t, kps in probes:
        i = int(np.argmin(np.abs(ts - t)))
        if abs(ts[i] - t) > 0.3:
            continue
        M = T @ H[i] @ S   # full-res frame px -> map px
        for k, (u, v) in kps.items():
            if A.world_fn(k) is None:
                continue
            p = M @ np.array([u, v, 1.0])
            out.setdefault(k, []).append(p[:2] / p[2])
    return {k: np.array(v) for k, v in out.items()}


def robust_points(sight):
    pts = {}
    for k, v in sight.items():
        if len(v) < MIN_SIGHTINGS:
            continue
        med = np.median(v, axis=0)
        spread = np.median(np.linalg.norm(v - med, axis=1))
        if spread <= MAX_SPREAD_PX:
            pts[k] = (med, len(v), spread)
    return pts


def fit_template(pts, q0, free_marks=True):
    """Homography + template sizes to the map points; template length fixed at q0[0] (scale comes later)."""
    ids = list(pts)
    U = np.array([pts[k][0] for k in ids])
    w = np.sqrt(np.array([min(pts[k][1], 50) for k in ids], float))
    X0 = np.array([A.world_fn(k)(q0) for k in ids], float)
    H0, _ = cv2.findHomography(X0, U, cv2.RANSAC, 10.0)
    if H0 is None:
        return None
    H0 = H0 / H0[2, 2]

    def res(z):
        q = np.r_[q0[0], z[:7]] if free_marks else np.r_[q0[0], z[0], q0[2:]]
        Hm = np.r_[z[7:], 1.0].reshape(3, 3) if free_marks else np.r_[z[1:], 1.0].reshape(3, 3)
        X = np.array([A.world_fn(k)(q) for k in ids], float)
        p = np.c_[X, np.ones(len(X))] @ Hm.T
        return ((p[:, :2] / p[:, 2:] - U) * w[:, None]).ravel()

    nq = 7 if free_marks else 1
    z0 = np.r_[q0[1:1 + nq], H0.ravel()[:8]]
    lb = np.r_[np.full(nq, 0.3), np.full(8, -np.inf)]
    ub = np.r_[np.full(nq, 400), np.full(8, np.inf)]
    r = least_squares(res, z0, loss="soft_l1", f_scale=5.0, bounds=(lb, ub), max_nfev=2000)
    q = np.r_[q0[0], r.x[:7]] if free_marks else np.r_[q0[0], r.x[0], q0[2:]]
    Hm = np.r_[r.x[nq:], 1.0].reshape(3, 3)
    err = np.linalg.norm(r.fun.reshape(-1, 2) / w[:, None], axis=1)
    return dict(q=q, H=Hm, ids=ids, err=float(np.median(err)), errs=err)


def refine_on_lines(fit, linemap, pts, iters=3):
    """Snap the fitted pitch onto the painted lines of the whole-match map (two-sided chamfer), keypoints as a weak
    anchor. Penalises drawn lines with no paint under them and paint near the pitch with no drawn line."""
    from scipy.optimize import minimize
    m = (linemap > 0.04).astype(np.uint8)   # painted in > 4% of the frames that saw it
    dt = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    ys, xs = np.nonzero(m)
    rng = np.random.default_rng(0)
    sel = rng.choice(len(xs), min(len(xs), 6000), replace=False)
    paint = np.c_[xs[sel], ys[sel]].astype(np.float64)
    h, w = dt.shape
    ids = fit["ids"]
    U = np.array([pts[k][0] for k in ids])
    CL = 25.0

    def cost(z):
        q = np.r_[fit["q"][0], z[:7]]
        Hm = np.r_[z[7:], 1.0].reshape(3, 3)
        P.set_pitch(q[0], q[1], dict(box_d=q[5], box_w=q[6], gbox_d=q[3], gbox_w=q[4], circle_r=q[7], spot=q[5] * 11 / 16.5, goal_w=q[2]))
        X = np.c_[P.PTS, np.ones(len(P.PTS))] @ Hm.T
        ok = X[:, 2] > 1e-6
        uv = X[ok, :2] / X[ok, 2:]
        vis = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        if vis.sum() < 100:
            return 1e3
        a = np.minimum(dt[uv[vis, 1].astype(int), uv[vis, 0].astype(int)], CL).mean()
        # paint inside the pitch outline should be explained by a drawn line
        inv = np.linalg.inv(Hm)
        pp = np.c_[paint, np.ones(len(paint))] @ inv.T
        pp = pp[:, :2] / pp[:, 2:]
        inside = (pp[:, 0] > 0) & (pp[:, 0] < q[0]) & (pp[:, 1] > 0) & (pp[:, 1] < q[1])
        model = np.zeros((h, w), np.uint8)
        for pl in P.LINES:
            Y = np.c_[pl, np.ones(len(pl))] @ Hm.T
            if (Y[:, 2] > 1e-6).all():
                cv2.polylines(model, [np.round(Y[:, :2] / Y[:, 2:]).astype(np.int32)], False, 1, 3)
        dm = cv2.distanceTransform(1 - model, cv2.DIST_L2, 3)
        pi = paint[inside].astype(int)
        b = np.minimum(dm[pi[:, 1], pi[:, 0]], CL).mean() if len(pi) > 50 else CL
        X2 = np.array([A.world_fn(k)(q) for k in ids], float)
        p2 = np.c_[X2, np.ones(len(X2))] @ Hm.T
        c = np.minimum(np.linalg.norm(p2[:, :2] / p2[:, 2:] - U, axis=1), 60).mean() / 10
        return a + b + c

    z = np.r_[fit["q"][1:], fit["H"].ravel()[:8]]
    scale = np.r_[np.abs(z[:7]) * 0.05, np.abs(z[7:]) * 0.02 + 1e-6]
    best = cost(z)
    for _ in range(iters):
        r = minimize(lambda d: cost(z + d * scale), np.zeros(len(z)), method="Powell", options=dict(maxiter=4000, xtol=1e-3, ftol=1e-4))
        if r.fun < best - 1e-3:
            z, best = z + r.x * scale, r.fun
        else:
            break
    out = dict(fit)
    out["q"] = np.r_[fit["q"][0], z[:7]]
    out["H"] = np.r_[z[7:], 1.0].reshape(3, 3)
    out["line_cost"] = float(best)
    return out


LEFT = {1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 31, 34, 37, 41, 45, 46, 47}
RIGHT = {3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 33, 36, 40, 44, 55, 56, 57}
MIDDLE = {2, 29, 32, 35, 38, 39, 42, 43, 48, 49, 50, 51, 52, 53, 54}


def line_score(fit, dt, CL=25.0):
    """Share-weighted distance from the drawn pitch to painted lines on the map (lower = better); counts only the
    part of the drawn pitch that falls inside the map."""
    q, Hm = fit["q"], fit["H"]
    P.set_pitch(q[0], q[1], dict(box_d=q[5], box_w=q[6], gbox_d=q[3], gbox_w=q[4], circle_r=q[7], spot=q[5] * 11 / 16.5, goal_w=q[2]))
    X = np.c_[P.PTS, np.ones(len(P.PTS))] @ Hm.T
    ok = X[:, 2] > 1e-6
    uv = X[ok, :2] / X[ok, 2:]
    h, w = dt.shape
    vis = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    if vis.sum() < 200:
        return 1e3
    d = np.minimum(dt[uv[vis, 1].astype(int), uv[vis, 0].astype(int)], CL)
    return float(d.mean() + CL * (1 - vis.mean()) * 0.5)


DOWN = 4   # judge on a 4x smaller copy of the map (fast)


def realistic(q):
    """Marking sizes in proportion to the pitch, for any format (5v5 ... 11v11)."""
    L, W, g, d1, w1, d2, w2, r = q
    return (1.2 <= L / W <= 2.0 and 0.05 <= r / L <= 0.13 and 0.08 <= d2 / L <= 0.22 and 0.25 <= w2 / W <= 0.75
            and 0.04 <= g / W <= 0.16 and d1 < d2 and w1 < w2 and g < w2)


class Judge:
    """Scores a proposed pitch against the whole-match map in both directions: share of the drawn pitch on white
    paint (precision) and share of the paint inside the pitch explained by a drawn line (recall). A known-good
    calibration must beat wrong fits; a shrunken drawing loses on recall."""

    def __init__(self, lm, colmap, tol=2.0):
        small = cv2.resize(lm, (lm.shape[1] // DOWN, lm.shape[0] // DOWN), interpolation=cv2.INTER_AREA)
        col = cv2.resize(colmap, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
        grass = cv2.dilate((cv2.inRange(cv2.cvtColor(col, cv2.COLOR_BGR2HSV), (25, 30, 30), (95, 255, 255)) > 0).astype(np.uint8),
                           np.ones((5, 5), np.uint8)) > 0
        self.paint = ((small > 0.03) & grass).astype(np.uint8)
        self.dt = cv2.distanceTransform(1 - self.paint, cv2.DIST_L2, 3)
        ys, xs = np.nonzero(self.paint)
        self.paint_xy = np.c_[xs, ys].astype(np.float64)
        self.tol = tol
        self.D = np.diag([1 / DOWN, 1 / DOWN, 1.0])

    def __call__(self, fit):
        q, Hm = fit["q"], self.D @ fit["H"]
        if not realistic(q):
            return 0.0
        P.set_pitch(q[0], q[1], dict(box_d=q[5], box_w=q[6], gbox_d=q[3], gbox_w=q[4], circle_r=q[7], spot=q[5] * 11 / 16.5, goal_w=q[2]))
        X = np.c_[P.PTS, np.ones(len(P.PTS))] @ Hm.T
        if (X[:, 2] <= 1e-6).mean() > 0.1:
            return 0.0
        uv = X[:, :2] / np.maximum(X[:, 2:], 1e-6)
        h, w = self.dt.shape
        vis = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        if vis.sum() < 100:
            return 0.0
        prec = (self.dt[uv[vis, 1].astype(int), uv[vis, 0].astype(int)] <= self.tol).mean()
        # recall: paint inside the pitch outline (+5%), explained by a drawn line
        inv = np.linalg.inv(Hm)
        pp = np.c_[self.paint_xy, np.ones(len(self.paint_xy))] @ inv.T
        pp = pp[:, :2] / pp[:, 2:]
        inside = (pp[:, 0] > -0.05 * q[0]) & (pp[:, 0] < 1.05 * q[0]) & (pp[:, 1] > -0.05 * q[1]) & (pp[:, 1] < 1.05 * q[1])
        if inside.sum() < 50:
            return 0.0
        model = np.zeros((h, w), np.uint8)
        for pl in P.LINES:
            Y = np.c_[pl, np.ones(len(pl))] @ Hm.T
            if (Y[:, 2] > 1e-6).all():
                cv2.polylines(model, [np.round(Y[:, :2] / Y[:, 2:]).astype(np.int32)], False, 1, 1)
        dm = cv2.distanceTransform(1 - model, cv2.DIST_L2, 3)
        pi = self.paint_xy[inside].astype(int)
        rec = (dm[pi[:, 1], pi[:, 0]] <= self.tol).mean()
        return float(2 * prec * rec / max(prec + rec, 1e-9) * min(1.0, vis.mean() / 0.6))


def ransac_fits(pts, q0s, judge, iters=400, seed=0):
    """Many fits from small random groups of named points; the judge keeps the best."""
    rng = np.random.default_rng(seed)
    ids = list(pts)
    best = []
    for _ in range(iters):
        k = int(rng.integers(5, min(9, len(ids)) + 1)) if len(ids) >= 5 else len(ids)
        sub = {i: pts[i] for i in rng.choice(ids, k, replace=False)}
        q0 = q0s[int(rng.integers(len(q0s)))]
        r = fit_template(sub, q0)
        if r is None:
            continue
        r["score"] = judge(r)
        r["name"] = "ransac " + ",".join(map(str, sorted(sub)))
        best.append(r)
    best.sort(key=lambda r: -r["score"])
    return best[:10]


def polish(fit, judge):
    """Fine-tune the chosen pitch to put as much of it on paint as possible."""
    from scipy.optimize import minimize
    z0 = np.r_[fit["q"][1:], fit["H"].ravel()[:8]]
    sc = np.r_[np.abs(z0[:7]) * 0.03, np.abs(z0[7:]) * 0.01 + 1e-7]

    def neg(d):
        z = z0 + d * sc
        return -judge(dict(q=np.r_[fit["q"][0], z[:7]], H=np.r_[z[7:], 1.0].reshape(3, 3)))

    r = minimize(neg, np.zeros(len(z0)), method="Powell", options=dict(maxiter=3000, xtol=1e-2, ftol=1e-3))
    z = z0 + r.x * sc
    out = dict(fit, q=np.r_[fit["q"][0], z[:7]], H=np.r_[z[7:], 1.0].reshape(3, 3), score=-r.fun)
    return out


def hypotheses(pts, q0s):
    """Fits from different subsets of the named points: one end's points may belong to a neighbouring pitch."""
    subsets = {"all": set(pts), "no far-left": set(pts) - LEFT, "no right": set(pts) - RIGHT,
               "middle + left": (set(pts) & (MIDDLE | LEFT)), "middle + right": (set(pts) & (MIDDLE | RIGHT))}
    out = []
    for name, ids in subsets.items():
        sub = {k: pts[k] for k in ids}
        if len(sub) < 5:
            continue
        for q0 in q0s:
            r = fit_template(sub, q0)
            if r:
                r["name"] = name
                out.append(r)
    return out


def frame_h(mos, i, Hm):
    """Pitch (template units) -> full-res frame i."""
    S = np.diag([SCALE, SCALE, 1.0])
    return np.linalg.inv(mos["T"] @ mos["H"][i] @ S) @ Hm


def scale_from_players(mos, Hm, players, size, n=200):
    """Metres per template unit from player heights (camera per frame from the frame's homography)."""
    pl = players[(players.kind == "player") & (players.conf > 0.6) & (players.y0 > 5) & (players.y1 < size[1] - 5)]
    ts = mos["t"]
    hs = []
    for i in np.linspace(0, len(ts) - 1, min(n, len(ts))).astype(int):
        g = pl[(pl.t - ts[i]).abs() < 0.05]
        if g.empty:
            continue
        H = frame_h(mos, i, Hm)
        try:
            cam, p = P.from_homography(H / H[2, 2], size)
        except Exception:
            continue
        if not np.isfinite(p).all():
            continue
        R = cv2.Rodrigues(p[:3])[0]
        Pm = cam.K(p[3]) @ np.c_[R, -R @ cam.C]
        gp = np.c_[(g.x0 + g.x1).values / 2, g.y1.values, np.ones(len(g))] @ np.linalg.inv(H).T
        X = np.c_[gp[:, :2] / gp[:, 2:], np.zeros(len(g)), np.ones(len(g))]
        vh = g.y0.values
        hs.extend(np.abs((vh * (X @ Pm[2]) - X @ Pm[1]) / (Pm[1, 2] - vh * Pm[2, 2])))
    hs = np.array(hs)
    hs = hs[np.isfinite(hs) & (hs > 0)]
    return (A.BOX_H_M / float(np.median(hs)), len(hs)) if len(hs) > 30 else (None, len(hs))


def draw(img, H, color=(255, 0, 255), thick=3):
    for pl in P.LINES:
        d = np.vstack([a + (b - a) * np.linspace(0, 1, 60)[:, None] for a, b in zip(pl[:-1], pl[1:])])
        q = np.c_[d, np.ones(len(d))] @ H.T
        ok = q[:, 2] > 1e-6
        uv = q[ok, :2] / q[ok, 2:]
        if len(uv) > 1:
            cv2.polylines(img, [uv.astype(np.int32)], False, color, thick)
    return img


def main():
    mos_prefix, kp_path, players_path, video, out = sys.argv[1:6]
    mos = dict(np.load(mos_prefix + ".npz"))
    probes = pickle.load(open(kp_path, "rb"))
    players = pd.read_parquet(players_path)
    cap = cv2.VideoCapture(video)
    size = (int(cap.get(3)), int(cap.get(4)))
    pts = robust_points(sightings(mos, probes))
    print(f"{len(pts)} named points agreed on the map: {sorted(pts)}", flush=True)
    q0s = []
    for sc in (1.0, 0.7, 0.5):
        q0 = A.STD * sc
        q0[2:] = A.STD[2:] * max(sc, 0.6)
        q0s.append(q0)
    lm = cv2.imread(mos_prefix + "_lines.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255 / 3   # stored x3
    judge = Judge(lm, cv2.imread(mos_prefix + "_color.jpg"))
    cands = hypotheses(pts, q0s)
    for c in cands:
        c["score"] = judge(c)
    cands = sorted(cands + ransac_fits(pts, q0s, judge), key=lambda c: -c["score"])
    if not cands or cands[0]["score"] <= 0:
        print("NO FIT", flush=True)
        return
    for c in cands[:5]:
        print(f"  {c['name'][:40]:40s} judge {c['score']:.1%}  L/W {c['q'][0] / c['q'][1]:.2f}", flush=True)
    best = polish(cands[0], judge)
    print(f"after polish: judge score {best['score']:.1%}", flush=True)
    s, n = scale_from_players(mos, best["H"], players, size)
    q = best["q"] * (s or 1.0)
    Hm = best["H"] @ np.diag([1 / (s or 1.0), 1 / (s or 1.0), 1.0])   # metres -> map
    seen = set(best["ids"])
    marks = A._prior_marks(q[0], q[1])
    if seen & A._OUTER:
        marks.update(box_d=float(q[5]), box_w=float(q[6]), spot=float(q[5]) * 11 / 16.5)
    if seen & A._INNER:
        marks.update(gbox_d=float(q[3]), gbox_w=float(q[4]))
    if seen & set(A._CIRCLE):
        marks.update(circle_r=float(q[7]))
    if seen & {13, 14, 17, 18}:
        marks.update(goal_w=float(q[2]))
    P.set_pitch(q[0], q[1], marks)
    print(f"pitch {q[0]:.1f} x {q[1]:.1f} m (players {n}), fit error {best['err']:.1f} px on the map, "
          f"box {marks['box_d']:.1f} x {marks['box_w']:.1f}, circle r {marks['circle_r']:.1f}, goal {marks['goal_w']:.2f}", flush=True)
    col = cv2.imread(mos_prefix + "_color.jpg")
    draw(col, Hm, thick=4)
    for k in best["ids"]:
        cv2.circle(col, tuple(np.int32(pts[k][0])), 8, (0, 255, 255), -1)
    s_ = 2400 / col.shape[1]
    cv2.imwrite(out + "_map.jpg", cv2.resize(col, None, fx=s_, fy=s_), [cv2.IMWRITE_JPEG_QUALITY, 85])
    tiles = []
    ts = mos["t"]
    for i in np.linspace(len(ts) * 0.1, len(ts) * 0.9, 4).astype(int):
        cap.set(cv2.CAP_PROP_POS_MSEC, ts[i] * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        draw(img, frame_h(mos, i, Hm), thick=4)
        cv2.putText(img, f"t={ts[i]:.0f}s", (30, 70), 0, 2, (255, 255, 255), 4)
        tiles.append(cv2.resize(img, (960, 540)))
    while len(tiles) < 4:
        tiles.append(np.zeros((540, 960, 3), np.uint8))
    cv2.imwrite(out + "_frames.jpg", np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    np.savez(out + "_pitch.npz", H_map=Hm, L=q[0], W=q[1], marks=np.array([marks], dtype=object))


if __name__ == "__main__":
    main()


def consensus_fit(pts, q0s, iters=1500, tol=15.0, seed=0):
    """Classic RANSAC: fit the pitch (sizes free) to 6 random named points, count how many of ALL points land within
    `tol` map px of where that pitch puts them, keep the largest agreeing set, refit on it. Consistently mislabelled
    points (near side, wrong circle points, a neighbouring pitch) disagree with the geometry of the others."""
    rng = np.random.default_rng(seed)
    ids = list(pts)
    U = {k: pts[k][0] for k in ids}
    best = None
    for _ in range(iters):
        sub = list(rng.choice(ids, min(6, len(ids)), replace=False))
        r = fit_template({k: pts[k] for k in sub}, q0s[int(rng.integers(len(q0s)))], free_marks=False)
        if r is None or not realistic(r["q"]):
            continue
        X = np.array([A.world_fn(k)(r["q"]) for k in ids], float)
        p = np.c_[X, np.ones(len(X))] @ r["H"].T
        ok = p[:, 2] > 1e-6
        d = np.full(len(ids), np.inf)
        if ok.any():
            Uok = np.array([U[k] for k, o in zip(ids, ok) if o]).reshape(-1, 2)
            d[ok] = np.linalg.norm(p[ok, :2] / p[ok, 2:] - Uok, axis=1)
        inl = [k for k, dd in zip(ids, d) if dd < tol]
        if best is None or len(inl) > len(best[1]) or (len(inl) == len(best[1]) and np.median(d[d < tol]) < best[2]):
            best = (r, inl, float(np.median(d[d < tol])) if (d < tol).any() else 1e9)
    if best is None or len(best[1]) < 6:
        return None
    final = None
    for q0 in q0s:
        r = fit_template({k: pts[k] for k in best[1]}, q0)
        if r and (final is None or r["err"] < final["err"]):
            final = r
    final["inliers"] = best[1]
    return final
