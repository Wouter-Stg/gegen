"""Whole-match pitch map for a camera that stays in one place and only turns / zooms (Veo follow cam, panned tripod).

Every frame is registered to one reference frame by chaining frame-to-frame homographies estimated on the grass
(players masked out). On that common canvas we accumulate, per pixel, how often it shows white line paint. Players
and touchline crowds move, so they fade; painted lines stay put, so they build up: faint lines become clear, and both
ends of the pitch appear in one image even if no single frame shows them.

Usage: python -m gegen.mosaic VIDEO PLAYERS.parquet OUT_PREFIX [--step 0.5] [--minutes 15]
Writes OUT_PREFIX_lines.png (line frequency), OUT_PREFIX_color.jpg (mean colour) and OUT_PREFIX.npz (homographies).
"""
import argparse

import cv2
import numpy as np
import pandas as pd

from . import pitch as P

SCALE = 0.5   # work at half resolution


def grass_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (25, 15, 25), (95, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def frame_h(orb, bf, a, b, ma, mb):
    """Homography mapping frame b to frame a, from ORB matches on the grass."""
    ka, da = orb.detectAndCompute(a, ma)
    kb, db = orb.detectAndCompute(b, mb)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None, 0
    m = bf.knnMatch(db, da, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 25:
        return None, 0
    src = np.float32([kb[g.queryIdx].pt for g in good])
    dst = np.float32([ka[g.trainIdx].pt for g in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    return H, int(inl.sum()) if inl is not None else 0


def match_h(bf, ka, da, kb, db):
    """Homography mapping frame b to frame a, from precomputed ORB keypoints / descriptors."""
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None, 0
    m = bf.knnMatch(db, da, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 25:
        return None, 0
    src = np.float32([kb[g.queryIdx].pt for g in good])
    dst = np.float32([ka[g.trainIdx].pt for g in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    return (H, int(inl.sum())) if H is not None else (None, 0)


def match_pts(bf, a, b, min_inl=25):
    """Homography mapping frame b to frame a (feats = (points, descriptors)), with its inlier correspondences."""
    (pa, da), (pb, db) = a, b
    if da is None or db is None or len(pa) < 30 or len(pb) < 30:
        return None, None, None
    m = bf.knnMatch(db, da, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < min_inl:
        return None, None, None
    src = pb[[g.queryIdx for g in good]]
    dst = pa[[g.trainIdx for g in good]]
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None or inl.sum() < min_inl:
        return None, None, None
    inl = inl.ravel().astype(bool)
    return H, src[inl], dst[inl]


BUNDLE = False


def register(feats, bf, w0, h0):
    """Each frame -> reference homography, globally consistent.
    1. Chain + keyframes (as before) give a first estimate and each frame's anchor keyframe.
    2. All overlapping keyframe pairs are matched; keyframe positions are adjusted together (bundle adjustment) so
       every overlap agrees, not just consecutive ones.
    3. Frames are re-anchored on the adjusted keyframes."""
    from scipy.optimize import least_squares
    centre = np.float32([[[w0 / 2, h0 / 2]]])
    keys, anchor = [], []       # keys: (frame index, H keyframe->ref); anchor: (keyframe idx, H frame->keyframe)
    H_prev = np.eye(3)
    for i, fe in enumerate(feats):
        H_pred = H_prev
        if i:
            Hr, _, _ = match_pts(bf, feats[i - 1], fe)
            if Hr is not None:
                H_pred = H_prev @ Hr
        best = None
        if keys:
            c = cv2.perspectiveTransform(centre, H_pred)[0, 0]
            kc = [cv2.perspectiveTransform(centre, k[1])[0, 0] for k in keys]
            for j in np.argsort([np.hypot(*(x - c)) for x in kc])[:3]:
                Hk, src, _ = match_pts(bf, feats[keys[j][0]], fe, 40)
                if Hk is not None and (best is None or len(src) > best[2]):
                    best = (j, Hk, len(src))
        if best is None or (keys and min(np.hypot(*(cv2.perspectiveTransform(centre, k[1])[0, 0]
                                                    - cv2.perspectiveTransform(centre, keys[best[0]][1] @ best[1])[0, 0])) for k in keys) > 0.25 * w0):
            H_cur = keys[best[0]][1] @ best[1] if best else H_pred
            keys.append((i, H_cur.copy()))
            anchor.append((len(keys) - 1, np.eye(3)))
        else:
            H_cur = keys[best[0]][1] @ best[1]
            anchor.append((best[0], best[1]))
        H_prev = H_cur
    # keyframe graph: every overlapping pair
    K = len(keys)
    kc = np.array([cv2.perspectiveTransform(centre, k[1])[0, 0] for k in keys])
    pairs = []
    for a in range(K):
        for b in range(a + 1, K):
            if np.hypot(*(kc[a] - kc[b])) > 1.2 * w0:
                continue
            Hab, src, dst = match_pts(bf, feats[keys[a][0]], feats[keys[b][0]], 30)
            if Hab is not None:
                sel = np.random.default_rng(a * K + b).choice(len(src), min(len(src), 150), replace=False)
                pairs.append((a, b, dst[sel].astype(np.float64), src[sel].astype(np.float64)))   # pts in a, pts in b
    G0 = np.array([k[1] / k[1][2, 2] for k in keys])

    def unpack(z):
        G = G0.copy()
        G[1:] = np.c_[z.reshape(-1, 8), np.ones(K - 1)].reshape(-1, 3, 3)
        return G

    def res(z):
        G = unpack(z)
        out = []
        for a, b, pa, pb in pairs:
            qa = np.c_[pa, np.ones(len(pa))] @ G[a].T
            qb = np.c_[pb, np.ones(len(pb))] @ G[b].T
            out.append((qa[:, :2] / qa[:, 2:] - qb[:, :2] / qb[:, 2:]).ravel())
        return np.concatenate(out) if out else np.zeros(1)

    if BUNDLE and K > 1 and pairs:   # off: keyframes already agree to ~1.4 px (Sunday); adjustment made it worse
        z0 = G0[1:].reshape(-1, 9)[:, :8].ravel()
        e0 = np.median(np.abs(res(z0)))
        r = least_squares(res, z0, loss="huber", f_scale=3.0, max_nfev=200, x_scale="jac")
        G = unpack(r.x)
        print(f"{K} keyframes, {len(pairs)} overlapping pairs: median disagreement {e0:.1f} -> {np.median(np.abs(r.fun)):.1f} px", flush=True)
    else:
        G = G0
    return np.array([G[k] @ Hk for k, Hk in anchor]), keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("players")
    ap.add_argument("out")
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--minutes", type=float, default=15)
    a = ap.parse_args()
    pl = pd.read_parquet(a.players)
    pl = pl[pl.kind == "player"]
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT), a.minutes * 60 * fps))
    step = max(1, int(round(a.step * fps)))
    orb = cv2.ORB_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    # pass 1: features of every sampled frame (players masked out)
    feats, ts = [], []
    for i in range(n):
        if not cap.grab():
            break
        if i % step:
            continue
        ok, f = cap.retrieve()
        if not ok:
            break
        t = i / fps
        sm = cv2.resize(f, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        m = grass_mask(sm)
        for r in pl[(pl.t - t).abs() < 0.05].itertuples():
            cv2.rectangle(m, (int(r.x0 * SCALE) - 3, int(r.y0 * SCALE) - 3), (int(r.x1 * SCALE) + 3, int(r.y1 * SCALE) + 3), 0, -1)
        kp, de = orb.detectAndCompute(g, m)
        feats.append((np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32), de))
        ts.append(t)
    h0, w0 = int(cap.get(4) * SCALE), int(cap.get(3) * SCALE)
    Hs, keys = register(feats, bf, w0, h0)
    Hs, ts = np.array(Hs), np.array(ts)
    # canvas: bounds of all frames mapped into the reference (first) frame
    h, w = (int(cap.get(4) * SCALE), int(cap.get(3) * SCALE))
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    pts = np.vstack([cv2.perspectiveTransform(corners[None], H)[0] for H in Hs])
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    lo, hi = np.maximum(lo, [-4 * w, -2 * h]), np.minimum(hi, [5 * w, 3 * h])
    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
    cw, ch = int(hi[0] - lo[0]), int(hi[1] - lo[1])
    print(f"{len(ts)} frames, canvas {cw} x {ch} (frame {w} x {h})", flush=True)
    lines = np.zeros((ch, cw), np.float32)
    cover = np.zeros((ch, cw), np.float32)
    color = np.zeros((ch, cw, 3), np.float32)
    cap = cv2.VideoCapture(a.video)
    k = 0
    for i in range(n):
        if not cap.grab():
            break
        if i % step:
            continue
        ok, f = cap.retrieve()
        if not ok or k >= len(Hs):
            break
        t = i / fps
        boxes = pl[(pl.t - t).abs() < 0.05][["x0", "y0", "x1", "y1"]].values
        lm = P.line_mask(f, boxes).astype(np.float32)                # half resolution, players removed
        hsv = cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        lm *= (hsv[..., 1] < 70)                                     # white only (not yellow / red sport lines)
        M = T @ Hs[k]
        lines += cv2.warpPerspective(lm, M, (cw, ch))
        cover += cv2.warpPerspective(np.ones((h, w), np.float32), M, (cw, ch))
        color += cv2.warpPerspective(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32), M, (cw, ch))
        k += 1
    freq = lines / np.maximum(cover, 1)
    freq[cover < 5] = 0
    cv2.imwrite(a.out + "_lines.png", np.clip(freq * 3 * 255, 0, 255).astype(np.uint8))
    cv2.imwrite(a.out + "_color.jpg", (color / np.maximum(cover, 1)[..., None]).astype(np.uint8))
    np.savez_compressed(a.out + ".npz", H=Hs, t=ts, T=T, size=[cw, ch])
    print("done", flush=True)


if __name__ == "__main__":
    main()
