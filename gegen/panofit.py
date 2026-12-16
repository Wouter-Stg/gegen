"""Find the pitch on the whole-match stitched view, and let the user correct it by dragging handles.

For a camera that stays in one place and only turns / zooms (Veo follow view). The followed camera (RUN/camera.parquet)
gives every frame's turn; each frame is laid into one panorama of directions (azimuth x elevation). Players move and
fade, painted lines stay and build up, so the whole pitch shows in one picture even with faint lines.

Fit (camera on the halfway line): pitch length L, camera distance Y from the pitch's long axis, height h and a small
turn Q of the whole match, to
  - the paint: halfway line, centre circle, boxes and arcs at standard sizes (they fix the scale);
  - the players: a standing player must come out ~BOX_H_M tall (tells "big pitch, camera far" from "small, close");
Width W: how far moving players get towards each touchline (subs and parents stand still and are dropped).
The user's dots then bend the picture (Fitter.warp), and the bend is built into every frame's camera (Fitter.save).

Files in RUN: pitchmap.npz / pitchmap.jpg (the stitched view), pitchmap_camera.parquet (the turns it was made with),
pitchmap_fit.json (automatic fit), pitchmap_edit.json (the user's dots), pitchmap_job.json (background job).
Usage: python -m gegen.panofit MATCH_ID build|refind|save
"""
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import pitch as P

RES = 0.04      # degrees per panorama pixel
EL_MIN = 0.5    # only below the horizon (degrees)
CLIP = 30.0     # paint distance cap (panorama px)
PW = 4000.0     # weight of the players' size term (soft_l1 makes big residuals linear, so it must be large)
ROT_SIG = np.radians(1.0)
MARKS = dict(P.STANDARD_MARKS)


def rays_to_pix(d, az0, el0):
    az = np.degrees(np.arctan2(d[..., 1], d[..., 0]))
    el = np.degrees(np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1])))   # z down: positive = looking down
    return (az - az0) / RES, (el - el0) / RES, el


def pix_to_rays(x, y, az0, el0):
    az, el = np.radians(np.asarray(x) * RES + az0), np.radians(np.asarray(y) * RES + el0)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def _job(run, **kw):
    (run / "pitchmap_job.json").write_text(json.dumps(dict(kw, pid=os.getpid(), updated=time.strftime("%Y-%m-%dT%H:%M:%S"))))


REFOUND_COST = 0.9 * P.RELOC_COST   # cost written for frames re-found by refind_lost (counts as followed)


def refind_lost(run, video, progress=None, every=0.4, ref_step=2.0):
    """Re-find frames the camera follower lost, by matching each (SIFT) to good frames looking the same way.
    The camera only turns and zooms from one spot, so two frames are related by an exact homography whatever the
    depth; the matched points give the lost frame's turn (Kabsch) and zoom (scan). Works on
    pitchmap_camera_all.parquet in place (the turns the map is made with). Frames between re-found ones (< every
    apart) are interpolated. Returns (lost before, re-found)."""
    run = Path(run)
    cam = pd.read_parquet(run / "pitchmap_camera_all.parquet").drop_duplicates("t").sort_values("t").reset_index(drop=True)
    C = np.load(run / "camera_C.npy") if not (run / "pitchmap_C.npy").exists() else np.load(run / "pitchmap_C.npy")
    pp = C[3:5] if len(C) >= 5 else np.array([960.0, 540.0])
    good = (cam.cost <= P.RELOC_COST).values
    lost = np.where(~good)[0]
    if not len(lost):
        return 0, 0
    S = 0.5
    sift = cv2.SIFT_create(nfeatures=1500)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=40))
    cap = cv2.VideoCapture(str(video))
    def feats(t):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, fr = cap.read()
        if not ok:
            return None
        kp, des = sift.detectAndCompute(cv2.cvtColor(cv2.resize(fr, None, fx=S, fy=S), cv2.COLOR_BGR2GRAY), None)
        return (np.float32([k.pt for k in kp]) / S, des) if des is not None and len(kp) >= 50 else None
    Rs = np.array([cv2.Rodrigues(v)[0] for v in cam[["rx", "ry", "rz"]].values])
    look = Rs[:, 2, :]   # view direction (R^T e3) in map axes
    gi = np.where(good)[0]
    lib, last = [], -1e9
    for k, i in enumerate(gi):   # reference library: good frames every ref_step s
        if cam.t[i] - last < ref_step:
            continue
        last = cam.t[i]; fe = feats(cam.t[i])
        if fe is not None:
            lib.append((i, *fe))
        if progress and k % 200 == 0:
            progress(f"re-finding lost camera frames: learning the view ({k * 100 // len(gi)}%)")
    if not lib:
        return len(lost), 0
    ldirs = look[[l[0] for l in lib]]
    todo, prev = [], -1e9
    for i in lost:
        if cam.t[i] - prev >= every:
            todo.append(i); prev = cam.t[i]
    found = {}
    for n, i in enumerate(todo):
        if progress and n % 50 == 0:
            progress(f"re-finding lost camera frames ({n * 100 // len(todo)}%)")
        fe = feats(cam.t[i])
        if fe is None:
            continue
        pts, des = fe
        near = [look[i]] + [look[j] for j in (gi[gi < i][-1:].tolist() + gi[gi > i][:1].tolist())]
        cand = set()
        for d in near:
            cand |= set(np.argsort(-ldirs @ d)[:4].tolist())
        best = None
        for k in cand:
            j, rp, rdes = lib[k]
            m = [a for a, b in (x for x in flann.knnMatch(des, rdes, k=2) if len(x) == 2) if a.distance < 0.75 * b.distance]
            if len(m) < 25:
                continue
            a = pts[[x.queryIdx for x in m]]; b = rp[[x.trainIdx for x in m]]
            H, inl = cv2.findHomography(b, a, cv2.RANSAC, 4.0)
            if H is not None and inl.sum() >= 40 and (best is None or inl.sum() > best[0]):
                best = (int(inl.sum()), j, a[inl.ravel() > 0], b[inl.ravel() > 0])
        if best is None:
            continue
        _, j, a, b = best
        w = np.c_[(b - pp) / cam.f[j], np.ones(len(b))] @ Rs[j]; w /= np.linalg.norm(w, axis=1, keepdims=True)
        bf = None
        for fl in cam.f[i] * np.geomspace(0.4, 2.5, 60):
            c = np.c_[(a - pp) / fl, np.ones(len(a))]; c /= np.linalg.norm(c, axis=1, keepdims=True)
            U, _, Vt = np.linalg.svd(w.T @ c)
            R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            e = np.median(np.degrees(np.arccos(np.clip((c * (w @ R.T)).sum(1), -1, 1))))
            if bf is None or e < bf[0]:
                bf = (e, R, fl)
        if bf[0] < 0.15:   # degrees: the matched points agree with one turn + zoom
            found[i] = (cv2.Rodrigues(bf[1])[0].ravel(), bf[2])
    # write: re-found frames, and lost frames between two re-found ones close in time interpolated
    keys = sorted(found)
    for i, (rv, fl) in found.items():
        cam.loc[i, ["rx", "ry", "rz", "f", "cost"]] = [*rv, fl, REFOUND_COST]
    for a, b in zip(keys[:-1], keys[1:]):
        if cam.t[b] - cam.t[a] > 1.5 * every:
            continue
        for i in range(a + 1, b):
            if cam.cost[i] > P.RELOC_COST:
                w_ = (cam.t[i] - cam.t[a]) / (cam.t[b] - cam.t[a])
                rv = (1 - w_) * found[a][0] + w_ * found[b][0]; fl = np.exp((1 - w_) * np.log(found[a][1]) + w_ * np.log(found[b][1]))
                cam.loc[i, ["rx", "ry", "rz", "f", "cost"]] = [*rv, fl, REFOUND_COST]
    cam.to_parquet(run / "pitchmap_camera_all.parquet")
    now = int((cam.cost > P.RELOC_COST).sum())
    return len(lost), len(lost) - now


def build_map(run, video, step=2.0, progress=None):
    """Stitch the line paint (and the colour picture) of the whole match into one panorama. ~1 s compute per frame."""
    run = Path(run)
    cam = pd.read_parquet(run / "pitchmap_camera_all.parquet").drop_duplicates("t").sort_values("t")
    cam = cam[cam.cost < P.RELOC_COST]
    C = np.load(run / "camera_C.npy"); pp = C[3:5] if len(C) >= 5 else np.array([960, 540])
    s = P.SCALE; hh, ww = int(1080 * s), int(1920 * s)
    vv, uu = np.mgrid[0:hh, 0:ww]
    pix = np.stack([uu, vv, np.ones_like(uu)], -1).reshape(-1, 3).astype(np.float64)
    sel = cam.iloc[np.unique(np.searchsorted(cam.t.values, np.arange(cam.t.min(), cam.t.max(), step)).clip(0, len(cam) - 1))]
    azs = [np.degrees(np.arctan2(*(cv2.Rodrigues(np.array([r.rx, r.ry, r.rz]))[0].T @ [0, 0, 1.0])[[1, 0]])) for r in sel.itertuples()]
    az0, el0 = min(azs) - 45, EL_MIN
    W_, H_ = int((max(azs) - min(azs) + 90) / RES), int(60 / RES)
    n = W_ * H_
    paint, seen, rgb = np.zeros(n), np.zeros(n), np.zeros((n, 3))
    cap = cv2.VideoCapture(str(video))
    for i, r in enumerate(sel.itertuples()):
        if progress and i % 50 == 0:
            progress(i, len(sel))
        cap.set(cv2.CAP_PROP_POS_MSEC, r.t * 1000); ok, fr = cap.read()
        if not ok:
            continue
        if fr.shape[:2] != (1080, 1920):   # cameras are in 1920 x 1080 pixels
            fr = cv2.resize(fr, (1920, 1080))
        m = P.line_mask(fr).reshape(-1)
        small = cv2.resize(fr, (ww, hh), interpolation=cv2.INTER_AREA).reshape(-1, 3)
        R = cv2.Rodrigues(np.array([r.rx, r.ry, r.rz]))[0]
        Kinv = np.linalg.inv(np.array([[r.f * s, 0, pp[0] * s], [0, r.f * s, pp[1] * s], [0, 0, 1.0]]))
        x, y, el = rays_to_pix(pix @ (R.T @ Kinv).T, az0, el0)
        ok_ = (el > EL_MIN) & (x >= 0) & (x < W_ - 1) & (y >= 0) & (y < H_ - 1)
        k = y[ok_].astype(int) * W_ + x[ok_].astype(int)
        seen += np.bincount(k, minlength=n); paint += np.bincount(k, m[ok_].astype(float), minlength=n)
        for c in range(3):
            rgb[:, c] += np.bincount(k, small[ok_, c].astype(float), minlength=n)
    seen, paint = seen.reshape(H_, W_), paint.reshape(H_, W_)
    freq = np.where(seen >= 3, paint / np.maximum(seen, 1), 0).astype(np.float32)
    img = (rgb.reshape(H_, W_, 3) / np.maximum(seen, 1)[..., None]).clip(0, 255).astype(np.uint8)
    ys, xs = (seen >= 3).nonzero()
    crop = [int(xs.min()), 0, int(xs.max()) + 1, int(ys.max()) + 5]   # x0, y0, x1, y1 of the picture shown
    np.savez_compressed(run / "pitchmap.npz", freq=freq, seen=seen.astype(np.float32), az0=az0, el0=el0, crop=crop)
    cv2.imwrite(str(run / "pitchmap.jpg"), img[crop[1]:crop[3], crop[0]:crop[2]], [cv2.IMWRITE_JPEG_QUALITY, 85])
    cam.to_parquet(run / "pitchmap_camera.parquet")
    np.save(run / "pitchmap_C.npy", C)
    if (run / "pitch.json").exists():
        (run / "pitchmap_pitch.json").write_text((run / "pitch.json").read_text())


def handles(L, W):
    """Named pitch points the user can drag (metres)."""
    r, bd, bw, gd, gw = MARKS["circle_r"], MARKS["box_d"], MARKS["box_w"], MARKS["gbox_d"], MARKS["gbox_w"]
    return {"circle_far": (L / 2, W / 2 - r), "circle_near": (L / 2, W / 2 + r),
            "circle_left": (L / 2 - r, W / 2), "circle_right": (L / 2 + r, W / 2),
            "halfway_far": (L / 2, 0), "halfway_near": (L / 2, W),
            "corner_far_left": (0, 0), "corner_far_right": (L, 0), "corner_near_left": (0, W), "corner_near_right": (L, W),
            "box_left_far": (bd, W / 2 - bw / 2), "box_left_near": (bd, W / 2 + bw / 2),
            "box_right_far": (L - bd, W / 2 - bw / 2), "box_right_near": (L - bd, W / 2 + bw / 2),
            "boxline_left_far": (0, W / 2 - bw / 2), "boxline_left_near": (0, W / 2 + bw / 2),
            "boxline_right_far": (L, W / 2 - bw / 2), "boxline_right_near": (L, W / 2 + bw / 2),
            "sixline_left_far": (0, W / 2 - gw / 2), "sixline_left_near": (0, W / 2 + gw / 2),
            "sixline_right_far": (L, W / 2 - gw / 2), "sixline_right_near": (L, W / 2 + gw / 2),
            "six_left_far": (gd, W / 2 - gw / 2), "six_left_near": (gd, W / 2 + gw / 2),
            "six_right_far": (L - gd, W / 2 - gw / 2), "six_right_near": (L - gd, W / 2 + gw / 2),
            "touch_far_left": (L / 4, 0), "touch_far_right": (3 * L / 4, 0),
            "touch_near_left": (L / 4, W), "touch_near_right": (3 * L / 4, W)}


def apply_h(H, X):
    """Ground points (n x 2 metres) through a 3x3 homography."""
    X = np.asarray(X, float)
    q = np.c_[X, np.ones(len(X))] @ H.T
    return q[:, :2] / q[:, 2:]


def fit_ground_h(Xp, Yp, Xl, Yl):
    """Homography taking pitch spots Xp to Yp, and line spots Yl back onto their touchline (the y of Xl) wherever
    along it they sit. Robust (Cauchy, 1 m): a dot metres off pulls far less than the rest agree. Identity when the
    dots can't fix one (fewer than 4 spots' worth)."""
    if len(Xp) + len(Xl) / 2 < 4:
        return np.eye(3)
    H0 = cv2.findHomography(Xp, Yp, 0)[0] if len(Xp) >= 4 else None
    H0 = np.eye(3) if H0 is None else H0 / H0[2, 2]
    def res(h):
        H = np.r_[h, 1].reshape(3, 3)
        r = [(apply_h(H, Xp) - Yp).ravel()]
        if len(Xl):
            r.append(apply_h(np.linalg.inv(H), Yl)[:, 1] - Xl[:, 1])
        return np.concatenate(r)
    r = least_squares(res, H0.ravel()[:8], loss="cauchy", f_scale=1.0, x_scale="jac")
    return np.r_[r.x, 1].reshape(3, 3)


def circle_sides(moved, at):
    """With the circle's far and near dots moved but not its sides, the sides follow: the circle grows or shrinks
    by the far-near ratio about its moved middle (else they'd hold still and pinch it). Dialog: PitchCheckDialog.tsx."""
    if "circle_far" not in moved or "circle_near" not in moved or not all(k in at for k in ("circle_far", "circle_near")):
        return moved
    f0, n0, f1, n1 = (np.asarray(v, float) for v in (at["circle_far"], at["circle_near"], moved["circle_far"], moved["circle_near"]))
    m0, m1 = (f0 + n0) / 2, (f1 + n1) / 2
    k = np.linalg.norm(n1 - f1) / max(np.linalg.norm(n0 - f0), 1e-9)
    out = dict(moved)
    for side in ("circle_left", "circle_right"):
        if side not in out and side in at:
            out[side] = tuple(m1 + k * (np.asarray(at[side], float) - m0))
    return out


class Fitter:
    """Everything one match's fit needs, loaded once (paint distance map, players with their frame's turn)."""

    def __init__(self, run):
        run = Path(run); self.run = run
        pn = np.load(run / "pitchmap.npz")
        self.raw, self.seen = pn["freq"], pn["seen"]
        self.az0, self.el0, self.crop = float(pn["az0"]), float(pn["el0"]), [int(v) for v in pn["crop"]]
        ridge = np.clip(cv2.GaussianBlur(self.raw, (0, 0), 2) - cv2.GaussianBlur(self.raw, (0, 0), 12), 0, None)
        thr = np.percentile(ridge[self.seen >= 3], 96)   # top 4% of the filmed ground: adapts to faint or strong paint
        paint = (ridge > thr).astype(np.uint8)
        # painted lines are long thin strokes; fence / tree / crowd noise is short bits or dense patches
        n, lab, st, _ = cv2.connectedComponentsWithStats(paint, connectivity=8)
        w_, h_, a_ = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_AREA]
        keep = (np.maximum(w_, h_) >= 60) & (a_ < 0.35 * w_ * h_); keep[0] = False
        self.dt = np.minimum(cv2.distanceTransform(1 - keep[lab].astype(np.uint8), cv2.DIST_L2, 5), CLIP).astype(np.float32)
        self.C0 = np.load(run / "pitchmap_C.npy")
        self.pp = self.C0[3:5] if len(self.C0) >= 5 else np.array([960.0, 540.0])
        pz = json.loads((run / "pitchmap_pitch.json").read_text()) if (run / "pitchmap_pitch.json").exists() else dict(L=100, W=65)
        self.start = dict(L=float(pz["L"]), W=float(pz["W"]), Y=float(self.C0[1] - pz["W"] / 2), h=float(-self.C0[2]))
        self.N = len(self._marks(120)[0]) + 50
        self._players()

    def _players(self):
        from .anysize import BOX_H_M
        self.box_h = BOX_H_M
        pl = pd.read_parquet(self.run / "players_tracked.parquet")
        pl = pl[(pl.kind == "player") & (pl.conf > 0.5) & (pl.y1 < 1075) & (pl.y0 > 5)]
        cam = pd.read_parquet(self.run / "pitchmap_camera.parquet")
        k = np.searchsorted(cam.t.values, pl.t.values).clip(0, len(cam) - 1)
        ok = np.abs(cam.t.values[k] - pl.t.values) < 0.25
        pl = pl[ok].assign(**{c: cam[c].values[k[ok]] for c in ("rx", "ry", "rz", "f")})
        self.all_players = pl
        s = pl.sample(min(3000, len(pl)), random_state=0)
        self.pl, self.plR = s, np.array([cv2.Rodrigues(v)[0] for v in s[["rx", "ry", "rz"]].values])

    # ---- geometry: z = [L, Y, h, q1, q2, q3]; C = (L/2, W/2 + Y, -h); W only moves the touchlines
    @staticmethod
    def geom(z, W):
        return np.array([z[0] / 2, W / 2 + z[1], -z[2]]), cv2.Rodrigues(np.asarray(z[3:6], float))[0]

    def to_pix(self, z, W, X):
        C, Q = self.geom(z, W)
        x, y, el = rays_to_pix((np.c_[X, np.zeros(len(X))] - C) @ Q.T, self.az0, self.el0)
        return x, y

    def _marks(self, L, W=None):
        W = W or L * 0.65
        P.set_pitch(L, W, MARKS)
        pts, wts = [], []
        for i, pl in enumerate(P.LINES[1:]):   # no outline: touchlines and goal lines are often faint, fenced or cut off
            q = P._sample([pl], 0.5); pts.append(q); wts.append(np.full(len(q), 2.0 if i == 1 else 1.0))   # circle counts double
        return np.vstack(pts), np.concatenate(wts)

    def res_lines(self, z, W):
        if z[2] < 1 or z[1] < 3:
            return np.full(self.N, CLIP)
        X, w = self._marks(z[0], W)
        x, y = self.to_pix(z, W, X)
        H_, W_ = self.dt.shape
        ok = (x >= 0) & (x < W_ - 1) & (y >= 0) & (y < H_ - 1)
        v = np.full(len(x), 0.5 * CLIP, np.float32)   # never filmed: a fixed price, so lines can't hide there for free
        xi, yi = x[ok].astype(int), y[ok].astype(int)
        d = cv2.remap(self.dt, x[ok].astype(np.float32)[:, None], y[ok].astype(np.float32)[:, None], cv2.INTER_LINEAR)[:, 0]
        v[ok] = np.where(self.seen[yi, xi] >= 3, d, 0.5 * CLIP)
        r = np.zeros(self.N, np.float32); k = min(self.N, len(v)); r[:k] = (v * w)[:k]
        return r

    def player_size(self, z, W):
        """Players' seen box height / what this camera predicts for a standing person (1.0 = right)."""
        C, Q = self.geom(z, W)
        R = self.plR @ Q
        p = self.pl
        d = np.einsum("nji,nj->ni", R, np.c_[(p.x.values - self.pp[0]) / p.f.values, (p.y1.values - self.pp[1]) / p.f.values, np.ones(len(p))])
        ok = d[:, 2] > 1e-3
        if not ok.any():
            return np.nan
        X = C + d[ok] * (-C[2] / d[ok, 2])[:, None]   # foot on the ground
        a = np.einsum("nij,nj->ni", R[ok], X - C); b = np.einsum("nij,nj->ni", R[ok], X - np.r_[0, 0, self.box_h] - C)
        return float(np.median((p.y1 - p.y0).values[ok] / (p.f.values[ok] * (a[:, 1] / a[:, 2] - b[:, 1] / b[:, 2]))))

    def residuals(self, z, W):
        sz = self.player_size(z, W)
        return np.r_[self.res_lines(z, W), PW * (np.log(sz) if np.isfinite(sz) else 1.0),
                     3 * CLIP * np.asarray(z[3:6]) / ROT_SIG / np.sqrt(self.N / 300)]

    def bounds(self, Y0):
        return (np.r_[45, 0.3 * Y0, 2.0, -0.035, -0.035, -0.035], np.r_[120, 3.0 * Y0, 15.0, 0.035, 0.035, 0.035])

    def width_from_players(self, z, W):
        """Pitch width from how far moving players get towards each touchline (metres)."""
        C, Q = self.geom(z, W)
        p = self.all_players
        R = np.array([cv2.Rodrigues(v)[0] for v in p[["rx", "ry", "rz"]].values]) @ Q
        d = np.einsum("nji,nj->ni", R, np.c_[(p.x.values - self.pp[0]) / p.f.values, (p.y1.values - self.pp[1]) / p.f.values, np.ones(len(p))])
        ok = d[:, 2] > 1e-3
        X = C + d * (-C[2] / np.where(ok, d[:, 2], 1))[:, None]
        p = p.assign(px=np.where(ok, X[:, 0], np.nan), py=np.where(ok, X[:, 1], np.nan)).dropna(subset=["px"])
        mv = p.groupby("id").agg(sx=("px", "std"), sy=("py", "std"), n=("px", "size"))
        movers = mv[(mv.n > 30) & (np.hypot(mv.sx, mv.sy) > 3)].index   # subs, coaches and parents stand still
        on = p[p.id.isin(movers) & (p.px > 0) & (p.px < z[0])]
        if len(on) < 500:
            return None
        near = np.percentile(on.py, 99.5) - W / 2
        far = W / 2 - np.percentile(on.py, 0.5)
        # the far side sits near the horizon, where a pixel is many metres: only trust it when it agrees with the near side
        return float(near + far - 2.0 if far <= 1.3 * near else 2 * (near - 1.0))

    def auto(self):
        """No clicks: coarse scan over size, fine fit from each scan minimum, then width from the players."""
        s0 = self.start
        z0 = np.r_[s0["L"], s0["Y"], s0["h"], 0, 0, 0]; W = s0["W"]
        lo, hi = self.bounds(s0["Y"])
        scan = []
        for k in np.geomspace(45 / s0["L"], 120 / s0["L"], 25):   # all of: size, distance and height scale together
            zs = np.clip(z0 * [k, k, k, 1, 1, 1], lo + 1e-3, hi - 1e-3)
            scan.append((0.5 * np.sum(self.residuals(zs, W * k) ** 2), k))
        cs = [c for c, _ in scan]
        minima = sorted((c, k) for i, (c, k) in enumerate(scan) if (i == 0 or c <= cs[i - 1]) and (i == len(cs) - 1 or c <= cs[i + 1]))
        best = None
        for _, k in minima[:3]:
            for Ys in (0.85, 1.0, 1.15):
                for hs in (0.85, 1.0, 1.15):
                    zs = np.clip(z0 * [k, k * Ys, k * hs, 1, 1, 1], lo + 1e-3, hi - 1e-3)
                    r = least_squares(lambda z: self.residuals(z, W * k), zs, loss="soft_l1", f_scale=5, bounds=(lo, hi),
                                      x_scale=[3, 3, 1, .005, .005, .005], diff_step=1e-3, max_nfev=200)
                    if best is None or r.cost < best[0].cost:
                        best = (r, W * k)
        z, W = best[0].x, best[1]
        W = self.width_from_players(z, W) or W
        return self.state(z, W)

    def state(self, z, W):
        z = np.asarray(z, float)
        return dict(L=float(z[0]), W=float(W), Y=float(z[1]), h=float(z[2]), q=[float(v) for v in z[3:6]],
                    player_size=round(self.player_size(z, W), 3))

    def rows(self, st):
        """Display stretch for the dialog: picture rows -> shown rows, each row scaled by how many metres of pitch it
        covers (far end up to 3.5x taller, never shorter), so a dot at the far touchline isn't a fraction of a screen
        pixel per metre. Knots (picture y, shown y), piecewise linear and increasing."""
        z = np.r_[st["L"], st["Y"], st["h"], st["q"]]; W = st["W"]
        H_ = self.crop[3] - self.crop[1]
        ys = np.arange(-15.0, W + 15.0, 1.0)
        _, v = self.to_pix(z, W, np.c_[np.full(len(ys), st["L"] / 2), ys])
        v = v - self.crop[1]
        ok = np.isfinite(v) & (np.gradient(v) > 0)
        v, ppm = v[ok], np.gradient(v)[ok]   # picture px per metre across the pitch, far (small) to near (big)
        c = np.interp(W / 2, ys[ok], ppm) if len(ppm) else 1.0
        # more than 15 m beyond the far touchline (trees, sky) is squeezed: nothing to place there
        scale = lambda y: np.where(y < v[0], 0.5, np.clip(c / np.interp(y, v, ppm), 1.0, 3.5)) if len(v) > 1 else np.ones_like(y)
        y = np.linspace(0, H_, 61)
        yd = np.r_[0, np.cumsum((scale(y[:-1]) + scale(y[1:])) / 2 * np.diff(y))]
        return [[round(float(a), 1) for a in y], [round(float(b), 1) for b in yd]]

    # ---- the same pitch and dots seen in one video frame (sharper than the stitched picture far away) ----
    def _frame_cam(self, t):
        """(R, K) of the frame at time t in the stitched picture's directions, or None where the camera is unknown."""
        if not hasattr(self, "_cam_all"):
            self._cam_all = pd.read_parquet(self.run / "pitchmap_camera_all.parquet")
        cam, prm, bad = P.cam_at([t], self._cam_all, np.r_[0, 0, 0, self.pp])
        if bad[0]:
            return None
        rx, ry, rz, f = prm[0]
        return cv2.Rodrigues(np.array([rx, ry, rz]))[0], np.array([[f, 0, self.pp[0]], [0, f, self.pp[1]], [0, 0, 1.0]])

    def picture_to_frame(self, t, uv):
        """Picture px (cropped stitched view) -> frame px at time t (NaN behind the camera); None if unknown."""
        c = self._frame_cam(t)
        if c is None:
            return None
        R, K = c
        uv = np.asarray(uv, float).reshape(-1, 2)
        d = pix_to_rays(uv[:, 0] + self.crop[0], uv[:, 1] + self.crop[1], self.az0, self.el0)
        q = (K @ R @ d.T).T
        ok = q[:, 2] > 1e-6
        return np.where(ok[:, None], q[:, :2] / np.where(ok, q[:, 2], 1)[:, None], np.nan)

    def frame_to_picture(self, t, xy):
        """Frame px at time t -> picture px (cropped stitched view); None if the camera is unknown then."""
        c = self._frame_cam(t)
        if c is None:
            return None
        R, K = c
        xy = np.asarray(xy, float).reshape(-1, 2)
        d = (R.T @ np.linalg.inv(K) @ np.c_[xy, np.ones(len(xy))].T).T
        x, y, _ = rays_to_pix(d, self.az0, self.el0)
        return np.c_[x - self.crop[0], y - self.crop[1]]

    def frame_view(self, st, pins, t, size=(1920, 1080)):
        """The bent pitch's lines and dots in the frame at time t (frame px), for dragging dots there.
        pins: the user's dots in full-map px. None if the camera is unknown at t."""
        if self._frame_cam(t) is None:
            return None
        d = self.drawing(st); D = self.warp(st, pins)
        c = np.array(self.crop[:2], float)
        bent = lambda pts: (lambda q: q + D(q) - c)(np.asarray(pts, float) + c)
        w, h = size
        inside = lambda p: np.isfinite(p).all(1) & (p[:, 0] > -0.5 * w) & (p[:, 0] < 1.5 * w) & (p[:, 1] > -0.5 * h) & (p[:, 1] < 1.5 * h)
        lines = []
        for l in d["lines"]:
            p = self.picture_to_frame(t, bent(l)); ok = inside(p)
            for seg in np.split(np.arange(len(p)), np.flatnonzero(~ok)):
                seg = seg[ok[seg]]
                if len(seg) > 1:
                    lines.append(np.round(p[seg], 1).tolist())
        hs = [hh for hh in d["anchors"] if not hh["name"].startswith("_")]
        if hs:
            bp = bent([[hh["u"], hh["v"]] for hh in hs])
            fp = self.picture_to_frame(t, bp)
        handles = [dict(name=hh["name"], label=hh["label"], x=round(float(a[0]), 1), y=round(float(a[1]), 1))
                   for hh, a in zip(hs, fp) if 0 <= a[0] <= w and 0 <= a[1] <= h] if hs else []
        return dict(t=t, width=w, height=h, lines=lines, handles=handles)

    def drawing(self, st):
        """Lines and handles in picture pixels (the cropped jpg) for the dialog."""
        z = np.r_[st["L"], st["Y"], st["h"], st["q"]]; W = st["W"]
        P.set_pitch(st["L"], W, MARKS)
        x0, y0 = self.crop[0], self.crop[1]
        lines = []
        for pl in P.LINES:
            x, y = self.to_pix(z, W, P._sample([pl], 0.4))
            seg = []
            for a, b in zip(x - x0, y - y0):   # break where a line wraps behind the camera
                if seg and abs(a - seg[-1][0]) > 200:
                    lines.append(seg); seg = []
                seg.append([round(float(a), 1), round(float(b), 1)])
            lines.append(seg)
        hs = handles(st["L"], W)
        x, y = self.to_pix(z, W, np.array(list(hs.values())))
        H_, W_ = self.crop[3] - self.crop[1], self.crop[2] - self.crop[0]
        # "left" / "right" as the user sees it: the model's x = 0 end may show on the right of the picture
        flip = x[list(hs).index("corner_far_left")] > x[list(hs).index("corner_far_right")]
        seen_as = lambda k: k.replace("left", "@").replace("right", "left").replace("@", "right") if flip else k
        allh = [dict(name=k, label=seen_as(k), u=round(float(a - x0), 1), v=round(float(b - y0), 1)) for k, a, b in zip(hs, x, y)
                if np.isfinite(a) and np.isfinite(b)]
        mx, my = 0.06 * W_, 0.2 * H_   # the dialog shows this much margin around the picture
        hd = [h for h in allh if -mx < h["u"] < W_ + mx and -my < h["v"] < H_ + my]
        # anchors: every dot, also those off the picture (they can't be moved, but they hold their part of the pitch),
        # plus a fixed frame far around the picture; joined into triangles, each bent evenly (Fitter.warp)
        m = 3000
        frame = [dict(name=f"_frame{i}", label="", u=float(a), v=float(b)) for i, (a, b) in enumerate(
            [(-m, -m), (W_ / 2, -m), (W_ + m, -m), (-m, H_ / 2), (W_ + m, H_ / 2), (-m, H_ + m), (W_ / 2, H_ + m), (W_ + m, H_ + m)])]
        anchors = allh + frame
        from scipy.spatial import Delaunay
        tri = Delaunay(np.array([[a["u"], a["v"]] for a in anchors])).simplices.tolist()
        return dict(lines=[l for l in lines if len(l) > 1], rows=self.rows(st), handles=hd, anchors=anchors, tri=tri, width=W_, height=H_,
                    pitch=[round(st["L"], 1), round(W, 1)], camera=dict(height=round(st["h"], 1), behind_touchline=round(st["Y"] - W / 2, 1)),
                    player_size=st["player_size"])

    def choose(self, st, pins):
        """(pitch, dots to bend through, size scale). Always the automatic pitch bent through the user's dots: exactly
        what the dialog showed them. If the automatic fit clearly failed (stuck at a size limit, or players come out
        >15% the wrong size), the size comes from a pitch re-fitted to the dots: positions are scaled by
        (L, W) re-fitted / automatic. (Bending the re-fitted pitch instead twisted the lines between the dots: its
        markings sit elsewhere than the ones the user dragged. Scoring by paint was tried: other pitches fool it.)"""
        failed = not (46 < st["L"] < 119) or abs(np.log(st["player_size"])) > np.log(1.15)
        s2 = self.fit_size(st, pins) if pins and failed else st
        return st, pins, [s2["L"] / st["L"], s2["W"] / st["W"]]

    def confirmed(self, st, pins):
        """The user's moved dots plus the dots they left alone on the picture (confirmed where the automatic fit
        put them), all in full-map px."""
        moved = {p["name"] for p in pins}
        d = self.drawing(st); W_, H_ = d["width"], d["height"]
        return list(pins) + [dict(name=h["name"], u=h["u"] + self.crop[0], v=h["v"] + self.crop[1]) for h in d["handles"]
                             if h["name"] not in moved and 0 <= h["u"] <= W_ and 0 <= h["v"] <= H_]

    def fit_size(self, st, pins):
        """Pitch size and camera re-fitted to the user's dots (6+), before bending: when the automatic fit is far off
        (wrong length, camera too far), bending alone keeps the wrong size. Held gently by the players' size and the
        automatic whole-match turn; the bend then only takes up what this rigid fit leaves."""
        if len(pins) < 6:
            return st
        pins = self.confirmed(st, pins)
        v0 = np.r_[st["L"], st["Y"], st["h"], st["q"], st["W"]]
        U = np.array([p["u"] for p in pins]); V = np.array([p["v"] for p in pins])
        def res(v):
            hs = handles(v[0], v[6]); X = np.array([hs[p["name"]] for p in pins])
            x, y = self.to_pix(v[:6], v[6], X)
            sz = self.player_size(v[:6], v[6])
            return np.r_[x - U, y - V, 200 * (np.log(sz) if np.isfinite(sz) else 1.0), 30 * (v[3:6] - v0[3:6]) / np.radians(1)]
        lo = np.r_[45, 0.3 * st["Y"], 2, -0.1, -0.1, -0.1, 20]; hi = np.r_[130, 3 * st["Y"], 15, 0.1, 0.1, 0.1, 100]
        r = least_squares(res, np.clip(v0, lo + 1e-3, hi - 1e-3), loss="soft_l1", f_scale=20, bounds=(lo, hi),
                          x_scale=[3, 3, 1, .005, .005, .005, 3], max_nfev=2000)
        return self.state(r.x[:6], r.x[6])

    def warp(self, st, pins):
        """The user's bend of the picture: displacement (full-map px) at any map point. The dots (and a fixed frame
        around the picture) are joined into triangles; each triangle bends evenly (linear), so a line between two dots
        gets one even shift: a single arch, no wiggles. The dialog draws the same (PitchCheckDialog.tsx: bend)."""
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import Delaunay
        d = self.drawing(st)
        A = np.array([[h["u"] + self.crop[0], h["v"] + self.crop[1]] for h in d["anchors"]])
        moved = circle_sides({p["name"]: (p["u"], p["v"]) for p in pins}, {h["name"]: a for h, a in zip(d["anchors"], A)})
        disp = np.array([np.subtract(moved[h["name"]], a) if h["name"] in moved else (0.0, 0.0) for h, a in zip(d["anchors"], A)])
        tri = Delaunay(A)   # same points as the dialog's d["tri"] (shifted), so the same triangles
        f = LinearNDInterpolator(tri, disp, fill_value=0.0)
        return lambda P_: f(np.asarray(P_, float))

    def _ground(self, z, W, px):
        """Map px -> ground metres through the automatic camera (NaN above the horizon)."""
        C, Q = self.geom(z, W)
        d = pix_to_rays(px[:, 0], px[:, 1], self.az0, self.el0) @ Q
        good = d[:, 2] > 1e-3
        g = C + d * (-C[2] / np.where(good, d[:, 2], 1))[:, None]
        return np.where(good[:, None], g[:, :2], np.nan)

    def warp_ground(self, st, pins):
        """The user's bend as a shift on the ground (metres, through the automatic camera) at any ground point: one
        projective map fitted to the dots, so every pitch line stays straight in every frame. (Dots joined into
        evenly bent triangles kinked each line where it crossed a triangle edge: zigzag lines.) Dots left alone on
        the picture count as confirmed; the touchline dots ("near touchline, left half") only say where that line
        is, not a spot along it. Far dots sit in a squashed strip and are often metres off, so the fit is robust."""
        z = np.r_[st["L"], st["Y"], st["h"], st["q"]]; W = st["W"]
        d = self.drawing(st)
        hs = [h for h in d["anchors"] if not h["name"].startswith("_frame")]
        names = [h["name"] for h in hs]
        A = np.array([[h["u"] + self.crop[0], h["v"] + self.crop[1]] for h in hs])
        moved = circle_sides({p["name"]: (p["u"], p["v"]) for p in pins}, dict(zip(names, A)))
        shown = {h["name"] for h in d["handles"]}
        B = np.array([moved.get(n, a) for n, a in zip(names, A)], float)
        Ga, Gb = self._ground(z, W, A), self._ground(z, W, B)
        ok = np.isfinite(Ga).all(1) & np.isfinite(Gb).all(1) & np.array([n in moved or n in shown for n in names])
        line = ok & np.array([n.startswith("touch_") for n in names])
        H = fit_ground_h(Ga[ok & ~line], Gb[ok & ~line], Ga[line], Gb[line])
        return lambda X: apply_h(H, X) - np.asarray(X, float)

    def bend(self, st, pins):
        """Pitch metres seen through the automatic camera -> metres on the pitch as the user bent it (exact at the
        dots). A frame's camera can't bend locally, so the bend is applied to positions (gegen.pitch.BEND)."""
        D = self.warp_ground(st, pins)
        def f(xy):
            out = np.array(xy, float); ok = np.isfinite(out).all(1)
            if ok.any():
                p = out[ok]; q = p.copy()
                for _ in range(60):   # q + D(q) = p: the bent pitch's spot the camera sees at p
                    q = q - 0.5 * (q + D(q) - p)   # damped: plain q = p - D(q) circles where the bend is steep
                out[ok] = q
            return out
        return f

    def unbend(self, st, pins):
        """Inverse of bend: metres on the user's bent pitch -> ground through the automatic camera (to draw the
        bent pitch's lines into video frames)."""
        D = self.warp_ground(st, pins)
        def f(xy):
            out = np.array(xy, float); ok = np.isfinite(out).all(1)
            if ok.any():
                out[ok] = out[ok] + D(out[ok])
            return out
        return f

    def save(self, st):
        """Write the match's camera (the map's turns x Q, position) and pitch size from the automatic fit."""
        C, Q = self.geom(np.r_[st["L"], st["Y"], st["h"], st["q"]], st["W"])
        cam = pd.read_parquet(self.run / "pitchmap_camera_all.parquet")
        cam[["rx", "ry", "rz"]] = np.array([cv2.Rodrigues(cv2.Rodrigues(np.array(v))[0] @ Q)[0].ravel() for v in cam[["rx", "ry", "rz"]].values])
        cam.to_parquet(self.run / "camera.parquet")
        np.save(self.run / "camera_C.npy", np.r_[C, self.pp])
        (self.run / "pitch.json").write_text(json.dumps(dict(L=st["L"], W=st["W"], marks=MARKS)))


def _keep_pitch(fn):
    """Building the fitter and its bend draws pitches of other sizes: put the run's pitch back afterwards."""
    def wrapped(run):
        keep = P.L, P.W, P.MARK
        try:
            return fn(run)
        finally:
            P.set_pitch(*keep)
    return wrapped


def _used(run):
    """(Fitter, the save's choice {fit, pins, scale}) for a run whose pitch the user bent with dots, else None."""
    run = Path(run)
    cur = current(run) if (run / "pitchmap.npz").exists() else None
    if not (cur and cur[1]):
        return None
    fit = Fitter(run)
    used = json.loads((run / "pitchmap_used.json").read_text()) if (run / "pitchmap_used.json").exists() else dict(fit=cur[0], pins=cur[1])
    return (fit, used) if used["pins"] else None


def _paint(run):
    """The pitch measured on its paint (gegen.paint_fit), as its NAMES vector, or None."""
    f = Path(run) / "pitch_paint.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    from .paint_fit import NAMES
    return np.array([d["pitch"][n] for n in NAMES]) if "pitch" in d else None


@_keep_pitch
def bend_for(run):
    """gegen.pitch.BEND: ground through the camera -> pitch metres. The pitch measured on the paint if there is one
    (the user's dots are then not used: the paint is what they approximated), else the user's dots; None without either."""
    v = _paint(run)
    if v is not None:
        from .paint_fit import to_pitch
        return lambda xy: to_pitch(v, xy)
    u = _used(run)
    if not u:
        return None
    fit, used = u
    f, k = fit.bend(used["fit"], used["pins"]), np.array(used.get("scale", [1.0, 1.0]))
    return lambda xy: f(xy) * k


@_keep_pitch
def unbend_for(run):
    """Inverse of bend_for (pitch metres -> ground through the camera), or None."""
    v = _paint(run)
    if v is not None:
        from .paint_fit import from_pitch
        return lambda m: from_pitch(v, m)
    u = _used(run)
    if not u:
        return None
    fit, used = u
    f, k = fit.unbend(used["fit"], used["pins"]), np.array(used.get("scale", [1.0, 1.0]))
    return lambda m: f(np.asarray(m, float) / k)


@lru_cache(maxsize=4)
def _fitter(run, mtime):
    return Fitter(run)


def fitter(run):
    run = Path(run)
    return _fitter(str(run), (run / "pitchmap.npz").stat().st_mtime)


def current(run):
    """(automatic fit, the user's dots in full-map px) or None before the map exists."""
    run = Path(run)
    if not (run / "pitchmap_fit.json").exists():
        return None
    pins = json.loads((run / "pitchmap_edit.json").read_text())["pins"] if (run / "pitchmap_edit.json").exists() else []
    return json.loads((run / "pitchmap_fit.json").read_text()), pins


def main(match_id, what):
    from . import db
    from sqlalchemy.orm import Session
    with Session(db.engine) as s:
        m = s.get(db.Match, match_id)
        run, video, title, played_on = Path(m.run_dir), m.video, m.title, m.played_on
    try:
        if what == "build":
            # keep the turns the map is made with: later saves rotate these, not an already-rotated camera
            full = pd.read_parquet(run / "camera.parquet").drop_duplicates("t").sort_values("t")
            if "h0" in full:   # one homography per frame (how uploads are mapped): no single turning camera to stitch
                # (splitting them into turns from one spot was tried on a Veo clip: 70-100 px off, nothing usable)
                raise RuntimeError("this match's pitch was mapped frame by frame, which the stitched view can't use yet. "
                                   "Use Set pitch points on the match page to fix the pitch instead.")
            full.to_parquet(run / "pitchmap_camera_all.parquet")
            refind_lost(run, video, progress=lambda m: _job(run, state="running", step=m))
            _job(run, state="running", step="stitching the whole match into one picture")
            build_map(run, video, progress=lambda i, n: _job(run, state="running", step=f"stitching the whole match into one picture ({i * 100 // n}%)"))
            _job(run, state="running", step="finding the pitch")
            st = Fitter(run).auto()
            (run / "pitchmap_fit.json").write_text(json.dumps(st))
            (run / "pitchmap_edit.json").unlink(missing_ok=True)
            _job(run, state="done", step="ready to check")
        elif what == "refind":   # matches already checked: re-find lost frames, keep the picture (and the user's dots)
            n, k = refind_lost(run, video, progress=lambda m: _job(run, state="running", step=m))
            cam = pd.read_parquet(run / "pitchmap_camera_all.parquet")
            cam[cam.cost < P.RELOC_COST].to_parquet(run / "pitchmap_camera.parquet")
            _job(run, state="done", step=f"re-found {k} of {n} lost camera frames")
        elif what == "save":
            f = fitter(run); st, pins = current(run)
            st2, pins2, scale = f.choose(st, pins)
            (run / "pitchmap_used.json").write_text(json.dumps(dict(fit=st2, pins=pins2, scale=scale)))
            _job(run, state="running", step="placing the players with the new pitch")
            f.save(st2)
            # positions are scaled to the re-fitted size: the markings with them, so they stay where the user put them
            pz = json.loads((run / "pitch.json").read_text()); kx, ky = scale
            mk = {k: v * (kx if k in ("box_d", "gbox_d", "spot") else ky if k in ("box_w", "gbox_w", "goal_w") else np.sqrt(kx * ky))
                  for k, v in pz["marks"].items()}
            (run / "pitch.json").write_text(json.dumps(dict(L=st2["L"] * kx, W=st2["W"] * ky, marks=mk)))
            _job(run, state="running", step="measuring the pitch and camera on the painted lines")
            from .paint_fit import fit_run
            for f in ("camera_before_paint.parquet", "camera_C_before_paint.npy", "pitch_before_paint.json", "pitch_paint.json"):
                (run / f).unlink(missing_ok=True)   # measure from this save's camera
            if fit_run(run, video, log=lambda m: _job(run, state="running", step=m.strip())) is None:
                _job(run, state="running", step="laying the pitch on the paint, frame by frame")
                from .cam_snap import snap_run
                (run / "camera_presnap.parquet").unlink(missing_ok=True)   # the new save's camera is the one to snap
                snap_run(run, video, log=None)
            from .recalibrate import light_dark
            import subprocess
            light, dark = light_dark(json.loads((run / "stats.json").read_text()))
            with open(run / "pitchmap_job.log", "w") as log:
                r = subprocess.run([sys.executable, "-m", "gegen.run", str(video), "--out", str(run), "--no-video",
                                    "--light-team", light, "--dark-team", dark], cwd=db.ROOT, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                raise RuntimeError(f"the pipeline stopped (exit {r.returncode}); details in pitchmap_job.log")
            _job(run, state="running", step="updating the dashboard")
            db.import_run(run, title, light, dark, played_on)
            _job(run, state="done", step="saved")
    except Exception as e:
        _job(run, state="failed", step=str(e))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), sys.argv[2]))
