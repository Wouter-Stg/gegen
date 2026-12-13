"""Pitch and camera measured on the painted lines, once per match: automatic, any pitch size with a centre circle.

gegen's camera comes from stitching the video and fitting a standard pitch, so its pitch size, markings, ground tilt
and place can be far off, and the stitch drifts and glitches (tens of degrees for a moment). Here, from the white paint:
  1. paint: bright ridges, thin and thick, on surface of this frame's own pitch colour (not trees, fences, courts).
  2. level ground: the centre circle's image ellipse gives a first ground tilt (its conic), followed over the frames
     that see it; the pitch around the circle on the levelled top-down map gives a first size.
  3. anchors: every frame that sees the circle gets its turn from circle + halfway line alone (wide search: the stitch
     can be far out); frames near them in time borrow it.
  4. pitch, ground tilt and lens centre with the frames, alternating: every frame searched under the current pitch,
     then everything refined together on the frames that fit. Scored both ways: drawn lines on the paint AND the
     paint on drawn lines, so a wrong pitch can't hide by fitting some lines and ignoring the rest.
  5. the whole match frame by frame: each frame from the previous frame's own camera (real cameras move smoothly;
     the stitch doesn't), or from the stitch's motion, or a wide search; frames that don't fit are filled in.
Kept only if the lines land on the paint clearly better than gegen's own camera. Scale: metres in units of gegen's
camera height (absolute size is a separate question; lines on the paint don't depend on it).

Writes RUN/camera.parquet, RUN/camera_C.npy, RUN/pitch.json (pitch at 0..L x 0..W, no bend needed) and
RUN/pitch_paint.json; the originals are kept as *_before_paint.

Usage: python -m gegen.paint_fit RUN VIDEO
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from multiprocessing import get_context
from scipy.sparse import block_diag, csr_matrix, hstack

from . import kp_clean as KC
from . import pitch as P

DENSE_STEP = 4.0    # s between calibration frames
MAX_FRAMES = 300    # at most this many calibration frames
RES, SPAN = 0.25, 150.0   # top-down map: metres per cell, half its size
NAMES = ["L", "W", "cx", "cy", "theta", "box_d", "box_w", "gbox_d", "gbox_w", "circle_r"]
NPP = 300           # paint pixels per frame in the fit
MARGIN = 15.0       # paint within this many metres of the pitch counts
GOOD = 0.5          # a frame fits at this score (F1 of drawn-on-paint and paint-on-drawn, 3 px at 960x540)
WORKERS = 10


# ---------- pitch template (ground metres) ----------

def ground_lines(v):
    """Markings of pitch v (NAMES) on the ground, as polylines: always the same lines with the same point counts (a
    penalty arc that doesn't reach past the box shrinks to a point), so fits keep their size whatever the shape."""
    L, W, cx, cy, th, bd, bw, gd, gw, r = v
    def arc(x, y, rr, a0, a1, n):
        a = np.linspace(a0, a1, n); return np.c_[x + rr * np.cos(a), y + rr * np.sin(a)]
    def box(x0, d, w, s):
        return np.array([[x0, W / 2 - w / 2], [x0 + s * d, W / 2 - w / 2], [x0 + s * d, W / 2 + w / 2], [x0, W / 2 + w / 2]])
    lines = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]]), np.array([[L / 2, 0], [L / 2, W]]), arc(L / 2, W / 2, r, 0, 2 * np.pi, 97)]
    a = np.arccos(np.clip(bd / 3 / max(r, 1e-6), -1, 1))   # penalty spot at 2/3 of the box depth, arc of the circle's radius
    for x0, s in ((0, 1), (L, -1)):
        lines += [box(x0, bd, bw, s), box(x0, gd, gw, s)]
        lines.append(arc(x0 + s * bd * 2 / 3, W / 2, r, -a, a, 25) if s == 1 else arc(x0 + s * bd * 2 / 3, W / 2, r, np.pi - a, np.pi + a, 25))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return [(pl - [L / 2, W / 2]) @ R.T + [cx, cy] for pl in lines]


def lines_of(s):
    """pitch s's markings, its centre circle off the long axis by s[16]: hand-painted pitches (and ground that isn't quite
    flat) put it a few metres off, and the frames that see it and the near touchline can't all fit otherwise"""
    lines = ground_lines(s[:10])
    if len(s) > 16 and s[16]:
        lines[2] = lines[2] + s[16] * np.r_[-np.sin(s[4]), np.cos(s[4])]
    return lines


def dense(lines, step=0.5):
    return np.concatenate([np.concatenate([np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / step)), endpoint=False)
                                           for a, b in zip(pl[:-1], pl[1:])]) for pl in lines])


def sampler(lines0, step=1.0):
    """Fixed point counts per segment (by length at the start): same residual count for any shape, every metre counts the same."""
    cnt = [[max(2, int(round(np.hypot(*(b - a)) / step))) for a, b in zip(pl[:-1], pl[1:])] for pl in lines0]
    return lambda lines: np.concatenate([np.linspace(a, b, n, endpoint=False) for pl, cs in zip(lines, cnt) for a, b, n in zip(pl[:-1], pl[1:], cs)])


def to_pitch(v, g):
    """Ground metres -> metres on pitch v (0..L, 0..W)."""
    L, W, cx, cy, th = v[:5]
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return (np.asarray(g, float) - [cx, cy]) @ R + [L / 2, W / 2]


def from_pitch(v, m):
    L, W, cx, cy, th = v[:5]
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return (np.asarray(m, float) - [L / 2, W / 2]) @ R.T + [cx, cy]


# ---------- camera ----------

def frame_prm(prm, z, q=None):
    """Frame camera (rx, ry, rz, f): turn z[:3] in the camera's axes, zoom exp(z[3]), then the ground tilt q (shared)."""
    R = cv2.Rodrigues(np.asarray(z[:3], float))[0] @ cv2.Rodrigues(np.asarray(prm[:3], float))[0]
    if q is not None:
        R = R @ cv2.Rodrigues(np.asarray(q, float))[0]
    return np.r_[cv2.Rodrigues(R)[0].ravel(), prm[3] * np.exp(z[3])]


def project(cam, p, g):
    """Ground points -> 960x540 px (NaN behind the camera)."""
    q = np.c_[g, np.ones(len(g))] @ cam.H(p).T
    ok = q[:, 2] > 1e-6
    uv = q[:, :2] / np.where(ok, q[:, 2], 1)[:, None] * 0.5
    uv[~ok] = np.nan
    return uv


def backproject(cam, p, uv_full):
    """Full-res px -> ground metres, and which are below the horizon."""
    H = cam.H(p)
    q = np.c_[uv_full, np.ones(len(uv_full))] @ np.linalg.inv(H).T
    g = q[:, :2] / q[:, 2:]
    front = (np.c_[g, np.ones(len(g))] @ H.T)[:, 2] * np.sign(q[:, 2]) > 0
    return g, front


# ---------- paint ----------

def clean_paint(img):
    """Line paint (1920x1080 bool) on open playing surface: 75%+ grass around, grass being this frame's own pitch colour
    by hue (measured on the bottom 60% of the frame; shadows keep the hue, trees and hedges don't), a thick white line
    counting as grass so lines near the camera survive. Wide ridge scales too (near lines are 10+ px thick); short
    blobs dropped unless long and thin (sunlit grass blades, turf texture)."""
    img = cv2.resize(img, (1920, 1080)) if img.shape[:2] != (1080, 1920) else img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    g0 = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), P.GRASS_LO, P.GRASS_HI) > 0
    ref = lab[430:][g0[430:]]                     # the bottom 60%: pitch, in sun and in shadow
    if len(ref) < 1000:
        ref = lab[430:].reshape(-1, 3)
    mu = np.median(ref, 0); sd = 1.4826 * np.median(np.abs(ref - mu), 0) + 2.0
    rid = np.asarray(KC.paint_ridges(img, scales=(1.2, 2.0, 3.5, 6.0))) > 0
    chroma, gch = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), np.hypot(mu[1] - 128, mu[2] - 128)
    white = rid & (chroma < 0.85 * gch + 3)          # the ridge test already asks for brighter than around it
    # grass by colour, not brightness: shadows of trees and stands darken the grass but keep its hue
    dc = np.sqrt((((lab[..., 1:] - mu[1:]) / sd[1:]) ** 2).sum(2))
    grass = ((dc < 4.5) & (lab[..., 0] > 0.35 * mu[0])) | (cv2.dilate(white.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    m = rid & (cv2.blur(grass.astype(np.float32), (41, 41)) > 0.75)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    yy, xx = np.nonzero(lab_); k = lab_[yy, xx]
    cnt = np.bincount(k, minlength=n) + 1e-9
    mx, my = np.bincount(k, xx, n) / cnt, np.bincount(k, yy, n) / cnt
    sxx, syy = np.bincount(k, xx * xx, n) / cnt - mx ** 2, np.bincount(k, yy * yy, n) / cnt - my ** 2
    sxy = np.bincount(k, xx * yy, n) / cnt - mx * my
    tr, det = sxx + syy, sxx * syy - sxy ** 2
    l1 = tr / 2 + np.sqrt(np.maximum(tr ** 2 / 4 - det, 0)); l2 = np.maximum(tr - l1, 1e-3)
    size = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    keep = (size >= 120) | ((size >= 60) & (l1 / l2 >= 30))   # short blobs only if long and thin (turf texture is neither)
    keep &= ~((cnt / np.maximum(size, 1) ** 2 > 0.12) & (l1 / l2 < 16))   # solid, not elongated: players in white, not lines
    keep[0] = False
    return keep[lab_]


def dists(uv, dt, c):
    ok = KC.inside(uv)
    d = np.full(len(uv), c)
    d[ok] = map_coordinates(np.minimum(dt, c), [uv[ok, 1], uv[ok, 0]], order=1)
    return d


def _at(img, uv):
    return map_coordinates(img, [uv[:, 1], uv[:, 0]], order=1)


def in_world(frames0, C, M):
    """The frames re-expressed in a world turned by M (gegen's world -> it), camera at its foot (0, 0, height)."""
    fr = [dict(f, prm=np.r_[cv2.Rodrigues(cv2.Rodrigues(f["prm"][:3])[0] @ M.T)[0].ravel(), f["prm"][3]]) for f in frames0]
    for f in fr:
        f.pop("dt", None); f.pop("rdt", None)
    return fr, P.Camera(np.r_[0.0, 0.0, C[2], C[3:]])



def raw_dt(f):
    if "rdt" not in f:
        f["rdt"] = cv2.distanceTransform((~f["paint"]).astype(np.uint8), cv2.DIST_L2, 3)
    return f["rdt"]


# Veo frames keep verticals vertical: a level lens turned (yaw) and rolled, the picture shifted down rather than the
# lens tilted. A frame's camera is (yaw, roll, tilt-equivalent a, f): picture shift v0 = -f tan(a).

def level_R(yaw, roll, pitch=0.0):
    """world -> camera for an optical axis at yaw (world z points down), pitched down by pitch, rolled about it"""
    cy, sy, cr, sr, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    return (np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1.0]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
            @ np.array([[-sy, cy, 0], [0, 0, 1.0], [cy, sy, 0]]))


def shift_params(prm):
    """A tilted camera (rx, ry, rz, f) as Veo's kind (yaw, roll, a, f), the same at the picture's centre"""
    R = cv2.Rodrigues(np.asarray(prm[:3], float))[0]; fw = R[2]
    a = np.arcsin(np.clip(fw[2], -1, 1)); yaw = np.arctan2(fw[1], fw[0])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Rr = R @ (Rx @ level_R(yaw, 0.0)).T
    return np.r_[yaw, np.arctan2(Rr[1, 0], Rr[0, 0]), a, prm[3]]


def cam_prm(ab, q=None, k=0.0):
    """(yaw, roll, a, f) -> camera params (rx, ry, rz, f, v0), the ground tilt q (shared) on the world side. The look
    down a is share k lens tilt, the rest picture shift: footage differs (Sunday's keeps verticals vertical, k = 0;
    Clapham's tilts like any camera, k = 1), so k is measured per match."""
    R = level_R(ab[0], ab[1], k * ab[2])
    if q is not None:
        R = R @ cv2.Rodrigues(np.asarray(q, float))[0]
    return np.r_[cv2.Rodrigues(R)[0].ravel(), ab[3], -ab[3] * np.tan((1 - k) * ab[2])]


def abs_of(prm, z):
    """frame camera (yaw, roll, a, f): the stitch frame's own, nudged by z (turn, roll, tilt-equivalent, log zoom)"""
    b = shift_params(prm); return np.r_[b[0] + z[0], b[1] + z[1], b[2] + z[2], b[3] * np.exp(z[3])]


def z_for(prm, ab):
    """the nudge giving camera ab on this stitch frame"""
    b = shift_params(prm); d = ab[0] - b[0]
    return np.r_[(d + np.pi) % (2 * np.pi) - np.pi, ab[1] - b[1], ab[2] - b[2], np.log(ab[3] / b[3])]


def prm_of(s, prm, z):
    return cam_prm(abs_of(prm, z), s[10:13], s[15])


RATIO_LO = np.r_[.11, .40, .25, .35]   # box_d/L, box_w/W, gbox_d/box_d, gbox_w/box_w: real pitches stay inside
RATIO_HI = np.r_[.22, .80, .45, .60]


def to_ratio(v):
    return np.r_[v[5] / v[0], v[6] / v[1], v[7] / v[5], v[8] / v[6]]


def from_ratio(v, r):
    out = np.array(v, float).copy()
    out[5] = r[0] * out[0]; out[6] = r[1] * out[1]; out[7] = r[2] * out[5]; out[8] = r[3] * out[6]
    return out



# ---------- frames, read in parallel ----------

def _read_job(ts):
    video, cam_df, C = _CTX["video"], _CTX["cam_df"], _CTX["C"]
    cap = cv2.VideoCapture(str(video)); out = []
    for t in ts:
        _, prm, lost = P.cam_at([t], cam_df, C)
        if lost[0]:
            continue
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, img = cap.read()
        if ok:
            out.append(dict(t=float(t), prm=np.asarray(prm[0], float),
                            paint=cv2.resize(clean_paint(img).astype(np.float32), (960, 540), interpolation=cv2.INTER_AREA) > 0))
    cap.release()
    return out


def sample_frames(video, cam_df, C):
    """Frames every DENSE_STEP s (at most MAX_FRAMES) where the stitch has a camera: time, stitch params, clean paint."""
    good = cam_df[cam_df.cost <= P.RELOC_COST]
    k = int(min(MAX_FRAMES, max(15, (good.t.max() - good.t.min()) / DENSE_STEP)))
    ts = np.linspace(good.t.min() + 3, good.t.max() - 3, k)
    return sum(_pool(_read_job, np.array_split(ts, WORKERS * 2), dict(video=video, cam_df=cam_df, C=C)), [])


_CTX = {}


def _workers():
    """pool size that fits in the memory free now (a run measured ~0.4 GB a worker): two 10-worker runs at once ran a
    14 GB machine out of memory"""
    with open("/proc/meminfo") as fh:
        avail = next(int(l.split()[1]) for l in fh if l.startswith("MemAvailable")) / 1e6   # GB
    return max(1, min(WORKERS, int((avail - 1.5) // 0.5)))


def _pool(fn, items, ctx, workers=None):
    """fork pool over items, the big shared things in _CTX (inherited, not pickled)"""
    workers = workers or _workers(); _CTX.clear(); _CTX.update(ctx)
    with get_context("fork").Pool(workers) as p:
        return p.map(fn, list(items))


# ---------- two-sided fit: drawn lines on the paint AND the paint on drawn lines ----------

def cam_of(cam0, s):
    """the camera with its lens centre (principal point) nudged by s[13:15]"""
    return P.Camera(np.r_[cam0.C, cam0.pp + s[13:15]])


def frame_paint(f, cam, prm, v, margin=MARGIN):
    """f['dt']: distance (960x540) to this frame's paint lying within margin m of pitch v (other pitches, fences,
    stands, sky don't count); f['pp']: NPP of those paint pixels (None if too few)."""
    L, W = v[:2]
    poly = from_pitch(v, np.array([[-margin, -margin], [L + margin, -margin], [L + margin, W + margin], [-margin, W + margin]]))
    yy, xx = np.nonzero(f["paint"]); pts = np.zeros((0, 2))
    if len(xx):
        try:
            g, front = backproject(cam, prm, np.c_[xx, yy] * 2.0 + 1)
            ok = front & MPath(poly).contains_points(np.nan_to_num(g, nan=1e9)); pts = np.c_[xx[ok], yy[ok]].astype(float)
        except np.linalg.LinAlgError:
            pass
    m = np.zeros((540, 960), bool); m[pts[:, 1].astype(int), pts[:, 0].astype(int)] = True
    f["dt"] = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
    f["pp"] = pts[np.random.default_rng(0).choice(len(pts), NPP, replace=len(pts) < NPP)] if len(pts) >= 20 else None


def segments(lines):
    """ground segments of the template: straight lines whole (they stay straight in the picture), arcs every 2nd point"""
    A, B = [], []
    for pl in lines:
        q = pl if len(pl) <= 5 else np.r_[pl[::2], pl[-1:]]
        A.append(q[:-1]); B.append(q[1:])
    return np.concatenate(A), np.concatenate(B)


def img_segments(cam, prm, A, B, eps=0.3):
    """ground segments -> 960x540 px, cut where they pass behind the camera"""
    H = cam.H(prm); qa = np.c_[A, np.ones(len(A))] @ H.T; qb = np.c_[B, np.ones(len(B))] @ H.T
    wa, wb = qa[:, 2], qb[:, 2]; keep = (wa > eps) | (wb > eps)
    t = np.clip((eps - wa) / np.where(np.abs(wb - wa) > 1e-12, wb - wa, 1e-12), 0, 1)
    Pc = A + t[:, None] * (B - A); qp = np.c_[Pc, np.ones(len(Pc))] @ H.T
    qa = np.where((wa > eps)[:, None], qa, qp); qb = np.where((wb > eps)[:, None], qb, qp)
    return qa[keep, :2] / qa[keep, 2:] * 0.5, qb[keep, :2] / qb[keep, 2:] * 0.5


def seg_dist(pts, A, B):
    AB = B - A; L2 = (AB ** 2).sum(1) + 1e-12
    t = np.clip(((pts[:, None, :] - A[None]) * AB[None]).sum(2) / L2, 0, 1)
    D = pts[:, None, :] - (A[None] + t[..., None] * AB[None])
    return np.sqrt((D ** 2).sum(2)).min(1)


def p2m(cam, f, prm, segs, c):
    """distance (px, capped at c) from the frame's paint pixels to the nearest drawn line"""
    if f["pp"] is None:
        return np.zeros(NPP)
    A, B = img_segments(cam, prm, *segs)
    return np.full(NPP, c) if not len(A) else np.minimum(seg_dist(f["pp"], A, B), c)


def frame_res(cam, f, s, z, g, segs, c, w):
    prm = prm_of(s, f["prm"], z)
    return np.r_[dists(project(cam, prm, g), f["dt"], c), w * p2m(cam, f, prm, segs, c)]


def frame_score(f, cam, s, z):
    """(drawn lines on paint, paint on drawn lines, F1 of the two) within 3 px; sets the frame's paint around s"""
    lines = lines_of(s); prm = prm_of(s, f["prm"], z); frame_paint(f, cam, prm, s[:10])
    sm = KC.on_share(project(cam, prm, dense(lines)), f["dt"])
    sp = float((p2m(cam, f, prm, segments(lines), 99) <= 3).mean()) if f["pp"] is not None else np.nan
    return sm, sp, (2 * sm * sp / (sm + sp) if sm == sm and sp == sp and sm + sp > 0 else 0.0)


def fit_frame(f, cam, s, z, stages=(8.0, 4.0, 2.5), nfev=30):
    """one frame's turn and zoom, two-sided, coarse to fine"""
    lines = lines_of(s); g = sampler(lines, 1.0)(lines); segs = segments(lines); w = np.sqrt(len(g) / NPP)
    frame_paint(f, cam, prm_of(s, f["prm"], z), s[:10])
    for c in stages:
        z = least_squares(lambda q: frame_res(cam, f, s, q, g, segs, c, w), z, loss="soft_l1", f_scale=c / 3,
                          x_scale=[.003, .003, .003, .02], diff_step=1e-4, max_nfev=nfev).x
    return z


def wide_fit(f, cam, s, z0, yaw=12, pit=3):
    """grid search around z0, then the two-sided fit: (z, F1)"""
    frame_paint(f, cam, prm_of(s, f["prm"], z0), s[:10])
    zg, _ = frame_search(f, cam, s, f["dt"], yaw=yaw, pit=pit, zooms=(-.15, -.08, 0, .08, .15), top=4, z0=z0)
    z = fit_frame(f, cam, s, zg)
    return z, frame_score(f, cam, s, z)[2]


NS = 17      # shared: pitch (10) + ground tilt (3) + lens centre nudge (2) + lens tilt share + circle offset; the camera stays put
SC = np.r_[1, 1, .5, .5, .005, .01, .01, .01, .01, .2, .003, .003, .003, 5, 5, .1, .2]


def _solve_job(job):
    """residuals of some frames (and their Jacobian rows: shared columns, own z columns) for the joint solve"""
    idx, u, c, want_jac = job; X = _CTX
    def blocks(uu):
        ss = X["full"](uu[:NS]); cam = cam_of(X["cam0"], ss); lines = lines_of(ss); g = X["smp"](lines); segs = segments(lines)
        return [frame_res(cam, X["frames"][i], ss, uu[NS + 4 * i:NS + 4 * i + 4], g, segs, c, X["w"]) for i in idx]
    r0 = blocks(u)
    if not want_jac:
        return np.concatenate(r0)
    Js = np.zeros((sum(len(r) for r in r0), NS)); Jz = [np.zeros((len(r), 4)) for r in r0]
    for p in range(NS):
        e = np.zeros_like(u); h = 0.05 * SC[p]; e[p] = h; Js[:, p] = (np.concatenate(blocks(u + e)) - np.concatenate(r0)) / h
    for j, h in enumerate((1e-4, 1e-4, 1e-4, 5e-4)):
        e = np.zeros_like(u); e[NS + j::4] = h
        for J, rp, r in zip(Jz, blocks(u + e), r0):
            J[:, j] = (rp - r) / h
    return Js, Jz


def solve(frames, cam0, s, Z, zb, stages, rel, nfev=25):
    """Joint robust least squares, two-sided, coarse to fine: shared s bounded around its start by rel (L, W as
    fractions; centre m; angle rad; circle fraction; tilt rad; lens centre px; markings as bounded ratios, so boxes
    can't collapse onto the goal line) and each frame's z within +-zb."""
    smp = sampler(ground_lines(s[:10]), 1.0); npts = len(smp(ground_lines(s[:10]))); k = len(frames)
    w = np.sqrt(npts / NPP); blk = npts + NPP
    s = s.copy(); s[5:9] = np.clip(to_ratio(s), RATIO_LO + 1e-6, RATIO_HI - 1e-6)
    def full(ss):
        o = ss.copy(); o[:10] = from_ratio(ss[:10], ss[5:9]); return o
    nw = min(_workers(), k); chunks = np.array_split(np.arange(k), nw)
    def res(pool, u, c):
        return np.concatenate(pool.map(_solve_job, [(ch, u, c, False) for ch in chunks]))
    def jac(pool, u, c):   # a frame's z moves only its own rows: shared columns dense, z columns block diagonal
        out = pool.map(_solve_job, [(ch, u, c, True) for ch in chunks])
        return hstack([csr_matrix(np.vstack([o[0] for o in out])), block_diag(sum([o[1] for o in out], []))]).tocsr()
    span = np.r_[rel[:5] * np.r_[s[0], s[1], 1, 1, 1], np.zeros(4), rel[5] * s[9], np.repeat(rel[6], 3), np.repeat(rel[7], 2), rel[8], rel[9] * s[1]]
    lo, hi = np.r_[s - span, (Z - zb).ravel()], np.r_[s + span, (Z + zb).ravel()]
    lo[5:9], hi[5:9] = RATIO_LO, RATIO_HI
    lo[15], hi[15] = max(lo[15], 0.0), min(hi[15], 1.0)
    lo[16], hi[16] = max(lo[16], -0.06 * s[1]), min(hi[16], 0.06 * s[1])
    u = np.clip(np.r_[s, Z.ravel()], lo + 1e-9, hi - 1e-9); xs = np.r_[SC, np.tile([.003, .003, .003, .02], k)]
    for c in stages:
        ss = full(u[:NS]); cam = cam_of(cam0, ss)
        for f, z in zip(frames, u[NS:].reshape(-1, 4)):
            frame_paint(f, cam, prm_of(ss, f["prm"], z), ss[:10])
        _CTX.clear(); _CTX.update(frames=frames, cam0=cam0, smp=smp, w=w, full=full)
        with get_context("fork").Pool(nw) as pool:
            u = least_squares(lambda q: res(pool, q, c), u, jac=lambda q: jac(pool, q, c), loss="soft_l1", f_scale=c / 3,
                              x_scale=xs, bounds=(lo, hi), tr_solver="lsmr", max_nfev=nfev, xtol=1e-10, ftol=1e-6).x
    return full(u[:NS]), u[NS:].reshape(-1, 4)



# ---------- 2. level ground from the centre circle ----------

def rays(cam, prm, uv):
    R = cv2.Rodrigues(np.asarray(prm[:3], float))[0]
    d = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(cam.K(prm[3])).T @ R
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def vp_M(a, b, t):
    Rt = cv2.Rodrigues(np.r_[a, b, 0.0])[0]; e1, e2, e3 = Rt[:, 0], Rt[:, 1], Rt[:, 2]
    return np.stack([np.cos(t) * e1 + np.sin(t) * e2, -np.sin(t) * e1 + np.cos(t) * e2, e3])


def vp_tilt(frames, cam, lim=6.0):
    """A first ground tilt and pitch direction: where the paint's straight lines meet, in two perpendicular ground
    directions (vanishing points). Rough (clutter, stitch drift); the circle refines it."""
    N, Wt = [], []
    for f in frames:
        L = cv2.HoughLinesP(f["paint"].astype(np.uint8) * 255, 1, np.pi / 360, 30, minLineLength=40, maxLineGap=6)
        if L is None:
            continue
        L = L.reshape(-1, 4).astype(float) * 2 + 1
        n = np.cross(rays(cam, f["prm"], L[:, :2]), rays(cam, f["prm"], L[:, 2:]))
        N.append(n / np.linalg.norm(n, axis=1, keepdims=True)); Wt.append(np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]) ** 2)
    if not N:
        return 0.0, 0.0, 0.0
    N, Wt = np.concatenate(N), np.concatenate(Wt); sig = np.radians(0.5)
    def score(a, b, th):
        Rt = cv2.Rodrigues(np.r_[a, b, 0.0])[0]; p, q = N @ Rt[:, 0], N @ Rt[:, 1]
        d1 = np.outer(p, np.cos(th)) + np.outer(q, np.sin(th)); d2 = -np.outer(p, np.sin(th)) + np.outer(q, np.cos(th))
        return (Wt[:, None] * (np.exp(-d1 ** 2 / (2 * sig ** 2)) + np.exp(-d2 ** 2 / (2 * sig ** 2)))).sum(0) / Wt.sum()
    th = np.radians(np.arange(0, 90, 0.25)); best = (-1, (0.0, 0.0, 0.0))
    for a in np.radians(np.arange(-lim, lim + .01, 0.5)):
        for b in np.radians(np.arange(-lim, lim + .01, 0.5)):
            sc = score(a, b, th); j = sc.argmax()
            if sc[j] > best[0]:
                best = (sc[j], (a, b, th[j]))
    return best[1]


def metric_map(frames, cam):
    """Paint share of every 0.25 m ground cell seen (camera foot at the centre), frames in a levelled world."""
    n = int(2 * SPAN / RES); paint, seen = np.zeros((n, n)), np.zeros((n, n)); h = -cam.C[2]
    gx, gy = np.meshgrid(np.arange(4, 1920, 8), np.arange(4, 1080, 8)); grid = np.c_[gx.ravel(), gy.ravel()].astype(float)
    def cells(uv, prm):
        d = rays(cam, prm, uv); ok = d[:, 2] > 1e-3; g = h * d[ok, :2] / d[ok, 2:3]
        ix, iy = ((g[:, 0] + SPAN) / RES).astype(int), ((g[:, 1] + SPAN) / RES).astype(int)
        k = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n); return iy[k], ix[k]
    for f in frames:
        vv, uu = np.nonzero(f["paint"])
        np.add.at(paint, cells(np.c_[uu, vv] * 2 + 1.0, f["prm"]), 1); np.add.at(seen, cells(grid, f["prm"]), 64)
    prob = cv2.GaussianBlur(paint, (0, 0), 1.0) / (cv2.GaussianBlur(seen, (0, 0), 2) + 1e-6)
    return prob / max(np.percentile(prob[seen > 0], 99), 1e-9), seen


def ring_candidates(prob, seen, k=6):
    """(score, x, y, r) of ring-shaped thin paint on the map: share of the ring on a thin bright line."""
    n = prob.shape[0]; m = n // 4
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False); cs, sn = np.cos(ang), np.sin(ang)
    cc = (np.arange(m) + 0.5) * 4.0; Yc, Xc = np.meshgrid(cc, cc, indexing="ij"); S = (seen > 0).astype(float)
    def ring(Pm, rr):
        return map_coordinates(Pm, [(Yc[..., None] + rr / RES * sn).ravel(), (Xc[..., None] + rr / RES * cs).ravel()], order=1, cval=0.0).reshape(m, m, 72)
    best = np.full((m, m), -9.0); bestr = np.zeros((m, m))
    for r in (4.0, 5.0, 6.0, 7.3, 8.2, 9.15, 10.5, 12.0, 14.0):
        c = np.clip(ring(prob, r) - 0.5 * (ring(prob, r - 1.5) + ring(prob, r + 1.5)), -0.5, 1)
        sc = (c > 0.15).mean(2) * np.minimum(ring(S, r + 1.5).mean(2), 1) * r ** 0.5
        upd = sc > best; best[upd] = sc[upd]; bestr[upd] = r
    picks = []
    for i in np.argsort(-best.ravel()):
        y, x = np.unravel_index(i, best.shape)
        if all(np.hypot(x + .5 - m / 2 - p[1], y + .5 - m / 2 - p[2]) > 6 for p in picks):
            picks.append((best[y, x], x + .5 - m / 2, y + .5 - m / 2, bestr[y, x]))
        if len(picks) == k:
            break
    return picks


def ellipse_conic(e):
    (cx, cy), (A, B), ang = e; a, b = A / 2, B / 2; t = np.radians(ang); c, s = np.cos(t), np.sin(t)
    T = np.array([[c, s, -(c * cx + s * cy)], [-s, c, -(-s * cx + c * cy)], [0, 0, 1]])
    return T.T @ np.diag([1 / a ** 2, 1 / b ** 2, -1]) @ T


def circle_normals(C, K):
    """The two plane normals (camera frame) of a circle whose image conic is C."""
    Q = K.T @ C @ K; Q = (Q + Q.T) / 2; lam, V = np.linalg.eigh(Q)
    if np.sum(lam > 0) == 1:
        lam = -lam
    o = np.argsort(-lam); lam, V = lam[o], V[:, o]; l1, l2, l3 = lam
    if not (l1 >= l2 > 0 > l3):
        return []
    return [V @ np.r_[s * np.sqrt((l1 - l2) / (l1 - l3)), 0, np.sqrt((l2 - l3) / (l1 - l3))] for s in (1, -1)]


def snap_ellipse(dt, e0):
    """Ellipse (960x540 px, cv2 form) laid onto the paint by robust chamfer, coarse to fine; (ellipse, share on paint)."""
    t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    def pts(w):
        cx, cy, a, b, ph = w; c, s = np.cos(ph), np.sin(ph)
        return np.c_[cx + a * np.cos(t) * c - b * np.sin(t) * s, cy + a * np.cos(t) * s + b * np.sin(t) * c]
    (cx, cy), (A, B), ang = e0
    w = np.r_[cx, cy, A / 2, B / 2, np.radians(ang)]
    for c in (30.0, 12.0, 5.0, 2.5):
        w = least_squares(lambda u: dists(pts(u), dt, c), w, loss="soft_l1", f_scale=c / 3, x_scale=np.r_[2, 2, 2, 1, .01], max_nfev=60).x
    uv = pts(w); ok = KC.inside(uv)
    if ok.mean() < 0.6 or min(w[2:4]) < 3:
        return None
    return ((w[0], w[1]), (2 * abs(w[2]), 2 * abs(w[3])), np.degrees(w[4])), float((dists(uv[ok], dt, 9.0) <= 2.0).mean())


def circle_tilt(frames, cam, x, y, r, min_frames=4, inside=0.7):
    """Ground normal (world) from the image ellipse of ground circle (x, y, r) in every frame that sees most of it: the
    projected ring snapped onto the paint, the plane normal from its conic, the solution nearer vertical kept.
    Returns (median normal or None, per-frame normals, [(frame, ellipse points full-res)])."""
    a = np.linspace(0, 2 * np.pi, 180, endpoint=False); ring = np.c_[x + r * np.cos(a), y + r * np.sin(a)]
    ns, idx = [], []
    for i, f in enumerate(frames):
        uv = project(cam, f["prm"], ring)
        if not KC.inside(uv).mean() > inside:
            continue
        try:
            e0 = cv2.fitEllipse(uv[np.isfinite(uv).all(1)].astype(np.float32))
        except cv2.error:
            continue
        sn = snap_ellipse(raw_dt(f), e0)
        if sn is None or sn[1] < 0.6:
            continue
        e = ((sn[0][0][0] * 2, sn[0][0][1] * 2), (sn[0][1][0] * 2, sn[0][1][1] * 2), sn[0][2])
        if min(e[1]) < 8:
            continue
        tt = np.linspace(0, 2 * np.pi, 120, endpoint=False); ph = np.radians(e[2])
        pts = np.c_[e[0][0] + e[1][0] / 2 * np.cos(tt) * np.cos(ph) - e[1][1] / 2 * np.sin(tt) * np.sin(ph),
                    e[0][1] + e[1][0] / 2 * np.cos(tt) * np.sin(ph) + e[1][1] / 2 * np.sin(tt) * np.cos(ph)]
        R = cv2.Rodrigues(np.asarray(f["prm"][:3], float))[0]
        cands = [R.T @ n for n in circle_normals(ellipse_conic(e), cam.K(f["prm"][3]))]
        if not cands:
            continue
        n = max((c * np.sign(c[2]) for c in cands), key=lambda c: c[2])
        ns.append(n / np.linalg.norm(n)); idx.append((i, pts))
    if len(ns) < min_frames:
        return None, np.array(ns), idx
    ns = np.array(ns); med = np.median(ns, 0)
    return med / np.linalg.norm(med), ns, idx


def circle_on_ground(frames, cam, idx):
    """Ground circle (x, y, r) through the ellipse points idx, robust least squares."""
    G = []
    for i, pts in idx:
        g, fr = backproject(cam, frames[i]["prm"], pts.astype(float)); G.append(g[fr])
    G = np.concatenate(G)
    c = np.linalg.lstsq(np.c_[2 * G, np.ones(len(G))], (G ** 2).sum(1), rcond=None)[0]
    x0 = np.r_[c[0], c[1], np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1.0))]
    return tuple(least_squares(lambda u: np.hypot(G[:, 0] - u[0], G[:, 1] - u[1]) - u[2], x0, loss="soft_l1", f_scale=0.3).x)


def rot_to_z(nrm):
    z = np.r_[0, 0, 1.0]; ax = np.cross(nrm, z); s = np.linalg.norm(ax)
    return np.eye(3) if s < 1e-12 else cv2.Rodrigues(ax / s * np.arctan2(s, nrm @ z))[0]


def level_by_circle(frames0, C, M0, iters=6):
    """Ring candidates on the start map, each followed: ground normal from its ellipses -> re-level the world -> the same
    ellipse points back on the new ground give the circle again; until level (0.05 deg). The best converged ring
    (most frames, least spread) is kept. Returns (M, (x, y, r), frames, spread deg) or None."""
    frames, cam = in_world(frames0, C, M0); prob, seen = metric_map(frames, cam); out = []
    for _, x, y, r in ring_candidates(prob, seen):
        M, circ = M0.copy(), (x, y, r)
        for _ in range(iters):
            fr, cm = in_world(frames0, C, M)
            med, ns, idx = circle_tilt(fr, cm, *circ)
            if med is None:
                break
            spread = np.degrees(np.median(np.arccos(np.clip(ns @ med, -1, 1)))); off = np.degrees(np.arccos(min(1.0, med[2])))
            if off > 10:
                break
            M = rot_to_z(med) @ M
            fr, cm = in_world(frames0, C, M); circ = circle_on_ground(fr, cm, idx)
            if not 2.0 < circ[2] < 20.0:
                break
            if off < 0.05:
                out.append((len(ns) / (spread + 0.3), M, circ, len(ns), spread)); break
    return max(out, key=lambda o: o[0])[1:] if out else None


# ---------- 3. the pitch around the circle ----------

def map_scorer(prob, lam=0.1):
    """Metres of template line on thin paint on the map, less a charge for every metre on nothing."""
    def at(g):
        cc = (np.asarray(g) + SPAN) / RES; return map_coordinates(prob, [cc[..., 1], cc[..., 0]], order=1, cval=0.0)
    def score(lines, off=1.5):
        tot = 0.0
        for pl in lines:
            pts, nrm = [], []
            for p0, p1 in zip(pl[:-1], pl[1:]):
                k = max(2, int(np.hypot(*(p1 - p0)) / 0.5)); d = (p1 - p0) / (np.hypot(*(p1 - p0)) + 1e-9)
                pts.append(p0 + (p1 - p0) * np.linspace(0, 1, k, endpoint=False)[:, None]); nrm.append(np.repeat([[-d[1], d[0]]], k, 0))
            p_, n_ = np.concatenate(pts), np.concatenate(nrm)
            tot += ((np.clip(at(p_) - 0.5 * (at(p_ + off * n_) + at(p_ - off * n_)), -0.5, 1.0) - lam) * 0.5).sum()
        return float(tot)
    return score


def pitch_from_circle(prob, circ):
    """On the levelled map: the halfway line through the circle (best thin line through its centre), length and width
    symmetric about it, then the markings; centre, size and halfway line stay as the circle measured them."""
    score = map_scorer(prob); x, y, r = circ
    def halfway(phi):
        d = np.r_[np.cos(phi), np.sin(phi)]
        return score([np.array([[x, y] + (r + 1) * d, [x, y] + (r + 30) * d])]) + score([np.array([[x, y] - (r + 1) * d, [x, y] - (r + 30) * d])])
    phi = max(np.radians(np.arange(0, 180, 0.25)), key=halfway)
    phi = max(phi + np.radians(np.arange(-0.5, 0.51, 0.05)), key=halfway)
    th = phi + np.pi / 2
    _, L, W = max((score(ground_lines(np.r_[L, W, x, y, th, 0, 0, 0, 0, r])[:2]), L, W)
                  for L in np.arange(max(4 * r, 30), 125, 1.0) for W in np.arange(max(2.2 * r, 18), min(L, 90), 1.0))
    v = np.r_[L, W, x, y, th, 0.157 * L, 0.6 * W, 0.052 * L, 0.27 * W, r]
    f = lambda u: score(ground_lines(u))
    for _ in range(2):
        for i, rng in ((5, np.arange(0.08 * L, 0.25 * L, .25)), (6, np.arange(0.35 * W, 0.85 * W, .25)), (7, np.arange(0.01 * L, 0.1 * L, .25)),
                       (8, np.arange(0.1 * W, 0.5 * W, .25)), (0, v[0] + np.arange(-3, 3.01, .25)), (1, v[1] + np.arange(-3, 3.01, .25))):
            v[i] = max(rng, key=lambda u: f(np.r_[v[:i], u, v[i + 1:]]))
    return v


# ---------- 4. frames placed, pitch refined, alternating ----------

def frame_search(f, cam, s, dt, yaw=10, pit=3, zooms=(-.12, -.06, 0, .06, .12), sig=6.0, top=3, lines=None, z0=None):
    """Turn/tilt/zoom of one frame laying pitch s on its paint: a grid around z0 scored softly, least squares from the
    best few (the stitch can be far out). Lines: pitch s, or the ones given. Returns (z, share)."""
    lines = lines_of(s) if lines is None else lines
    g = sampler(lines, 1.0)(lines); gd = dense(lines); z0 = np.zeros(4) if z0 is None else np.asarray(z0, float); cand = []
    for a in np.radians(np.arange(-pit, pit + .01, 1.0)):
        for b in np.radians(np.arange(-yaw, yaw + .01, 1.0)):
            for lz in zooms:
                z = z0 + np.r_[b, 0, a, lz]; uv = project(cam, prm_of(s, f["prm"], z), g); ok = KC.inside(uv)
                if ok.sum() >= 20:
                    d = _at(dt, uv[ok]); cand.append((np.exp(-d ** 2 / (2 * sig ** 2)).sum() - 0.2 * ok.sum(), z))
    cand.sort(key=lambda c: -c[0]); best = (z0, -1.0); picked = []
    for _, zc in cand:
        if any(np.abs(zc - p).max() < np.radians(1.5) for p in picked):
            continue
        picked.append(zc); z = zc.copy()
        for c in (12.0, 6.0, 3.0):
            z = least_squares(lambda w: dists(project(cam, prm_of(s, f["prm"], w), g), dt, c), z, loss="soft_l1", f_scale=c / 3,
                              x_scale=[.003, .003, .003, .02], diff_step=1e-4, max_nfev=40).x
        sh = KC.on_share(project(cam, prm_of(s, f["prm"], z), gd), dt)
        if sh == sh and sh > best[1]:
            best = (z, sh)
        if len(picked) == top:
            break
    return best


def std_marks(v):
    """11-a-side markings in proportion to the circle (other formats scale about the same), kept inside real ratios"""
    v = np.array(v, float).copy(); k = v[9] / 9.15; v[5:9] = [16.5 * k, 40.32 * k, 5.5 * k, 18.32 * k]
    return from_ratio(v, np.clip(to_ratio(v), RATIO_LO + 1e-3, RATIO_HI - 1e-3))


def _anchor_job(i):
    f, cam, s = _CTX["frames"][i], _CTX["cam"], _CTX["s"]
    a = np.linspace(0, 2 * np.pi, 120, endpoint=False); ring = np.c_[s[2] + s[9] * np.cos(a), s[3] + s[9] * np.sin(a)]
    z, sh = frame_search(f, cam, s, raw_dt(f), yaw=30, pit=4, lines=ground_lines(s[:10])[1:3])
    ok = sh >= 0.6 and KC.inside(project(cam, prm_of(s, f["prm"], z), ring)).mean() >= 0.6
    return z if ok else None


def anchors(frames, cam, s):
    """Each frame's z where it sees the circle (circle + halfway line on its paint, searched wide: the stitch can be far
    out); other frames borrow from the anchors around them in time (both within 20 s, or one within 8 s). NaN: none."""
    T = np.array([f["t"] for f in frames]); Z = np.full((len(frames), 4), np.nan)
    got = _pool(_anchor_job, range(len(frames)), dict(frames=frames, cam=cam, s=s))
    ai = np.array([i for i, z in enumerate(got) if z is not None], int)
    if len(ai) == 0:
        return Z, 0
    at, AZ = T[ai], np.array([got[i] for i in ai])
    for i in range(len(frames)):
        j = np.searchsorted(at, T[i]); lo, hi = (j - 1 if j > 0 else None), (j if j < len(at) else None)
        if got[i] is not None:
            Z[i] = got[i]
        elif lo is not None and hi is not None and T[i] - at[lo] <= 20 and at[hi] - T[i] <= 20:
            w = (T[i] - at[lo]) / max(at[hi] - at[lo], 1e-9); Z[i] = (1 - w) * AZ[lo] + w * AZ[hi]
        elif lo is not None and T[i] - at[lo] <= 8:
            Z[i] = AZ[lo]
        elif hi is not None and at[hi] - T[i] <= 8:
            Z[i] = AZ[hi]
    return Z, len(ai)


def _outline_job(v):
    """mean two-sided soft score of pitch v over the anchored frames as they are"""
    cam, s = _CTX["cam"], _CTX["s"]; lines = ground_lines(v); gd = dense(lines, 1.0); segs = segments(lines); F = []
    for f, z in zip(_CTX["frames"], _CTX["Z"]):
        prm = prm_of(s, f["prm"], z); uv = project(cam, prm, gd); ok = KC.inside(uv)
        if ok.sum() < 30 or f["pp"] is None:
            continue
        sm = np.exp(-_at(f["dt"], uv[ok]) ** 2 / 18).mean(); sp = np.exp(-p2m(cam, f, prm, segs, 99) ** 2 / 18).mean()
        F.append(2 * sm * sp / (sm + sp + 1e-9))
    return float(np.mean(F)) if F else 0.0


def near_touchline(prob, v):
    """Distance from the centre to the near touchline on the map, or None: the strongest line along the length between
    the circle and the camera foot. The camera stands just off it, so it is the best-resolved line there is; the far
    side's lines are squeezed into a few pixels and other pitches' lines lie beyond it."""
    score = map_scorer(prob); c, r = v[2:4], v[9]; best = (4.0, None)
    for th in v[4] + np.radians(np.arange(-10, 10.1, 0.5)):   # the map can be bent a little
        e = np.r_[np.cos(th), np.sin(th)]; dh = np.r_[-e[1], e[0]]; dh = dh if dh @ -c > 0 else -dh
        for u in np.arange(r + 3, dh @ -c - 0.5, 0.25):
            sc = score([np.array([c + u * dh - 25 * e, c + u * dh + 25 * e])])
            if sc > best[0]:
                best = (sc, u)
    return best[1]


def search_outline(frames, cam, s, Z, widths=np.arange(.85, 1.61, .04)):
    """Length and width (markings in proportion to the circle) laid on the anchored frames as they are: the map's size
    can be far off, and the joint fit only moves it so far."""
    use = np.flatnonzero(np.isfinite(Z[:, 0])); sub = [frames[i] for i in use]; Zs = Z[use]
    big = s[:10].copy(); big[0] *= 1.5; big[1] *= 1.6
    for f, z in zip(sub, Zs):
        frame_paint(f, cam, prm_of(s, f["prm"], z), big, 8.0)
    grid = [std_marks(np.r_[L, W, s[2:10]]) for L in s[0] * np.arange(.8, 1.51, .04) for W in s[1] * widths if W < L]
    sc = _pool(_outline_job, grid, dict(frames=sub, cam=cam, s=s, Z=Zs))
    return grid[int(np.argmax(sc))]


def _place_job(i):
    """refit one frame under the current pitch; wide search if it doesn't fit"""
    f, cam, s, z, zn = _CTX["frames"][i], _CTX["cam"], _CTX["s"], _CTX["Z"][i], _CTX["Zn"][i]
    if np.isfinite(z).all():
        z = fit_frame(f, cam, s, z); sc = frame_score(f, cam, s, z)[2]
        if sc >= 0.6:
            return z, sc
    else:
        z, sc = zn, 0.0
    zw, sw = wide_fit(f, cam, s, z)
    return (zw, sw) if sw > sc else (z, sc)


def place(frames, cam, s, Z):
    """every frame refit under pitch s (wide where needed): (Z, F1)"""
    ok = np.flatnonzero(np.isfinite(Z[:, 0])); T = np.array([f["t"] for f in frames])
    Zn = Z[ok[np.abs(T[:, None] - T[ok][None]).argmin(1)]] if len(ok) else np.zeros_like(Z)   # nearest placed frame's z
    out = _pool(_place_job, range(len(frames)), dict(frames=frames, cam=cam, s=s, Z=Z, Zn=Zn))
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


# (stages px, bounds: L, W fraction; centre m; angle rad; circle fraction; tilt rad; lens centre px). The lens centre
# stays put until the pitch and tilt have settled (early on it soaks up their errors).
COARSE = ((16.0, 8.0, 4.0), np.r_[.3, .3, 3, 3, .05, .1, .06, 1e-6, 1, .03])   # a start still far off (size, tilt)
FINE = ((8.0, 4.0, 2.5), np.r_[.1, .1, 2, 2, .03, .05, .04, 1e-6, .3, .03])
FINAL = ((8.0, 4.0, 2.5), np.r_[.1, .1, 2, 2, .03, .05, .04, 40, .3, .03])


def pick_frames(frames, cam, s, Z, F, k=40, floor=0.3):
    """Frames for the joint fit, from every part of the pitch (ends, sides, middle: 3 x 3 by where each looks), the
    best-fitting few of each even if not yet good: frames the current pitch gets wrong must get a say in fixing it."""
    L, W = s[:2]; cell = np.full(len(frames), -1)
    for i, f in enumerate(frames):
        if not np.isfinite(Z[i]).all() or F[i] < floor:
            continue
        prm = prm_of(s, f["prm"], Z[i])
        for v in (540.0, 800.0, 1000.0):   # the picture's centre, or lower if that is above the horizon
            g, fr = backproject(cam, prm, np.array([[960.0, v]]))
            if fr[0]:
                x, y = to_pitch(s[:10], g)[0]; cell[i] = 3 * int(np.clip(x / L * 3, 0, 2)) + int(np.clip(y / W * 3, 0, 2)); break
    pick = []
    for c in range(9):
        idx = np.flatnonzero(cell == c); pick += list(idx[np.argsort(-F[idx])][:max(1, k // 9)])
    rest = [i for i in np.argsort(-F) if i not in pick and F[i] >= GOOD and np.isfinite(Z[i]).all()]
    pick += rest[:max(0, k - len(pick))]
    return np.array(sorted(pick), int)


def alternate(frames, cam0, s, Z, rounds, log, tag="", first=None, fine=FINE):
    """every frame placed under the pitch <-> pitch, tilt, lens centre refined on the frames that fit, repeated.
    first=(stages, bounds): Z came from the circle anchors, not from this pitch: the pitch is first fitted to those
    frames as they are (end views too; refitting them to a wrong pitch first would only teach it back its errors)."""
    if first is not None:
        use = np.flatnonzero(np.isfinite(Z[:, 0])); pick = use[np.linspace(0, len(use) - 1, min(40, len(use))).astype(int)]
        s, Z[pick] = solve([frames[i] for i in pick], cam0, s, Z[pick], np.r_[.04, .04, .04, .12], *first)
    Z, F = place(frames, cam_of(cam0, s), s, Z)
    if first is not None:
        log(f"paint fit: {tag}frames fitting {np.mean(F >= GOOD):.0%} (median score {np.median(F):.2f}, lens tilt {s[15]:.2f})")
    for rnd in range(rounds):
        pick = pick_frames(frames, cam_of(cam0, s), s, Z, F)
        if len(pick) < 6:
            break
        s, Z[pick] = solve([frames[i] for i in pick], cam0, s, Z[pick], np.r_[.03, .03, .03, .1], *fine)
        Z, F = place(frames, cam_of(cam0, s), s, Z)
        log(f"paint fit: {tag}round {rnd + 1}, frames fitting {np.mean(F >= GOOD):.0%} (median score {np.median(F):.2f}, lens tilt {s[15]:.2f})")
    return s, Z, F


def calibrate(frames0, C, log):
    """Pitch s (10 + tilt 3 + lens centre 2), every calibration frame's z and score, world turn M; or None."""
    lev = frames0[::max(1, len(frames0) // 60)]
    starts = [vp_M(*vp_tilt([dict(f) for f in lev], P.Camera(C))), np.eye(3)]
    res = [r for r in (level_by_circle(lev, C, M0) for M0 in starts) if r]
    if not res:
        log("paint fit: no centre circle found"); return None
    M, circ, k, spread = max(res, key=lambda r: r[2] / (r[3] + 0.3))
    log(f"paint fit: ground levelled on the centre circle ({k} frames agree within {spread:.1f} deg)")
    frames, cam0 = in_world(frames0, C, M); prob, seen = metric_map(frames, cam0)
    s0 = np.r_[std_marks(pitch_from_circle(prob, circ)), 0, 0, 0, 0, 0, 0.5, 0.0]   # lens tilt share, circle offset: measured below
    Z, na = anchors(frames, cam0, s0)
    log(f"paint fit: {na} frames see the circle, {np.isfinite(Z[:, 0]).sum()} of {len(frames)} placed from them")
    if na < 3:
        log("paint fit: too few frames see the circle"); return None
    near = near_touchline(prob, s0[:10])
    if near:
        s0[1] = 2 * near; s0[:10] = std_marks(s0[:10])
        log(f"paint fit: near touchline {near:.1f} from the centre on the map: width {s0[1]:.0f}")
    s0[:10] = search_outline(frames, cam0, s0, Z, *([np.r_[1.0]] if near else []))
    log(f"paint fit: size from the anchored frames {s0[0]:.0f} x {s0[1]:.0f} (circle {s0[9]:.1f})")
    # without a near touchline: the levelled map can squeeze or stretch the far side (small tilt errors), so narrower
    # and wider pitches are tried too (a wide one can hide its near touchline under the camera and still score well)
    hyps = []
    for wf in ((1.0,) if near else (0.8, 1.0, 1.3)):
        s = s0.copy(); s[1] = min(s0[1] * wf, 0.9 * s0[0]); s[:10] = std_marks(s[:10])
        s, Zh, F = alternate(frames, cam0, s, Z.copy(), 0, log, tag=f"width x{wf}: ", first=COARSE)
        hyps.append(((F >= GOOD).sum(), np.median(F), s, Zh, F))
    _, _, s, Z, F = max(hyps, key=lambda h: (h[0], h[1]))
    s, Z, F = alternate(frames, cam0, s, Z, 1, log, tag="settling: ")
    s, Z, F = alternate(frames, cam0, s, Z, 1, log, tag="lens centre too: ", fine=FINAL)
    return s, Z, F, M, frames, cam0


# ---------- 5. the whole match, frame by frame ----------

def _track_chunk(idx):
    c = _CTX; cam_df, s, M, cam, T, Zk, Fk = c["cam_df"], c["s"], c["M"], c["cam"], c["T"], c["Zk"], c["Fk"]
    cap = cv2.VideoCapture(str(c["video"])); fps = cap.get(cv2.CAP_PROP_FPS); fno = -1; out = []; prev = None
    for r in cam_df.iloc[idx].itertuples():
        want = int(round(r.t * fps))
        if want <= fno or want - fno > 50:
            cap.set(cv2.CAP_PROP_POS_FRAMES, want); fno = want - 1
        while fno < want - 1:
            cap.grab(); fno += 1
        ok, img = cap.read(); fno += 1
        if not ok:
            break
        ps = np.r_[cv2.Rodrigues(cv2.Rodrigues(np.r_[r.rx, r.ry, r.rz])[0] @ M.T)[0].ravel(), r.f]
        f = dict(t=r.t, prm=ps, paint=cv2.resize(clean_paint(img).astype(np.float32), (960, 540), interpolation=cv2.INTER_AREA) > 0)
        if prev is None or r.t - prev[3] > 2.0:   # (re)start from the nearest calibration frame that fits
            j = np.flatnonzero(Fk >= GOOD); j = j[np.abs(T[j] - r.t).argmin()] if len(j) else np.abs(T - r.t).argmin()
            z = fit_frame(f, cam, s, Zk[j]); sc = frame_score(f, cam, s, z)[2]
            if sc < GOOD:
                zw, sw = wide_fit(f, cam, s, Zk[j])
                z, sc = (zw, sw) if sw > sc else (z, sc)
        else:
            # (a) the stitch's motion: the previous nudge on this frame (right while the stitch is)
            z = fit_frame(f, cam, s, prev[0], stages=(6.0, 3.0), nfev=20); sc = frame_score(f, cam, s, z)[2]
            if sc < 0.6:   # (b) the previous frame's own camera (the stitch glitched): same turn, tilt, zoom
                zb = fit_frame(f, cam, s, z_for(ps, prev[1]), stages=(6.0, 3.0), nfev=20)
                sb = frame_score(f, cam, s, zb)[2]
                z, sc = (zb, sb) if sb > sc else (z, sc)
            if sc < GOOD:
                zw, sw = wide_fit(f, cam, s, z)
                z, sc = (zw, sw) if sw > sc else (z, sc)
        if sc >= GOOD:
            prev = (z, abs_of(ps, z), None, r.t)
        out.append((r.Index, z, sc))
    cap.release()
    return out


def track(video, cam_df, s, M, cam, T, Zk, Fk, workers=None):
    """Every stitch sample (row of cam_df with a camera) placed on its own frame's paint: DataFrame(row, t, z0..z3, score)."""
    rows = np.flatnonzero((cam_df.cost <= P.RELOC_COST).values); workers = workers or _workers()
    parts = [p for p in np.array_split(rows, workers * 4) if len(p)]
    got = sum(_pool(_track_chunk, parts, dict(video=video, cam_df=cam_df, s=s, M=M, cam=cam, T=T, Zk=Zk, Fk=Fk), workers), [])
    i = np.array([g[0] for g in got]); Zt = np.array([g[1] for g in got])
    return pd.DataFrame(dict(row=i, t=cam_df.t.values[i], z0=Zt[:, 0], z1=Zt[:, 1], z2=Zt[:, 2], z3=Zt[:, 3],
                             score=[g[2] for g in got])).sort_values("t").reset_index(drop=True)


def cameras(cam_df, trk, M, gap=3.0):
    """Every row's camera (yaw, roll, a, f): frames that fit as tracked; short gaps filled (by the stitch's motion if
    it moved smoothly there, else evenly between the neighbours); the rest lost. Returns (n x 4, lost)."""
    n = len(cam_df); t = cam_df.t.values
    PS = [np.r_[cv2.Rodrigues(cv2.Rodrigues(np.asarray(p[:3], float))[0] @ M.T)[0].ravel(), p[3]] for p in cam_df[["rx", "ry", "rz", "f"]].values]
    Rs = [cv2.Rodrigues(p[:3])[0] for p in PS]
    good = trk[trk.score >= GOOD]; gi = good.row.values.astype(int); GZ = good[["z0", "z1", "z2", "z3"]].values
    # a real camera moves smoothly: a fitted frame that jumps off its neighbours (within +-1 s) and back locked onto
    # the wrong paint (players in white, other markings), however well it scored
    G = np.array([abs_of(PS[i], z) for i, z in zip(gi, GZ)]).reshape(-1, 4)
    if len(G) >= 5:
        Gs = G.copy(); Gs[:, 0] = np.unwrap(Gs[:, 0]); Gs[:, 3] = np.log(Gs[:, 3])
        med = pd.DataFrame(Gs, index=t[gi]).rolling(11, center=True, min_periods=3).median().values
        dev = np.abs(Gs - med); ok = (dev[:, 0] < np.radians(1.0)) & (dev[:, 2] < np.radians(0.6)) & (dev[:, 3] < 0.03)
        gi, GZ, G = gi[ok], GZ[ok], G[ok]
    AB, lost = np.zeros((n, 4)), np.ones(n, bool)
    for i, ab in zip(gi, G):
        AB[i] = ab; lost[i] = False
    step = np.r_[0, [np.degrees(np.arccos(np.clip((np.trace(Rs[i - 1].T @ Rs[i]) - 1) / 2, -1, 1))) for i in range(1, n)]]
    for i in np.flatnonzero(lost):
        j = np.searchsorted(gi, i); a, b = (gi[j - 1] if j > 0 else None), (gi[j] if j < len(gi) else None)
        if a is not None and b is not None and t[b] - t[a] <= gap:
            w = (t[i] - t[a]) / max(t[b] - t[a], 1e-9)
            if step[a + 1:b + 1].max(initial=0) < 2.0:      # stitch moved smoothly: follow it with the nudge in between
                AB[i] = abs_of(PS[i], (1 - w) * GZ[j - 1] + w * GZ[j])
            else:                                           # stitch glitched: evenly between the two
                d = AB[b] - AB[a]; d[0] = (d[0] + np.pi) % (2 * np.pi) - np.pi
                AB[i] = AB[a] + w * d; AB[i, 3] = AB[a, 3] * (AB[b, 3] / AB[a, 3]) ** w
            lost[i] = False
        elif a is not None and t[i] - t[a] <= 1.0 and step[a + 1:i + 1].max(initial=0) < 2.0:
            AB[i] = abs_of(PS[i], GZ[j - 1]); lost[i] = False
        elif b is not None and t[b] - t[i] <= 1.0 and step[i + 1:b + 1].max(initial=0) < 2.0:
            AB[i] = abs_of(PS[i], GZ[j]); lost[i] = False
    return AB, lost


# ---------- the run ----------

def gegen_score(frames0, C, pz):
    """F1 of lines and paint with gegen's own camera and pitch, for comparison."""
    mk = pz.get("marks") or {}
    v = np.r_[pz["L"], pz["W"], pz["L"] / 2, pz["W"] / 2, 0, mk.get("box_d", 16.5), mk.get("box_w", 40.32), mk.get("gbox_d", 5.5),
              mk.get("gbox_w", 18.32), mk.get("circle_r", 9.15), np.zeros(5)]
    cam = P.Camera(C); lines = ground_lines(v[:10]); gd = dense(lines); segs = segments(lines); out = []
    for f in frames0:   # gegen's own (tilted) camera as it is
        frame_paint(f, cam, f["prm"], v[:10]); sm = KC.on_share(project(cam, f["prm"], gd), f["dt"])
        sp = float((p2m(cam, f, f["prm"], segs, 99) <= 3).mean()) if f["pp"] is not None else np.nan
        out.append(2 * sm * sp / (sm + sp) if sm == sm and sp == sp and sm + sp > 0 else 0.0)
    return float(np.nanmedian(out))


def fit_run(run, video, log=print):
    """Measure pitch and camera on the paint and place every frame; write the files if clearly better than gegen's
    own camera. Returns a summary dict, or None when not kept."""
    run = Path(run); log = log or (lambda *a: None)
    cam_path, c_path = run / "camera_before_paint.parquet", run / "camera_C_before_paint.npy"
    cam_df = pd.read_parquet(cam_path if cam_path.exists() else run / "camera.parquet").reset_index(drop=True)
    if "h0" in cam_df:
        log("paint fit: needs a turning camera (this run has per-frame homographies)"); return None
    C = np.load(c_path if c_path.exists() else run / "camera_C.npy")
    pz = json.loads(((run / "pitch_before_paint.json") if (run / "pitch_before_paint.json").exists() else run / "pitch.json").read_text())
    log("paint fit: reading frames")
    frames0 = sample_frames(video, cam_df, C)
    if len(frames0) < 15:
        log("paint fit: too few frames"); return None
    before = gegen_score(frames0, C, pz)
    cal = calibrate(frames0, C, log)
    if cal is None:
        return None
    s, Zk, Fk, M, frames, cam0 = cal
    cam = cam_of(cam0, s)
    log("paint fit: placing every frame")
    trk = track(video, cam_df, s, M, cam, np.array([f["t"] for f in frames]), Zk, Fk)
    trk.to_parquet(run / "paint_track.parquet")
    ok = trk.score.values >= GOOD; after = float(np.nanmedian(trk.score.values))
    AB, lost = cameras(cam_df, trk, M)
    v = s[:10]; L, W, cx, cy, th = v[:5]
    side = lambda th: (np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) @ -np.array([cx, cy]))[1]
    if side(th) * (C[1] - pz["W"] / 2) < 0:   # the paint is symmetric, so the fit can land on the pitch turned 180 deg
        th, s = th + np.pi, np.r_[s[:16], -s[16], s[17:]]   # (Rangers did): keep the camera beside the touchline gegen's stitch put it
    summary = dict(pitch={n: float(x) for n, x in zip(NAMES, np.r_[L, W, L / 2, W / 2, 0, v[5:]])}, tilt=s[10:13].tolist(),
                   lens_centre=(cam.pp).tolist(), score_gegen=before, score_after=after, trusted=float(ok.mean()),
                   share_gegen=before, share_after=after, lens_tilt=float(s[15]), circle_offset=float(s[16]))   # share_*: older readers
    if not (after >= max(before + 0.1, 0.5)) or ok.sum() < 10:
        log(f"paint fit: not kept (score {before:.2f} -> {after:.2f})")
        (run / "pitch_paint_rejected.json").write_text(json.dumps(summary)); return None
    Rq3 = cv2.Rodrigues(s[10:13])[0] @ cv2.Rodrigues(np.r_[0, 0, th])[0]; out = cam_df.copy()
    rv = np.array([cv2.Rodrigues(level_R(a[0], a[1], s[15] * a[2]) @ Rq3)[0].ravel() for a in AB])   # into pitch metres
    out[["rx", "ry", "rz"]] = rv; out["f"] = np.where(lost, cam_df.f.values, AB[:, 3])
    out["v0"] = np.where(lost, 0.0, -AB[:, 3] * np.tan((1 - s[15]) * AB[:, 2]))
    out["cost"] = np.where(lost, np.maximum(cam_df.cost.values, P.RELOC_COST * 10 + 1), cam_df.cost.values)
    foot = np.array([L / 2, W / 2]) + np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) @ -np.array([cx, cy])
    if not cam_path.exists():
        cam_df.to_parquet(cam_path); np.save(c_path, C)
    if not (run / "pitch_before_paint.json").exists():
        (run / "pitch_before_paint.json").write_text(json.dumps(pz))
    out.to_parquet(run / "camera.parquet"); np.save(run / "camera_C.npy", np.r_[foot, cam0.C[2], cam.pp])
    mk = dict(pz.get("marks") or {}, box_d=v[5], box_w=v[6], gbox_d=v[7], gbox_w=v[8], circle_r=v[9], circle_dy=float(s[16]), spot=v[5] * 2 / 3)
    (run / "pitch.json").write_text(json.dumps(dict(L=float(L), W=float(W), marks={k: float(x) for k, x in mk.items()})))
    (run / "pitch_paint.json").write_text(json.dumps(summary))
    log(f"paint fit: kept, score {before:.2f} -> {after:.2f}, {ok.mean():.0%} of frames fit, pitch {L:.0f} x {W:.0f} (camera-height units)")
    return summary


if __name__ == "__main__":
    # self-checks: template inverse; sampler keeps its size; plane normal of a synthetic circle from its image ellipse;
    # segment cut behind the camera stays on the line
    v = np.r_[90, 60, 45, 30, 0.01, 16.5, 40.3, 5.5, 18.3, 9.15]
    m = np.array([[0, 0], [90, 60], [45, 30.0]])
    assert np.allclose(to_pitch(v, from_pitch(v, m)), m)
    smp = sampler(ground_lines(v))
    assert len(smp(ground_lines(v))) == len(smp(ground_lines(np.r_[60, 40, 30, 20, 0, 10, 28, 4, 12, 6])))
    assert np.allclose(from_ratio(v, to_ratio(v)), v)
    K = np.array([[1500, 0, 960], [0, 1500, 540], [0, 0, 1.0]]); Cw = np.r_[0, 0, -5.0]; ctr = np.r_[8, -40, 0]
    z_ = (ctr - Cw) / np.linalg.norm(ctr - Cw); x_ = np.cross(z_, [0, 0, 1.0]); x_ /= np.linalg.norm(x_); R = np.stack([x_, np.cross(z_, x_), z_])
    a = np.linspace(0, 2 * np.pi, 400); q = (ctr + 9.15 * np.c_[np.cos(a), np.sin(a), 0 * a] - Cw) @ R.T @ K.T
    e = cv2.fitEllipse((q[:, :2] / q[:, 2:]).astype(np.float32))
    assert min(np.degrees(np.arccos(min(1, abs(n @ (R @ [0, 0, 1.0]))))) for n in circle_normals(ellipse_conic(e), K)) < 0.01
    cam_t = P.Camera(np.r_[Cw, 960, 540]); prm_t = np.r_[cv2.Rodrigues(R)[0].ravel(), 1500]
    A_, B_ = img_segments(cam_t, prm_t, np.array([[8.0, -40]]), np.array([[8.0, 30]]))   # runs from in front to behind
    mid = project(cam_t, prm_t, np.array([[8.0, -20]]))[0]
    d_ = (B_[0] - A_[0]) / np.linalg.norm(B_[0] - A_[0]); e_ = mid - A_[0]; assert abs(d_[0] * e_[1] - d_[1] * e_[0]) < 1e-6   # cut piece on the line
    # Veo camera: round trips; a tilted camera's centre ray lands on the centre of its level-shifted twin; verticals
    # stay vertical
    ab = np.r_[0.7, 0.0, 0.25, 1400.0]; pr = cam_prm(ab); assert np.allclose(shift_params(pr[:4])[[0, 1, 3]], ab[[0, 1, 3]]) and abs(shift_params(pr[:4])[2]) < 1e-9
    tilt = np.r_[cv2.Rodrigues(np.array([[1, 0, 0], [0, np.cos(.25), -np.sin(.25)], [0, np.sin(.25), np.cos(.25)]]) @ level_R(0.7, 0))[0].ravel(), 1400.0]
    camT = P.Camera(np.r_[0, 0, -8.0, 960, 540]); g0 = backproject(camT, tilt, np.array([[960.0, 540]]))[0]
    assert np.allclose(project(camT, cam_prm(shift_params(tilt)), g0) * 2, [[960, 540]], atol=1e-6)
    zt = np.r_[.01, -.02, .03, .1]; assert np.allclose(z_for(tilt, abs_of(tilt, zt)), zt)
    Rv = cv2.Rodrigues(pr[:3])[0]; Kv = camT.K(pr[3], pr[4]); top, bot = Kv @ (Rv @ (np.r_[30, 20, -5.0] - camT.C)), Kv @ (Rv @ (np.r_[30, 20, 0.0] - camT.C))
    assert abs(top[0] / top[2] - bot[0] / bot[2]) < 1e-6
    sv = np.r_[100, 64, 50, 32, 0.3, 16, 40, 5, 18, 9, np.zeros(6), 2.0]; a0, a1 = ground_lines(sv[:10]), lines_of(sv)
    assert all(np.allclose(x, y) for j, (x, y) in enumerate(zip(a0, a1)) if j != 2) and np.isclose(np.linalg.norm(a1[2] - a0[2], axis=1), 2).all()
    pk = cam_prm(shift_params(tilt), k=1.0)   # all lens tilt: the stitch's own tilted camera back
    assert np.allclose(cv2.Rodrigues(pk[:3])[0], cv2.Rodrigues(tilt[:3])[0], atol=1e-9) and abs(pk[4]) < 1e-9
    print("self-checks pass")
    if len(sys.argv) == 3:
        print(fit_run(sys.argv[1], sys.argv[2]))
