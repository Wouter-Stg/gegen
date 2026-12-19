"""Stage 2b: pitch calibration — image pixels <-> pitch metres.

The camera sits at a fixed spot in the stands and only pans/tilts/zooms. One frame calibrated from a few
landmarks gives its position; every other frame is then fitted with 4 numbers (rotation + zoom) by aligning
the projected pitch markings with the white lines seen in the image (chamfer distance).

Pitch frame: x along the length 0..L m (left goal line to right), y across 0..W m (far touchline to near).
L x W is 105 x 68 unless the GEGEN_PITCH environment variable says otherwise (e.g. GEGEN_PITCH=90x55 for a
small amateur pitch: boxes, circle and goals keep their standard sizes, only the outline changes). set_pitch()
changes the size and, for small-sided pitches, the markings too (box sizes, goal width, centre circle).
"""
import os

import cv2
import numpy as np
from scipy.optimize import minimize

L, W = (float(v) for v in os.environ.get("GEGEN_PITCH", "105x68").lower().split("x"))
assert 45 <= L <= 120 and 25 <= W <= 90 and W < L, f"GEGEN_PITCH out of range: {L} x {W}"
SCALE = 0.5          # fit on half-resolution images
CLIP = 8.0           # chamfer distance cap (half-res px) so missing lines don't dominate


def _arc(cx, cy, r, a0, a1, n=48):
    a = np.linspace(a0, a1, n)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def _box(x0, depth, width, side):
    y0, y1 = W / 2 - width / 2, W / 2 + width / 2
    x1 = x0 + depth * side
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


STANDARD_MARKS = dict(box_d=16.5, box_w=40.32, gbox_d=5.5, gbox_w=18.32, circle_r=9.15, spot=11.0, goal_w=7.32)
MARK = dict(STANDARD_MARKS)   # current pitch's markings (metres); small-sided pitches differ


def model_lines():
    """Pitch markings as polylines in metres."""
    m = MARK
    lines = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]]),       # outline
             np.array([[L / 2, 0], [L / 2, W]]),                         # halfway
             _arc(L / 2, W / 2 + m.get("circle_dy", 0.0), m["circle_r"], 0, 2 * np.pi, 96)]   # centre circle (painted off-centre by circle_dy)
    for x0, side in ((0, 1), (L, -1)):
        lines.append(_box(x0, m["box_d"], m["box_w"], side))           # penalty area
        if m.get("gbox_d"):                                            # goal area (small-sided pitches may have none)
            lines.append(_box(x0, m["gbox_d"], m["gbox_w"], side))
        spot = x0 + m["spot"] * side
        if m["box_d"] - m["spot"] < m["circle_r"]:                     # arc outside the box
            a = np.arccos((m["box_d"] - m["spot"]) / m["circle_r"])
            r = m["circle_r"]
            lines.append(_arc(spot, W / 2, r, -a, a) if side == 1 else _arc(spot, W / 2, r, np.pi - a, np.pi + a))
    return lines


def _sample(lines, step=0.5):
    pts = []
    for pl in lines:
        for a, b in zip(pl[:-1], pl[1:]):
            n = max(int(np.hypot(*(b - a)) / step), 1)
            pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(pts)


LINES = model_lines()
PTS = _sample(LINES)


STATIC = None   # half-res mask of on-screen overlays (logos, scoreboards) that never move; set by find_static()


def find_static(video, n=60, thresh=6.0):
    """Pixels that barely change across the whole video are overlays burnt into the picture (broadcaster logo,
    uploader watermark): while the camera pans, nothing on the pitch or in the stands stays put. Returns a
    half-res uint8 mask (1 = static) and stores it in STATIC for line_mask / frame_motion."""
    global STATIC
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(total * 0.02, total * 0.98, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.cvtColor(cv2.resize(f, None, fx=SCALE, fy=SCALE), cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    sd = np.std(np.stack(frames), axis=0)
    m = (sd < thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # drop isolated still pixels
    STATIC = cv2.dilate(m, np.ones((25, 25), np.uint8))   # semi-transparent logos are only partly "still"
    return STATIC


LINE_MAX_SAT = 70
LINE_SAT_RATIO = 0.8
LINE_MIN_PX = 20   # half-res pixels; connected pieces smaller than this are texture, not paint
GRASS_LO, GRASS_HI = (18, 30, 30), (95, 255, 255)   # wide enough for pale / yellow park grass (hue ~26), not only
                                                    # lush daylight green (was 30-90; Woodside had 2% "grass" -> no lines)


def line_mask(frame, boxes=()):
    """White pitch markings: bright thin structures on grass. Player boxes and the stream overlay removed."""
    f = cv2.resize(frame, None, fx=SCALE, fy=SCALE)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, GRASS_LO, GRASS_HI)
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    lum = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)[:, :, 0]
    top = cv2.morphologyEx(lum, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    sat = hsv[:, :, 1].astype(np.float32)
    local = cv2.blur(sat, (31, 31))   # surrounding grass saturation
    whiter = sat < np.minimum(LINE_SAT_RATIO * local, LINE_MAX_SAT * 2)   # paint is whiter than the grass around it
    m = ((top > 25) & (grass > 0) & whiter).astype(np.uint8)
    if LINE_MIN_PX:   # drop speckle (close-up grass texture): painted lines are long connected strokes
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        long_ = (st[:, cv2.CC_STAT_AREA] >= LINE_MIN_PX) | (np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= 3 * LINE_MIN_PX // 2)
        long_[0] = False
        m = long_[lab].astype(np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[int(y0 * SCALE) - 2:int(y1 * SCALE) + 2, int(x0 * SCALE) - 2:int(x1 * SCALE) + 2] = 0
    h, w = m.shape
    m[int(0.9 * h):, int(0.8 * w):] = 0
    if STATIC is not None and STATIC.shape == m.shape:
        m[STATIC > 0] = 0
    return m


def clean_line_mask(frame, boxes=(), erode_px=11):
    """Pitch line mask restricted to the largest connected grass region (removes trees, sky, roof, ad boards,
    and the Veo corner watermark). erode_px trims the outer turf edge slightly against perimeter clutter."""
    f = cv2.resize(frame, None, fx=SCALE, fy=SCALE)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (25, 35, 30), (90, 255, 255))
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(grass, connectivity=8)
    if n > 1:
        biggest = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        grass = (lab == biggest).astype(np.uint8) * 255
    if erode_px > 0:
        grass = cv2.erode(grass, np.ones((erode_px, erode_px), np.uint8))
    lum = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)[:, :, 0]
    top = cv2.morphologyEx(lum, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    sat = hsv[:, :, 1].astype(np.float32)
    local = cv2.blur(sat, (31, 31))
    whiter = sat < np.minimum(LINE_SAT_RATIO * local, LINE_MAX_SAT * 2)
    m = ((top > 25) & (grass > 0) & whiter).astype(np.uint8)
    if LINE_MIN_PX:
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        long_ = (st[:, cv2.CC_STAT_AREA] >= LINE_MIN_PX) | (
            np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= 3 * LINE_MIN_PX // 2
        )
        long_[0] = False
        m = long_[lab].astype(np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[max(0, int(y0 * SCALE) - 3):int(y1 * SCALE) + 3,
          max(0, int(x0 * SCALE) - 3):int(x1 * SCALE) + 3] = 0
    h, w = m.shape
    m[int(0.84 * h):, int(0.80 * w):] = 0   # Veo watermark sits slightly above 0.9*h
    if STATIC is not None and STATIC.shape == m.shape:
        m[STATIC > 0] = 0
    return m


class Camera:
    """Pinhole camera at fixed centre C; per frame: rotation vector + focal length (full-res px), and optionally a
    vertical picture shift v0 (px): Veo frames keep verticals vertical, a level lens shifted down rather than tilted.
    C may carry 2 extra numbers: the principal point (lens centre in the image), for re-framed / cropped uploads;
    by default it is the image centre."""

    def __init__(self, C, size=(1920, 1080)):
        C = np.asarray(C, float)
        self.w, self.h = size
        self.C = C[:3]
        self.pp = C[3:5] if len(C) >= 5 else np.array([self.w / 2, self.h / 2])

    @property
    def params(self):
        """What to save: centre + principal point."""
        return np.r_[self.C, self.pp]

    def K(self, f, v0=0.0):
        return np.array([[f, 0, self.pp[0]], [0, f, self.pp[1] + v0], [0, 0, 1.0]])

    def H(self, p):
        """Homography pitch (x, y, 1) -> image pixels for params p = (rx, ry, rz, f[, v0])."""
        R = cv2.Rodrigues(np.asarray(p[:3], float))[0]
        t = -R @ self.C
        return self.K(p[3], p[4] if len(p) > 4 else 0.0) @ np.c_[R[:, 0], R[:, 1], t]

    def project(self, p, xy):
        q = np.c_[xy, np.ones(len(xy))] @ self.H(p).T
        ok = q[:, 2] > 1e-6
        return q[:, :2] / np.where(ok, q[:, 2], 1)[:, None], ok


def from_homography(H, size=(1920, 1080)):
    """Decompose a pitch->image homography (principal point at the image centre) into camera centre + params."""
    w, h = size
    Hc = np.linalg.inv(np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1.0]])) @ H
    f = np.sqrt(-(Hc[0, 0] * Hc[0, 1] + Hc[1, 0] * Hc[1, 1]) / (Hc[2, 0] * Hc[2, 1]))
    M = np.diag([1 / f, 1 / f, 1]) @ Hc
    s = 1 / np.linalg.norm(M[:, 0])
    r1, r2, t = M[:, 0] * s, M[:, 1] * s, M[:, 2] * s
    if t[2] < 0:   # pitch must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    R = U @ Vt
    C = -R.T @ t
    return Camera(C, size), np.r_[cv2.Rodrigues(R)[0].ravel(), f]


def chamfer(cam, p, dt, mask_pts):
    """Two-sided line alignment cost (half-res px): model->image and image->model, both clipped."""
    h, w = dt.shape
    uv, ok = cam.project(p, PTS)
    uv = uv * SCALE
    vis = ok & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    if vis.sum() < 50:
        return 1e3
    a = np.minimum(dt[uv[vis, 1].astype(int), uv[vis, 0].astype(int)], CLIP).mean()
    model = np.zeros((h, w), np.uint8)
    for pl in LINES:
        q, okk = cam.project(p, pl)
        if okk.all():
            cv2.polylines(model, [np.round(q * SCALE).astype(np.int32)], False, 1, 2)
    dm = cv2.distanceTransform(1 - model, cv2.DIST_L2, 3)
    b = np.minimum(dm[mask_pts[:, 1], mask_pts[:, 0]], CLIP).mean() if len(mask_pts) else CLIP
    return a + b


def chamfer_a(cam, p, dt, mask_pts):
    """One-sided line alignment cost (model->image only, half-res px): immune to turf glare and extra perimeter lines,
    and ~4-5x faster than two-sided chamfer since it skips the second distanceTransform."""
    h, w = dt.shape
    uv, ok = cam.project(p, PTS)
    uv = uv * SCALE
    vis = ok & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    if vis.sum() < 50:
        return 1e3
    return float(np.minimum(dt[uv[vis, 1].astype(int), uv[vis, 0].astype(int)], CLIP).mean())


def fit(cam, p0, mask, iters=300):
    """Refine camera params so projected markings land on the detected lines."""
    dt = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    ys, xs = np.nonzero(mask)
    sel = np.random.default_rng(0).choice(len(xs), min(len(xs), 3000), replace=False) if len(xs) else []
    mp = np.c_[xs[sel], ys[sel]] if len(xs) else np.zeros((0, 2), int)
    scale = np.r_[0.01, 0.01, 0.01, 0.02 * p0[3]]   # optimise in roughly equal-sensitivity units
    r = minimize(lambda z: chamfer(cam, p0 + z * scale, dt, mp), np.zeros(4), method="Powell",
                 options=dict(maxiter=iters, xtol=1e-3, ftol=1e-4))
    return p0 + r.x * scale, r.fun


def to_pitch(cam, p, uv):
    """Image pixels (full res) -> pitch metres."""
    q = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(cam.H(p)).T
    return q[:, :2] / q[:, 2:3]


_ORB = None


MOTION_PITCH_ONLY = True   # estimate frame-to-frame motion from the grass only: the pitch is a true plane, so its
                           # homography is exact even if the camera moves; the stands then move differently


def _grass(gray_bgr_small):
    hsv = cv2.cvtColor(gray_bgr_small, cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))
    return cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


def frame_motion(prev_gray, gray, prev_grass=None, grass=None):
    """Image-to-image homography between two frames (full-res px) from ORB matches; None if unreliable.
    For a camera that only rotates and zooms this is exact, whatever the scene depth."""
    global _ORB
    if _ORB is None:
        _ORB = (cv2.ORB_create(3000), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True))
    orb, bf = _ORB
    m = np.full(gray.shape, 255, np.uint8)
    h, w = m.shape
    m[int(0.9 * h):, int(0.8 * w):] = 0          # stream overlay is fixed on screen, not in the scene
    m[:int(0.14 * h), int(0.8 * w):] = 0          # broadcaster logo
    if STATIC is not None and STATIC.shape == m.shape:
        m[STATIC > 0] = 0                          # any other overlay that never moves
    m1, m2 = m, m
    if MOTION_PITCH_ONLY and prev_grass is not None and grass is not None:
        m1, m2 = cv2.bitwise_and(m, prev_grass), cv2.bitwise_and(m, grass)
    k1, d1 = orb.detectAndCompute(prev_gray, m1)
    k2, d2 = orb.detectAndCompute(gray, m2)
    if d1 is None or d2 is None:
        return None
    mt = bf.match(d1, d2)
    if len(mt) < 30:
        return None
    a = np.float32([k1[x.queryIdx].pt for x in mt])
    b = np.float32([k2[x.trainIdx].pt for x in mt])
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
    if H is None or inl.sum() < 25:
        return None
    s = 1 / SCALE
    S = np.diag([s, s, 1.0])
    return S @ H @ np.linalg.inv(S)


_GRID = np.array([[x, y] for x in np.linspace(0, L, 15) for y in np.linspace(0, W, 9)])


def set_pitch(length, width, marks=None):
    """Use a pitch of this size (and these markings) everywhere. Modules that imported L / W / LINES by name get
    the new values too, so call this before analysing."""
    global L, W, MARK, LINES, PTS, _GRID
    import sys
    L, W = float(length), float(width)
    MARK = dict(STANDARD_MARKS, **(marks or {}))
    LINES = model_lines()
    PTS = _sample(LINES)
    _GRID = np.array([[x, y] for x in np.linspace(0, L, 15) for y in np.linspace(0, W, 9)])
    for name, mod in list(sys.modules.items()):   # `from .pitch import L, W, LINES` copies made at import time
        if name.startswith("gegen.") and mod is not sys.modules[__name__]:
            for k, v in (("L", L), ("W", W), ("LINES", LINES)):
                if k in vars(mod):
                    setattr(mod, k, v)


def predict(cam, p, H_img):
    """New camera params whose projection matches H_img applied to the old projection (pitch points in view)."""
    from scipy.optimize import least_squares
    uv, ok = cam.project(p, _GRID)
    vis = ok & (uv[:, 0] > -cam.w) & (uv[:, 0] < 2 * cam.w) & (uv[:, 1] > -cam.h) & (uv[:, 1] < 2 * cam.h)
    if vis.sum() < 6:
        return p
    q = np.c_[uv[vis], np.ones(vis.sum())] @ H_img.T
    target = q[:, :2] / q[:, 2:3]
    pts = _GRID[vis]
    scale = np.r_[0.01, 0.01, 0.01, 0.02 * p[3]]
    r = least_squares(lambda z: (cam.project(p + z * scale, pts)[0] - target).ravel(), np.zeros(4))
    return p + r.x * scale


def calibrate(video, cam, p0, t0, t1, step_s=0.2, refine_s=1.0, boxes=None, log=None, checkpoint=None):
    """Follow the camera from t0 to t1 (t1 < t0 runs backwards): chain frame-to-frame motion every step_s,
    re-align to the pitch lines every refine_s, search again when lost. Returns rows (t, rx, ry, rz, f, cost).
    boxes: optional frame -> player boxes to mask out of the line image."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(int(round(step_s * fps)), 1)
    back = t1 < t0
    n, end = int(t0 * fps), int(t1 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    p, prev, rows, last_refine, cost = np.asarray(p0, float), None, [], None, np.nan
    p_good, last_reloc = p, -1e9
    while (n >= end) if back else (n <= end):
        if back:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, f = cap.read()
        if not ok:
            break
        t = n / fps
        small = cv2.resize(f, None, fx=SCALE, fy=SCALE)
        gray, grass = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), _grass(small)
        if prev is not None:
            Hm = frame_motion(prev, gray, prev_grass, grass)
            if Hm is not None:
                p = predict(cam, p, Hm)
        if last_refine is None or abs(t - last_refine) >= refine_s:
            mask = line_mask(f, boxes.get(n, ()) if boxes else ())
            p, cost = fit(cam, p, mask, iters=120)
            if cost > RELOC_COST and abs(t - last_reloc) >= RELOC_EVERY_S:
                p2, c2 = relocalize(cam, p_good, mask)
                last_reloc = t
                if c2 < cost:
                    p, cost = p2, c2
            if cost <= RELOC_COST:
                p_good = p
            last_refine = t
        rows.append((t, *p, cost))
        if len(rows) % 50 == 0:
            if log:
                log(f"{t:.0f}s cost {cost:.1f}")
            if checkpoint:
                checkpoint(rows)
        prev, prev_grass = gray, grass
        if back:
            n -= step
        else:
            for _ in range(step - 1):
                cap.grab()
            n += step
    cap.release()
    return rows[::-1] if back else rows


def from_landmarks(cam, pts, p0):
    """Rotation + focal length for a camera with known centre, from (pitch_x, pitch_y, u, v) correspondences."""
    from scipy.optimize import least_squares
    pts = np.asarray(pts, float)
    scale = np.r_[0.01, 0.01, 0.01, 0.02 * p0[3]]
    r = least_squares(lambda z: (cam.project(p0 + z * scale, pts[:, :2])[0] - pts[:, 2:]).ravel(), np.zeros(4))
    return p0 + r.x * scale


def from_landmarks_full(cam, pts, p0):
    """Camera centre, principal point, rotation and focal length from one frame's landmarks (9 numbers).
    Needed when the video was cropped / re-framed, so the lens centre isn't the image centre."""
    from scipy.optimize import least_squares
    pts = np.asarray(pts, float)
    x0 = np.r_[cam.C, cam.pp, p0]
    scale = np.r_[2.0, 2.0, 2.0, 20.0, 20.0, 0.01, 0.01, 0.01, 0.02 * p0[3]]
    size = (cam.w, cam.h)
    def res(z):
        x = x0 + z * scale
        return (Camera(x[:5], size).project(x[5:], pts[:, :2])[0] - pts[:, 2:]).ravel()
    r = least_squares(res, np.zeros(9))
    x = x0 + r.x * scale
    return Camera(x[:5], size), x[5:]


def _h_segment(args):
    video, H0, t0, t1, static = args
    global STATIC
    STATIC = static
    return calibrate_h(video, H0, t0, t1)


def _m_segment(args):
    video, H0, t0, t1, static, step_s = args
    global STATIC
    STATIC = static
    return calibrate_motion_segment(video, H0, t0, t1, step_s=step_s)


def _c_segment(args):
    """Run 4-DOF fixed-tripod camera tracking on one segment using clean_line_mask (erode=11) + one-sided chamfer_a."""
    video, C, p0, size, t0, t1, static, erode_px = args
    global STATIC, chamfer, line_mask
    STATIC = static
    orig_ch, orig_lm = chamfer, line_mask
    chamfer = chamfer_a
    line_mask = lambda f, boxes=(): clean_line_mask(f, boxes, erode_px=erode_px)
    try:
        return calibrate(video, Camera(C, size), p0, t0, t1, step_s=0.2, refine_s=1.0)
    finally:
        chamfer, line_mask = orig_ch, orig_lm


def fit_fixed_camera(frames, size=(1920, 1080), log=None):
    """Fit one shared fixed-tripod camera centre C + per-anchor (rx, ry, rz, f) across all landmark frames,
    using solvePnP initialization to prevent 180-degree rotation flips."""
    from scipy.optimize import least_squares
    w, h = size
    good_cs, inits = [], []
    for f in frames:
        pts = np.float32(f["points"])
        H0, _ = cv2.findHomography(pts[:, :2], pts[:, 2:])
        cm, p0 = from_homography(H0, size=(w, h))
        if cm.C[2] < 0 and abs(cm.C[2]) < 20 and -20 < cm.C[0] < L + 20:
            good_cs.append(cm.C)
        inits.append((cm, p0))
    C_init = np.median(good_cs, axis=0) if good_cs else inits[0][0].C
    cam_tmp = Camera(C_init, (w, h))

    def _init_p(pts):
        obj = np.c_[pts[:, :2], np.zeros(len(pts))].astype(np.float64)
        img = pts[:, 2:].astype(np.float64)
        best_p, best_e = None, 1e9
        for f_try in (1200, 1600, 2000, 2600, 3400):
            K = np.array([[f_try, 0, cam_tmp.pp[0]], [0, f_try, cam_tmp.pp[1]], [0, 0, 1.0]])
            ok, rvec, _ = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            p_try = np.r_[rvec.ravel(), float(f_try)]
            uv, vis = cam_tmp.project(p_try, pts[:, :2])
            if not vis.all():
                continue
            e = float(np.linalg.norm(uv - pts[:, 2:], axis=1).mean())
            if e < best_e:
                best_e, best_p = e, p_try
        if best_p is None:
            _, p0 = min(inits, key=lambda x: np.linalg.norm(x[0].C - C_init))
            best_p = p0.copy()
        return from_landmarks(cam_tmp, pts, best_p)

    p_inits = [_init_p(np.float32(f["points"])) for f in frames]
    x0 = np.r_[C_init, np.concatenate(p_inits)]

    def resid(x):
        c = Camera(x[:3], (w, h))
        out = []
        for i, f in enumerate(frames):
            pi = x[3 + 4 * i : 3 + 4 * (i + 1)]
            pts = np.float32(f["points"])
            uv, ok = c.project(pi, pts[:, :2])
            diff = uv - pts[:, 2:]
            diff[~ok] = 200.0
            out.append(diff.ravel())
        return np.concatenate(out)

    res = least_squares(resid, x0, loss="soft_l1", f_scale=5.0, max_nfev=300)
    cam = Camera(res.x[:3], (w, h))
    p_anchors = [res.x[3 + 4 * i : 3 + 4 * (i + 1)] for i in range(len(frames))]
    if log:
        log(f"fixed camera C (from {len(frames)} anchors): {np.round(cam.C, 2)} (height={abs(cam.C[2]):.2f}m)")
        for i, (f, pi) in enumerate(zip(frames, p_anchors)):
            pts = np.float32(f["points"])
            uv, _ = cam.project(pi, pts[:, :2])
            err = np.linalg.norm(uv - pts[:, 2:], axis=1)
            log(f"  anchor {i+1} t={f['t']/60:5.1f}m ({len(pts)} pt): mean={err.mean():.1f}px max={err.max():.1f}px f={pi[3]:.0f}")
    return cam, p_anchors


def _valid_motion(Hm, size=(1920, 1080)):
    """Reject degenerate ORB homographies (flips, wild zooms, teleports) between adjacent frames."""
    if Hm is None or not np.all(np.isfinite(Hm)) or abs(Hm[2, 2]) < 1e-8:
        return False
    H = Hm / Hm[2, 2]
    det = np.linalg.det(H[:2, :2])
    if not (0.45 <= det <= 2.2):
        return False
    w, h = size
    cx, cy = w / 2.0, h / 2.0
    q = H @ np.array([cx, cy, 1.0])
    if abs(q[2]) < 1e-6:
        return False
    dx, dy = q[0] / q[2] - cx, q[1] / q[2] - cy
    return np.hypot(dx, dy) <= 0.4 * max(w, h)


def blend_homographies(H_a, H_b, weight_b, size=(1920, 1080)):
    """Smoothly blend two pitch->image homographies by interpolating projected pitch grid points."""
    if weight_b <= 0.0:
        return H_a / H_a[2, 2]
    if weight_b >= 1.0:
        return H_b / H_b[2, 2]
    cam = HomographyCam(size)
    pa, pb = _h_norm(H_a), _h_norm(H_b)
    uv_a, ok_a = cam.project(pa, _GRID)
    uv_b, ok_b = cam.project(pb, _GRID)
    w, h = size
    in_a = ok_a & (uv_a[:, 0] > -0.5 * w) & (uv_a[:, 0] < 1.5 * w) & (uv_a[:, 1] > -0.5 * h) & (uv_a[:, 1] < 1.5 * h)
    in_b = ok_b & (uv_b[:, 0] > -0.5 * w) & (uv_b[:, 0] < 1.5 * w) & (uv_b[:, 1] > -0.5 * h) & (uv_b[:, 1] < 1.5 * h)
    vis = in_a & in_b
    if vis.sum() < 4:
        vis = ok_a & ok_b
    if vis.sum() < 4:
        return (H_a / H_a[2, 2]) if weight_b < 0.5 else (H_b / H_b[2, 2])
    uv = (1.0 - weight_b) * uv_a[vis] + weight_b * uv_b[vis]
    H_blend, _ = cv2.findHomography(_GRID[vis].astype(np.float32), uv.astype(np.float32))
    if H_blend is None or not np.all(np.isfinite(H_blend)) or abs(H_blend[2, 2]) < 1e-8:
        return (H_a / H_a[2, 2]) if weight_b < 0.5 else (H_b / H_b[2, 2])
    return H_blend / H_blend[2, 2]


def calibrate_motion_segment(video, H0, t0, t1, step_s=0.2, log=None):
    """Pure ORB frame-motion propagation from an anchor homography H0 at t0 to t1 (no line_mask/fit_h).
    Uses the full static scene (MOTION_PITCH_ONLY=False), which is exact for a fixed tripod camera (e.g. Veo)
    and immune to faint pitch lines, fences, and goalposts."""
    global MOTION_PITCH_ONLY
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(int(round(step_s * fps)), 1)
    back = t1 < t0
    n = min(max(int(round(t0 * fps)), 0), max(total - 1, 0))
    end = min(max(int(round(t1 * fps)), 0), max(total - 1, 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)

    prev_mode = MOTION_PITCH_ONLY
    MOTION_PITCH_ONLY = False
    p, prev, rows = _h_norm(H0), None, []
    try:
        while (n >= end) if back else (n <= end):
            if back:
                cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, f = cap.read()
            if not ok:
                break
            t = n / fps
            small = cv2.resize(f, None, fx=SCALE, fy=SCALE)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            cost = 1.0
            if prev is not None:
                Hm = frame_motion(prev, gray)
                if _valid_motion(Hm, (w, h)):
                    p = _h_norm(Hm @ HomographyCam.H(p))
                else:
                    cost = 2.0
            rows.append((t, *p, cost))
            if log and len(rows) % 100 == 0:
                log(f"motion {t:.0f}s")
            prev = gray
            if back:
                n -= step
            else:
                for _ in range(step - 1):
                    cap.grab()
                n += step
    finally:
        MOTION_PITCH_ONLY = prev_mode
        cap.release()
    return rows[::-1] if back else rows


def _blend_segment_rows(fwd_rows, bwd_rows, t_start, t_end, size=(1920, 1080)):
    """Blend forward (t_start->t_end) and backward (t_end->t_start) homography tracks smoothly."""
    if not fwd_rows:
        return bwd_rows
    if not bwd_rows:
        return fwd_rows
    bwd_ts = np.array([r[0] for r in bwd_rows], dtype=float)
    span = max(t_end - t_start, 1e-6)
    blended = []
    for r in fwd_rows:
        t = r[0]
        w_b = float(np.clip((t - t_start) / span, 0.0, 1.0))
        j = int(np.argmin(np.abs(bwd_ts - t)))
        H_f = HomographyCam.H(r[1:9])
        H_b = HomographyCam.H(bwd_rows[j][1:9])
        H_m = blend_homographies(H_f, H_b, w_b, size=size)
        cost = (1.0 - w_b) * r[9] + w_b * bwd_rows[j][9]
        blended.append((t, *_h_norm(H_m), cost))
    return blended


def calibrate_video(video, landmarks, duration, log=None, mode="homography", workers=None, step_s=0.2):
    """landmarks: {"t": s, "points": [[pitch_x, pitch_y, u, v], ...]} for one frame (4+ points), or
    {"frames": [ {"t": ..., "points": ...}, ... ]} for several (the click tool can export more than one).
    mode "homography" (default): one homography per frame, no camera model — robust to re-framed / cropped uploads,
    ~12x real time, so the video is split into segments around the landmark frames and run in parallel.
    mode "camera": fixed pan/tilt/zoom camera, ~3x real time, one landmark frame; good for raw broadcast feeds.
    mode "motion": pure ORB frame-motion propagation with bidirectional blending between anchor frames — fast and
    immune to faint lines / fences / goalposts on fixed-tripod Veo footage.
    Returns (camera track DataFrame, camera params)."""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    find_static(video)
    frames = sorted(landmarks.get("frames", [landmarks]), key=lambda f: f["t"])
    if mode == "camera":
        cap = cv2.VideoCapture(str(video))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080)
        cap.release()
        if len(frames) >= 2:
            cam, p_anchors = fit_fixed_camera(frames, size=size, log=log)
        else:
            lm = frames[0]
            pts = np.float32(lm["points"])
            H, _ = cv2.findHomography(pts[:, :2], pts[:, 2:])
            cam, p = from_homography(H, size=size)
            if len(pts) >= 6:
                cam, p = from_landmarks_full(cam, pts, p)
            p_anchors = [p]
        ts = [f["t"] for f in frames]
        bounds = [0.0] + [(a + b) / 2 for a, b in zip(ts, ts[1:])] + [duration]
        jobs, keep = [], []
        for i, f in enumerate(frames):
            lo, hi = bounds[i], bounds[i + 1]
            if lo < f["t"]:
                jobs.append((str(video), cam.C, p_anchors[i], size, float(f["t"]), float(lo), STATIC, 11))
                keep.append((lo, f["t"]))
            jobs.append((str(video), cam.C, p_anchors[i], size, float(f["t"]), float(hi), STATIC, 11))
            keep.append((f["t"], hi + 1e-6))
        if log:
            log(f"calibrating {len(jobs)} camera segments in parallel (4-DOF, clean_line_mask erode=11, a-only chamfer)")
        workers = workers or int(os.environ.get("GEGEN_CALIB_WORKERS", 0)) or None
        import time as _time
        from concurrent.futures import as_completed
        t_start = _time.perf_counter()
        results = [None] * len(jobs)
        if len(jobs) == 1:
            results[0] = _c_segment(jobs[0])
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_c_segment, j): idx for idx, j in enumerate(jobs)}
                done = 0
                for fut in as_completed(futs):
                    idx = futs[fut]
                    res = fut.result()
                    results[idx] = res
                    done += 1
                    if log:
                        _, _, _, _, jt0, jt1, _, _ = jobs[idx]
                        med_cost = float(np.nanmedian([r[-1] for r in res])) if res else float("nan")
                        dt_s = _time.perf_counter() - t_start
                        log(f"  [{done}/{len(jobs)}] segment {jt0:.0f}s->{jt1:.0f}s done ({len(res)} pts, med a={med_cost:.2f}) [{dt_s/60:.1f}m elapsed]")
        cols = ["t", "rx", "ry", "rz", "f", "cost"]
        parts = [pd.DataFrame(r, columns=cols).query("@lo <= t < @hi") for r, (lo, hi) in zip(results, keep)]
        cam_df = pd.concat(parts).sort_values("t").drop_duplicates("t").reset_index(drop=True)
        return cam_df, cam.params
    if mode == "motion":
        cap = cv2.VideoCapture(str(video))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080)
        cap.release()
        anchors = []
        for f in frames:
            pts = np.float32(f["points"])
            H0, _ = cv2.findHomography(pts[:, :2], pts[:, 2:])
            anchors.append((float(f["t"]), H0 / H0[2, 2]))
        jobs = []
        # Lead-in before first anchor
        if anchors[0][0] > 0:
            jobs.append(("lead", (str(video), anchors[0][1], anchors[0][0], 0.0, STATIC, step_s)))
        # Bidirectional pairs between consecutive anchors
        for i in range(len(anchors) - 1):
            t_a, H_a = anchors[i]
            t_b, H_b = anchors[i + 1]
            jobs.append((("fwd", i), (str(video), H_a, t_a, t_b, STATIC, step_s)))
            jobs.append((("bwd", i), (str(video), H_b, t_b, t_a, STATIC, step_s)))
        # Tail after last anchor
        if anchors[-1][0] < duration:
            jobs.append(("tail", (str(video), anchors[-1][1], anchors[-1][0], duration, STATIC, step_s)))
        if log:
            log(f"calibrating {len(jobs)} motion segments in parallel (step={step_s}s)")
        workers = workers or int(os.environ.get("GEGEN_CALIB_WORKERS", 0)) or None
        raw_jobs = [j[1] for j in jobs]
        if len(raw_jobs) == 1:
            results = [_m_segment(raw_jobs[0])]
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_m_segment, raw_jobs))
        by_key = {k: res for (k, _), res in zip(jobs, results)}
        all_rows = []
        if "lead" in by_key:
            all_rows.extend(by_key["lead"])
        for i in range(len(anchors) - 1):
            t_a, _ = anchors[i]
            t_b, _ = anchors[i + 1]
            all_rows.extend(_blend_segment_rows(by_key[("fwd", i)], by_key[("bwd", i)], t_a, t_b, size=size))
        if "tail" in by_key:
            all_rows.extend(by_key["tail"])
        cols = ["t"] + [f"h{i}" for i in range(8)] + ["cost"]
        cam = pd.DataFrame(all_rows, columns=cols).sort_values("t").drop_duplicates("t").reset_index(drop=True)
        return cam, np.zeros(3)
    # homography mode: each anchor covers from halfway to the previous anchor to halfway to the next
    ts = [f["t"] for f in frames]
    bounds = [0.0] + [(a + b) / 2 for a, b in zip(ts, ts[1:])] + [duration]
    jobs, keep = [], []
    for i, f in enumerate(frames):
        pts = np.float32(f["points"])
        H0, _ = cv2.findHomography(pts[:, :2], pts[:, 2:])
        lo, hi = bounds[i], bounds[i + 1]
        if lo < f["t"]:
            jobs.append((str(video), H0, f["t"], lo, STATIC)); keep.append((lo, f["t"]))
        jobs.append((str(video), H0, f["t"], hi, STATIC)); keep.append((f["t"], hi + 1e-6))
    if log:
        log(f"calibrating {len(jobs)} segments in parallel", )
    workers = workers or int(os.environ.get("GEGEN_CALIB_WORKERS", 0)) or None   # cap it on machines short of memory
    import time as _time
    from concurrent.futures import as_completed
    t_start = _time.perf_counter()
    results = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_h_segment, j): idx for idx, j in enumerate(jobs)}
        done = 0
        for fut in as_completed(futs):
            idx = futs[fut]
            res = fut.result()
            results[idx] = res
            done += 1
            if log:
                _, _, jt0, jt1, _ = jobs[idx]
                med_cost = float(np.nanmedian([r[-1] for r in res])) if res else float("nan")
                dt_s = _time.perf_counter() - t_start
                log(f"  [{done}/{len(jobs)}] segment {jt0:.0f}s->{jt1:.0f}s done ({len(res)} pts, med cost {med_cost:.1f}) [{dt_s/60:.1f}m elapsed]")
    cols = ["t"] + [f"h{i}" for i in range(8)] + ["cost"]
    parts = [pd.DataFrame(r, columns=cols).query("@lo <= t < @hi") for r, (lo, hi) in zip(results, keep)]
    cam = pd.concat(parts).sort_values("t").drop_duplicates("t").reset_index(drop=True)
    return cam, np.zeros(3)


RELOC_COST = 11.0   # refine cost above this = lost; search again around the last good view
RELOC_EVERY_S = 10.0  # the search is slow (~1 min): while lost, trust the frame-to-frame motion in between


def _rot(ax, a):
    v = np.zeros(3)
    v[ax] = a
    return cv2.Rodrigues(v)[0]


def relocalize(cam, p_ref, mask, pan_deg=45, tilt_deg=15, zooms=(0.45, 0.6, 0.75, 0.9, 1.05, 1.25, 1.5), top=20):
    """Coarse grid search over pan / tilt / zoom about a reference view (camera centre fixed), scored by how many
    projected markings land on detected lines, then fine fit of the best candidates."""
    dt = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    h, w = dt.shape
    R0 = cv2.Rodrigues(np.asarray(p_ref[:3], float))[0]
    X = np.c_[PTS, np.zeros(len(PTS))] - cam.C            # pitch points relative to the camera
    cands = []
    for roll in np.radians((-3, 0, 3)):
        for pan in np.radians(np.arange(-pan_deg, pan_deg + 1, 1.5)):
            for tilt in np.radians(np.arange(-tilt_deg, tilt_deg + 1, 1.0)):
                R = _rot(2, roll) @ _rot(0, tilt) @ _rot(1, pan) @ R0
                c = X @ R.T
                c = c[c[:, 2] > 1]
                a, b = c[:, 0] / c[:, 2], c[:, 1] / c[:, 2]
                for z in zooms:   # zoom only scales the projection: reuse the rotated points
                    f = p_ref[3] * z
                    u, v = f * a * SCALE + cam.pp[0] * SCALE, f * b * SCALE + cam.pp[1] * SCALE
                    vis = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
                    if vis.sum() < 200:
                        continue
                    d = np.minimum(dt[v[vis].astype(int), u[vis].astype(int)], CLIP)
                    cands.append(((d < 2).sum(), np.r_[cv2.Rodrigues(R)[0].ravel(), f]))
    if not cands:
        return p_ref, 1e3
    cands.sort(key=lambda c: -c[0])
    picked = []   # keep distinct views only: neighbouring grid cells are the same answer
    for sc, p in cands:
        if all(np.abs(p[:3] - q[:3]).max() > 0.03 or abs(p[3] / q[3] - 1) > 0.1 for q in picked):
            picked.append(p)
        if len(picked) == top:
            break
    return min((fit(cam, p, mask, iters=150) for p in picked), key=lambda r: r[1])


LOST_GAP_S = 2.0   # camera lost for at most this long (a quick pan): carried across from the views either side


def cam_at(t, cam_df, C):
    """Camera at times t: (camera model, parameters per time, unknown per time). Interpolated between the good
    camera samples (cost <= RELOC_COST); unknown where the nearest good samples either side are more than
    LOST_GAP_S apart, or outside the track."""
    hom = "h0" in cam_df   # homography mode: no camera model, one homography per frame
    cam = HomographyCam() if hom else Camera(C)
    cols = [f"h{i}" for i in range(8)] if hom else ["rx", "ry", "rz", "f"] + (["v0"] if "v0" in cam_df else [])
    g = cam_df[cam_df.cost.values <= RELOC_COST]
    t = np.asarray(t, float)
    if len(g) < 2:
        return cam, np.zeros((len(t), len(cols))), np.ones(len(t), bool)
    ts = g.t.values
    prm = np.c_[[np.interp(t, ts, g[c].values) for c in cols]].T
    k = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    step = np.median(np.diff(cam_df.t.values)) if len(cam_df) > 1 else 0.0
    bad = (ts[k] - ts[k - 1] > LOST_GAP_S + step) | (t < ts[0]) | (t > ts[-1])
    return cam, prm, bad


def to_metres(t, u, v, cam_df, C):
    """Image points (u, v) seen at times t -> pitch metres, using the camera track (interpolated in time, across
    short losses: cam_at). Points at times the camera is unknown come back as NaN."""
    t = np.asarray(t, float)
    ut, inv = np.unique(t, return_inverse=True)
    cam, prm, bad = cam_at(ut, cam_df, C)
    Hinv = np.stack([np.linalg.inv(cam.H(p)) for p in prm])
    q = np.einsum("nij,nj->ni", Hinv[inv], np.c_[u, v, np.ones(len(u))])
    xy = q[:, :2] / q[:, 2:3]
    xy[bad[inv]] = np.nan
    return BEND(xy) if BEND is not None else xy


ON_PITCH_M = 3.0   # people further outside the pitch than this are not in the match (other pitches, crowd, subs bench)


def on_pitch(t, u, v, cam_df, C, margin=ON_PITCH_M):
    """True for image points (feet) on the pitch or within `margin` metres of it. Unknown (camera lost): kept."""
    xy = to_metres(t, u, v, cam_df, C)
    out = (xy[:, 0] < -margin) | (xy[:, 0] > L + margin) | (xy[:, 1] < -margin) | (xy[:, 1] > W + margin)
    return ~out   # NaN compares False: kept


BEND = None   # optional correction of positions on the pitch (the user's dots in the pitch check, gegen.panofit)


def add_pitch(df, cam_df, C, smooth=5):
    """px, py (metres) for every player and ball row: feet / ball bottom through the camera track,
    players smoothed with a short rolling median along their track (box-bottom jitter)."""
    df = df.copy()
    xy = to_metres(df.t.values, df.x.values, df.y1.values, cam_df, C)
    df["px"], df["py"] = xy[:, 0], xy[:, 1]
    m = df.kind == "player"
    p = df[m].sort_values(["id", "frame"])
    g = p.groupby("id")
    for c in ("px", "py"):
        df.loc[p.index, c] = g[c].transform(lambda s: s.rolling(smooth, center=True, min_periods=1).median())
    return df


def event_metres(ev, cam_df, C):
    """Pass / turnover start (u0, v0 at t) and end (u1, v1 at t_end) in metres."""
    ev = ev.copy()
    if len(ev) and "u0" in ev:
        a = to_metres(ev.t.values, ev.u0.values, ev.v0.values, cam_df, C)
        b = to_metres(ev.t_end.fillna(ev.t).values, ev.u1.values, ev.v1.values, cam_df, C)
        ev["x0"], ev["y0"], ev["x1"], ev["y1"] = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    return ev


class HomographyCam:
    """No camera model: one pitch->image homography per frame (8 numbers, h33 = 1). For re-framed uploads
    (digital crop / zoom) where the fixed-camera model can't follow. Same interface as Camera for chamfer()."""

    def __init__(self, size=(1920, 1080)):
        self.w, self.h = size

    @staticmethod
    def H(p):
        return np.r_[np.asarray(p, float)[:8], 1.0].reshape(3, 3)

    def project(self, p, xy):
        H = self.H(p)
        q = np.c_[xy, np.ones(len(xy))] @ H.T
        # h33 = 1 fixes the scale but not the sign: when the pitch origin is behind the camera (a panning camera
        # looking at the far goal) every visible point gets w < 0. The ground seen low in the image centre is in
        # front by definition, so its sign decides.
        front = np.sign(np.linalg.solve(H, [self.w / 2, 0.9 * self.h, 1.0])[2]) or 1.0
        ok = q[:, 2] * front > 1e-6
        return q[:, :2] / np.where(ok, q[:, 2], 1)[:, None], ok


def _h_norm(H):
    return (H / H[2, 2]).ravel()[:8]


FIT_H_CLIPS = (20.0, 8.0)


def fit_h(p0, mask, iters=400):
    """Refine a homography so projected markings land on the detected lines. Parametrised as a small image-space
    correction (translation, rotation/scale/shear, perspective) applied after the current homography."""
    cam = HomographyCam()
    dt = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    ys, xs = np.nonzero(mask)
    sel = np.random.default_rng(0).choice(len(xs), min(len(xs), 3000), replace=False) if len(xs) else []
    mp = np.c_[xs[sel], ys[sel]] if len(xs) else np.zeros((0, 2), int)
    H0 = HomographyCam.H(p0)
    cx, cy = cam.w / 2, cam.h / 2
    T, Ti = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]]), np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    def H_of(z):
        a, b, c, d, tx, ty, g, h = z * np.r_[0.01, 0.01, 0.01, 0.01, 5, 5, 1e-5, 1e-5]
        D = np.array([[1 + a, b, tx], [c, 1 + d, ty], [g, h, 1.0]])   # correction about the image centre
        return T @ D @ Ti @ H0
    global CLIP
    clip0, z = CLIP, np.zeros(8)
    try:
        for CLIP in FIT_H_CLIPS:   # coarse to fine: after drift, far-off lines still pull at first
            r = minimize(lambda zz: chamfer(cam, _h_norm(H_of(zz)), dt, mp), z, method="Powell",
                         options=dict(maxiter=iters, xtol=1e-3, ftol=1e-4))
            z = r.x
    finally:
        CLIP = clip0
    return _h_norm(H_of(z)), chamfer(cam, _h_norm(H_of(z)), dt, mp)


def calibrate_h(video, H0, t0, t1, step_s=0.2, refine_s=0.8, log=None, checkpoint=None):
    """Homography mode of calibrate(): chain frame-to-frame motion (exact for any projection of the flat pitch),
    re-align to the lines every refine_s. Rows: (t, h0..h7, cost).
    Backward segments are decoded in forward 10-second chunks to avoid slow per-frame backward MP4 seeks."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(int(round(step_s * fps)), 1)
    back = t1 < t0
    n, end = int(t0 * fps), int(t1 * fps)
    p, prev, rows, last_refine, cost = _h_norm(H0), None, [], None, np.nan
    prev_grass = None

    def _step_frame(t, small, gray, grass, raw_frame_or_mask, is_mask=False):
        nonlocal p, prev, prev_grass, last_refine, cost
        if prev is not None:
            Hm = frame_motion(prev, gray, prev_grass, grass)
            if Hm is not None:
                p = _h_norm(Hm @ HomographyCam.H(p))
        if last_refine is None or abs(t - last_refine) >= refine_s:
            mask = raw_frame_or_mask if is_mask else line_mask(raw_frame_or_mask)
            p, cost = fit_h(p, mask, iters=120)
            last_refine = t
        rows.append((t, *p, cost))
        if len(rows) % 50 == 0:
            if log:
                log(f"{t:.0f}s cost {cost:.1f}")
            if checkpoint:
                checkpoint(rows)
        prev, prev_grass = gray, grass

    if not back:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        while n <= end:
            ok, f = cap.read()
            if not ok:
                break
            t = n / fps
            small = cv2.resize(f, None, fx=SCALE, fy=SCALE)
            gray, grass = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), _grass(small)
            _step_frame(t, small, gray, grass, f, is_mask=False)
            for _ in range(step - 1):
                cap.grab()
            n += step
    else:
        # Walk backwards in 10s chunks, decoding each chunk strictly forward once
        chunk_steps = max(1, int(round(10.0 / step_s)))
        hi = n
        while hi >= end:
            lo = max(end, hi - (chunk_steps - 1) * step)
            # Align lo to the same step grid as hi
            rem = (hi - lo) % step
            if rem:
                lo += rem
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
            buf = []
            cur = lo
            while cur <= hi:
                ok, f = cap.read()
                if not ok:
                    break
                small = cv2.resize(f, None, fx=SCALE, fy=SCALE)
                gray, grass = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), _grass(small)
                # Compute line_mask only for small-scale storage; exact same input as fit_h
                buf.append((cur / fps, small, gray, grass, line_mask(f)))
                if cur + step <= hi:
                    for _ in range(step - 1):
                        cap.grab()
                cur += step
            for t, small, gray, grass, mask in reversed(buf):
                _step_frame(t, small, gray, grass, mask, is_mask=True)
            hi = lo - step
    cap.release()
    return rows[::-1] if back else rows
