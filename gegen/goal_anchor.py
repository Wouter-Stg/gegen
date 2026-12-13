"""Goal anchor: a detected goal box fixes the camera's pan (+ zoom from the goal's size on screen).

The goal is modelled as a 3D box: front posts on the goal line (width GOAL_W, height GOAL_H), net going back
NET_D at the ground and NET_TOP at the crossbar. The detector's box is compared with the projected box of that frame.
Pitch coords: x along the touchline, y from the far touchline, z DOWN (so up is -z).
"""
import numpy as np
from scipy.optimize import least_squares

GOAL_W, GOAL_H = 7.32, 2.44
NET_D, NET_TOP = 1.5, 0.8
EDGE_PX = 8           # boxes touching the picture edge are cut off: their size says nothing
MAX_PAN = 0.6         # rad: largest drift in pan a goal may correct
ZOOM_RANGE = (0.8, 1.25)   # zoom tracking from picture motion is good; a fit needing more is a wrong goal
MAX_ERR = 25.0        # px, median box-edge error after the solve
MIN_SCORE = 0.4


def goal_corners(L, W, side, gw=None, gh=None):
    gw, gh = gw or GOAL_W, gh or GOAL_H
    gx, s = (0.0, -1.0) if side == 0 else (L, 1.0)   # s: direction out of the pitch
    pts = []
    for y in (W / 2 - gw / 2, W / 2 + gw / 2):
        pts += [(gx, y, 0.0), (gx, y, -gh), (gx + s * NET_D, y, 0.0), (gx + s * NET_TOP, y, -gh)]
    return np.array(pts)


def project3(cam, p, X):
    import cv2
    R = cv2.Rodrigues(np.asarray(p[:3], float))[0]
    q = (X - cam.C) @ R.T
    ok = q[:, 2] > 1e-3
    uv = q[:, :2] / np.where(ok, q[:, 2], 1)[:, None] * p[3] + cam.pp
    return uv, ok


def goal_box(cam, p, L, W, side, gw=None, gh=None):
    uv, ok = project3(cam, p, goal_corners(L, W, side, gw, gh))
    if not ok.all():
        return None
    return np.r_[uv.min(0), uv.max(0)]


def usable(b, size):
    w, h = size
    return b[0] > EDGE_PX and b[2] < w - EDGE_PX and b[1] > EDGE_PX and b[3] < h - EDGE_PX


def anchor(cam, p, boxes, L, W, size, pan_of, from_pan, gw=None, gh=None):
    """Camera (pan + zoom; tilt kept) that puts a goal exactly on a detected box, or None.
    Works after big drift: each usable detection is tried against both goals over a wide pan range, zoom may only
    change a little (spare goals on nearby pitches need a different zoom / height to fit), and of the fits that
    agree the one needing the smallest turn wins."""
    (a0, t0), f0 = pan_of(p), p[3]
    par = lambda z: from_pan(a0 + z[0], f0 * np.exp(z[1]), t0)
    wts = np.array([1.0, 0.5, 1.0, 0.5])   # x edges are sharp; top / bottom less so (net, grass)
    lz = np.log(ZOOM_RANGE)
    cands = []
    for b in boxes:
        if b[4] < MIN_SCORE or not usable(b, size):
            continue
        b = np.asarray(b[:4], float)
        for side in (0, 1):
            coarse = []
            for da in np.linspace(-MAX_PAN, MAX_PAN, 49):
                pb = goal_box(cam, par([da, 0.0]), L, W, side, gw, gh)
                if pb is not None:
                    coarse.append((abs((pb[0] + pb[2]) - (b[0] + b[2])), da))
            if not coarse:
                continue
            da0 = min(coarse)[1]
            def res(z):
                pb = goal_box(cam, par(z), L, W, side, gw, gh)
                return (pb - b) * wts if pb is not None else np.full(4, 1e3)
            r = least_squares(res, [da0, 0.0], bounds=([-MAX_PAN - 0.1, lz[0]], [MAX_PAN + 0.1, lz[1]]),
                              x_scale=[0.02, 0.05])
            e = np.median(np.abs(r.fun))
            if e <= MAX_ERR:
                cands.append((abs(r.x[0]), e, side, par(r.x)))
    if not cands:
        return None
    return min(cands, key=lambda c: c[0])[3]


def _selftest():
    from . import pitch as P
    import cv2
    L, W = 100.0, 64.0
    cam = P.Camera([50, 75, -8])
    # look at the x=L goal from the touchline camera
    fwd = np.array([90, 32, 0.0]) - cam.C; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, -1.0]); right /= np.linalg.norm(right); down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    p = np.r_[cv2.Rodrigues(R)[0].ravel(), 2500.0]
    b = goal_box(cam, p, L, W, 1)
    assert b is not None and usable(b, (1920, 1080)), b
    # perturb pan by rotating about world vertical, then recover with a simple pan/zoom parametrisation
    def from_pan(a, f, tl=0.0):
        c, s = np.cos(a), np.sin(a)
        return np.r_[cv2.Rodrigues(R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]))[0].ravel(), f]
    def pan_of(pp):
        M = R.T @ cv2.Rodrigues(np.asarray(pp[:3], float))[0]
        return np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]), 0.0
    guess = from_pan(0.3, 2300.0)   # big drift: 17 degrees off
    got = anchor(cam, guess, [np.r_[b, 0.9]], L, W, (1920, 1080), pan_of, from_pan)
    assert got is not None and abs(pan_of(got)[0]) < 2e-3 and abs(got[3] - 2500) < 25, (pan_of(got), got[3])
    print("goal_anchor selftest ok")


if __name__ == "__main__":
    _selftest()
