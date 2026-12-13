"""Judge a proposed pitch (size + pitch->map homography) on real frames: place it in N frames through the map, let
the per-frame line fit adjust only the camera (absorbs map error), and score the median line-fit cost. A pitch of the
wrong size or shape can't fit every frame at once.  Lower = better (Sunday hand calibration ~6.5)."""
import cv2
import numpy as np
import pandas as pd

from . import pitch as P
from .mosaic import SCALE


def frames_for(mos, video, players, n=8):
    cap = cv2.VideoCapture(video)
    ts = mos["t"]
    out = []
    for i in np.linspace(len(ts) * 0.05, len(ts) * 0.95, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_MSEC, ts[i] * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        g = players[(players.t - ts[i]).abs() < 0.05]
        out.append((i, P.line_mask(img, g[["x0", "y0", "x1", "y1"]].values)))
    return out


def score(fit, mos, frames, iters=120):
    q, Hm = fit["q"], fit["H"]
    P.set_pitch(q[0], q[1], dict(box_d=q[5], box_w=q[6], gbox_d=q[3], gbox_w=q[4], circle_r=q[7], spot=q[5] * 11 / 16.5, goal_w=q[2]))
    S = np.diag([SCALE, SCALE, 1.0])
    costs = []
    for i, mask in frames:
        H = np.linalg.inv(mos["T"] @ mos["H"][i] @ S) @ Hm
        p, c = P.fit_h(P._h_norm(H / H[2, 2]), mask, iters=iters)
        costs.append(c)
    return float(np.median(costs)), costs


def consensus_step(fit, mos, frames, iters=80, grid_n=12):
    """One improvement step: refine each frame's camera to the lines, collect where the frames put pitch points on the
    map, then refit size + map homography to agree with all frames."""
    from scipy.optimize import least_squares
    q, Hm = fit["q"].copy(), fit["H"]
    P.set_pitch(q[0], q[1], dict(box_d=q[5], box_w=q[6], gbox_d=q[3], gbox_w=q[4], circle_r=q[7], spot=q[5] * 11 / 16.5, goal_w=q[2]))
    S = np.diag([SCALE, SCALE, 1.0])
    # pitch points described relative to the pitch (fractions of L, W): stable when sizes change
    fr = np.array([[x, y] for x in np.linspace(0, 1, grid_n) for y in np.linspace(0, 1, 7)])
    obs, costs = [], []
    for i, mask in frames:
        M = mos["T"] @ mos["H"][i] @ S
        H = np.linalg.inv(M) @ Hm
        p, c = P.fit_h(P._h_norm(H / H[2, 2]), mask, iters=iters)
        costs.append(c)
        Hf = P.HomographyCam.H(p)                     # refined pitch -> frame
        X = np.c_[fr * [q[0], q[1]], np.ones(len(fr))]
        uv = X @ (M @ Hf).T                           # where this frame puts each pitch point on the map
        img = X @ Hf.T
        img = img[:, :2] / img[:, 2:]
        h, w = mask.shape[0] / SCALE, mask.shape[1] / SCALE
        vis = (img[:, 0] > -0.2 * w) & (img[:, 0] < 1.2 * w) & (img[:, 1] > -0.2 * h) & (img[:, 1] < 1.2 * h)
        obs.append((uv[:, :2] / uv[:, 2:], vis, c))
    # weights: frames that fit well count more
    def res(z):
        L, W = z[0], z[1]
        H2 = np.r_[z[2:], 1.0].reshape(3, 3)
        X = np.c_[fr * [L, W], np.ones(len(fr))] @ H2.T
        pred = X[:, :2] / X[:, 2:]
        out = []
        for uv, vis, c in obs:
            wgt = 1.0 / max(c, 3.0)
            out.append(((pred[vis] - uv[vis]) * wgt).ravel())
        return np.concatenate(out)
    z0 = np.r_[q[0], q[1], (Hm / Hm[2, 2]).ravel()[:8]]
    r = least_squares(res, z0, loss="huber", f_scale=10.0, max_nfev=400)
    k = r.x[0] / q[0]   # keep the template's length unit; the shape (L/W) and placement change
    q2 = q.copy(); q2[1] = r.x[1] / k
    H2 = np.r_[r.x[2:], 1.0].reshape(3, 3) @ np.diag([k, k, 1.0])
    return dict(fit, q=q2, H=H2), float(np.median(costs))
