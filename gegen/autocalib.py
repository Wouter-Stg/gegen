"""Automatic first calibration: no hand-marked landmarks needed when the footage allows it.

Every STEP_S seconds, PnLCalib (a broadcast-trained pitch keypoint + line model, github.com/mguti97/PnLCalib) proposes
a camera; gegen's own line refinement (pitch.fit_h) tightens it and scores how well the projected markings land on the
white lines. Only clean fits count. If they cover the match well, a few of them become the calibration's anchor frames;
otherwise the match is marked as needing pitch points from the user (the dashboard asks).

Measured against the hand calibrations: TV broadcast (Spain v France) 80% of frames within 1 m, median 0.5 m -> automatic;
Veo amateur footage with extra markings (Sunday league) and a screen-captured stream (Brazil v Korea) -> ask the user.
Needs the PnLCalib repository and its SV_kp / SV_lines weights in PNL_DIR (default: ./PnLCalib) and a CUDA GPU.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from . import pitch as P

PNL_DIR = Path(os.environ.get("PNL_DIR", Path(__file__).resolve().parent.parent / "PnLCalib"))
AMATEUR_KP = Path(__file__).resolve().parent.parent / "models/pitch/gegen-pitch.pth"   # hf download fattymango/gegen-pitch
STEP_S = 10.0
GOOD_COST = 6.0          # refined line-fit cost at or below this = a clean fit (broadcast ~4.3-4.9, wrong fits 7+)
MIN_GOOD_SHARE = 0.5     # at least this share of sampled frames must fit cleanly...
MAX_GAP_S = 90.0         # ...with no longer stretch than this between clean fits
ANCHOR_EVERY_S = 120.0   # one anchor frame (the best fit) per this many seconds
MIN_FOCAL_PX = 300       # PnLCalib sometimes returns a degenerate camera with a tiny focal length
CAM_TOL_M = 8.0          # a match camera stays put (it only pans/zooms): fits placing it further than this from the
                         # median position are wrong matches of the lines (e.g. one box mistaken for the other)


def available():
    return (PNL_DIR / "SV_kp").exists() and (PNL_DIR / "SV_lines").exists()


def _models(device):
    import torch, yaml
    import torchvision.transforms as T
    sys.path.insert(0, str(PNL_DIR))
    import inference as I
    from model.cls_hrnet import get_cls_net
    from model.cls_hrnet_l import get_cls_net as get_cls_net_l
    from utils.utils_calib import FramebyFrameCalib
    I.device, I.transform2 = device, T.Resize((540, 960))
    m = get_cls_net(yaml.safe_load(open(PNL_DIR / "config/hrnetv2_w48.yaml")))
    kp_w = os.environ.get("GEGEN_KP_WEIGHTS") or (AMATEUR_KP if AMATEUR_KP.exists() else PNL_DIR / "SV_kp")
    m.load_state_dict(torch.load(kp_w, map_location=device)); m.to(device).eval()
    ml = get_cls_net_l(yaml.safe_load(open(PNL_DIR / "config/hrnetv2_w48_l.yaml")))
    ml.load_state_dict(torch.load(PNL_DIR / "SV_lines", map_location=device)); ml.to(device).eval()
    return I, m, ml, FramebyFrameCalib


def _to_ours(Ht, w, h):
    """PnLCalib's pitch (centred, 105 x 68) -> ours (0..L, 0..W). Boxes are standard size whatever the pitch, so on a
    smaller pitch the frame is anchored at the goal end it looks at."""
    c = np.linalg.solve(Ht, [w / 2, 0.75 * h, 1.0])
    dx = 0.0 if c[0] / c[2] < 0 else 105 - P.L
    return Ht @ np.array([[1, 0, dx - 52.5], [0, 1, (68 - P.W) / 2 - 34], [0, 0, 1.0]])


def anchor_points(H, w, h, n=12):
    """Pitch landmarks visible in a calibrated frame, as [x, y, u, v] rows (the landmarks format)."""
    from .landmarks import snap_points
    pts = np.array(list(snap_points().values()), float)
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    front = np.sign(np.linalg.solve(H, [w / 2, 0.9 * h, 1.0])[2]) or 1.0
    ok = q[:, 2] * front > 1e-6
    uv = q[:, :2] / np.where(ok, q[:, 2], 1)[:, None]
    ok &= (uv[:, 0] > 0.03 * w) & (uv[:, 0] < 0.97 * w) & (uv[:, 1] > 0.03 * h) & (uv[:, 1] < 0.97 * h)
    rows = np.c_[pts[ok], uv[ok]]
    return rows[np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)].round(2).tolist() if len(rows) else []


def camera_position(H):
    """Ground position and height of the camera implied by a pitch->image homography (principal point at centre)."""
    cam, _ = P.from_homography(H)
    return np.array([cam.C[0], cam.C[1], abs(cam.C[2])])


def same_camera(fits):
    """Keep the fits that agree on where the camera stands; drop the outliers."""
    if len(fits) < 3:
        return fits
    pos = []
    for f in fits:
        try:
            pos.append(camera_position(f[1]))
        except Exception:
            pos.append(np.full(3, np.nan))
    pos = np.array(pos)
    med = np.nanmedian(pos, axis=0)
    d = np.linalg.norm(pos - med, axis=1)
    return [f for f, dist in zip(fits, d) if np.isfinite(dist) and dist <= CAM_TOL_M]


def auto_landmarks(video, duration, log=print, device="cuda:0"):
    """Returns (landmarks dict or None, report). None means: ask the user for pitch points."""
    if not available():
        return None, dict(reason=f"automatic calibration model not installed (looked in {PNL_DIR})")
    I, m, ml, Calib = _models(device)
    P.find_static(video)
    cap = cv2.VideoCapture(str(video))
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    calib = Calib(iwidth=w, iheight=h, denormalize=True)
    fits, times = [], np.arange(STEP_S / 2, duration, STEP_S)
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, fr = cap.read()
        if not ok:
            break
        try:
            res = I.inference(calib, fr, m, ml, 0.3434, 0.7867, True)
        except Exception:
            res = None
        if res is None or res["cam_params"]["x_focal_length"] < MIN_FOCAL_PX:
            continue
        H0 = _to_ours(I.projection_from_cam_params(res)[:, [0, 1, 3]], w, h)
        p, cost = P.fit_h(P._h_norm(H0), P.line_mask(fr))
        fits.append((float(t), P.HomographyCam.H(p), float(cost)))
    cap.release()
    good = [f for f in fits if f[2] <= GOOD_COST]
    good = same_camera(good)
    gaps = np.diff([0.0] + [f[0] for f in good] + [float(duration)])
    report = dict(sampled=len(times), proposals=len(fits), clean=len(good), clean_share=round(len(good) / max(len(times), 1), 2),
                  longest_gap_s=round(float(gaps.max()), 1) if len(gaps) else None, pitch=[P.L, P.W])
    log(f"automatic calibration: {report}")
    if report["clean_share"] < MIN_GOOD_SHARE or report["longest_gap_s"] > MAX_GAP_S:
        report["reason"] = ("the footage doesn't look like a standard broadcast: only "
                            f"{round(100 * report['clean_share'])}% of frames gave a clean pitch fit (need {round(100 * MIN_GOOD_SHARE)}%)"
                            if report["clean_share"] < MIN_GOOD_SHARE else
                            f"the pitch couldn't be found for {report['longest_gap_s']:.0f} s in a row")
        return None, report
    frames = []
    for lo in np.arange(0, duration, ANCHOR_EVERY_S):
        win = [f for f in good if lo <= f[0] < lo + ANCHOR_EVERY_S]
        if win:
            t, H, _ = min(win, key=lambda f: f[2])
            pts = anchor_points(H, w, h)
            if len(pts) >= 4:
                frames.append(dict(t=t, points=pts))
    if not frames:
        return None, dict(report, reason="no frame showed enough pitch markings")
    return dict(pitch=f"{P.L:g}x{P.W:g}", auto=True, frames=frames), report
