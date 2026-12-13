"""Automatic pitch fit, frame-level (no whole-match map): the any-size joint fit (one fixed camera position, every
pitch size free) on named keypoints from many frames, keeping only far-side and middle points (a camera on the near
touchline rarely sees the near side; points it reports there are mostly wrong), several starting sizes; each
candidate is judged by the per-frame line fit on its own frames (camera may adjust per frame, the pitch may not).
Usage: python -m gegen.autofit NAME KP.pkl PLAYERS.parquet VIDEO OUT_PREFIX"""
import os
import pickle
import sys

import cv2
import numpy as np
import pandas as pd

from . import anysize as A, pitch as P

FAR_Y = 34.0 + 1.0   # far half only (incl. the circle's far half): including the near circle half made Sunday worse


def frames_from(probes, far_only=True):
    out = []
    for t, kps in probes:
        if far_only:
            kps = {k: v for k, v in kps.items() if k <= 57 and A._KP[k - 1][1] <= FAR_Y}
        o = A._obs(kps)
        if len(o) >= A.MIN_KP:
            out.append((t, o))
    return out


MISS_COST = 12.0   # judge moment the candidate has no fitted frame near: counts as a failed fit
NEAR_S = 3.0
# The user's rule: the outline (touchlines + goal lines) and halfway line decide the pitch; circle and boxes are drawn
# in proportion afterwards. Judge candidates on those lines only (faint boxes / circle can't pull the size off).
JUDGE_OUTLINE = os.environ.get("GEGEN_JUDGE_OUTLINE", "1") == "1"


def judge_times(video, n=12):
    cap = cv2.VideoCapture(video)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    return list(np.linspace(0.04 * dur, 0.96 * dur, n))


MIN_FRAMES = 30   # candidates fitted on fewer frames get a penalty (they may only cover the easy views)


def judge(r, video, times=None, n=12, iters=80, size=(1920, 1080)):
    """Median per-frame line-fit cost on n of the candidate's own fitted frames, spread over the match (camera may
    adjust per frame, the pitch may not). Lower = better (good ~4-6). +3 when the candidate covers few frames."""
    q = r["q"]
    P.set_pitch(q[0], q[1], dict(box_d=q[5], box_w=q[6], gbox_d=q[3], gbox_w=q[4], circle_r=q[7], spot=q[5] * 11 / 16.5, goal_w=q[2]))
    cam = P.Camera(r["C"], size)
    cap = cv2.VideoCapture(video)
    costs, per = [], []
    for j in np.linspace(0, len(r["frames"]) - 1, min(n, len(r["frames"]))).astype(int):
        t = r["frames"][j]["t"]
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        H = cam.H(r["ps"][j])
        mask = pitch_only(P.line_mask(img), H, q)
        if JUDGE_OUTLINE:
            full_lines, full_pts = P.LINES, P.PTS
            try:
                P.LINES = P.LINES[:2]   # outline polygon + halfway line
                P.PTS = P._sample(P.LINES)
                model = np.zeros_like(mask)
                for pl in P.LINES:
                    uv = np.c_[pl, np.ones(len(pl))] @ H.T
                    if (uv[:, 2] > 1e-6).all():
                        cv2.polylines(model, [np.round(uv[:, :2] / uv[:, 2:] * P.SCALE).astype(np.int32)], False, 1, 2)
                mask = mask & cv2.dilate(model, np.ones((41, 41), np.uint8))   # ignore paint far from outline / halfway
                pp, c = P.fit_h(P._h_norm(H / H[2, 2]), mask, iters=iters)
            finally:
                P.LINES, P.PTS = full_lines, full_pts
        else:
            pp, c = P.fit_h(P._h_norm(H / H[2, 2]), mask, iters=iters)
        costs.append(c)
        per.append((float(c), float(t), pp))
    r["per_frame"] = per
    m = float(np.median(costs)) if costs else 1e9
    ratio = r["q"][0] / r["q"][1]
    return m + (3.0 if len(r["frames"]) < MIN_FRAMES else 0.0) + (5.0 if not 1.3 <= ratio <= 1.9 else 0.0)


def pitch_only(mask, H, q, margin=0.08):
    """Keep line pixels inside the candidate pitch (+ margin): houses, cars, fences and other pitches don't count."""
    L, W = q[0], q[1]
    poly = np.array([[-margin * L, -margin * W], [(1 + margin) * L, -margin * W], [(1 + margin) * L, (1 + margin) * W],
                     [-margin * L, (1 + margin) * W]], float)
    # densify so the outline stays right through the perspective
    pts = np.vstack([a + (b - a) * np.linspace(0, 1, 30)[:, None] for a, b in zip(poly, np.roll(poly, -1, 0))])
    uv = np.c_[pts, np.ones(len(pts))] @ H.T
    ok = uv[:, 2] > 1e-6
    if ok.sum() < 10:
        return mask
    uv = uv[ok, :2] / uv[ok, 2:] * P.SCALE
    keep = np.zeros_like(mask)
    cv2.fillPoly(keep, [np.clip(uv, -5000, 5000).astype(np.int32)], 1)
    return mask & keep


def anchors(r, n=8, max_cost=6.5, L=None, W=None):
    """Cleanest judged frames as landmarks for the camera follower: visible pitch points [x, y, u, v] in metres."""
    s = r.get("s") or 1.0
    q = r["q"] * s
    snap = [(0, 0), (q[0], 0), (q[0], q[1]), (0, q[1]), (q[0] / 2, 0), (q[0] / 2, q[1]), (q[0] / 2, q[1] / 2),
            (q[5], q[1] / 2 - q[6] / 2), (q[5], q[1] / 2 + q[6] / 2), (q[0] - q[5], q[1] / 2 - q[6] / 2), (q[0] - q[5], q[1] / 2 + q[6] / 2),
            (0, q[1] / 2 - q[6] / 2), (0, q[1] / 2 + q[6] / 2), (q[0], q[1] / 2 - q[6] / 2), (q[0], q[1] / 2 + q[6] / 2),
            (q[0] / 2, q[1] / 2 - q[7]), (q[0] / 2, q[1] / 2 + q[7]), (q[0] / 2 - q[7], q[1] / 2), (q[0] / 2 + q[7], q[1] / 2)]
    snap = np.array(snap, float)
    out = []
    per = sorted(r.get("per_frame", []))
    lim = max(max_cost, 1.25 * per[0][0]) if per else max_cost   # the candidate's own best frames, if none are under max_cost
    for c, t, pp in per[:n]:
        if c > lim:
            continue
        Hm = P.HomographyCam.H(pp) @ np.diag([1 / s, 1 / s, 1.0])   # metres -> image
        uv = np.c_[snap, np.ones(len(snap))] @ Hm.T
        ok = uv[:, 2] > 1e-6
        uv = uv[:, :2] / np.where(ok, uv[:, 2], 1)[:, None]
        ok &= (uv[:, 0] > 40) & (uv[:, 0] < 1880) & (uv[:, 1] > 30) & (uv[:, 1] < 1050)
        if ok.sum() >= 4:
            out.append(dict(t=t, points=np.c_[snap[ok], uv[ok]].round(2).tolist()))
    return sorted(out, key=lambda f: f["t"])


def save(r, path):
    pickle.dump(dict(q=r["q"], C=r["C"], ps=r["ps"], t=[f["t"] for f in r["frames"]], judge=r.get("judge"), s=r.get("s"),
                     tag=r.get("tag"), per_frame=[(c, t, pp) for c, t, pp in r.get("per_frame", [])]), open(path, "wb"))
    import json
    s = r.get("s") or 1.0
    q = r["q"] * s
    marks = dict(box_d=float(q[5]), box_w=float(q[6]), gbox_d=float(q[3]), gbox_w=float(q[4]), circle_r=float(q[7]),
                 spot=float(q[5]) * 11 / 16.5, goal_w=float(q[2]))
    lm = dict(pitch=f"{q[0]:.1f}x{q[1]:.1f}", marks=marks, auto="autofit", judge=r.get("judge"), frames=anchors(r))
    json.dump(lm, open(path.replace(".pkl", "_landmarks.json"), "w"), indent=1)


def candidates(probes):
    out = []
    for far in (True, False):
        fr = frames_from(probes, far)
        for L, W in ((105, 68), (90, 56), (75, 48), (60, 40)):
            q0 = A.STD.copy()
            q0[0], q0[1] = L, W
            q0[2:] = A.STD[2:] * max(L / 105, 0.6)
            r = A.fit(fr, q0)
            if r:
                r["tag"] = f"{'far' if far else 'all'} start {L}x{W}"
                out.append(r)
    return out


def main():
    name, kp, players_path, video, out = sys.argv[1:6]
    probes = pickle.load(open(kp, "rb"))
    probes = probes[::2] if len(probes) > 600 else probes
    players = pd.read_parquet(players_path)
    best = None
    for r in candidates(probes):
        j = judge(r, video)
        hs = A.heights(r, players, tol=0.05)
        s = A.BOX_H_M / np.median(hs) if len(hs) > 30 else float("nan")
        q = r["q"] * s
        print(f"{name} {r['tag']:22s} frames {len(r['frames']):3d} err {r['med_err']:5.1f}px judge {j:6.2f} -> "
              f"{q[0]:.0f} x {q[1]:.0f} m, camera {abs(r['C'][2]) * s:.1f} m", flush=True)
        r["judge"], r["s"] = j, (s if np.isfinite(s) else None)
        if best is None or j < best["judge"]:
            best = r
    # second stage: an 11-a-side-sized pitch has standard markings; refit with them fixed (in metres via the scale)
    if best is not None and best.get("s") and best["q"][0] * best["s"] >= 80:
        q0 = best["q"].copy()
        q0[2:] = A.STD[2:] / best["s"]
        for far in (True, False):
            r = A.fit(frames_from(probes, far), q0, fixed_marks=True)
            if r is None:
                continue
            r["tag"] = f"{'far' if far else 'all'} standard markings"
            j = judge(r, video)
            hs = A.heights(r, players, tol=0.05)
            s = A.BOX_H_M / np.median(hs) if len(hs) > 30 else float("nan")
            q = r["q"] * s
            print(f"{name} {r['tag']:22s} frames {len(r['frames']):3d} err {r['med_err']:5.1f}px judge {j:6.2f} -> "
                  f"{q[0]:.0f} x {q[1]:.0f} m, camera {abs(r['C'][2]) * s:.1f} m", flush=True)
            r["judge"], r["s"] = j, (s if np.isfinite(s) else None)
            if j < best["judge"]:
                best = r
    if best is None:
        print(f"{name} NO CANDIDATES (too few frames with named pitch points)", flush=True)
        return
    save(best, out + ".pkl")
    print(f"{name} BEST {best['tag']} judge {best['judge']:.2f}", flush=True)


if __name__ == "__main__":
    main()
