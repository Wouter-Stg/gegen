"""Seed gegen.steady from pitch points: seed.py LANDMARKS PLAYERS T0 DUR OUTDIR -> OUTDIR/{fit.pkl,kp.pkl,players_tracked.parquet}

LANDMARKS: landmarks.json (pitch points per frame, as the app's calibration dialog writes them). PLAYERS: the run's
players_tracked.parquet. T0 DUR: the stretch of video to seed (0 999999 = all). One fixed camera and the pitch size
are fitted to all points at once; standard markings (circle 9.15 m, boxes) fix the scale."""
import json, os, pickle, sys
import numpy as np, pandas as pd
from gegen import anysize as A
lm, pl_path, t0, dur, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
pl = pd.read_parquet(pl_path)
fps = float(((pl.frame / pl.t)[pl.t > 0]).median())   # analysed frame numbers are video frames
f0 = int(round(t0 * fps))
pl = pl[(pl.frame >= f0) & (pl.frame < f0 + dur * fps)].copy()
pl["frame"] -= f0; pl["t"] = pl.frame / fps
pl.to_parquet(f"{out}/players_tracked.parquet")
# the click fit, as from_clicks does it (all frames, joint camera), scaled by player heights
land = json.load(open(lm))
frames = []
for fr in land["frames"]:
    obs = []
    for x, y, u, v in fr["points"]:
        k = next((i + 1 for i, p in enumerate(A._KP) if abs(p[0] - x) < 0.05 and abs(p[1] - y) < 0.05 and A.world_fn(i + 1)), None)
        if k:
            obs.append((A.world_fn(k), np.array([u, v], float), k))
    if len(obs) >= A.MIN_KP:
        frames.append((fr["t"], obs))
best = None
for scale in (1.0, 0.7):
    q0 = A.STD * scale; q0[2:] = A.STD[2:] * max(scale, 0.6)
    r = A.fit(frames, q0)
    if r and (best is None or r["med_err"] < best["med_err"]):
        best = r
full = pd.read_parquet(pl_path)
s = A.BOX_H_M / float(np.median(A.heights(best, full, tol=0.05)))
marks = A._prior_marks(best["q"][0] * s, best["q"][1] * s)
q = best["q"].copy()   # unmeasured markings -> the drawn ones (template units)
q[2:8] = np.array([marks["goal_w"], marks["gbox_d"], marks["gbox_w"], marks["box_d"], marks["box_w"], marks["circle_r"]]) / s
# frames whose own points couldn't place the camera: the camera's spot is known now, so solve only turn + zoom
from scipy.optimize import least_squares
from gegen import pitch as P
cam = P.Camera(best["C"], (1920, 1080))
done = {f["t"] for f in best["frames"]}
for t, obs in frames:
    if t in done:
        continue
    X = np.array([f(q) for f, _, _ in obs], float); U = np.array([u for _, u, _ in obs], float)
    tries = []
    import cv2
    starts = []
    for p0 in best["ps"]:   # each fitted frame's camera, turned about the vertical by -90..90 degrees
        R0 = cv2.Rodrigues(np.asarray(p0[:3], float))[0]
        for a in np.radians(np.arange(-90, 91, 5)):
            Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            starts.append(np.r_[cv2.Rodrigues(R0 @ Rz)[0].ravel(), p0[3]])
    for p0 in starts:
        res = lambda p: (lambda uv_ok: np.where(uv_ok[1][:, None], uv_ok[0] - U, 300).ravel())(cam.project(p, X))
        r = least_squares(res, np.asarray(p0, float), loss="soft_l1", f_scale=5.0)
        tries.append((float(np.median(np.abs(r.fun))), r.x))
    e, pbest = min(tries, key=lambda x: x[0])
    print(f"refit frame {t}: {len(obs)} points, error {e:.1f} px")
    if e < 6:
        best["frames"].append(dict(t=t, obs=obs)); best["ps"] = np.vstack([best["ps"], pbest])
# all frames together, standard markings fixing the scale (circle 9.15, boxes 16.5 x 40.32...): camera spot (3),
# pitch length / width and each frame's turn + zoom. Player heights only gave a first guess.
if os.environ.get("JOINT", "1") == "1":
    qs = best["q"] * s
    ftab = [(fr["t"], obs) for fr in best["frames"] for t_, obs in frames if t_ == fr["t"]]
    def unpack(z):
        n = len(ftab); C_ = z[:3]; L_, W_ = z[3:5]; ps_ = z[5:5 + 4 * n].reshape(n, 4)
        return C_, np.r_[L_, W_, A.STD[2:]], ps_
    def res(z):
        C_, q_, ps_ = unpack(z); cm = P.Camera(C_, (1920, 1080)); out = []
        for (t, obs), p_ in zip(ftab, ps_):
            X = np.array([f(q_) for f, _, _ in obs], float); U = np.array([u for _, u, _ in obs], float)
            uv, ok = cm.project(p_, X); out.append(np.where(ok[:, None], uv - U, 300).ravel())
        return np.concatenate(out)
    z0 = np.r_[best["C"] * s, qs[0], qs[1], np.ravel(best["ps"])]
    r = least_squares(res, z0, loss="soft_l1", f_scale=5.0, max_nfev=2000)
    C_, q_, ps_ = unpack(r.x)
    print("joint refit: error", round(float(np.median(np.abs(r.fun))), 2), "px, pitch", np.round(q_[:2], 1), "camera", np.round(C_, 1),
          "per frame", [round(float(np.median(np.abs(r.fun[k:k + 2 * len(o)]))), 1) for k, o in
                        zip(np.cumsum([0] + [2 * len(o) for _, o in ftab[:-1]]), [o for _, o in ftab])])
    best["C"], best["ps"], q, s = C_, ps_, q_, 1.0
ts = [f["t"] for f in best["frames"]]
print("fitted frames", ts, "err", round(best["med_err"], 2), "pitch", np.round(q[:2] * s, 1), "cam", np.round(best["C"] * s, 1))
keep = [i for i, t in enumerate(ts) if t0 <= t < t0 + dur]
ps = [best["ps"][i] for i in keep]; tk = [ts[i] - t0 for i in keep]
pickle.dump(dict(q=q, C=best["C"], ps=ps, t=tk, s=s, per_frame=[(0.0, t, p) for t, p in zip(tk, ps)]), open(f"{out}/fit.pkl", "wb"))
pickle.dump([(-999.0, {})], open(f"{out}/kp.pkl", "wb"))
print("keyframes in clip", tk, "players", len(pl))
