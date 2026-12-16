"""gfit.py SEED_FIT LANDMARKS RUN VIDEO PLAYERS OUT_FIT [n_frames=40]
One fixed camera + pitch size fitted to the painted lines of many frames at once (plus the pitch points in LANDMARKS).
Frames: the point frames + the n_frames frames of RUN (a gegen.steady run scored by score.py) with the most paint.
Writes OUT_FIT (same format as seed.py's fit.pkl); frames whose lines sit on paint (KEEP=0.35) become keyframes."""
import json, os, pickle, sys
import cv2, numpy as np, pandas as pd
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
sys.path.insert(0, os.getcwd())
from gegen import pitch as P, anysize as A
seed, clicks, run, video, plp, outp = sys.argv[1:7]
nf = int(sys.argv[7]) if len(sys.argv) > 7 else 40
sd = pickle.load(open(seed, "rb"))
q0, C0 = np.asarray(sd["q"], float) * sd["s"], np.asarray(sd["C"], float) * sd["s"]
MK = dict(goal_w=7.32, gbox_d=5.5, gbox_w=18.32, box_d=16.5, box_w=40.32, circle_r=9.15, spot=11.0)
size = (1920, 1080)

NS = None
def world(L, W):   # fixed number of samples per segment (set on the first call) so residual indices stay stable
    global NS
    P.set_pitch(L, W, MK)
    segs = [(a, b) for ln in P.model_lines() for a, b in zip(np.asarray(ln, float)[:-1], np.asarray(ln, float)[1:])]
    if NS is None:
        NS = [max(2, int(np.ceil(np.linalg.norm(b - a)))) for a, b in segs]
    return np.vstack([a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None] for (a, b), n in zip(segs, NS)])
NW = len(world(q0[0], q0[1]))

# clicks
land = json.load(open(clicks)); ck = {}
for fr in land["frames"]:
    obs = []
    for x, y, u, v in fr["points"]:
        k = next((i + 1 for i, p in enumerate(A._KP) if abs(p[0] - x) < 0.05 and abs(p[1] - y) < 0.05 and A.world_fn(i + 1)), None)
        if k: obs.append((A.world_fn(k), np.array([u, v], float)))
    ck[fr["t"]] = obs
# frames: clicks + most-paint frames of the run
cam_df = pd.read_parquet(os.path.join(run, "camera.parquet"))
sc = pd.read_csv(os.path.join(run, "score.csv")).sort_values("paint", ascending=False)
tsel = sorted(sc.t.values[:nf])
seed_t = list(sd["t"])
frames = []   # (t, p0, clicks)
for t, p in zip(seed_t, sd["ps"]):
    frames.append((float(t), np.asarray(p, float), ck.get(float(t), [])))
_, prm, _ = P.cam_at(tsel, cam_df, C0)
for t, p in zip(tsel, prm):
    frames.append((float(t), np.asarray(p, float), []))
pl = pd.read_parquet(plp); pl = pl[pl.kind == "player"]
cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS); P.find_static(video)
dts = []
for t, _, _ in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, img = cap.read()
    m = P.line_mask(img, pl[(pl.t - t).abs() < 0.07][["x0", "y0", "x1", "y1"]].values)
    dts.append(cv2.distanceTransform(1 - m, cv2.DIST_L2, 3) / P.SCALE)   # full-res px
print(len(frames), "frames,", NW, "model points each", flush=True)
N = len(frames)

def unpack(z):
    return z[:3], z[3], z[4], z[5:].reshape(N, 4)

def residuals(z, vis, clip, wclick):
    C, L, W, ps = unpack(z); cam = P.Camera(C, size); X = world(L, W); out = []
    q = np.r_[L, W, MK["goal_w"], MK["gbox_d"], MK["gbox_w"], MK["box_d"], MK["box_w"], MK["circle_r"]]
    for i, (t, _, obs) in enumerate(frames):
        uv, ok = cam.project(ps[i], X[vis[i]])
        d = map_coordinates(dts[i], [uv[:, 1] * P.SCALE, uv[:, 0] * P.SCALE], order=1, mode="nearest") / 1.0
        out.append(np.where(ok, np.minimum(d, clip), clip) / np.sqrt(max(vis[i].sum(), 1) / 100))   # each frame ~ equal weight
        if obs:
            Xc = np.array([f(q) for f, _ in obs]); U = np.array([u for _, u in obs])
            uvc, okc = cam.project(ps[i], Xc)
            out.append(wclick * np.where(okc[:, None], uvc - U, 300).ravel())
    return np.concatenate(out)

def visible(z):
    C, L, W, ps = unpack(z); cam = P.Camera(C, size); X = world(L, W); vis = []
    for i in range(N):
        uv, ok = cam.project(ps[i], X)
        v = ok & (uv[:, 0] > 5) & (uv[:, 0] < size[0] - 5) & (uv[:, 1] > 5) & (uv[:, 1] < size[1] - 5)
        vis.append(v)
    return vis

def sparsity(vis):
    rows = []
    for i, (_, _, obs) in enumerate(frames):
        rows.append((i, int(vis[i].sum()) + 2 * len(obs)))
    m = sum(r for _, r in rows); S = lil_matrix((m, 5 + 4 * N), dtype=int); r0 = 0
    for i, n in rows:
        S[r0:r0 + n, :5] = 1; S[r0:r0 + n, 5 + 4 * i:9 + 4 * i] = 1; r0 += n
    return S

def report(z, tag):
    C, L, W, ps = unpack(z); vis = visible(z); r = residuals(z, vis, 1e9, 0.0)
    cam = P.Camera(C, size); X = world(L, W); per = []
    for i in range(N):
        uv, ok = cam.project(ps[i], X[vis[i]])
        d = map_coordinates(dts[i], [uv[:, 1] * P.SCALE, uv[:, 0] * P.SCALE], order=1, mode="nearest")
        per.append(np.mean(d < 8) if len(d) else np.nan)
    per = np.array(per)
    print(f"{tag}: C {np.round(C, 2)} L {L:.1f} W {W:.1f} | model on paint: mean {np.nanmean(per):.2f} worst "
          + ", ".join(f"{frames[i][0]:.0f}:{per[i]:.2f}" for i in np.argsort(per)[:6]), flush=True)

z = np.r_[C0, q0[0], q0[1], np.ravel([p for _, p, _ in frames])]
report(z, "start")
for clip in (80, 40, 20, 10):
    for _ in range(2):
        vis = visible(z)
        r = least_squares(residuals, z, args=(vis, clip, 2.0), jac_sparsity=sparsity(vis), loss="soft_l1",
                          f_scale=clip / 3, max_nfev=60, x_scale="jac")
        z = r.x
    report(z, f"clip {clip}")
C, L, W, ps = unpack(z)
q = np.r_[L, W, MK["goal_w"], MK["gbox_d"], MK["gbox_w"], MK["box_d"], MK["box_w"], MK["circle_r"]]
cam = P.Camera(C, size); X = world(L, W); vis = visible(z); good = []
for i in range(N):   # keep frames where most visible model lines sit on paint (keyframes for steady)
    uv, ok = cam.project(ps[i], X[vis[i]])
    d = map_coordinates(dts[i], [uv[:, 1] * P.SCALE, uv[:, 0] * P.SCALE], order=1, mode="nearest")
    sc_ = float(np.mean(d < 8)) if len(d) else 0.0
    if frames[i][2]:   # the user's clicks pin these: always keep, and prefer them as start frames
        good.append((0.0, frames[i][0], ps[i]))
    elif sc_ >= float(os.environ.get("KEEP", "0.35")):
        good.append((1 - sc_, frames[i][0], ps[i]))
print("kept", len(good), "of", N, "frames")
pickle.dump(dict(q=q, C=C, ps=[g[2] for g in good], t=[g[1] for g in good], s=1.0, per_frame=good), open(outp, "wb"))
print("saved", outp)
