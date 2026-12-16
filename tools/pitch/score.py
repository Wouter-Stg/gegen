"""score.py RUN VIDEO PLAYERS [every_s=5]: per sampled frame, share of visible paint within 6 px (full res) of the drawn
pitch. Prints worst frames + pass share (>=60% paint explained). Frames with little paint are skipped."""
import json, sys, os
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from gegen import pitch as P
run, video, plp = sys.argv[1:4]
every = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
pz = json.load(open(os.path.join(run, "pitch.json"))); P.set_pitch(pz["L"], pz["W"], pz.get("marks"))
cam_df, C = pd.read_parquet(os.path.join(run, "camera.parquet")), np.load(os.path.join(run, "camera_C.npy"))
pl = pd.read_parquet(plp); pl = pl[pl.kind == "player"]
cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS)
P.find_static(video)
ts = np.arange(cam_df.t.min() + 1, cam_df.t.max(), every)
cam, prm, bad = P.cam_at(list(ts), cam_df, C)
out = []
for t, p, b in zip(ts, prm, bad):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, img = cap.read()
    if not ok:
        continue
    bx = pl[(pl.t - t).abs() < 0.07][["x0", "y0", "x1", "y1"]].values
    m = P.line_mask(img, bx)
    if m.sum() < 400:
        continue
    if b:
        out.append((t, 0.0, int(m.sum()))); continue
    model = np.zeros_like(m)
    H = cam.H(p)
    for ln in P.model_lines():
        ln = np.asarray(ln, float); seg = np.linspace(0, 1, 100)[:, None]
        sp = np.vstack([a + (c - a) * seg for a, c in zip(ln[:-1], ln[1:])])
        w = np.c_[sp, np.ones(len(sp))] @ H.T
        ok_ = w[:, 2] > 1e-9; uv = w[:, :2] / np.where(ok_, w[:, 2], 1)[:, None] * P.SCALE
        for r in np.split(np.arange(len(sp)), np.where(~ok_)[0]):
            r = r[ok_[r]]
            if len(r) > 1:
                cv2.polylines(model, [np.clip(uv[r], -1e4, 1e4).astype(np.int32)], False, 1, 1)
    dm = cv2.distanceTransform(1 - model, cv2.DIST_L2, 3)
    ys, xs = np.nonzero(m)
    out.append((t, float((dm[ys, xs] <= 3).mean()), int(m.sum())))
df = pd.DataFrame(out, columns=["t", "ok", "paint"])
df.to_csv(os.path.join(run, "score.csv"), index=False)
print(f"{len(df)} frames  pass(>=0.6) {(df.ok >= 0.6).mean():.1%}  mean {df.ok.mean():.2f}")
print("worst:", ", ".join(f"{t:.0f}s {o:.2f}" for t, o in df.sort_values("ok").head(12)[["t", "ok"]].values))
