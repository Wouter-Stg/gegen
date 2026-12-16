"""overlay.py RUN VIDEO OUT.jpg t1,t2,...: the run's pitch drawn on frames at those times, tiled 2 wide"""
import json, sys, os
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from gegen import pitch as P
run, video, out, ts = sys.argv[1], sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4].split(",")]
pz = json.load(open(os.path.join(run, "pitch.json"))); P.set_pitch(pz["L"], pz["W"], pz.get("marks"))
cam_df, C = pd.read_parquet(os.path.join(run, "camera.parquet")), np.load(os.path.join(run, "camera_C.npy"))
cam, prm, bad = P.cam_at(ts, cam_df, C)
cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS); ims = []
for t, p, b in zip(ts, prm, bad):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, img = cap.read()
    if not b:
        H = cam.H(p)
        for ln in P.model_lines():   # sampled finely; parts behind the camera left out
            ln = np.asarray(ln, float); seg = np.linspace(0, 1, 200)[:, None]
            sp = np.vstack([a + (c - a) * seg for a, c in zip(ln[:-1], ln[1:])])
            w = np.c_[sp, np.ones(len(sp))] @ H.T
            ok_ = w[:, 2] > 1e-9; uv = w[:, :2] / np.where(ok_, w[:, 2], 1)[:, None]
            for run_ in np.split(np.arange(len(sp)), np.where(~ok_)[0]):
                run_ = run_[ok_[run_]]
                if len(run_) > 1:
                    cv2.polylines(img, [np.clip(uv[run_], -1e4, 1e4).astype(np.int32)], False, (0, 0, 255), 3)
    c = cam_df.cost.values[np.argmin(np.abs(cam_df.t.values - t))]
    cv2.putText(img, f"{t/60:.2f} min  cost {c:.1f}{'  LOST' if b else ''}", (30, 70), 0, 2, (0, 255, 255), 4)
    ims.append(cv2.resize(img, (640, 360)))
if len(ims) % 2: ims.append(np.zeros_like(ims[0]))
cv2.imwrite(out, np.vstack([np.hstack(ims[i:i + 2]) for i in range(0, len(ims), 2)]))
print("ok")
