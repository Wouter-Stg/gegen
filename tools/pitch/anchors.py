"""Draw the landmark file's pitch on each of its anchor frames: anchors.py LANDMARKS VIDEO OUTDIR"""
import json, sys, os
import cv2, numpy as np
sys.path.insert(0, os.getcwd())
from gegen import pitch as P
d = json.load(open(sys.argv[1])); L, W = (float(v) for v in d["pitch"].split("x")); P.set_pitch(L, W, d.get("marks"))
cap = cv2.VideoCapture(sys.argv[2]); fps = cap.get(cv2.CAP_PROP_FPS); os.makedirs(sys.argv[3], exist_ok=True)
for fr in d["frames"]:
    pts = np.float32(fr["points"]); H, _ = cv2.findHomography(pts[:, :2], pts[:, 2:])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr["t"] * fps)); ok, img = cap.read()
    for ln in P.model_lines():   # sampled finely; parts behind the camera are left out
        ln = np.asarray(ln, float); seg = np.linspace(0, 1, 200)[:, None]
        sp = np.vstack([a + (b - a) * seg for a, b in zip(ln[:-1], ln[1:])])
        w = np.c_[sp, np.ones(len(sp))] @ H.T
        ok = w[:, 2] > 1e-9; uv = w[:, :2] / np.where(ok, w[:, 2], 1)[:, None]
        for run in np.split(np.arange(len(sp)), np.where(~ok)[0]):
            run = run[ok[run]]
            if len(run) > 1:
                cv2.polylines(img, [np.clip(uv[run], -1e4, 1e4).astype(np.int32)], False, (0, 0, 255), 2)
    for x, y, u, v in pts:
        cv2.circle(img, (int(u), int(v)), 6, (255, 255, 0), 2)
    cv2.imwrite(os.path.join(sys.argv[3], f"a{int(fr['t']):05d}.jpg"), cv2.resize(img, (960, 540)))
print("ok")
