"""Experiment: collect PnLCalib camera proposals + line masks every STEP seconds (GPU PC), for pitch-size estimation.
Usage: python -m gegen.pitchsize_probe VIDEO OUT.npz [step_s]"""
import sys

import cv2
import numpy as np

from . import autocalib as A, pitch as P


def main(video, out, step=5.0):
    I, m, ml, Calib = A._models("cuda:0")
    P.find_static(video)
    cap = cv2.VideoCapture(str(video))
    fps, w, h, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4)), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    calib = Calib(iwidth=w, iheight=h, denormalize=True)
    ts, Hs, masks = [], [], []
    for t in np.arange(step / 2, n / fps, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, fr = cap.read()
        if not ok:
            break
        try:
            res = I.inference(calib, fr, m, ml, 0.3434, 0.7867, True)
        except Exception:
            res = None
        H = np.full((3, 3), np.nan) if res is None or res["cam_params"]["x_focal_length"] < A.MIN_FOCAL_PX \
            else I.projection_from_cam_params(res)[:, [0, 1, 3]]
        ts.append(t); Hs.append(H); masks.append(P.line_mask(fr))
        print(f"{t:.0f}s {'ok' if np.isfinite(H).all() else '-'}", flush=True)
    np.savez_compressed(out, t=np.array(ts), H=np.array(Hs), masks=np.array(masks), size=[w, h])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 5.0)
