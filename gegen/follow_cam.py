"""Camera follower for a camera that stays in one place (supported setups), seeded by the automatic pitch fit.
Uses pitch.calibrate (rotation + zoom only, camera position fixed from autofit, relocalises when lost) instead of
the 8-number homography follower, which drifts on faint lines. Segments around the best fitted frames run in parallel.
Usage: python -m gegen.follow_cam AUTOFIT.pkl VIDEO RUN_DIR [n_anchors]"""
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import pitch as P


def _job(a):
    video, C, p, t, t1, q = a
    P.set_pitch(q[0], q[1], dict(box_d=q[5], box_w=q[6], gbox_d=q[3], gbox_w=q[4], circle_r=q[7], spot=q[5] * 11 / 16.5, goal_w=q[2]))
    P.find_static(video)
    return P.calibrate(video, P.Camera(C), p, t, t1)


def main():
    fit_path, video, run = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    run = Path(run)
    r = pickle.load(open(fit_path, "rb"))
    s = r["s"] or 1.0
    q = np.asarray(r["q"]) * s
    C = np.asarray(r["C"]) * s
    cap = cv2.VideoCapture(video)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    # anchors: the fitted frames whose judged line fit was best, spread over the match
    per = sorted(r.get("per_frame", []))
    good_t = sorted(t for c, t, _ in per[:n])
    ft = np.array(r["t"])
    anchors = [(t, np.asarray(r["ps"][int(np.argmin(np.abs(ft - t)))], float)) for t in good_t]
    bounds = [0.0] + [(a[0] + b[0]) / 2 for a, b in zip(anchors, anchors[1:])] + [dur]
    jobs, keep = [], []
    for i, (t, p) in enumerate(anchors):
        lo, hi = bounds[i], bounds[i + 1]
        if lo < t:
            jobs.append((video, C, p, t, lo, q)); keep.append((lo, t))
        jobs.append((video, C, p, t, hi, q)); keep.append((t, hi + 1e-6))
    print(f"{len(anchors)} anchors, {len(jobs)} segments", flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("GEGEN_CALIB_WORKERS", 3))) as ex:
        results = list(ex.map(_job, jobs))
    parts = [pd.DataFrame(rr, columns=["t", "rx", "ry", "rz", "f", "cost"]).query("@lo <= t < @hi") for rr, (lo, hi) in zip(results, keep)]
    cam = pd.concat(parts).sort_values("t").drop_duplicates("t").reset_index(drop=True)
    cam.to_parquet(run / "camera.parquet")
    np.save(run / "camera_C.npy", C)
    marks = dict(box_d=float(q[5]), box_w=float(q[6]), gbox_d=float(q[3]), gbox_w=float(q[4]), circle_r=float(q[7]),
                 spot=float(q[5]) * 11 / 16.5, goal_w=float(q[2]))
    json.dump(dict(L=float(q[0]), W=float(q[1]), marks=marks), open(run / "pitch.json", "w"))
    print(f"lost share {(cam.cost > P.RELOC_COST).mean():.1%}, median cost {cam.cost.median():.2f}", flush=True)


if __name__ == "__main__":
    main()
