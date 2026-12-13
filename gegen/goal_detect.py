"""Goal boxes once per STEP seconds with the fine-tuned RF-DETR goal detector (class 0 = goal).

Usage: python -m gegen.goal_detect VIDEO OUT.parquet [--weights models/goal/checkpoint_best_total.pth] [--step 1]
Writes t, x0, y0, x1, y1, score (full-resolution pixels); used by gegen.steady through GEGEN_GOALS.
"""
import argparse

import cv2
import pandas as pd


SHAPE = 1184   # prediction size must be divisible by 32 (training ran at 1176)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--weights", default="models/goal/checkpoint_best_total.pth")
    ap.add_argument("--resolution", type=int, default=1176)
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--min-score", type=float, default=0.2)
    a = ap.parse_args()
    from rfdetr import RFDETRMedium
    model = RFDETRMedium(resolution=a.resolution, pretrain_weights=a.weights)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    every = max(1, int(round(a.step * fps)))
    rows, n = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if n % every == 0:
            _, f = cap.retrieve()
            d = model.predict(f[:, :, ::-1].copy(), threshold=a.min_score, shape=(SHAPE, SHAPE))
            for (x0, y0, x1, y1), s in zip(d.xyxy, d.confidence):
                rows.append((n / fps, x0, y0, x1, y1, float(s)))
        n += 1
    pd.DataFrame(rows, columns=["t", "x0", "y0", "x1", "y1", "score"]).to_parquet(a.out)
    print(f"{len(rows)} goal boxes in {n // every} frames")


if __name__ == "__main__":
    main()
