"""Compare ball detectors on held-out labelled frames (COCO test split from gegen.ball_label export).

Per frame the detector's most confident ball is its answer if its confidence >= a threshold, else "no ball".
Right = same answer as the label: no ball when there is none, or within max(10 px, 1.5x the ball's size) of the ball.
Reports, per detector, accuracy at its best threshold, plus how often the ball is the top candidate when present
and how often a "ball" is claimed (conf >= 0.3) on frames without one.
Usage: python -m gegen.ball_eval DATASET/test WEIGHTS [WEIGHTS ...] [--resolution 1344]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def predict_all(weights, folder, images, resolution):
    import torch
    from PIL import Image
    from rfdetr import RFDETRMedium
    model = RFDETRMedium(resolution=resolution, pretrain_weights=weights)
    out = []
    for im in images:
        d = model.predict(Image.open(Path(folder) / im["file_name"]).convert("RGB"), threshold=0.05)
        b = d.class_id == 0
        if b.any():
            k = np.argmax(np.where(b, d.confidence, -1))
            x0, y0, x1, y1 = d.xyxy[k]
            out.append(((x0 + x1) / 2, (y0 + y1) / 2, float(d.confidence[k])))
        else:
            out.append(None)
    del model
    torch.cuda.empty_cache()
    return out


def score(preds, truth):
    res = {}
    for thr in np.arange(0.05, 0.9, 0.05):
        ok = 0
        for p, t in zip(preds, truth):
            ans = p if p is not None and p[2] >= thr else None
            if t is None:
                ok += ans is None
            elif ans is not None:
                ok += np.hypot(ans[0] - t[0], ans[1] - t[1]) <= max(10, 1.5 * t[2])
        res[round(float(thr), 2)] = ok / len(truth)
    best = max(res, key=res.get)
    has = [(p, t) for p, t in zip(preds, truth) if t is not None]
    top = np.mean([p is not None and np.hypot(p[0] - t[0], p[1] - t[1]) <= max(10, 1.5 * t[2]) for p, t in has])
    none = [p for p, t in zip(preds, truth) if t is None]
    fa = np.mean([p is not None and p[2] >= 0.3 for p in none]) if none else float("nan")
    return dict(best_threshold=best, accuracy=round(res[best], 3), ball_is_top=round(float(top), 3), false_ball=round(float(fa), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--resolution", type=int, default=1344)
    a = ap.parse_args()
    coco = json.loads((Path(a.folder) / "_annotations.coco.json").read_text())
    images = coco["images"]
    balls = {x["image_id"]: x["bbox"] for x in coco["annotations"] if x["category_id"] == 0}
    truth = [(balls[i["id"]][0] + balls[i["id"]][2] / 2, balls[i["id"]][1] + balls[i["id"]][3] / 2, max(balls[i["id"]][2:]))
             if i["id"] in balls else None for i in images]
    print(f"{len(images)} frames, {sum(t is not None for t in truth)} with the ball")
    for w in a.weights:
        print(w, score(predict_all(w, a.folder, images, a.resolution), truth))


if __name__ == "__main__":
    main()
