"""Round-2 ball frames: run a ball detector over many videos and keep the frames worth labelling.

Per video, frames spread evenly over the match (skipping the first and last 2%); per frame the detector's top ball
and confident players. Kept per video: half where the detector is unsure (top ball conf 0.1-0.6, it learns most
there), a quarter it is sure of (catches confident mistakes), a quarter with no real candidate (missed balls).
Writes OUT/<video>_<frame>.jpg plus OUT/mine.json; gegen.ball_label add-mined turns them into label items.

Usage: python -m gegen.ball_mine WEIGHTS OUT VIDEO:N [VIDEO:N ...] [--scan 400] [--resolution 1344]
"""
import argparse
import json
from pathlib import Path

import numpy as np

UNSURE = (0.1, 0.6)
PLAYER_CONF = 0.5


def pick(confs, n, rng):
    """Indexes to keep: n/2 unsure, n/4 sure, n/4 empty, topped up from the rest when a group runs short."""
    c = np.asarray(confs)
    groups = [np.flatnonzero((c >= UNSURE[0]) & (c < UNSURE[1])), np.flatnonzero(c >= UNSURE[1]), np.flatnonzero(c < UNSURE[0])]
    want = [n - 2 * (n // 4), n // 4, n // 4]
    out = []
    for g, w in zip(groups, want):
        out += list(rng.choice(g, min(w, len(g)), replace=False))
    rest = np.setdiff1d(np.arange(len(c)), out)
    out += list(rng.choice(rest, min(n - len(out), len(rest)), replace=False))
    return sorted(int(i) for i in out)


def mine(weights, out, videos, scan=400, resolution=1344, seed=0):
    import cv2
    from PIL import Image
    from rfdetr import RFDETRMedium
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    model = RFDETRMedium(resolution=resolution, pretrain_weights=weights)
    rng = np.random.default_rng(seed)
    js = out / "mine.json"
    items = json.loads(js.read_text()) if js.exists() else []
    done = {it["video"] for it in items}
    for spec in videos:
        path, n = spec.rsplit(":", 1)
        stem = Path(path).stem
        if stem in done:
            continue
        cap = cv2.VideoCapture(path)
        total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        seen = []
        for f in np.linspace(total * 0.02, total * 0.98, scan).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, img = cap.read()
            if not ok:
                continue
            d = model.predict(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), threshold=0.05)
            b = d.class_id == 0
            k = int(np.argmax(np.where(b, d.confidence, -1))) if b.any() else None
            box = lambda r: [round(float(r[0]), 1), round(float(r[1]), 1), round(float(r[2] - r[0]), 1), round(float(r[3] - r[1]), 1)]
            seen.append(dict(video=stem, frame=int(f), t=round(f / fps, 3), conf=float(d.confidence[k]) if k is not None else 0.0,
                             guess=box(d.xyxy[k]) if k is not None else None,
                             players=[box(r) for r, c, cl in zip(d.xyxy, d.confidence, d.class_id) if cl == 1 and c >= PLAYER_CONF]))
        for i in pick([s["conf"] for s in seen], int(n), rng):
            s = seen[i]
            cap.set(cv2.CAP_PROP_POS_FRAMES, s["frame"])
            ok, img = cap.read()
            if ok:
                s["image"] = f"{stem}_{s['frame']}.jpg"
                cv2.imwrite(str(out / s["image"]), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                items.append(s)
        js.write_text(json.dumps(items))   # after each video, so a stop keeps what's done
        print(stem, sum(it["video"] == stem for it in items), "frames kept", flush=True)
    return items


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    k = pick([0.0] * 30 + [0.3] * 30 + [0.9] * 30, 20, rng)
    assert len(k) == 20 and sum(30 <= i < 60 for i in k) == 10 and sum(i >= 60 for i in k) == 5
    assert len(pick([0.9] * 8, 20, rng)) == 8   # short video: all it has
    ap = argparse.ArgumentParser()
    ap.add_argument("weights"); ap.add_argument("out"); ap.add_argument("videos", nargs="+")
    ap.add_argument("--scan", type=int, default=400); ap.add_argument("--resolution", type=int, default=1344)
    a = ap.parse_args()
    mine(a.weights, a.out, a.videos, a.scan, a.resolution)
