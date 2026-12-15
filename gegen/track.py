"""Stages 1-2.

detect(): RF-DETR on every Nth frame → raw detections + shirt colour (slow, GPU; cached as detections.parquet).
track():  BoT-SORT with camera-motion compensation over the cached detections (fast; re-run freely).
"""
import cv2
import numpy as np
import pandas as pd
import supervision as sv
from tqdm import tqdm

PERSON, BALL = 1, 37  # COCO ids as used by rfdetr
GREEN_LO, GREEN_HI = (30, 40, 40), (90, 255, 255)


def on_grass(frame, x, y, lo=GREEN_LO, half_w=6, share=0.4):
    """True if the pixels just below (x, y) are mostly pitch green."""
    h, w = frame.shape[:2]
    top = y if half_w == 6 else y - 4
    patch = frame[max(0, top):min(h, y + 8 if half_w == 6 else y + 12), max(0, x - half_w):min(w, x + half_w)]
    if patch.size == 0:
        return False
    return cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), lo, GREEN_HI).mean() > 255 * share


DEFAULT_OK = 0.7   # share of confident players whose ground passes the default band, above which it is kept


def pitch_green(video, dets, n=40):
    """Lower HSV bound of "pitch green" for this video, learned from the ground under confident players.
    Pitches differ: floodlit 3G at night is far less saturated (median S ~33) than grass by day (~160), and sunny
    or dry grass is yellower (hue ~26) than the default band starts (30). The default bound is only ever widened."""
    d = dets[(dets.kind == "player") & (dets.conf > 0.6)]
    cap, px = cv2.VideoCapture(str(video)), []
    for fr in d.frame.unique()[np.linspace(0, d.frame.nunique() - 1, min(n, d.frame.nunique())).astype(int)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr))
        ok, f = cap.read()
        if not ok:
            continue
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        for r in d[d.frame == fr].itertuples():
            x, y = int((r.x0 + r.x1) / 2), int(r.y1)
            p = hsv[y:y + 8, max(0, x - 6):x + 6].reshape(-1, 3)
            if len(p):
                px.append(np.median(p, 0))
    cap.release()
    if len(px) < 50:
        return GREEN_LO
    px = np.array(px)
    ok = ((px >= GREEN_LO) & (px <= GREEN_HI)).all(1).mean()
    if ok >= DEFAULT_OK:   # the default band fits this pitch: keep it (benchmarks unchanged)
        return GREEN_LO
    h, s, v = np.median(px, 0)
    return (int(min(GREEN_LO[0], h - 10)), int(np.clip(0.4 * s, 12, GREEN_LO[1])), int(np.clip(0.4 * v, 20, GREEN_LO[2])))


def torso_color(frame, box):
    """Mean Lab colour of the shirt area, ignoring grass pixels."""
    x0, y0, x1, y1 = box.astype(int)
    h, w = y1 - y0, x1 - x0
    crop = frame[y0 + int(h * 0.2):y0 + int(h * 0.5), x0 + int(w * 0.25):x1 - int(w * 0.25)]
    if crop.size == 0:
        return (np.nan,) * 3
    keep = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), GREEN_LO, GREEN_HI) == 0
    if keep.sum() < 5:
        return (np.nan,) * 3
    return tuple(cv2.cvtColor(crop, cv2.COLOR_BGR2Lab)[keep].mean(axis=0))


def frames(video, stride):
    """Yield (index, frame) for every `stride`-th frame, decoding sequentially (seeking is slow)."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in tqdm(range(total), unit="f", mininterval=5):
        if not cap.grab():
            break
        if i % stride == 0:
            yield i, cap.retrieve()[1]
    cap.release()


def detect(video, stride=2, batch=4, person_min=0.2, ball_min=0.1, max_balls=5, resolution=None, weights=None, fast=False):
    """Store generously (low thresholds, all ball candidates, grass flag) so later stages can be tuned
    from the cache without re-running the GPU."""
    from rfdetr import RFDETRMedium
    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
    kw = {k: v for k, v in dict(resolution=resolution, pretrain_weights=weights).items() if v}
    model = RFDETRMedium(**kw)
    predict = model.predict
    import torch
    fast = fast and torch.cuda.is_available()   # half precision is a GPU speed-up only
    if fast:   # half precision, compiled for a fixed batch: ~10x faster detection on an RTX 3060 Ti, same boxes (99.9%)
        predict = model.inference(batch_size=batch, dtype=torch.float16).predict
    # fine-tuned football model (classes football=0, player=1) vs. generic COCO (person=1, sports ball=37)
    ball_id, person_id = (0, 1) if weights else (BALL, PERSON)
    rows, buf = [], []

    def flush():
        imgs = [f[:, :, ::-1].copy() for _, f in buf]
        n = len(imgs)
        imgs += [imgs[-1]] * (batch - n) if fast else []   # compiled batch size is fixed: pad the last batch
        dets = predict(imgs, threshold=min(person_min, ball_min))
        dets = (dets if isinstance(dets, list) else [dets])[:n]
        for (i, f), d in zip(buf, dets):
            balls = d[d.class_id == ball_id]
            for k in np.argsort(-balls.confidence)[:max_balls]:
                x0, y0, x1, y1 = balls.xyxy[k]
                rows.append(dict(frame=i, kind="ball_cand", conf=balls.confidence[k], x0=x0, y0=y0, x1=x1, y1=y1))
            people = d[(d.class_id == person_id) & (d.confidence >= person_min)]
            for box, conf in zip(people.xyxy, people.confidence):
                L, A, B = torso_color(f, box)
                rows.append(dict(frame=i, kind="player", conf=conf, x0=box[0], y0=box[1], x1=box[2], y1=box[3],
                                 L=L, A=A, B=B, grass=on_grass(f, int((box[0] + box[2]) / 2), int(box[3]))))
        buf.clear()

    for i, f in frames(video, stride):
        buf.append((i, f))
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    df = pd.DataFrame(rows)
    df["t"] = df.frame / fps
    return df, fps


def track(video, dets, fps, stride, person_conf=0.35):
    """BoT-SORT over cached player detections. Decodes frames again only for camera-motion compensation.
    Returns tracked players only (balls are handled by ball.path)."""
    from trackers import BoTSORTTracker
    tracker = BoTSORTTracker(frame_rate=fps / stride, lost_track_buffer=round(3 * fps / stride),
                             track_activation_threshold=0.4, high_conf_det_threshold=0.5)
    players = dets[(dets.kind == "player") & (dets.conf >= person_conf)].reset_index(drop=True)
    lo = pitch_green(video, players)
    print(f"pitch colour: lower HSV bound {lo}")
    by_frame = dict(tuple(players.groupby("frame")))
    ids = np.full(len(players), -1)
    for i, f in frames(video, stride):
        g = by_frame.get(i)
        if g is not None:   # on the pitch, judged against this video's own green
            # floodlit pitches: each player stands on their own dark shadow, so look at a patch as wide as the player
            kw = {} if lo[1] >= GREEN_LO[1] else lambda r: dict(half_w=max(6, int(r.x1 - r.x0)), share=0.25)
            g = g[[on_grass(f, int((r.x0 + r.x1) / 2), int(r.y1), lo, **(kw(r) if kw else {})) for r in g.itertuples()]]
        if g is None or g.empty:
            d = sv.Detections.empty()
            d.data["row"] = np.array([], dtype=int)
        else:
            d = sv.Detections(xyxy=g[["x0", "y0", "x1", "y1"]].values.astype(float), confidence=g.conf.values,
                              class_id=np.full(len(g), PERSON), data={"row": g.index.values})
        out = tracker.update(d, f)
        if len(out):
            keep = out.tracker_id >= 0
            ids[out.data["row"][keep]] = out.tracker_id[keep]
    players["id"] = ids
    players = players[players.id >= 0].copy()
    players["x"] = (players.x0 + players.x1) / 2
    players["y"] = players.y1
    return players.reset_index(drop=True)
