"""Ball labels on the user's own (Veo) matches, to fine-tune the ball detector on that footage.

prepare: frames spread over each match (from the cached detection frames), each with gegen's current guess (the
         ball path's pick, else the most confident candidate). Two thirds where the path picked a ball, one third
         where it didn't (the hard cases). Stored in data/labels/ball_labels.json; the dashboard's labelling page
         (#/label) shows them and saves the user's answer: a ball box, or "none".
add-mined: frames picked by gegen.ball_mine (any video, imported or not) join the list; their pictures are kept in
         data/labels/ball_frames and they carry the detector's player boxes. Frames within 1 s of one already
         labelled from the same video are skipped.
export:  COCO dataset (classes football=0, player=1 as data/ft): the labelled ball, plus players from the current
         detector's confident boxes (so a fine-tune keeps finding players). Every 5th labelled frame of each match
         (in time order) goes to test/: held out, never trained on, for comparing detectors.

Usage: python -m gegen.ball_label prepare 23 24 25 26 [--per-match 125]
       python -m gegen.ball_label add-mined MINE_DIR
       python -m gegen.ball_label export OUT_DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import db

LABELS = db.ROOT / "data" / "labels" / "ball_labels.json"
FRAMES = LABELS.parent / "ball_frames"   # pictures of mined frames
PLAYER_CONF = 0.5   # current detector's player boxes kept as labels


def load():
    return json.loads(LABELS.read_text()) if LABELS.exists() else []


def save(items):
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    tmp = LABELS.with_suffix(".tmp")
    tmp.write_text(json.dumps(items))
    tmp.replace(LABELS)


def _box(r):
    return [round(float(r.x0), 1), round(float(r.y0), 1), round(float(r.x1 - r.x0), 1), round(float(r.y1 - r.y0), 1)]


def prepare(match_ids, per_match=125, seed=0):
    from sqlalchemy.orm import Session
    items = load()
    have = {(it["match"], it["frame"]) for it in items}
    rng = np.random.default_rng(seed)
    for mid in match_ids:
        with Session(db.engine) as s:
            m = s.get(db.Match, mid)
            run = Path(m.run_dir)
        dets = pd.read_parquet(run / "detections.parquet")
        tr = pd.read_parquet(run / "tracks.parquet", columns=["frame", "kind", "x0", "y0", "x1", "y1"])
        balls = tr[tr.kind == "ball"].drop_duplicates("frame").set_index("frame")
        cands = dets[dets.kind.isin(["ball_cand", "ball"])].sort_values("conf", ascending=False).drop_duplicates("frame").set_index("frame")
        frames = np.array(sorted(dets.frame.unique()))
        t_of = dets.groupby("frame").t.first()
        with_ball, without = frames[np.isin(frames, balls.index)], frames[~np.isin(frames, balls.index)]
        n_b = min(len(with_ball), round(per_match * 2 / 3)); n_n = min(len(without), per_match - n_b)
        pick = np.r_[rng.choice(with_ball, n_b, replace=False), rng.choice(without, n_n, replace=False)]
        for f in sorted(pick):
            if (mid, int(f)) in have:
                continue
            g = balls.loc[f] if f in balls.index else cands.loc[f] if f in cands.index else None
            items.append(dict(match=mid, frame=int(f), t=round(float(t_of[f]), 3), guess=_box(g) if g is not None else None, label=None))
    save(items)
    return items


def add_mined(folder):
    import shutil
    import cv2
    from sqlalchemy.orm import Session
    folder = Path(folder)
    items = load()
    with Session(db.engine) as s:   # the video behind each imported match, to skip frames already labelled
        stem = {it["match"]: Path(s.get(db.Match, it["match"]).video).stem for it in items if isinstance(it["match"], int)}
    have = {}
    for it in items:
        have.setdefault(stem.get(it["match"], it["match"]), []).append(it["t"])
    FRAMES.mkdir(parents=True, exist_ok=True)
    new = []
    for m in json.loads((folder / "mine.json").read_text()):
        if any(abs(m["t"] - t) < 1 for t in have.get(m["video"], [])):
            continue
        img = cv2.imread(str(folder / m["image"]))   # None: not copied over yet
        if img is None or img.shape[:2] != (1080, 1920):   # the label page works in 1920x1080 pixels
            continue
        shutil.copy(folder / m["image"], FRAMES / m["image"])
        new.append(dict(match=m["video"], frame=m["frame"], t=m["t"], guess=m["guess"], label=None, image=m["image"], players=m["players"]))
        have.setdefault(m["video"], []).append(m["t"])
    # re-read just before saving: the user may be labelling meanwhile.
    # shortcut: no file lock, a label saved in the same millisecond could be lost; add one if this runs often
    save(load() + new)
    return len(new)


def _add(coco, split, out, name, img, label, players):
    import cv2
    c = coco[split]
    cv2.imwrite(str(out / split / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    iid = len(c["images"])
    c["images"].append(dict(id=iid, file_name=name, width=img.shape[1], height=img.shape[0]))
    for cat, b in ([(0, label)] if isinstance(label, list) else []) + [(1, p) for p in players]:
        c["annotations"].append(dict(id=len(c["annotations"]), image_id=iid, category_id=cat, bbox=[float(v) for v in b],
                                     area=float(b[2] * b[3]), segmentation=[], iscrowd=0))


def export(out):
    from sqlalchemy.orm import Session
    import cv2
    out = Path(out)
    items = [it for it in load() if it["label"] is not None]
    by_match = {}
    for it in items:
        by_match.setdefault(it["match"], []).append(it)
    split = {}
    for mid, its in by_match.items():
        for k, it in enumerate(sorted(its, key=lambda x: x["t"])):
            split[(mid, it["frame"])] = "test" if k % 5 == 4 else "train"
    coco = {s: dict(images=[], annotations=[], categories=[dict(id=0, name="football", supercategory="ball"),
                                                            dict(id=1, name="player", supercategory="person")]) for s in ("train", "test")}
    for s in coco:
        (out / s).mkdir(parents=True, exist_ok=True)
    for mid, its in by_match.items():
        if isinstance(mid, str):   # mined frames: saved picture and players
            for it in its:
                img = cv2.imread(str(FRAMES / it["image"]))
                _add(coco, split[(mid, it["frame"])], out, f"{mid}_f{it['frame']}.jpg", img, it["label"], it["players"])
            continue
        with Session(db.engine) as ss:
            m = ss.get(db.Match, mid)
            run, video = Path(m.run_dir), m.video
        dets = pd.read_parquet(run / "detections.parquet")
        players = dets[(dets.kind == "player") & (dets.conf >= PLAYER_CONF)]
        cap = cv2.VideoCapture(str(video))
        for it in its:
            cap.set(cv2.CAP_PROP_POS_MSEC, it["t"] * 1000)
            ok, img = cap.read()
            if not ok:
                continue
            s = split[(mid, it["frame"])]
            _add(coco, s, out, f"m{mid}_f{it['frame']}.jpg", img, it["label"], [_box(r) for r in players[players.frame == it["frame"]].itertuples()])
    for s, c in coco.items():
        (out / s / "_annotations.coco.json").write_text(json.dumps(c))
    return {s: len(c["images"]) for s, c in coco.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prepare", "add-mined", "export"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--per-match", type=int, default=125)
    a = ap.parse_args()
    if a.what == "prepare":
        print(len(prepare([int(v) for v in a.args], a.per_match)), "frames to label")
    elif a.what == "add-mined":
        print(add_mined(a.args[0]), "frames added")
    else:
        print(export(a.args[0]))
