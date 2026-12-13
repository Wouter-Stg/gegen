"""Pitch labels made straight on video frames (training data for the pitch keypoint model).

prepare: video frames of every stitched pitch (data/pitches) that has a pitch through it (the user's confirmed dots,
  else the automatic guess), each with that pitch drawn through the frame's camera snapped onto the paint
  (gegen.kp_clean.snap). Rounds of a few frames per pitch, so the page has every pitch early. Writes
  OUT/<pitch>_<t*10>.jpg (1920x1080) + .json {pitch, t, q, H (pitch metres -> 960x540 px), share}.
The page (/#/frames) shows the drawn pitch; the user drags it onto the lines, or skips. Answers: OUT/labels.json.
export: the accepted frames as kp_train folders (960x540 jpg + {kp, exists, q}).

Usage: python -m gegen.frame_label prepare [--per-round 10] [--rounds 12]
       python -m gegen.frame_label export OUT_DIR
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import db
from . import kp_clean as KC
from . import pitchlabel as PL
from .kp_synth import keypoints_world, lines_world

OUT = db.ROOT / "data" / "labels" / "pitch_frames"
LABELS = OUT / "labels.json"
EVERY = 2.0      # s between candidate frames
OFFSET = 1.0     # half-way between the times gegen.pitchlabel export already used


def load():
    return json.loads(LABELS.read_text()) if LABELS.exists() else {}


def save_label(stem, value):
    labs = load()   # re-read right before writing: the page and an export may both write
    labs[stem] = value
    tmp = LABELS.with_suffix(".tmp"); tmp.write_text(json.dumps(labs)); tmp.replace(LABELS)


def _pitch(name, lab):
    """(world->ray homography, template q) for a pitch: the user's confirmed dots, else the automatic guess."""
    if lab.get("bad"):
        return None
    if lab.get("confirmed"):
        f = PL.trusted_fit(name, lab)
    else:
        a = PL.DIR / name / "auto.json"
        f = PL.fit(name, json.loads(a.read_text())["points"]) if a.exists() else None
    if f is None:
        return None
    L, W, d2, w2, d1, w1, r = f["marks"]
    q = (L, W, 7.32 * w1 / 18.32, d1, w1, d2, w2, r, 11 * d2 / 16.5, 1, 1)
    Hw = f["H"] / np.sign((f["H"] @ [L / 2, W / 2, 1])[2])   # ground points in front (ray z > 0)
    return Hw, q


def image_h(Hw, R, f):
    """Pitch metres -> 960x540 px for a frame camera (R, f in full-res px)."""
    K = np.array([[f * PL.S, 0, 480], [0, f * PL.S, 270], [0, 0, 1.0]])
    H = K @ R @ Hw
    return H / H[2, 2]


def kp_px(H, q):
    """The 57 keypoints in 960x540 px (-1 where absent, behind the camera or off the frame)."""
    kw = keypoints_world(q)
    has = np.isfinite(kw[:, 0])
    p = np.c_[np.nan_to_num(kw), np.ones(len(kw))] @ H.T
    front = p[:, 2] > 1e-9
    uv = p[:, :2] / np.where(front, p[:, 2], 1)[:, None]
    ok = has & front & KC.inside(uv)
    uv[~ok] = -1
    return uv, has


def prepare(per_round=10, rounds=12, log=print):
    OUT.mkdir(parents=True, exist_ok=True)
    labs = PL.load()
    jobs = []
    for name in PL.pitches():
        d = PL.DIR / name
        if not (d / "pitchmap_camera.parquet").exists() or not (d / "source.json").exists():
            continue
        p = _pitch(name, labs.get(name, {}))
        if p is None:
            continue
        cam = pd.read_parquet(d / "pitchmap_camera.parquet").sort_values("t")
        ts = np.arange(cam.t.min() + OFFSET, cam.t.max(), EVERY)
        ts = np.random.default_rng(len(name)).permutation(ts)   # each round spread over the clip
        jobs.append((name, p, cam, json.loads((d / "source.json").read_text())["video"], ts))
    log(f"{len(jobs)} pitches")
    for rd in range(rounds):
        made = 0
        for name, (Hw, q), cam, video, ts in jobs:
            cap = cv2.VideoCapture(str(video))
            Xl = None
            for t in ts[rd * per_round:(rd + 1) * per_round]:
                stem = f"{name}_{int(round(t * 10)):05d}"
                if (OUT / f"{stem}.json").exists():
                    continue
                row = cam.iloc[(cam.t - t).abs().argmin()]
                if abs(row.t - t) > 0.5:
                    continue
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, img = cap.read()
                if not ok:
                    continue
                if img.shape[:2] != (1080, 1920):
                    img = cv2.resize(img, (1920, 1080))
                if Xl is None:
                    pts = np.concatenate([np.concatenate([np.linspace(a, b, 25) for a, b in zip(l[:-1], l[1:])]) for l in lines_world(q)])
                    Xl = np.c_[pts, np.ones(len(pts))] @ Hw.T
                    Xl /= np.linalg.norm(Xl, axis=1, keepdims=True)
                R0 = cv2.Rodrigues(np.array([row.rx, row.ry, row.rz]))[0]
                dt = KC.dist_to_paint(img)
                s0 = KC.on_share(KC.project(Xl, R0, row.f), dt)
                R1, f1 = KC.snap(Xl, R0, row.f, dt)
                s1 = KC.on_share(KC.project(Xl, R1, f1), dt)
                if not s1 >= s0:
                    R1, f1, s1 = R0, row.f, s0
                H = image_h(Hw, R1, f1)
                if (kp_px(H, q)[0][:, 0] >= 0).sum() < 4:   # (almost) no pitch in view
                    continue
                cv2.imwrite(str(OUT / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
                (OUT / f"{stem}.json").write_text(json.dumps(dict(pitch=name, t=round(float(t), 1), q=np.round(q, 3).tolist(),
                                                                  H=H.tolist(), share=None if s1 != s1 else round(s1, 3))))
                made += 1
            cap.release()
        log(f"round {rd + 1}/{rounds}: {made} frames, {len(list(OUT.glob('*.jpg')))} in all")


PER_PITCH = 3   # frames the page asks for per pitch: variety matters more than count


def items():
    """Prepared frames, oldest first: key, pitch, t, the user's answer status, and pick: PER_PITCH frames per pitch
    spread over its clip (the ones the page asks for)."""
    labs = load()
    js = sorted((p for p in OUT.glob("*.json") if p.name != "labels.json"), key=lambda p: p.stat().st_mtime)
    out = [dict(key=p.stem, pitch=p.stem.rsplit("_", 1)[0], t=int(p.stem.rsplit("_", 1)[1]) / 10,
                status=(labs.get(p.stem) or {}).get("status"), pick=False) for p in js]
    by = {}
    for it in out:
        by.setdefault(it["pitch"], []).append(it)
    for its in by.values():
        its = sorted(its, key=lambda i: i["t"])
        for k in range(PER_PITCH):
            its[min(len(its) - 1, int((k + 0.5) * len(its) / PER_PITCH))]["pick"] = True
    return out


def parts(q):
    """The pitch's markings as separately movable parts {name: polyline in metres} (the page moves one at a time)."""
    L, W, g, d1, w1, d2, w2, r, spot, six, circ = q
    def arc(cx, cy, rr, a0, a1, n=64):
        a = np.linspace(a0, a1, n)
        return np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a)]
    def box(x0, d, w, s):
        return np.array([[x0, W / 2 - w / 2], [x0 + s * d, W / 2 - w / 2], [x0 + s * d, W / 2 + w / 2], [x0, W / 2 + w / 2]])
    out = {"touch_far": np.array([[0, 0], [L, 0]]), "touch_near": np.array([[0, W], [L, W]]),
           "goal_left": np.array([[0, 0], [0, W]]), "goal_right": np.array([[L, 0], [L, W]]),
           "halfway": np.array([[L / 2, 0], [L / 2, W]])}
    if circ:
        out["circle"] = arc(L / 2, W / 2, r, 0, 2 * np.pi, 128)
    for side, x0, s in (("left", 0, 1), ("right", L, -1)):
        out[f"box_{side}"] = box(x0, d2, w2, s)
        if six:
            out[f"six_{side}"] = box(x0, d1, w1, s)
        if circ and spot + r > d2:
            a = np.arccos((d2 - spot) / r)
            out[f"arc_{side}"] = arc(x0 + s * spot, W / 2, r, -a, a) if s == 1 else arc(x0 + s * spot, W / 2, r, np.pi - a, np.pi + a)
    return out


def item(stem):
    """One frame for the page: the pitch's parts and keypoints (metres), the drawn pitch H, the user's answer."""
    m = json.loads((OUT / f"{stem}.json").read_text())
    return dict(key=stem, pitch=m["pitch"], t=m["t"], H=m["H"], share=m.get("share"),
                parts={k: v.round(2).tolist() for k, v in parts(m["q"]).items()},
                kp=np.nan_to_num(keypoints_world(m["q"]), nan=-1e4).round(3).tolist(), label=load().get(stem))


def export(out, log=print):
    """Accepted frames -> OUT/<pitch>/<stem>.jpg (960x540) + .json {kp, exists, q}: gegen.kp_train's format."""
    out = Path(out); n = 0
    for stem, lab in load().items():
        if not lab or lab.get("status") != "good":
            continue
        m = json.loads((OUT / f"{stem}.json").read_text())
        uv, has = kp_px(np.array(lab["H"], float), m["q"])
        if lab.get("kp"):   # the user's dots, part by part (not one pitch-wide H)
            uv = np.array(lab["kp"], float)
            uv[~(has & KC.inside(uv))] = -1
        if (uv[:, 0] >= 0).sum() < 4:
            continue
        d = out / m["pitch"]; d.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(OUT / f"{stem}.jpg"))
        cv2.imwrite(str(d / f"{stem}.jpg"), cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA))
        (d / f"{stem}.json").write_text(json.dumps(dict(kp=uv.round(1).tolist(), exists=has.tolist(), q=np.round(m["q"], 2).tolist())))
        n += 1
    log(f"{n} frames exported to {out}")
    return n


if __name__ == "__main__":
    # self-check: a camera looking straight down at the pitch puts the centre spot in the middle of the frame
    Hw = np.array([[1, 0, -52.5], [0, 1, -34], [0, 0, 50.0]])
    H = image_h(Hw, np.eye(3), 1000.0)
    uv, _ = kp_px(H, (105, 68, 7.32, 5.5, 18.32, 16.5, 40.32, 9.15, 11, 1, 1))
    c = np.c_[52.5, 34, 1] @ H.T
    assert np.allclose(c[0, :2] / c[0, 2], [480, 270]), c
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prepare", "export"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--per-round", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=12)
    a = ap.parse_args()
    if a.what == "prepare":
        prepare(a.per_round, a.rounds)
    else:
        export(a.out)
