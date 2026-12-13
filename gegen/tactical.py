"""Top-down tactical view video: the match from above, for analysts.

Usage: python -m gegen.tactical RUN_DIR [--from-s 0 --to-s 600] [--out tactical.mp4]
Needs a calibrated run (tracks.parquet with px, py). Shows players (team colour, role number), ball, short trails,
each team's outline (compactness) and last defensive line, possession share and clock.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

from .pitch import LINES, L, W
from .render import hex_bgr

SCALE = 11          # px per metre -> 1155 x 748 pitch
PAD = 40
TRAIL_S = 2.0
GHOST_S = 10.0      # keep showing an off-camera player at his last known spot (faded) for this long


def _base():
    w, h = int(L * SCALE) + 2 * PAD, int(W * SCALE) + 2 * PAD + 50
    img = np.full((h, w, 3), (38, 105, 48), np.uint8)
    for i in range(0, int(L), 7):   # mowing stripes
        if (i // 7) % 2:
            cv2.rectangle(img, (PAD + int(i * SCALE), PAD), (PAD + int(min(i + 7, L) * SCALE), PAD + int(W * SCALE)), (42, 115, 53), -1)
    for pl in LINES:
        cv2.polylines(img, [np.round(pl * SCALE + PAD).astype(np.int32)], False, (230, 230, 230), 2, cv2.LINE_AA)
    return img


def _pt(x, y):
    return int(PAD + x * SCALE), int(PAD + y * SCALE)


def render(run, out, t0=0.0, t1=None, fps_out=15):
    df = pd.read_parquet(run / "tracks.parquet")
    if "px" not in df:
        raise SystemExit("run is not calibrated: re-run gegen.run with --landmarks")
    stats = json.loads((run / "stats.json").read_text())
    colors = [hex_bgr(c) for c in stats["team_colors"]]
    df = df[df.px.notna() & (df.t >= t0) & ((df.t <= t1) if t1 else True)]
    df = df[(df.px > -5) & (df.px < L + 5) & (df.py > -5) & (df.py < W + 5)]
    from .events import possession_by_shape
    poss = possession_by_shape(pd.read_parquet(run / "tracks.parquet"))
    base = _base()
    h, w = base.shape[:2]
    raw = run / "tactical_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
    frames = sorted(df.frame.unique())
    by = dict(tuple(df.groupby("frame")))
    hist = []          # recent frames for trails
    last = {}          # (team, role) -> (t, x, y): last seen position, for off-camera players
    for fr in frames:
        g = by[fr]
        t = g.t.iloc[0]
        img = base.copy()
        ov = base.copy()   # translucent layer (team areas, off-camera players): blended once per frame
        hist = [x for x in hist if t - x[0] <= TRAIL_S] + [(t, g)]
        pl = g[(g.kind == "player") & (g.team >= 0)]
        hulls = []
        for team in (0, 1):
            q = pl[(pl.team == team) & ~pl.get("keeper", False)]
            if len(q) >= 3:   # team outline = how compact the block is
                hull = cv2.convexHull(np.array([_pt(x, y) for x, y in zip(q.px, q.py)], np.int32))
                cv2.fillPoly(ov, [hull], colors[team])
                hulls.append((hull, colors[team]))
        for _, g2 in hist[:-1]:   # trails
            for r in g2[(g2.kind == "player") & (g2.team >= 0)].itertuples():
                cv2.circle(img, _pt(r.px, r.py), 2, colors[r.team], -1)
        seen = set()
        for r in pl.itertuples():
            role = getattr(r, "role_frame", getattr(r, "role", -1))
            if role >= 0:
                last[(r.team, role)] = (t, r.px, r.py)
                seen.add((r.team, role))
        ghosts = [(team, x, y) for (team, role), (ts, x, y) in last.items() if (team, role) not in seen and t - ts <= GHOST_S]
        for team, x, y in ghosts:
            cv2.circle(ov, _pt(x, y), 9, colors[team], -1, cv2.LINE_AA)
        img = cv2.addWeighted(ov, 0.2, img, 0.8, 0)
        for hull, c in hulls:
            cv2.polylines(img, [hull], True, c, 1, cv2.LINE_AA)
        for team, x, y in ghosts:
            cv2.circle(img, _pt(x, y), 9, colors[team], 1, cv2.LINE_AA)
        for r in pl.itertuples():
            c = _pt(r.px, r.py)
            cv2.circle(img, c, 9, colors[r.team], -1, cv2.LINE_AA)
            cv2.circle(img, c, 9, (20, 20, 20), 1, cv2.LINE_AA)
            role = getattr(r, "role_frame", getattr(r, "role", -1))
            if role >= 0:
                lab = "GK" if role == 10 else str(role + 1)
                cv2.putText(img, lab, (c[0] - 6, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (15, 15, 15), 1, cv2.LINE_AA)
        b = g[g.kind == "ball"]
        if len(b):
            c = _pt(b.px.iloc[0], b.py.iloc[0])
            cv2.circle(img, c, 6, (0, 230, 255), -1, cv2.LINE_AA)
            cv2.circle(img, c, 6, (0, 0, 0), 1, cv2.LINE_AA)
        # possession share so far + clock
        done = poss[poss.t0 <= t]
        secs = (done.t1.clip(upper=t) - done.t0).clip(lower=0).groupby(done.team).sum().reindex([0, 1], fill_value=0)
        a = secs[0] / secs.sum() if secs.sum() else 0.5
        y = h - 35
        cv2.rectangle(img, (PAD, y), (PAD + int(300 * a), y + 18), colors[0], -1)
        cv2.rectangle(img, (PAD + int(300 * a), y), (PAD + 300, y + 18), colors[1], -1)
        cv2.putText(img, f"possession {100 * a:.0f}% - {100 * (1 - a):.0f}%     {int(t // 60):02d}:{int(t % 60):02d}",
                    (PAD + 315, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
        vw.write(img)
    vw.release()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264",
                    "-preset", "fast", "-crf", "24", "-pix_fmt", "yuv420p", str(out)], check=True)
    raw.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--from-s", type=float, default=0)
    ap.add_argument("--to-s", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.run / "tactical.mp4"
    render(a.run, out, a.from_s, a.to_s)
    print(f"tactical view: {out}")


if __name__ == "__main__":
    main()
