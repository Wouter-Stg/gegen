"""Tracking from the motion + ground check saved during detection gives the same tracks as decoding the video."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from gegen.track import frames, new_cmc, on_ground, pitch_green, track

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/up_d5609bc6ded6")
meta = json.loads((run / "meta.json").read_text())
dets = pd.read_parquet(run / "detections.parquet")
video, fps, stride = meta["video"], meta["fps"], meta["stride"]
old = track(video, dets, fps, stride)

lo, cmc, motion = pitch_green(video, dets[(dets.kind == "player") & (dets.conf >= 0.35)]), new_cmc(), []
dets = dets.assign(ground=False)
for i, f in frames(video, stride):   # what detect() now does per frame
    motion.append(cmc.estimate(f))
    m = (dets.frame == i) & (dets.kind == "player")
    dets.loc[m, "ground"] = [on_ground(f, r.x0, r.x1, r.y1, lo) for r in dets[m].itertuples()]
new = track(video, dets, fps, stride, motion=np.array(motion, dtype=np.float32))

assert len(old) == len(new), (len(old), len(new))
assert (old[["frame", "x0", "y0", "id"]].values == new[["frame", "x0", "y0", "id"]].values).all()
print("ok", len(old), "tracked rows,", old.id.nunique(), "tracks")
