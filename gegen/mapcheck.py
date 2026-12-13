"""Precision check of a whole-match map against a known-good per-frame calibration (camera.parquet with h0..h7):
project known pitch points through many frames onto the map; a precise map puts each point in the same place.
Usage: python -m gegen.mapcheck MOSAIC_PREFIX RUN_DIR L W"""
import sys
import numpy as np
import pandas as pd
from .mosaic import SCALE

mos = dict(np.load(sys.argv[1] + ".npz"))
cam = pd.read_parquet(sys.argv[2] + "/camera.parquet").drop_duplicates("t").set_index("t")
L, W = float(sys.argv[3]), float(sys.argv[4])
S = np.diag([SCALE, SCALE, 1.0])
pts = np.array([[L / 2, W / 2, 1], [L / 2, 0, 1], [0, 0, 1], [L, 0, 1], [16.5, W / 2, 1], [L - 16.5, W / 2, 1]], float)
proj = []
for i in range(0, len(mos["t"]), max(1, len(mos["t"]) // 60)):
    tt = cam.index[np.abs(cam.index - mos["t"][i]).argmin()]
    if abs(tt - mos["t"][i]) > 0.5 or cam.loc[tt, "cost"] > 7:
        continue
    Hc = np.r_[cam.loc[tt, [f"h{k}" for k in range(8)]].values.astype(float), 1].reshape(3, 3)
    q = pts @ (mos["T"] @ mos["H"][i] @ S @ Hc).T
    proj.append(q[:, :2] / q[:, 2:])
proj = np.array(proj)
spread = np.median(np.linalg.norm(proj - np.median(proj, 0), axis=2), axis=0)
print(f"{len(proj)} frames; spread of known points on the map (half-res px): " + ", ".join(f"{s:.1f}" for s in spread)
      + f" | median {np.median(spread):.1f}")
