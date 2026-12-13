"""Drop camera moments that are probably wrong, instead of showing them (early stage: fewer frames, all trustworthy).

A camera that stays in one place pans smoothly. For each moment, project a grid of pitch points with that moment's
camera and with the median camera of its neighbours (+-WINDOW_S); if they differ by more than MAX_JUMP_PX, the
moment is a jump the real camera didn't make: marked lost (cost 99). Short isolated islands of mapped moments
between lost stretches are dropped too.
Usage: python -m gegen.cam_clean RUN_DIR   (rewrites RUN/camera.parquet; keeps the original as camera_raw.parquet)"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import pitch as P

WINDOW_S = 1.0
MAX_JUMP_PX = 60.0
MIN_ISLAND_S = 2.0


def main():
    run = Path(sys.argv[1])
    raw = run / "camera_raw.parquet"
    if not raw.exists():
        shutil.copy(run / "camera.parquet", raw)
    cam = pd.read_parquet(raw).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    pz = json.load(open(run / "pitch.json"))
    c = P.Camera(np.load(run / "camera_C.npy"))
    grid = np.array([[x, y] for x in np.linspace(0, pz["L"], 7) for y in np.linspace(0, pz["W"], 5)])
    prm = cam[["rx", "ry", "rz", "f"]].values.astype(float)
    good = (cam.cost <= P.RELOC_COST).values
    t = cam.t.values
    proj = np.full((len(cam), len(grid), 2), np.nan)
    for i in np.flatnonzero(good):
        uv, ok = c.project(prm[i], grid)
        uv[~ok] = np.nan
        proj[i] = uv
    jump = np.zeros(len(cam), bool)
    for i in np.flatnonzero(good):
        nb = np.flatnonzero(good & (np.abs(t - t[i]) <= WINDOW_S))
        nb = nb[nb != i]
        if len(nb) < 2:
            continue
        ref = np.nanmedian(proj[nb], axis=0)
        d = np.linalg.norm(proj[i] - ref, axis=1)
        vis = np.isfinite(d) & (np.abs(ref[:, 0] - 960) < 1500) & (np.abs(ref[:, 1] - 540) < 900)
        if vis.sum() >= 4 and np.median(d[vis]) > MAX_JUMP_PX:
            jump[i] = True
    good2 = good & ~jump
    # drop short islands
    island = np.zeros(len(cam), bool)
    i = 0
    while i < len(cam):
        if good2[i]:
            j = i
            while j + 1 < len(cam) and good2[j + 1]:
                j += 1
            if t[j] - t[i] < MIN_ISLAND_S:
                island[i:j + 1] = True
            i = j + 1
        else:
            i += 1
    good3 = good2 & ~island
    cam.loc[~good3 & good, "cost"] = 99.0
    cam.to_parquet(run / "camera.parquet")
    print(f"{run.name}: mapped {good.mean():.1%} -> {good3.mean():.1%} (jumps {jump.sum()}, short islands {island.sum()})", flush=True)


if __name__ == "__main__":
    main()
