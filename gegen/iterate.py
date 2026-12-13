"""Fast experiment loop: re-run the analysis on both benchmark matches from cached tracks and score each.

Usage: python -m gegen.iterate [--rebuild] [--only sf|bk]
Default (~1-2 min): events, goals, possession, shots from runs/X/tracks.parquet. Use for changes in events.py,
goals.py, the possession / pass rules.
--rebuild (~5 min): also redo ball path, teams, keepers, roles from the cached detections and player tracks.
Use for changes in ball.py, roles.py, team assignment.
No GPU, no video decoding, no report or videos. Results go to .scratch/gegen_iter/<match>/, never to runs/.
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MATCHES = {   # run dir, StatsBomb events, light kit, dark kit
    "sf": ("runs/bench_fast", "data/bench/events_3942752.json", "France", "Spain"),
    "bk": ("runs/bk", "data/bench2/events_3869253.json", "Brazil", "South Korea"),
}
SCRATCH = Path(__file__).resolve().parent.parent / ".scratch" / "gegen_iter"   # on disk: /tmp is RAM on this machine


def one(key, rebuild, out=None, save=False):
    from . import report as R
    from .run import analyse, build_tracks
    run, events, light, dark = MATCHES[key]
    run, out = ROOT / run, Path(out or SCRATCH / key)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cam_df, C = pd.read_parquet(run / "camera.parquet"), np.load(run / "camera_C.npy")
    if rebuild:
        df, centers = build_tracks(pd.read_parquet(run / "detections.parquet"), pd.read_parquet(run / "players_tracked.parquet"), cam_df, C)
        colors = [R.lab_to_hex(c) for c in centers]
        df.to_parquet(out / "tracks.parquet")   # scratch copy for gegen.bench_players
        if save:   # new cached baseline for the fast loop (previous one kept as tracks_prev.parquet)
            (run / "tracks.parquet").replace(run / "tracks_prev.parquet")
            df.to_parquet(run / "tracks.parquet")
    else:
        df = pd.read_parquet(run / "tracks.parquet")
        colors = json.loads((run / "stats.json").read_text())["team_colors"]
    analyse(df, cam_df, C, colors, out, light, dark)
    score = subprocess.run([sys.executable, "-m", "gegen.benchmark", str(out), str(ROOT / events), "--quiet",
                            "--light", light, "--dark", dark], capture_output=True, text=True, cwd=ROOT)
    return f"{key} ({time.time() - t0:.0f}s): {score.stdout.strip() or score.stderr.strip()[-500:]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="also redo ball path, teams, roles (ball.py / roles.py changes)")
    ap.add_argument("--only", choices=list(MATCHES), action="append")
    ap.add_argument("--save", action="store_true", help="with --rebuild: store the rebuilt tracks as the new runs/X/tracks.parquet")
    a = ap.parse_args()
    keys = a.only or list(MATCHES)
    t0 = time.time()
    with ProcessPoolExecutor(len(keys)) as ex:
        for line in ex.map(one, keys, [a.rebuild] * len(keys), [None] * len(keys), [a.save and a.rebuild] * len(keys)):
            print(line, flush=True)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
