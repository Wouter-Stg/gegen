"""Re-calibrate one match from pitch points the user set in the dashboard, then refresh it in the database.

Usage: python -m gegen.recalibrate MATCH_ID   (started in the background by the API; progress in RUN/calib_job.json)

The heavy part (following the camera through the whole video) runs on the GPU machine when GEGEN_REMOTE names its
SSH host (code, cached detections and the points are copied there, the video too if it's missing, results come back).
Otherwise it runs here with GEGEN_CALIB_WORKERS processes (default 2: laptops run out of memory with more).
Keeps the previous calibration as camera_prev.parquet and puts it back if anything fails.
"""
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np

from . import db

REMOTE = os.environ.get("GEGEN_REMOTE", "")              # e.g. "gpu" (an SSH host with a Windows checkout of gegen)
REMOTE_DIR = os.environ.get("GEGEN_REMOTE_DIR", "football")
REMOTE_PY = os.environ.get("GEGEN_REMOTE_PY", r".venv\Scripts\python")
INPUTS = ("detections.parquet", "players_tracked.parquet", "meta.json", "landmarks.json")
OUTPUTS = ("camera.parquet", "camera_C.npy", "pitch.json", "tracks.parquet", "events.csv", "shots.csv", "stats.json")


def _job(run, **kw):
    (run / "calib_job.json").write_text(json.dumps(dict(kw, pid=os.getpid(), updated=time.strftime("%Y-%m-%dT%H:%M:%S"))))


def light_dark(stats):
    """(light team name, dark team name) from the kit colours the pipeline stored."""
    lum = [cv2.cvtColor(np.uint8([[[int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)]]]), cv2.COLOR_BGR2Lab)[0, 0, 0]
           for h in stats["team_colors"]]
    names = stats["team_names"]
    return names[int(np.argmax(lum))], names[int(np.argmin(lum))]


def _ssh(cmd, log, check=True):
    r = subprocess.run(["ssh", REMOTE, cmd], stdout=log, stderr=subprocess.STDOUT)
    if check and r.returncode != 0:
        raise RuntimeError(f"remote command failed ({r.returncode})")
    return r.returncode


def _scp(src, dst, log):
    for _ in range(3):   # the link to the GPU machine sometimes drops a transfer
        if subprocess.run(["scp", "-q", src, dst], stdout=log, stderr=subprocess.STDOUT).returncode == 0:
            return
        time.sleep(3)
    raise RuntimeError(f"copy failed: {src} -> {dst}")


def run_remote(run, video, pitch, light, dark, log):
    rel = run.resolve().relative_to(db.ROOT)
    rvid = Path(video).resolve().relative_to(db.ROOT)
    win = lambda p: str(p).replace("/", "\\")
    # current code
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(db.ROOT / "gegen", arcname="gegen", filter=lambda ti: None if "__pycache__" in ti.name else ti)
    tmp = run / "gegen_code.tar"
    tmp.write_bytes(buf.getvalue())
    _scp(str(tmp), f"{REMOTE}:{REMOTE_DIR}/gegen_code.tar", log)
    tmp.unlink()
    _ssh(f"cd {REMOTE_DIR} && tar xf gegen_code.tar && del gegen_code.tar && (if not exist {win(rel)} mkdir {win(rel)}) "
         f"&& (if exist {win(rel)}\\camera.parquet del {win(rel)}\\camera.parquet)", log)
    for f in INPUTS:
        if (run / f).exists():
            _scp(str(run / f), f"{REMOTE}:{REMOTE_DIR}/{rel.as_posix()}/{f}", log)
    if _ssh(f"cd {REMOTE_DIR} && if exist {win(rvid)} (exit 0) else (exit 1)", log, check=False) != 0:
        _job(run, state="running", step="sending the video to the GPU machine")
        _ssh(f"cd {REMOTE_DIR} && if not exist {win(rvid.parent)} mkdir {win(rvid.parent)}", log)
        _scp(str(video), f"{REMOTE}:{REMOTE_DIR}/{rvid.as_posix()}", log)
    _job(run, state="running", step="calibrating on the GPU machine (follows the camera through the whole video; can take a while)")
    _ssh(f'cd {REMOTE_DIR} && set PYTHONUTF8=1&& set GEGEN_PITCH={pitch}&& {REMOTE_PY} -m gegen.run {win(rvid)} --out {win(rel)} '
         f'--landmarks {win(rel)}\\landmarks.json --no-video --light-team "{light}" --dark-team "{dark}"', log)
    _job(run, state="running", step="copying the results back")
    for f in OUTPUTS:
        _scp(f"{REMOTE}:{REMOTE_DIR}/{rel.as_posix()}/{f}", str(run / f), log)


def run_local(run, video, pitch, light, dark, log):
    env = dict(os.environ, GEGEN_PITCH=pitch, GEGEN_CALIB_WORKERS=os.environ.get("GEGEN_CALIB_WORKERS", "2"))
    r = subprocess.run([sys.executable, "-m", "gegen.run", str(video), "--out", str(run), "--landmarks", str(run / "landmarks.json"),
                        "--no-video", "--light-team", light, "--dark-team", dark], cwd=db.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"the pipeline stopped (exit {r.returncode})")


def main(match_id):
    from sqlalchemy.orm import Session
    with Session(db.engine) as s:
        m = s.get(db.Match, match_id)
        run, video, title, played_on = Path(m.run_dir), m.video, m.title, m.played_on
    pitch = json.loads((run / "landmarks.json").read_text()).get("pitch", "105x68")
    pitch = "105x68" if pitch == "auto" else pitch   # auto: run.py measures the size from the spots (anysize.from_clicks)
    where = f"on the GPU machine ({REMOTE})" if REMOTE else "on this computer"
    _job(run, state="running", step=f"starting {where}")
    cam, prev = run / "camera.parquet", run / "camera_prev.parquet"
    if cam.exists():
        cam.replace(prev)
        (run / "camera_C.npy").unlink(missing_ok=True)
    light, dark = light_dark(json.loads((run / "stats.json").read_text()))
    try:
        with open(run / "calib_job.log", "w") as log:
            if REMOTE:
                run_remote(run, video, pitch, light, dark, log)
            else:
                _job(run, state="running", step="calibrating on this computer (follows the camera through the whole video; can take a while)")
                run_local(run, video, pitch, light, dark, log)
        if not cam.exists():
            raise RuntimeError("no calibration came out")
    except Exception as e:
        if prev.exists() and not cam.exists():
            prev.replace(cam)
        _job(run, state="failed", step=f"{e}; details in calib_job.log")
        return 1
    _job(run, state="running", step="updating the dashboard")
    os.environ["GEGEN_PITCH"] = pitch
    db.import_run(run, title, light, dark, played_on)
    import pandas as pd
    from .pitch import RELOC_COST
    _job(run, state="done", step="finished", lost_share=round(float((pd.read_parquet(cam).cost > RELOC_COST).mean()), 3))
    prev.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
