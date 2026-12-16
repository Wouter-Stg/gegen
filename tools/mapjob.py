"""Re-run the later stages of one match after its camera / pitch files changed: mapjob.py MATCH_ID|RUN_DIR STEP...
Steps, in order: anchor (gegen.run with LANDMARKS=landmarks.json as the pitch points), build / save (gegen.panofit),
stats (events and stats from the run's camera files), people (tactical board), review (review video), import (database).
Run from the Gegen folder (or set GEGEN_HOME). Back up data/gegen.db first. Log: RUN/mapjob.log."""
import json, os, subprocess, sys, time
root = os.environ.get("GEGEN_HOME", os.getcwd()); os.chdir(root); sys.path.insert(0, root)
from pathlib import Path
from gegen import db
from sqlalchemy.orm import Session

# MATCH_ID, or RUN_DIR plus env TITLE / PLAYED / LIGHT / DARK for a run not imported yet
arg, steps = sys.argv[1], sys.argv[2:]
if arg.isdigit():
    mid = int(arg)
    with Session(db.engine) as s:
        m = s.get(db.Match, mid); run, video, title, played_on = Path(m.run_dir), m.video, m.title, m.played_on
else:
    mid, run = None, Path(arg).resolve()
    video = json.loads((run / "meta.json").read_text())["video"]
    title, played_on = os.environ["TITLE"], os.environ.get("PLAYED")
py = sys.executable
log = open(run / "mapjob.log", "a")
def say(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(msg, flush=True); log.write(msg + "\n"); log.flush()
def sh(*args, env=None):
    say("$", *args)
    r = subprocess.run([py, *args], cwd=root, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, **(env or {})))
    if r.returncode:
        say("FAILED", r.returncode); sys.exit(r.returncode)
from gegen.recalibrate import light_dark
light, dark = (os.environ["LIGHT"], os.environ["DARK"]) if "LIGHT" in os.environ else light_dark(json.loads((run / "stats.json").read_text()))
say("match", mid, run, video, "light", light, "dark", dark)
for step in steps:
    if step == "anchor":   # pitch points (landmarks.json) -> camera followed from them
        lm = Path(os.environ["LANDMARKS"]).resolve()
        for f in ("camera.parquet", "camera_C.npy"):
            (run / f).unlink(missing_ok=True)
        sh("-m", "gegen.run", video, "--out", str(run), "--landmarks", str(lm), "--calib-mode", "camera",
           "--no-video", "--light-team", light, "--dark-team", dark)
    elif step == "build":
        sh("-m", "gegen.panofit", str(mid), "build")
        say("panofit job", (run / "pitchmap_job.json").read_text())
    elif step == "save":
        sh("-m", "gegen.panofit", str(mid), "save")
        say("panofit job", (run / "pitchmap_job.json").read_text())
    elif step == "stats":   # events and stats again from the camera files already in the run
        sh("-m", "gegen.run", video, "--out", str(run), "--no-video", "--light-team", light, "--dark-team", dark)
    elif step == "people":
        sh("-m", "gegen.people", str(run), video)
    elif step == "review":
        sh("-m", "gegen.review", str(run))
    elif step == "import":
        mid = db.import_run(run, title, light, dark, played_on); say("imported", mid)
say("done", steps)
