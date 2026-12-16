"""Automatic processing of uploaded matches: a queue of jobs, run one at a time by a background worker.

A job is data/jobs/ID.json; its video is in data/uploads/ID/ and its results in runs/up_ID/. Stages run as
subprocesses (the existing pipeline commands); progress comes from their progress counters, from the files each
stage writes when it's done, and from time estimates where neither exists.

Usage: python -m gegen.process work   (started by the API when a job is queued; exits when the queue is empty)
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import db

JOBS = db.ROOT / "data" / "jobs"
UPLOADS = db.ROOT / "data" / "uploads"
WORKER_PID = JOBS / "worker.pid"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}

# key, label, what's happening (shown under the bar), share of the total time on a typical match
STAGES = [
    ("check", "Checking the video", "Reading the file: length, resolution and frame rate.", 0.01),
    ("detect", "Finding players and the ball", "Looking at every other frame for players and the ball. This is the longest step.", 0.46),
    ("track", "Following each player", "Linking detections from frame to frame so each player keeps one track.", 0.14),
    ("pitch", "Mapping the pitch", "Finding the pitch lines and following the camera, so positions can be measured in metres.", 0.16),
    ("stats", "Working out the match", "Teams, possession, passes, shots and goals.", 0.05),
    ("people", "Placing players on the tactical board", "Recognising the same player across the match and placing them on the board.", 0.1),
    ("review", "Drawing the review video", "Drawing what Gegen saw onto the video so you can check it.", 0.07),
    ("import", "Adding the match to your library", "Saving the stats, players and shots.", 0.01),
]
STAGE_KEYS = [s[0] for s in STAGES]
# seconds of work per second of video, for stages that report nothing themselves (rough, CPU laptop)
EST_PER_VIDEO_S = {"pitch": 1.2, "stats": 0.15, "people": 0.5, "review": 0.4, "import": 0.02}


# ---------- job files ----------

def _path(job_id):
    if not re.fullmatch(r"[0-9a-f]{12}", job_id):
        raise ValueError("bad job id")
    return JOBS / f"{job_id}.json"


def load(job_id):
    p = _path(job_id)
    return json.loads(p.read_text()) if p.exists() else None


def save(job):
    job["updated"] = time.time()
    p = _path(job["id"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(job))
    for wait in (0.05, 0.1, 0.2, 0.5, 1, 2, 0):
        try:
            tmp.replace(p)   # readers never see half a file
            return
        except PermissionError:   # Windows: the API is reading the file right now
            if not wait:
                raise
            time.sleep(wait)


def cancel_flag(job_id):
    return _path(job_id).with_suffix(".cancel")


def alive(pid):
    try:
        pid = int(pid)
    except (ValueError, TypeError):
        return False
    if os.name == "nt":   # on Windows os.kill(pid, 0) sends Ctrl+C (which stopped the whole app), it tests nothing
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259   # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def all_jobs():
    JOBS.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(JOBS.glob("*.json")):
        try:
            job = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if job.get("state") == "running" and not alive(job.get("worker_pid")):   # the worker died (reboot, crash)
            job.update(state="failed", error="Processing stopped unexpectedly. Retry to start again.")
            save(job)
        elif job.get("state") == "uploading" and time.time() - job["created"] > 3600:   # the browser went away mid-upload
            job.update(state="failed", error="The upload didn't finish. Upload the video again.")
            save(job)
        out.append(job)
    return sorted(out, key=lambda j: j["created"], reverse=True)


def new_job(filename, title=None, played_on=None):
    job_id = uuid.uuid4().hex[:12]
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)[:80] or "match.mp4"
    if Path(safe).suffix.lower() not in VIDEO_EXT:
        raise ValueError(f"not a video file: {filename}")
    (UPLOADS / job_id).mkdir(parents=True, exist_ok=True)
    JOBS.mkdir(parents=True, exist_ok=True)
    job = dict(id=job_id, state="uploading", created=time.time(), filename=Path(filename).name,
               title=(title or Path(filename).stem.replace("_", " ").strip())[:120], played_on=played_on,
               video=str((UPLOADS / job_id / safe).relative_to(db.ROOT)), run=f"runs/up_{job_id}",
               stages=[dict(key=k, label=l, detail=d, state="pending", progress=0.0) for k, l, d, _ in STAGES],
               stage=None, progress=0.0, eta_s=None, message="Uploading…", error=None, warnings=[], match_id=None, log=[])
    save(job)
    return job


def overall(job):
    w = {k: wt for k, _, _, wt in STAGES}
    done = sum(w[s["key"]] * (1.0 if s["state"] in ("done", "skipped") else s["progress"]) for s in job["stages"])
    return round(min(1.0, done / sum(w.values())), 4)


# ---------- progress parsing ----------

TQDM = re.compile(r"(\d+)/(\d+) \[")


def tqdm_fraction(text):
    """Last 'n/total [' counter in a chunk of tqdm output, as a fraction, or None."""
    m = TQDM.findall(text)
    if not m:
        return None
    n, total = (int(x) for x in m[-1])
    return min(1.0, n / total) if total else None


def estimate(elapsed, expected):
    """Progress for a stage with no counter: rises steadily, never claims to be done."""
    return min(0.95, elapsed / expected * 0.9) if expected > 0 else 0.5


# ---------- the worker ----------

class Cancelled(Exception):
    pass


class Runner:
    def __init__(self, job):
        self.job, self.proc = job, None
        self.root = db.ROOT
        self.run_dir = self.root / job["run"]
        self.video = self.root / job["video"]
        self.duration = 0.0
        self.t_start = time.time()

    # bookkeeping
    def stage(self, key, state, progress=None, message=None):
        for s in self.job["stages"]:
            if s["key"] == key:
                s["state"] = state
                if progress is not None:
                    s["progress"] = round(progress, 4)
                if state == "running" and "started" not in s:
                    s["started"] = time.time()
                if state == "done":
                    s["progress"], s["finished"] = 1.0, time.time()
                if state == "skipped":
                    s["progress"] = 0.0
                    s.pop("finished", None)
        if state == "running":
            self.job["stage"] = key
            self.job["message"] = next(l for k, l, _, _ in STAGES if k == key)
        if message:
            self.job["message"] = message
        self.job["progress"] = overall(self.job)
        el = time.time() - self.t_start
        p = self.job["progress"]
        self.job["eta_s"] = round(el * (1 - p) / p) if p > 0.03 else None
        self.check_cancel()
        save(self.job)

    def log(self, line):
        line = line.strip()
        if line:
            self.job["log"] = (self.job["log"] + [line[:300]])[-40:]

    def check_cancel(self):
        if cancel_flag(self.job["id"]).exists():   # a separate file: the API never writes the job file while it runs
            if self.proc and self.proc.poll() is None:
                if os.name == "nt":
                    # no process groups on Windows: /T also ends the pitch finder's pool workers, which kill() orphaned
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True,
                                   creationflags=0x0800_0000)   # CREATE_NO_WINDOW
                else:
                    os.killpg(self.proc.pid, signal.SIGTERM)
            raise Cancelled()

    def sub(self, args, on_tick, env=None):
        """Run a pipeline command; call on_tick(output_chunk, elapsed) about once a second."""
        logf = open(self.run_dir / "process.log", "a", encoding="utf-8")   # not the Windows code page: progress bars are block characters
        logf.write(f"\n$ {' '.join(map(str, args))}\n")
        logf.flush()
        self.proc = subprocess.Popen([sys.executable, *map(str, args)], cwd=self.root, env={**os.environ, "PYTHONUTF8": "1", **(env or {})},
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        self.job["child_pid"] = self.proc.pid
        os.set_blocking(self.proc.stdout.fileno(), False)
        t0, buf = time.time(), ""
        while True:
            done = self.proc.poll() is not None
            chunk = (self.proc.stdout.read() or b"").decode("utf-8", "replace")
            if chunk:
                logf.write(chunk)
                logf.flush()
                buf = (buf + chunk)[-4000:]
                for line in re.split(r"[\r\n]", chunk):
                    if line.strip() and not TQDM.search(line):
                        self.log(line)
            on_tick(buf, time.time() - t0)
            if done:
                break
            time.sleep(1)
        logf.close()
        if self.proc.returncode != 0:
            self.check_cancel()
            raise RuntimeError(f"{args[1] if len(args) > 1 else args[0]} stopped with exit code {self.proc.returncode}")

    # stages
    def check(self):
        self.stage("check", "running")
        import cv2   # bundled with the Python packages, so users don't need a system ffmpeg
        cap = cv2.VideoCapture(str(self.video))
        w_, h_, fps, n = (cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS,
                                                cv2.CAP_PROP_FRAME_COUNT))
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if not ok or not fps or n <= 0:
            raise RuntimeError("This file has no readable video. Is it an MP4 or MOV from your camera?")
        st, self.duration = dict(width=int(w_), height=int(h_)), n / fps
        self.job["video_info"] = dict(width=st["width"], height=st["height"], fps=round(fps, 2), duration_s=round(self.duration, 1))
        w = self.job["warnings"]
        if self.duration < 60:
            w.append("The video is under a minute long, so the stats will be thin.")
        if st["height"] < 720:
            w.append(f"The video is low resolution ({st['width']}×{st['height']}); players far from the camera may be missed.")
        self.stage("check", "done")

    def gegen_run(self):
        """detect -> track -> pitch -> stats in one process; the stage is whichever output file is still missing."""
        state = {"key": None, "since": time.time(), "tqdm_from": 0, "warned": False}

        def current():
            have = lambda f: (self.run_dir / f).exists()
            if not have("detections.parquet"):
                return "detect"
            if not have("players_tracked.parquet"):
                return "track"
            if not (have("camera.parquet") or have("tracks.parquet")):   # tracks.parquet: past the pitch step, mapped or not
                return "pitch"
            return "stats"

        def tick(buf, _):
            key = current()
            if key != state["key"]:
                for k in STAGE_KEYS[STAGE_KEYS.index("detect"):STAGE_KEYS.index(key)]:
                    self.stage(k, "done")
                state.update(key=key, since=time.time(), tqdm_from=len(buf))
            if "pitch not mapped automatically" in buf and not state["warned"]:
                state["warned"] = True
                self.job["warnings"].append("The pitch couldn't be found automatically, so maps, distances and the tactical "
                                            "board are missing. You can set pitch points from the match page.")
            if key in ("detect", "track"):
                f = tqdm_fraction(buf[state["tqdm_from"]:] if key == "track" else buf)
                self.stage(key, "running", f)
            else:
                self.stage(key, "running", estimate(time.time() - state["since"], EST_PER_VIDEO_S[key] * max(self.duration, 60)))

        self.sub(["-m", "gegen.run", self.job["video"], "--out", self.job["run"], "--no-video", "--fast"], tick)
        for k in ("detect", "track", "pitch", "stats"):
            self.stage(k, "skipped" if k == "pitch" and not (self.run_dir / "camera.parquet").exists() else "done")
        if not (self.run_dir / "stats.json").exists():
            raise RuntimeError("The analysis finished without results.")

    def timed(self, key, args):
        self.stage(key, "running")
        self.sub(args, lambda _b, el: self.stage(key, "running", estimate(el, EST_PER_VIDEO_S[key] * max(self.duration, 60))))
        self.stage(key, "done")

    def people(self):
        if not (self.run_dir / "camera.parquet").exists():   # no pitch: the board can't be drawn
            self.stage("people", "skipped")
            return
        self.timed("people", ["-m", "gegen.people", self.job["run"], self.job["video"]])

    def review(self):
        self.timed("review", ["-m", "gegen.review", self.job["run"]])

    def import_(self):
        self.stage("import", "running")
        from .recalibrate import light_dark
        stats = json.loads((self.run_dir / "stats.json").read_text())
        light, dark = light_dark(stats) if stats.get("team_colors") else ("Team B", "Team A")
        self.job["match_id"] = db.import_run(self.run_dir, self.job["title"], light, dark, self.job.get("played_on"))
        self.stage("import", "done")

    def go(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.job.update(state="running", worker_pid=os.getpid(), started=time.time(), error=None)
        save(self.job)
        try:
            for step in (self.check, self.gegen_run, self.people, self.review, self.import_):
                step()
            self.job.update(state="done", progress=1.0, eta_s=0, message="Ready", finished=time.time())
        except Cancelled:
            self.job.update(state="cancelled", message="Cancelled", eta_s=None)
        except Exception as e:   # one failed match must not stop the queue
            for s in self.job["stages"]:
                if s["state"] == "running":
                    s["state"] = "failed"
            self.job.update(state="failed", error=str(e), eta_s=None, message="Stopped")
        self.job.pop("child_pid", None)
        cancel_flag(self.job["id"]).unlink(missing_ok=True)
        save(self.job)


def work():
    """Run queued jobs, oldest first, until none are left. Only one worker runs at a time."""
    JOBS.mkdir(parents=True, exist_ok=True)
    if WORKER_PID.exists() and alive(WORKER_PID.read_text().strip()) and WORKER_PID.read_text().strip() != str(os.getpid()):
        return
    WORKER_PID.write_text(str(os.getpid()))
    try:
        while True:
            queued = [j for j in all_jobs() if j["state"] == "queued"]
            if not queued:
                return
            Runner(min(queued, key=lambda j: j["created"])).go()
    finally:
        WORKER_PID.unlink(missing_ok=True)


def ensure_worker():
    """Start the background worker unless one is already running."""
    if WORKER_PID.exists() and alive(WORKER_PID.read_text().strip()):
        return
    log = open(JOBS / "worker.log", "a")   # a worker crash leaves its traceback here
    # UTF-8 mode, as the launcher sets: started by a plain `python -m gegen.api` on Windows, the worker and the pipeline
    # would otherwise write logs in the code page, which can't hold progress-bar characters, and stop at about 1%.
    subprocess.Popen([sys.executable, "-m", "gegen.process", "work"], cwd=db.ROOT, start_new_session=True,
                     stdout=log, stderr=log, env=dict(os.environ, PYTHONUTF8="1"))


if __name__ == "__main__":
    if sys.argv[1:] == ["work"]:
        work()
    else:
        print(__doc__)
