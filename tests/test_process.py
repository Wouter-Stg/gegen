"""Self-check for the upload/processing job logic (gegen/process.py). Run: PYTHONPATH=. .venv/bin/python tests/test_process.py"""
import tempfile
from pathlib import Path

import gegen.process as PR

# progress counters from tqdm output (carriage-return updates, last one wins)
assert PR.tqdm_fraction("  0%| | 0/600 [00:00\r 10%|# | 60/600 [00:05\r 50%|#### | 300/600 [00:25") == 0.5
assert PR.tqdm_fraction("no counter here") is None
assert PR.tqdm_fraction("5/0 [") is None
# time estimates rise but never claim to be finished
assert PR.estimate(0, 100) == 0 and PR.estimate(50, 100) == 0.45 and PR.estimate(10_000, 100) == 0.95

# jobs: weighted overall progress, file round trip, bad names and ids refused
with tempfile.TemporaryDirectory() as d:
    PR.JOBS, PR.UPLOADS = Path(d) / "jobs", Path(d) / "uploads"
    PR.db.ROOT = Path(d)
    job = PR.new_job("My Match_2026.MOV", None, None)
    assert job["title"] == "My Match 2026" and job["state"] == "uploading" and job["video"].endswith("My_Match_2026.MOV")
    assert PR.overall(job) == 0
    for s in job["stages"]:
        s["state"] = "done"
    assert PR.overall(job) == 1.0
    PR.save(job)
    assert PR.load(job["id"])["stages"][0]["state"] == "done"
    for bad in ("../../etc/passwd", "x.txt"):
        try:
            PR.new_job(bad) if bad.endswith(".txt") else PR.load(bad)
            raise SystemExit(f"accepted {bad}")
        except ValueError:
            pass
print("ok")
