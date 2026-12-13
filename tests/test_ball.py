"""drop_decoys: a candidate sitting on the same pitch spot all match is dropped; a moving ball is kept."""
import numpy as np
import pandas as pd

from gegen import ball


def test_drop_decoys_fixed_spot():
    cam = pd.DataFrame(dict(t=[0.0, 1000.0], cost=[0.0, 0.0], **{f"h{i}": [v, v] for i, v in enumerate([1, 0, 0, 0, 1, 0, 0, 0])}))
    t = np.arange(0, 1000, 1.0)
    fixed = pd.DataFrame(dict(frame=t.astype(int), t=t, kind="ball_cand", conf=0.2, x0=70.0, x1=72.0, y0=30.0, y1=32.0))
    moving = pd.DataFrame(dict(frame=t.astype(int), t=t, kind="ball_cand", conf=0.2, x0=t % 100, x1=t % 100 + 2, y0=40 + t % 25, y1=42 + t % 25))   # clear of the fixed spot
    dets = pd.concat([fixed, moving], ignore_index=True)
    kept = ball.drop_decoys(dets, cam, None)
    assert (kept.index < len(fixed)).sum() == 0          # the fixed spot is gone
    assert (kept.index >= len(fixed)).sum() == len(moving)   # the moving ball stays


def test_off_pitch_ball_kept_when_moving():
    """A ball in the air projects far past the pitch (shots, clearances): kept. A spare ball resting off the pitch: dropped."""
    cam = pd.DataFrame(dict(t=[0.0, 1000.0], cost=[0.0, 0.0], **{f"h{i}": [v, v] for i, v in enumerate([1, 0, 0, 0, 1, 0, 0, 0])}))
    t = np.arange(0, 1000, 1.0)
    spare = pd.DataFrame(dict(frame=t.astype(int), t=t, kind="ball_cand", conf=0.9, x0=150.0, x1=151.0, y0=34.0, y1=35.0))
    flying = pd.DataFrame(dict(frame=t.astype(int), t=t, kind="ball_cand", conf=0.9, x0=120 + t % 50, x1=121 + t % 50, y0=20.0, y1=21.0))
    kept = ball.drop_decoys(pd.concat([spare, flying], ignore_index=True), cam, None)
    assert (kept.index < len(spare)).sum() == 0
    assert (kept.index >= len(spare)).sum() == len(flying)
