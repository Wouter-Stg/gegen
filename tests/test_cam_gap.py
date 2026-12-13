import numpy as np
import pandas as pd

from gegen import pitch as P


def test_short_camera_loss_is_bridged_long_is_not():
    cam = pd.DataFrame(dict(t=np.arange(0, 20, 0.2), rx=0.0, ry=0.0, rz=0.0, f=1000.0, cost=1.0))
    cam.loc[(cam.t > 5) & (cam.t < 6), "cost"] = 99     # 1 s lost
    cam.loc[(cam.t > 10) & (cam.t < 15), "cost"] = 99   # 5 s lost
    _, _, bad = P.cam_at([5.5, 12.0, 3.0, 25.0], cam, np.array([50, 80, -8, 960, 540.0]))
    assert list(bad) == [False, True, False, True]
