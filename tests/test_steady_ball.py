import numpy as np

from gegen.api import steady_ball


def test_lone_jump_dropped_steady_run_kept():
    t = np.arange(10) * 0.067
    x = np.r_[0, .5, 1, 1.5, 40, 2.5, 3, 3.5, 4, 4.5]   # frame 4: a boot 40 m away picked as the ball
    keep = steady_ball(t, x, np.zeros(10))
    assert keep.tolist() == [True] * 4 + [False] + [True] * 5
    assert not steady_ball(t[:3], x[:3], np.zeros(3)).any()   # too short a run to trust


def test_steady_wrong_spot_loses_to_longer_real_run():
    t = np.arange(14) * 0.067
    x = np.r_[np.linspace(0, 3, 8), [40] * 4, 3.5, 4]   # 4 frames on a bottle 40 m away, then back to the ball
    keep = steady_ball(t, x, np.zeros(14))
    assert keep[:8].all() and not keep[8:12].any()
