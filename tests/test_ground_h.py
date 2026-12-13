import numpy as np

from gegen.panofit import apply_h, fit_ground_h


def test_straight_fit_ignores_slide_and_bad_dot():
    H = np.array([[1.02, 0.01, 3], [0.005, 0.97, -2], [1e-4, 2e-4, 1]])
    Xp = np.array([[0, 0], [90, 0], [0, 60], [90, 60], [16.5, 10], [16.5, 50], [73.5, 10], [73.5, 50],
                   [45, 0], [45, 60], [5.5, 21], [84.5, 39.0]])
    Yp = apply_h(H, Xp)
    Yp[0] += [6, 9]   # a far corner dot 11 m off
    Yp[1:] += np.random.default_rng(0).normal(0, 0.7, (len(Yp) - 1, 2))   # ordinary dot noise
    Xl = np.array([[22, 60], [67, 60.0]])
    Yl = apply_h(H, np.array([[30, 60], [50, 60.0]]))   # touchline dots slid 8 m / 17 m along the line
    e = np.hypot(*(apply_h(fit_ground_h(Xp, Yp, Xl, Yl), Xp) - apply_h(H, Xp)).T)
    assert e[1:].max() < 1.2 and e[0] < 3


def test_too_few_dots_leaves_pitch_alone():
    assert np.allclose(fit_ground_h(np.zeros((2, 2)), np.ones((2, 2)), np.zeros((0, 2)), np.zeros((0, 2))), np.eye(3))
