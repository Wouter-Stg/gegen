"""gegen.pitchlabel: the pitch fitted through clicked points gives them back, and degenerate clicks are refused."""
import cv2
import numpy as np

from gegen import pitchlabel as PL
from gegen.panofit import rays_to_pix


def test_rodrigues():
    r = np.random.default_rng(0).normal(size=(5, 3))
    assert all(np.allclose(PL._rodrigues(r)[i], cv2.Rodrigues(r[i])[0]) for i in range(5))


def test_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(PL, "DIR", tmp_path)
    (tmp_path / "p").mkdir()
    np.savez(tmp_path / "p" / "pitchmap.npz", az0=-80.0, el0=0.5, crop=[0, 0, 4000, 900])
    C = np.array([52.5, 80.0, -8.0])   # camera 12 m behind the near touchline, 8 m up (z down)
    m = PL._metres(PL.STD * [1, 64 / 68, 1, 1, 1, 1, 1])
    pts = {}
    for k in ["corner_far_left", "corner_far_right", "halfway_far", "circle_near", "box_left_far", "box_left_near",
              "box_right_far", "six_right_near"]:
        d = np.array([*m[k], 0.0]) - C
        x, y, _ = rays_to_pix(d / np.linalg.norm(d), -80.0, 0.5)
        pts[k] = [float(x), float(y)]
    f = PL.fit("p", pts)
    assert max(f["err_deg"].values()) < 0.01
    assert PL.fit("p", {k: pts[k] for k in ["corner_far_left", "corner_far_right", "halfway_far", "box_left_far"]}) is None
