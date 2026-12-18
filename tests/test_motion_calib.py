"""Tests for Veo-safe pure-motion calibration mode with bidirectional blending."""
import cv2
import numpy as np
import pytest

from gegen import pitch as P


def _sample_homography(dx=0.0, dy=0.0):
    src = np.float32([[52.5, 0], [52.5, 68], [88.5, 13.84], [88.5, 54.16], [105, 0]])
    dst = np.float32([[483 + dx, 203 + dy], [555 + dx, 918 + dy],
                      [1285 + dx, 245 + dy], [1722 + dx, 577 + dy], [1500 + dx, 165 + dy]])
    H, _ = cv2.findHomography(src, dst)
    return H / H[2, 2]


def test_valid_motion_accepts_small_pan_and_rejects_bad_homographies():
    pan = np.array([[1.0, 0.0, 40.0], [0.0, 1.0, -10.0], [0.0, 0.0, 1.0]])
    assert P._valid_motion(pan, (1920, 1080))

    # Orientation flip (negative determinant)
    flip = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert not P._valid_motion(flip, (1920, 1080))

    # Wild teleport (> 40% of frame width in one step)
    teleport = np.array([[1.0, 0.0, 1200.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert not P._valid_motion(teleport, (1920, 1080))

    # Extreme zoom jump
    zoom = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    assert not P._valid_motion(zoom, (1920, 1080))

    assert not P._valid_motion(None, (1920, 1080))


def test_blend_homographies_interpolates_endpoints_and_midpoint():
    H_a = _sample_homography(dx=0.0, dy=0.0)
    H_b = _sample_homography(dx=40.0, dy=-20.0)

    # Endpoints match exact anchors
    assert np.allclose(P.blend_homographies(H_a, H_b, 0.0), H_a, atol=1e-6)
    assert np.allclose(P.blend_homographies(H_a, H_b, 1.0), H_b, atol=1e-6)

    # Midpoint projects pitch centre halfway between H_a and H_b
    H_mid = P.blend_homographies(H_a, H_b, 0.5)
    cam = P.HomographyCam()
    pt = np.array([[70.0, 34.0]])
    uv_a, _ = cam.project(P._h_norm(H_a), pt)
    uv_b, _ = cam.project(P._h_norm(H_b), pt)
    uv_m, _ = cam.project(P._h_norm(H_mid), pt)
    assert np.allclose(uv_m, 0.5 * (uv_a + uv_b), atol=1.0)


def test_blend_segment_rows_cancels_linear_drift():
    H0 = _sample_homography(dx=0.0)
    # Forward drifts +20px by t=10, backward drifts -20px by t=0 (opposite sign at t=5)
    fwd = [(float(t), *P._h_norm(_sample_homography(dx=2.0 * t)), 1.0) for t in range(11)]
    bwd = [(float(t), *P._h_norm(_sample_homography(dx=-2.0 * (10 - t))), 1.0) for t in range(11)]

    blended = P._blend_segment_rows(fwd, bwd, t_start=0.0, t_end=10.0)
    assert len(blended) == 11
    cam = P.HomographyCam()
    pt = np.array([[70.0, 34.0]])
    uv_true, _ = cam.project(P._h_norm(H0), pt)
    # At t=0, t=5, t=10 blended projection should stay locked on true H0
    for idx in (0, 5, 10):
        uv_b, _ = cam.project(blended[idx][1:9], pt)
        assert np.linalg.norm(uv_b - uv_true) < 1.5


def test_calibrate_video_motion_mode_end_to_end(tmp_path):
    """Create a short synthetic textured panning video and verify motion mode tracks it smoothly."""
    rng = np.random.default_rng(42)
    # Rich textured canvas (simulating fixed stadium/trees/pitch background)
    canvas = rng.integers(30, 220, size=(720, 1600, 3), dtype=np.uint8)
    for _ in range(120):
        x, y = int(rng.integers(20, 1580)), int(rng.integers(20, 700))
        cv2.rectangle(canvas, (x, y), (x + 18, y + 18), (int(rng.integers(0, 255)), 200, 50), -1)

    vid_path = tmp_path / "pan.mp4"
    fps, w, h, n_frames = 10.0, 640, 360, 25
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k in range(n_frames):
        ox = 100 + k * 4  # steady 4 px/frame pan right
        frame = canvas[180:180 + h, ox:ox + w]
        vw.write(frame)
    vw.release()

    # Anchor 1 at t=0.0 and Anchor 2 at t=2.0 (shifted by -80px in image x)
    pts_pitch = np.array([[52.5, 0.0], [52.5, 68.0], [88.5, 13.84], [88.5, 54.16]])
    pts_uv0 = np.array([[300.0, 60.0], [300.0, 300.0], [520.0, 100.0], [560.0, 260.0]])
    pts_uv2 = pts_uv0 - np.array([[80.0, 0.0]])

    landmarks = {
        "pitch": "105x68",
        "frames": [
            {"t": 0.0, "points": [[*p, *u] for p, u in zip(pts_pitch, pts_uv0)]},
            {"t": 2.0, "points": [[*p, *u] for p, u in zip(pts_pitch, pts_uv2)]},
        ],
    }

    cam_df, C = P.calibrate_video(vid_path, landmarks, duration=2.4, mode="motion", workers=1, step_s=0.2)
    assert len(cam_df) >= 10
    assert (cam_df["cost"] <= P.RELOC_COST).all()

    # Verify round-trip projection at midpoint t=1.0s (expected shift = -40px in u)
    expected_uv = pts_uv0 - np.array([[40.0, 0.0]])
    back = P.to_metres(np.full(len(expected_uv), 1.0), expected_uv[:, 0], expected_uv[:, 1], cam_df, C)
    assert np.all(np.isfinite(back))
    assert np.abs(back - pts_pitch).max() < 2.0
