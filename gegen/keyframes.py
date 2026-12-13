"""Keyframe relocalisation: the camera never moves, it only turns and zooms, so any two frames are related by an exact
image homography whatever the scene depth. Frames whose camera is known (autofit's line-fitted frames) are stored with
their ORB features; a new frame matched to the nearest stored view gets an absolute camera with no drift build-up.
Background (trees, fences, buildings), goals and grass texture all count; players are masked out."""
import cv2
import numpy as np

from . import pitch as P

N_FEAT = 4000
RATIO = 0.8
MIN_INLIERS = 60
MAX_PAN = 0.5          # rad: only try stored views pointing roughly the same way
TRY = 3                # nearest stored views tried per frame
MODEL_PX = 40.0        # full-res px: the matches must fit a pure turn + zoom of the camera (good matches: 3-25 px
                       # left over, from the lens / Veo rendering; wrong ones: hundreds)


def feature_mask(shape, boxes):
    m = np.full(shape, 255, np.uint8)
    h, w = shape
    m[int(0.9 * h):, int(0.8 * w):] = 0
    m[:int(0.14 * h), int(0.8 * w):] = 0
    if P.STATIC is not None and P.STATIC.shape == m.shape:
        m[P.STATIC > 0] = 0
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(m, (int(x0 * P.SCALE) - 3, int(y0 * P.SCALE) - 3), (int(x1 * P.SCALE) + 3, int(y1 * P.SCALE) + 3), 0, -1)
    return m


class Keyframes:
    def __init__(self, video, times, params, boxes_at):
        self.orb = cv2.ORB_create(N_FEAT)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.kf = []
        cap = cv2.VideoCapture(video)
        for t, p in zip(times, params):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, f = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(cv2.resize(f, None, fx=P.SCALE, fy=P.SCALE), cv2.COLOR_BGR2GRAY)
            k, d = self.orb.detectAndCompute(g, feature_mask(g.shape, boxes_at(t)))
            if d is not None and len(k) > 200:
                self.kf.append((t, np.asarray(p, float), np.float32([x.pt for x in k]), d))

    def add(self, t, p, gray, boxes):
        k, d = self.orb.detectAndCompute(gray, feature_mask(gray.shape, boxes))
        if d is not None and len(k) > 200:
            self.kf.append((t, np.asarray(p, float), np.float32([x.pt for x in k]), d))

    def novel(self, p, pan_of, min_gap=0.12):
        """No stored view points this way at this zoom yet (pan difference + log zoom ratio > min_gap)."""
        a = pan_of(p)[0]
        return all(abs(pan_of(q)[0] - a) + abs(np.log(p[3] / q[3])) > min_gap for _, q, _, _ in self.kf)

    def locate(self, cam, gray, boxes, p_guess, pan_of, search_all=False):
        """Absolute camera for this frame (half-res gray) from the best-matching stored view, or None.
        search_all: try every stored view (after being lost for a while the pan guess can't be trusted).
        Returns (params, inliers, keyframe time)."""
        k, d = self.orb.detectAndCompute(gray, feature_mask(gray.shape, boxes))
        if d is None or len(k) < 100:
            return None
        a0 = pan_of(p_guess)[0]
        near = self.kf if search_all else sorted(self.kf, key=lambda x: abs(pan_of(x[1])[0] - a0))[:TRY]
        pts = np.float32([x.pt for x in k])
        best = None
        for t, p, kp, kd in near:
            if not search_all and abs(pan_of(p)[0] - a0) > MAX_PAN:
                continue
            mt = [m for m, n in (x for x in self.bf.knnMatch(kd, d, k=2) if len(x) == 2) if m.distance < RATIO * n.distance]
            if len(mt) < MIN_INLIERS:
                continue
            src = kp[[m.queryIdx for m in mt]]
            dst = pts[[m.trainIdx for m in mt]]
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
            if H is None or inl.sum() < MIN_INLIERS:
                continue
            if best is not None and inl.sum() <= best[1]:
                continue
            s = 1 / P.SCALE
            S = np.diag([s, s, 1.0])
            Hf = S @ H @ np.linalg.inv(S)
            pn = P.predict(cam, p, Hf)
            # the camera only turns and zooms: the implied image-to-image map must explain the matches
            Hm = cam.H(pn) @ np.linalg.inv(cam.H(p))
            a = np.c_[src[inl.ravel() > 0] * s, np.ones(int(inl.sum()))] @ Hm.T
            err = np.median(np.linalg.norm(a[:, :2] / a[:, 2:] - dst[inl.ravel() > 0] * s, axis=1))
            if err <= MODEL_PX:
                best = (pn, int(inl.sum()), t)
        return best
