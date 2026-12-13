"""Experiment: PnLCalib's raw named-line + keypoint detections per sampled frame (no camera solve).
Usage: python -m gegen.pnl_lines_probe VIDEO OUT.pkl [step_s]"""
import pickle, sys

import cv2
import numpy as np
import torch

from . import autocalib as A


def main(video, out, step=10.0):
    I, m, ml, _ = A._models("cuda:0")
    from utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool, get_keypoints_from_heatmap_batch_maxpool_l,
                                     coords_to_dict)
    import torchvision.transforms.functional as F
    cap = cv2.VideoCapture(str(video)); fps, n = cap.get(5), cap.get(7)
    res = []
    for t in np.arange(step / 2, n / fps, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, fr = cap.read()
        if not ok:
            break
        x = I.transform2(F.to_tensor(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).float().unsqueeze(0)).to("cuda:0")
        with torch.no_grad():
            hk, hl = m(x), ml(x)
        kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(hk[:, :-1]), threshold=0.3434)[0]
        ln = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(hl[:, :-1]), threshold=0.7867)[0]
        res.append(dict(t=float(t), kp=kp, lines=ln))
        print(t, len(kp), len(ln), flush=True)
    pickle.dump(res, open(out, "wb"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 10.0)
