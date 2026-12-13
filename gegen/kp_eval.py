"""Draw the pitch keypoints a model finds on sample frames: the original PnLCalib weights vs a fine-tuned checkpoint.
Usage: python -m gegen.kp_eval VIDEO OUT.jpg WEIGHTS [WEIGHTS2] [--n 6]"""
import sys

import cv2
import numpy as np
import torch

from .kp_train import model, PNL_DIR
from .anysize import _KP


def detect(m, frames, device="cuda:0"):
    sys.path.insert(0, str(PNL_DIR))
    from utils.utils_heatmap import coords_to_dict, get_keypoints_from_heatmap_batch_maxpool
    out = []
    for f in frames:
        x = torch.from_numpy(cv2.resize(f, (960, 540))[:, :, ::-1].astype(np.float32).transpose(2, 0, 1) / 255).unsqueeze(0).to(device)
        with torch.no_grad():
            kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(m(x)[:, :-1]), threshold=0.3434)[0]
        out.append({k: (v["x"], v["y"]) for k, v in kp.items()})
    return out


def main():
    argv = sys.argv[1:]
    n = 6
    if "--n" in argv:
        i = argv.index("--n"); n = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    args = argv
    video, out, weights = args[0], args[1], args[2:]
    cap = cv2.VideoCapture(video)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    frames = []
    for t in np.linspace(30, dur - 30, n):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok:
            frames.append(f)
    rows = []
    for w in weights:
        m = model(w, "cuda:0").eval()
        dets = detect(m, frames)
        tiles = []
        for f, kp in zip(frames, dets):
            im = cv2.resize(f, (960, 540))
            for k, (x, y) in kp.items():
                cv2.circle(im, (int(x), int(y)), 6, (0, 0, 255), -1)
                cv2.putText(im, str(k), (int(x) + 5, int(y) - 5), 0, 0.5, (0, 255, 255), 2)
            cv2.putText(im, f"{w.replace(chr(92), '/').split('/')[-2 if 'kp_' in w else -1]}: {len(kp)} pts", (10, 35), 0, 1, (255, 255, 255), 2)
            tiles.append(cv2.resize(im, (480, 270)))
        rows.append(np.hstack(tiles))
        del m
        torch.cuda.empty_cache()
    cv2.imwrite(out, np.vstack(rows))


if __name__ == "__main__":
    main()
