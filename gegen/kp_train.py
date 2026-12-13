"""Fine-tune PnLCalib's pitch keypoint model (HRNet-w48, 57 points + background) on amateur pitches, one GPU.

Data: gegen.kp_synth output folders (jpg + json with the 57 keypoint positions at 960x540, -1 = not in view).
Targets follow PnLCalib: Gaussian heatmaps (sigma 2) at half resolution, plus a background channel.
Usage: python -m gegen.kp_train --data data/kp/st:1 data/kp/real:2 data/kp/synth:0.1 --val-dirs data/kp/st_val --out models/kp_amateur2
"""
import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PNL_DIR = Path(os.environ.get("PNL_DIR", Path(__file__).resolve().parent.parent / "PnLCalib"))
N_KP, HW = 57, (270, 480)   # heatmap size (half of 540 x 960)
# PnLCalib keypoints 12, 15, 16, 19 are the goalpost tops (crossbar height), not ground points; our labels come from
# ground-plane maps, so those channels are left out of the loss and the score (the model keeps what it knew).
SKIP = [11, 14, 15, 18]
KEEP = torch.ones(N_KP + 1)
KEEP[SKIP] = 0


def heatmaps(kp, sigma=2.0):
    ys, xs = np.mgrid[:HW[0], :HW[1]].astype(np.float32)
    out = np.zeros((N_KP + 1, *HW), np.float32)
    for i, (x, y) in enumerate(kp):
        if x >= 0:
            out[i] = np.exp(-((xs - x / 2) ** 2 + (ys - y / 2) ** 2) / (2 * sigma ** 2))
    out[N_KP] = np.clip(1 - out[:N_KP].sum(0), 0, 1)
    return np.clip(out, 0, 1)


class KP(Dataset):
    def __init__(self, files, train=True):
        self.files, self.train = files, train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        img = cv2.imread(f)
        kp = np.array(json.load(open(f[:-4] + ".json"))["kp"], float)
        if self.train:
            img, kp = augment(img, kp)
        x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0))
        return x, torch.from_numpy(heatmaps(kp))


def _lowfreq(h, w, cell=60):
    return cv2.resize(np.random.rand(h // cell + 2, w // cell + 2).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


def harden(img, p_fade=0.4):
    """Make a (real, correctly labelled) frame look like a worse pitch day: faded / worn paint, long shadows,
    dry straw patches. Labels don't move: the lines are still where they were, just harder to see."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    if random.random() < p_fade:   # fade the white paint toward the surrounding grass, patchily (worn in places)
        lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        paint = cv2.morphologyEx(lum, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8)).astype(np.float32)
        paint = np.clip((paint - 15) / 40, 0, 1)
        a = random.uniform(0.4, 0.85) * np.clip(_lowfreq(h, w) * 1.6, 0, 1)
        grass = cv2.medianBlur(img, 15).astype(np.float32)
        m = (paint * a)[..., None]
        out = out * (1 - m) + grass * m
    if random.random() < 0.3:   # long shadows across the pitch
        sh = np.zeros((h, w), np.float32)
        for _ in range(random.randint(1, 3)):
            x0 = random.uniform(-0.3, 1.0) * w; wd = random.uniform(0.1, 0.5) * w; sk = random.uniform(-0.8, 0.8) * w
            cv2.fillPoly(sh, [np.array([[x0, 0], [x0 + wd, 0], [x0 + wd + sk, h], [x0 + sk, h]], np.int32)], 1.0)
        sh = cv2.GaussianBlur(sh, (0, 0), random.uniform(3, 15))
        out *= (1 - sh * random.uniform(0.3, 0.55))[..., None]
    if random.random() < 0.2:   # dry straw-coloured patches on the grass (greens only)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        green = ((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)).astype(np.float32)   # grass, not sky
        green = cv2.erode(green, np.ones((9, 9), np.uint8))
        a = (np.clip((_lowfreq(h, w) - random.uniform(0.3, 0.6)) * 2.5, 0, 1) * green * random.uniform(0.4, 0.8))[..., None]
        straw = np.array(random.choice([[90, 150, 170], [80, 140, 150], [100, 160, 180]]), np.float32)
        out = out * (1 - a) + (straw * (out.mean(axis=2, keepdims=True) / 130.0)) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def augment(img, kp):
    """Strong augmentation so one ground's look can't be memorised: zoom/shift (labels follow), grass hue and
    saturation, brightness/contrast, blur, noise, grayscale."""
    h, w = img.shape[:2]
    s = random.uniform(1.0, 1.4)   # zoom in only, shift within the margin: no filled-in borders (mirrored fake lines)
    tx, ty = random.uniform(-1, 1) * (s - 1) * w / 2, random.uniform(-1, 1) * (s - 1) * h / 2
    A = np.array([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]])
    img = cv2.warpAffine(img, A, (w, h), borderMode=cv2.BORDER_REFLECT)
    vis = kp[:, 0] >= 0
    kp = kp.copy()
    kp[vis] = kp[vis] @ A[:, :2].T + A[:, 2]
    kp[~((kp[:, 0] >= 0) & (kp[:, 0] < w) & (kp[:, 1] >= 0) & (kp[:, 1] < h)) | ~vis] = -1
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + random.uniform(-12, 12)) % 180
    hsv[..., 1] *= random.uniform(0.5, 1.4)
    hsv[..., 2] = hsv[..., 2] * random.uniform(0.6, 1.3) + random.uniform(-25, 25)
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    img = harden(img)
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 1.8))
    if random.random() < 0.3:
        img = np.clip(img + np.random.normal(0, random.uniform(3, 12), img.shape), 0, 255).astype(np.uint8)
    if random.random() < 0.1:
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return img, kp


def model(weights, device):
    import yaml
    sys.path.insert(0, str(PNL_DIR))
    from model.cls_hrnet import get_cls_net
    m = get_cls_net(yaml.safe_load(open(PNL_DIR / "config/hrnetv2_w48.yaml")))
    m.load_state_dict(torch.load(weights, map_location=device))
    return m.to(device)


def score(m, dv, device, tol=10.0):
    """On held-out real frames: share of labelled pitch points found within `tol` px (recall), share of reported
    points that are right (precision), using PnLCalib's own peak picking and threshold."""
    sys.path.insert(0, str(PNL_DIR))
    from utils.utils_heatmap import coords_to_dict, get_keypoints_from_heatmap_batch_maxpool
    tp = fp = fn = 0
    m.eval()
    with torch.no_grad():
        for x, y, kp in dv:
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(x.to(device)).float()
            for b in range(len(x)):
                det = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(out[b:b + 1, :-1]), threshold=0.3434)[0]
                truth = kp[b].numpy()
                for k in range(N_KP):
                    if k in SKIP:
                        continue
                    gx, gy = truth[k]
                    if (k + 1) in det:
                        d = det[k + 1]
                        if gx >= 0 and np.hypot(d["x"] - gx, d["y"] - gy) <= tol:
                            tp += 1
                        else:
                            fp += 1
                    elif gx >= 0:
                        fn += 1
    return tp / max(1, tp + fn), tp / max(1, tp + fp)


class KPv(KP):
    def __getitem__(self, i):
        x, y = super().__getitem__(i)
        return x, y, torch.tensor(json.load(open(self.files[i][:-4] + ".json"))["kp"], dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="DIR or DIR:WEIGHT (sampling weight per image)")
    ap.add_argument("--val-dirs", nargs="+", required=True, help="held-out real frames (never trained on)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", default=str(PNL_DIR / "SV_kp"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=3000, help="training steps per epoch")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--freeze", action="store_true", help="train only the last stages (keeps general features)")
    a = ap.parse_args()
    device = "cuda:0"
    files, wts = [], []
    for spec in a.data:
        d, _, w = spec.partition(":")
        fs = sorted(f for f in glob.glob(os.path.join(d, "*.jpg")) if os.path.exists(f[:-4] + ".json"))
        files += fs
        wts += [float(w or 1.0)] * len(fs)
        print(f"{d}: {len(fs)} images, weight {w or 1.0}", flush=True)
    vals = {d: DataLoader(KPv(sorted(f for f in glob.glob(os.path.join(d, "*.jpg")) if os.path.exists(f[:-4] + ".json"))[::2], train=False),
                          batch_size=a.batch, num_workers=2) for d in a.val_dirs}
    print(f"{len(files)} train images; held-out: " + ", ".join(f"{d} {len(v.dataset)}" for d, v in vals.items()), flush=True)
    sampler = torch.utils.data.WeightedRandomSampler(wts, a.steps * a.batch, replacement=True)
    dl = DataLoader(KP(files), batch_size=a.batch, sampler=sampler, num_workers=2, drop_last=True)
    m = model(a.weights, device)

    def report(tag):
        res = {d: score(m, v, device) for d, v in vals.items()}
        print(f"{tag}: " + " | ".join(f"{os.path.basename(d.rstrip(chr(92)).rstrip('/'))} recall {r:.1%} precision {p:.1%}" for d, (r, p) in res.items()), flush=True)
        r, p = res[a.val_dirs[0]]
        return r * p

    best = report("before training")
    if a.freeze:   # keep the general line/edge features from broadcast training; adapt only the last stages
        for name, mod in m.named_children():
            if name not in ("upsample", "head", "stage4", "transition3"):
                for p_ in mod.parameters():
                    p_.requires_grad = False
    opt = torch.optim.Adam([p_ for p_ in m.parameters() if p_.requires_grad], lr=a.lr)
    scaler = torch.cuda.amp.GradScaler()
    a.out.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        m.train(); t0, run = time.time(), 0.0
        for i, (x, y) in enumerate(dl):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(x)
            w = KEEP.to(device)[None, :, None, None]
            loss = (((out.float() - y) ** 2) * w).sum() / (w.sum() * y.shape[0] * y.shape[2] * y.shape[3])
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item()
            if i % 500 == 0:
                print(f"epoch {ep} step {i}/{len(dl)} loss {run / (i + 1):.6f} {time.time() - t0:.0f}s", flush=True)
        sc = report(f"epoch {ep} done, loss {run / len(dl):.6f} ({time.time() - t0:.0f}s)")
        torch.save(m.state_dict(), a.out / f"ep{ep}.pth")
        if sc > best:
            best = sc
            torch.save(m.state_dict(), a.out / "best.pth")
            print(f"  new best", flush=True)


if __name__ == "__main__":
    main()
