"""Pitch keypoints for a whole video with the configured point model (GEGEN_KP_WEIGHTS / GEGEN_KP_THRESHOLD).
Usage: python -m gegen.kp_probe VIDEO OUT.pkl [step_s]   ->  [(t, {id: (u, v) full-res px})]"""
import pickle, sys

from .anysize import probe

if __name__ == "__main__":
    pickle.dump(probe(sys.argv[1], step=float(sys.argv[3]) if len(sys.argv) > 3 else 1.0), open(sys.argv[2], "wb"))
