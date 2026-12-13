"""Joining track pieces into people: alike pieces join, pieces on screen together never do, nor impossible runs."""
import numpy as np
import pandas as pd

from gegen import identity as I


def frag(fid, t0, t1, x0, x1, n=100):
    return dict(team=1, id=fid, t0=t0, t1=t1, n=n, x0=x0, y0=30.0, x1=x1, y1=30.0, keeper=False, roles=np.ones(I.SQUAD))


def test_alike_pieces_join_and_rules_hold():
    A, B = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    fr = pd.DataFrame([frag(1, 0, 10, 20, 22), frag(2, 0, 10, 50, 52),      # two people on screen together
                       frag(3, 15, 25, 25, 27), frag(4, 15, 25, 55, 57),    # both reappear 5 s later near where they left
                       frag(5, 11, 12, 90, 90)])                            # looks like A but 68 m away 1 s later: impossible
    looks = {1: A, 2: B, 3: A, 4: B, 5: A}
    own = I.cluster_team(fr, looks, target=2)
    assert own[1] == own[3] != own[2] == own[4]
    assert own[5] != own[1]


if __name__ == "__main__":
    test_alike_pieces_join_and_rules_hold()
    print("ok")
