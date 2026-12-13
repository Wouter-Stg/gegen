"""Synthetic checks for keepers and officials (pitch 105 x 68, team 0 defends x = 0).
Team 1 attackers crowd team 0's box at a corner: they must not become team 0 keepers. A yellow linesman lives on the
touchline and the referee wears the same yellow: both get no team."""
import numpy as np
import pandas as pd

from gegen import pitch as P
from gegen import roles as RO

RED, WHITE, YELLOW = (100, 163, 160), (170, 129, 130), (150, 140, 172)


def rows():
    P.set_pitch(105, 68)
    out = []
    #       id: (team, shirt, x, y)
    people = {1: (0, RED, 2.0, 34.0),      # team 0 keeper on his line
              2: (0, RED, 20.0, 30.0), 3: (0, RED, 25.0, 40.0), 4: (0, RED, 30.0, 20.0),   # team 0 outfield
              5: (1, WHITE, 6.0, 30.0), 6: (1, WHITE, 7.0, 36.0), 7: (1, WHITE, 8.0, 40.0),  # team 1 attackers in team 0's box
              8: (1, WHITE, 95.0, 30.0), 9: (1, WHITE, 70.0, 40.0), 10: (0, RED, 25.0, 50.0),
              13: (1, WHITE, 104.0, 69.0),  # team 1 corner taker at the flag, wrongly guessed a keeper by colour/passes
              11: (1, YELLOW, 60.0, 69.0),  # linesman (wrongly given team 1 by colour)
              12: (0, YELLOW, 52.0, 34.0)}  # referee in the same yellow (wrongly given team 0)
    for f in range(200):
        for pid, (team, (L, A, B), x, y) in people.items():
            if pid == 11:
                x += f * 0.1   # runs along the line
            out.append(dict(frame=f, t=f / 15, kind="player", id=pid, team=team, keeper=pid == 13, px=x, py=y, L=L, A=A, B=B))
    return pd.DataFrame(out)


def test_keepers_and_officials():
    df = RO.mark_officials(RO.mark_keepers(rows()))
    per = df.groupby("id").agg(team=("team", "first"), keeper=("keeper", "any"), official=("official", "any"))
    assert per.loc[1, "keeper"] and per.loc[1, "team"] == 0
    assert not per.loc[[5, 6, 7, 13], "keeper"].any() and (per.loc[[5, 6, 7, 13], "team"] == 1).all()   # attackers stay attackers
    assert per.loc[[11, 12], "official"].all() and (per.loc[[11, 12], "team"] == -1).all()
    assert not per.loc[[1, 2, 3, 4, 5, 8, 10], "official"].any()
    assert (df[df.keeper].groupby(["frame", "team"]).id.nunique() <= 1).all()


if __name__ == "__main__":
    test_keepers_and_officials()
    print("ok")
