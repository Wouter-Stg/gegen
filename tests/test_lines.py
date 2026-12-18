"""Tests for team line-distance & compactness analysis (gegen.lines)."""
import numpy as np
import pandas as pd

from gegen import lines as L


def _make_formation_frame(frame: int, t: float, team: int, x_lines=(25.0, 40.0, 58.0),
                          y_def=(10.0, 26.0, 42.0, 58.0), y_mid=(16.0, 34.0, 52.0), y_att=(14.0, 34.0, 54.0),
                          defends_left: bool = True, pitch_l: float = 105.0):
    rows = []
    # Goalkeeper
    gk_x = 5.0 if defends_left else pitch_l - 5.0
    rows.append(dict(frame=frame, t=t, kind="player", id=team * 100, team=team, keeper=True, px=gk_x, py=34.0))
    pid = team * 100 + 1
    for lx, ys in zip(x_lines, (y_def, y_mid, y_att)):
        for y in ys:
            px = lx if defends_left else (pitch_l - lx)
            rows.append(dict(frame=frame, t=t, kind="player", id=pid, team=team, keeper=False, px=px, py=y))
            pid += 1
    return rows


def test_partition_lines_auto_and_fixed_formation():
    ax = np.array([25, 26, 25, 24, 40, 41, 39, 58, 59, 57], dtype=float)
    y = np.array([10, 26, 42, 58, 16, 34, 52, 14, 34, 54], dtype=float)

    d, m, a = L.partition_lines(ax, y, formation="auto")
    assert sorted(len(g) for g in (d, m, a)) == [3, 3, 4]
    assert len(d) == 4 and len(m) == 3 and len(a) == 3

    d2, m2, a2 = L.partition_lines(ax, y, formation="4-4-2")
    assert (len(d2), len(m2), len(a2)) == (4, 4, 2)


def test_compute_line_metrics_exact_distances_both_directions():
    rows = []
    # Team 0 defends left: D=25, M=40 (gap 15m), A=60 (gap 20m -> >18m), att_width=40m, att_spacing=20m
    # Team 1 defends right: D=30, M=42 (gap 12m), A=54 (gap 12m), att_width=24m, att_spacing=12m
    for f in range(20):
        t = f * 0.5
        rows.extend(_make_formation_frame(f, t, team=0, x_lines=(25.0, 40.0, 60.0),
                                          y_def=(10.0, 26.0, 42.0, 58.0),
                                          y_mid=(16.0, 34.0, 52.0),
                                          y_att=(14.0, 34.0, 54.0), defends_left=True))
        rows.extend(_make_formation_frame(f, t, team=1, x_lines=(30.0, 42.0, 54.0),
                                          y_def=(14.0, 27.0, 41.0, 54.0),
                                          y_mid=(20.0, 34.0, 48.0),
                                          y_att=(22.0, 34.0, 46.0), defends_left=False))
    df = pd.DataFrame(rows)
    res = L.compute_line_metrics(df, pitch_l=105.0, pitch_w=68.0, formations=("auto", "4-3-3"))

    t0 = res["teams"]["0"]["all"]
    assert t0["frames"] == 20
    assert t0["def_mid"]["mean"] == 15.0
    assert t0["mid_att"]["mean"] == 20.0
    assert t0["mid_att"]["gap_pct"] == 100.0
    assert t0["def_att"]["mean"] == 35.0
    assert t0["lines"]["attack"]["width_m"] == 40.0
    assert t0["lines"]["attack"]["avg_spacing_m"] == 20.0
    assert t0["lines"]["defense"]["width_m"] == 48.0
    assert t0["lines"]["defense"]["avg_spacing_m"] == 16.0

    t1 = res["teams"]["1"]["all"]
    assert t1["frames"] == 20
    assert t1["def_mid"]["mean"] == 12.0
    assert t1["mid_att"]["mean"] == 12.0
    assert t1["mid_att"]["gap_pct"] == 0.0
    assert t1["lines"]["attack"]["width_m"] == 24.0
    assert t1["lines"]["attack"]["avg_spacing_m"] == 12.0

    assert len(res["timeline"]) >= 4
    assert res["timeline"][0]["t0_mid_att"] == 20.0
    assert res["timeline"][0]["t1_def_mid"] == 12.0
