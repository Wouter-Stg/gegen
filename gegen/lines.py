"""Team line-distance & compactness analysis (defense / midfield / attack).

Splits each team's visible outfield players per frame into three tactical lines
(defense, midfield, attack) along the attacking axis, either via optimal 1D
3-cluster partitioning ('auto') or a fixed formation (e.g. '4-3-3', '4-4-2',
'3-5-2', '4-5-1', '5-3-2').

Computes:
- Vertical inter-line distances: defense <-> midfield, midfield <-> attack,
  and total block length (defense <-> attack), plus % of time exceeding gap
  thresholds.
- Horizontal intra-line distances for defense, midfield, and attack:
  line width (min..max y), average neighbor spacing, max neighbor spacing,
  and average line height from own goal line.
- Split by possession phase: all / with_ball / without_ball.
- Downsampled timeline for interactive click-to-watch charts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import events as E
from . import goals as G
from . import pitch as P

MIN_OUTFIELD = 6          # need at least 6 visible outfield players to form 3 meaningful lines
DEF_MID_GAP_M = 15.0      # threshold for "gap between defense and midfield"
MID_ATT_GAP_M = 18.0      # threshold for "gap between midfield and attack"

FORMATIONS: dict[str, tuple[int, int, int]] = {
    "4-3-3": (4, 3, 3),
    "4-4-2": (4, 4, 2),
    "3-5-2": (3, 5, 2),
    "4-5-1": (4, 5, 1),
    "5-3-2": (5, 3, 2),
}


def _optimal_3_split(xs_sorted: np.ndarray) -> tuple[int, int]:
    """Return split indices (i, j) partitioning sorted 1D array into 3 non-empty groups
    minimising total within-group sum of squared deviations (exact 1D k-means, k=3)."""
    n = len(xs_sorted)
    # Prefix sums of x and x^2 for O(1) variance lookup
    ps = np.concatenate(([0.0], np.cumsum(xs_sorted)))
    ps2 = np.concatenate(([0.0], np.cumsum(xs_sorted * xs_sorted)))

    def sse(a: int, b: int) -> float:
        m = b - a
        s = ps[b] - ps[a]
        s2 = ps2[b] - ps2[a]
        return max(0.0, s2 - (s * s) / m)

    best_cost = float("inf")
    best_ij = (1, 2)
    for i in range(1, n - 1):
        c1 = sse(0, i)
        if c1 >= best_cost:
            continue
        for j in range(i + 1, n):
            cost = c1 + sse(i, j) + sse(j, n)
            if cost < best_cost:
                best_cost = cost
                best_ij = (i, j)
    return best_ij


def _formation_split(n: int, formation: str) -> tuple[int, int]:
    """Split n sorted players into 3 non-empty lines according to formation ratios."""
    d, m, a = FORMATIONS[formation]
    total = d + m + a
    if n == total:
        return d, d + m
    # Scale proportionally when fewer/more than 10 outfield players are visible
    nd = max(1, min(n - 2, int(round(n * d / total))))
    na = max(1, min(n - nd - 1, int(round(n * a / total))))
    nm = n - nd - na
    if nm < 1:
        nm = 1
        if nd > na:
            nd -= 1
        else:
            na -= 1
    return nd, nd + nm


def partition_lines(ax: np.ndarray, y: np.ndarray, formation: str = "auto") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition outfield players into (defense_idx, midfield_idx, attack_idx) indices into ax/y.

    `ax` is each player's coordinate along the team's attacking axis (0 = own goal line, L = opponent goal line).
    """
    order = np.argsort(ax, kind="mergesort")
    xs_sorted = ax[order]
    n = len(xs_sorted)
    if formation != "auto" and formation in FORMATIONS:
        i, j = _formation_split(n, formation)
    else:
        i, j = _optimal_3_split(xs_sorted)
    return order[:i], order[i:j], order[j:]


def _line_horizontal_stats(ax: np.ndarray, y: np.ndarray, idx: np.ndarray) -> dict:
    """Compute height, width, and neighbor spacings for one tactical line."""
    lx = ax[idx]
    ly = y[idx]
    height = float(np.mean(lx))
    if len(idx) < 2:
        return dict(height=height, width=0.0, avg_spacing=np.nan, max_spacing=np.nan, count=int(len(idx)))
    y_ord = np.argsort(ly)
    sx, sy = lx[y_ord], ly[y_ord]
    width = float(sy[-1] - sy[0])
    dists = np.hypot(np.diff(sx), np.diff(sy))
    return dict(
        height=height,
        width=width,
        avg_spacing=float(np.mean(dists)),
        max_spacing=float(np.max(dists)),
        count=int(len(idx)),
    )


def _agg_series(vals: pd.Series, gap_thresh: float | None = None) -> dict:
    clean = vals.dropna()
    if len(clean) == 0:
        out = dict(mean=None, median=None, p90=None)
        if gap_thresh is not None:
            out["gap_pct"] = None
        return out
    out = dict(
        mean=round(float(clean.mean()), 1),
        median=round(float(clean.median()), 1),
        p90=round(float(np.percentile(clean, 90)), 1),
    )
    if gap_thresh is not None:
        out["gap_pct"] = round(float((clean > gap_thresh).mean() * 100.0), 1)
    return out


def _summarise_phase(sub: pd.DataFrame) -> dict:
    if len(sub) == 0:
        return dict(
            frames=0,
            def_mid=_agg_series(pd.Series(dtype=float), DEF_MID_GAP_M),
            mid_att=_agg_series(pd.Series(dtype=float), MID_ATT_GAP_M),
            def_att=_agg_series(pd.Series(dtype=float)),
            lines={
                name: dict(height_m=None, width_m=None, avg_spacing_m=None, max_spacing_m=None)
                for name in ("defense", "midfield", "attack")
            },
        )
    lines_out = {}
    for name in ("defense", "midfield", "attack"):
        w = sub[f"{name}_width"].dropna()
        h = sub[f"{name}_height"].dropna()
        avg_s = sub[f"{name}_avg_spacing"].dropna()
        max_s = sub[f"{name}_max_spacing"].dropna()
        lines_out[name] = dict(
            height_m=round(float(h.mean()), 1) if len(h) else None,
            width_m=round(float(w.mean()), 1) if len(w) else None,
            avg_spacing_m=round(float(avg_s.mean()), 1) if len(avg_s) else None,
            max_spacing_m=round(float(max_s.mean()), 1) if len(max_s) else None,
        )
    return dict(
        frames=int(len(sub)),
        def_mid=_agg_series(sub["def_mid"], DEF_MID_GAP_M),
        mid_att=_agg_series(sub["mid_att"], MID_ATT_GAP_M),
        def_att=_agg_series(sub["def_att"]),
        lines=lines_out,
    )


def _possession_team_at(ts: np.ndarray, poss: pd.DataFrame) -> np.ndarray:
    """Return owning team (0, 1, or -1 if unknown) for each timestamp in `ts`."""
    out = np.full(len(ts), -1, dtype=int)
    if poss is None or len(poss) == 0:
        return out
    t0s = poss["t0"].values
    t1s = poss["t1"].values
    teams = poss["team"].values
    for t0, t1, tm in zip(t0s, t1s, teams):
        mask = (ts >= t0) & (ts <= t1)
        out[mask] = int(tm)
    return out


def compute_line_metrics(
    df: pd.DataFrame,
    pitch_l: float | None = None,
    pitch_w: float | None = None,
    formations: tuple[str, str] = ("auto", "auto"),
    bucket_s: float = 2.0,
) -> dict:
    """Compute full team line-distance metrics and a downsampled timeline from `tracks.parquet`."""
    L = float(pitch_l if pitch_l is not None else P.L)
    W = float(pitch_w if pitch_w is not None else P.W)

    if "px" not in df.columns or "py" not in df.columns:
        return dict(
            pitch=[L, W],
            thresholds=dict(def_mid_m=DEF_MID_GAP_M, mid_att_m=MID_ATT_GAP_M),
            formations=list(formations),
            available_formations=["auto", *FORMATIONS.keys()],
            teams={"0": {p: _summarise_phase(pd.DataFrame()) for p in ("all", "with_ball", "without_ball")},
                   "1": {p: _summarise_phase(pd.DataFrame()) for p in ("all", "with_ball", "without_ball")}},
            timeline=[],
        )

    valid = df[
        (df["kind"] == "player")
        & (df["team"].isin([0, 1]))
        & df["px"].notna()
        & df["py"].notna()
        & df["px"].between(-3.0, L + 3.0)
        & df["py"].between(-3.0, W + 3.0)
    ].copy()
    if "keeper" in valid.columns:
        valid = valid[~valid["keeper"].fillna(False).astype(bool)]

    sides_fn = G.own_goals(df)
    poss = E.possession_by_shape(df)

    # Frame-level records per team
    records: dict[int, list[dict]] = {0: [], 1: []}
    for (fr, tm), grp in valid.groupby(["frame", "team"], sort=True):
        if len(grp) < MIN_OUTFIELD:
            continue
        t = float(grp["t"].iloc[0])
        tm = int(tm)
        px = grp["px"].values.astype(float)
        py = grp["py"].values.astype(float)

        own_x = sides_fn(t).get(tm, 0.0)
        # Normalise so ax=0 is own goal line and ax=L is opponent goal line
        ax = px if own_x < L / 2.0 else (L - px)
        d_idx, m_idx, a_idx = partition_lines(ax, py, formation=formations[tm])

        d_st = _line_horizontal_stats(ax, py, d_idx)
        m_st = _line_horizontal_stats(ax, py, m_idx)
        a_st = _line_horizontal_stats(ax, py, a_idx)

        def_mid = m_st["height"] - d_st["height"]
        mid_att = a_st["height"] - m_st["height"]
        def_att = a_st["height"] - d_st["height"]

        records[tm].append(dict(
            frame=int(fr),
            t=t,
            def_mid=def_mid,
            mid_att=mid_att,
            def_att=def_att,
            defense_height=d_st["height"],
            defense_width=d_st["width"],
            defense_avg_spacing=d_st["avg_spacing"],
            defense_max_spacing=d_st["max_spacing"],
            midfield_height=m_st["height"],
            midfield_width=m_st["width"],
            midfield_avg_spacing=m_st["avg_spacing"],
            midfield_max_spacing=m_st["max_spacing"],
            attack_height=a_st["height"],
            attack_width=a_st["width"],
            attack_avg_spacing=a_st["avg_spacing"],
            attack_max_spacing=a_st["max_spacing"],
        ))

    teams_summary: dict[str, dict] = {}
    dfs_by_team: dict[int, pd.DataFrame] = {}
    for tm in (0, 1):
        tdf = pd.DataFrame(records[tm])
        dfs_by_team[tm] = tdf
        if len(tdf):
            owner = _possession_team_at(tdf["t"].values, poss)
            with_ball = tdf[owner == tm]
            without_ball = tdf[owner == (1 - tm)]
        else:
            with_ball = tdf
            without_ball = tdf
        teams_summary[str(tm)] = dict(
            all=_summarise_phase(tdf),
            with_ball=_summarise_phase(with_ball),
            without_ball=_summarise_phase(without_ball),
        )

    # Build downsampled timeline (every `bucket_s` seconds)
    timeline = []
    buckets: dict[int, dict] = {}
    for tm in (0, 1):
        tdf = dfs_by_team[tm]
        if len(tdf) == 0:
            continue
        tdf = tdf.assign(bucket=(tdf["t"] // bucket_s).astype(int))
        for b_id, bg in tdf.groupby("bucket"):
            entry = buckets.setdefault(int(b_id), {"t": round(float(b_id * bucket_s + bucket_s / 2.0), 1)})
            entry[f"t{tm}_def_mid"] = round(float(bg["def_mid"].mean()), 1)
            entry[f"t{tm}_mid_att"] = round(float(bg["mid_att"].mean()), 1)
            entry[f"t{tm}_def_att"] = round(float(bg["def_att"].mean()), 1)
            entry[f"t{tm}_att_w"] = round(float(bg["attack_width"].mean()), 1)
            entry[f"t{tm}_mid_w"] = round(float(bg["midfield_width"].mean()), 1)
            entry[f"t{tm}_def_w"] = round(float(bg["defense_width"].mean()), 1)
    for b_id in sorted(buckets):
        timeline.append(buckets[b_id])

    return dict(
        pitch=[L, W],
        thresholds=dict(def_mid_m=DEF_MID_GAP_M, mid_att_m=MID_ATT_GAP_M),
        formations=list(formations),
        available_formations=["auto", *FORMATIONS.keys()],
        teams=teams_summary,
        timeline=timeline,
    )
