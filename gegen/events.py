"""Stages 3 + 5: teams, track stitching, touches and possession events, all in image space."""
import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import pitch as P

MIN_TRACK_ROWS = 15  # tracks shorter than this are too noisy to judge by colour
MAX_GAP_S = 4.0      # ball unseen longer than this breaks the possession chain
MIN_TOUCH_FRAMES = 2  # ~0.13 s at 15 analysed fps
CONFIRM_S = 0.5      # a turnover counts only if the new team keeps the ball this long (or touches it again)
AMBIGUOUS = 0.5      # colour distance ratio near/far above this -> not clearly either team (keeper, referee)
STITCH_GAP_S = 4.0   # join a track that ends to a same-team track starting within this time...
STITCH_DIST_H = 4.0  # ...and within this many player-heights


THIRD_OUT = False
MIXED_SHARE = 0.18
KITS = None  # per team, the colour centres that make up its kit (set by assign_teams, used by split_by_kit)
LAB_WEIGHTS = np.array([0.45, 1.0, 1.0])  # downweight L (sun/shadow) vs chroma (A, B)


def hex_to_lab(hex_color):
    """Convert RGB hex string (e.g. '#1b4d2e') to OpenCV Lab float array [L, A, B]."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2Lab)[0, 0].astype(float)


def _kit_dist(X, kits):
    Xw = X * LAB_WEIGHTS
    return np.stack(
        [np.linalg.norm(Xw[:, None] - (np.asarray(k) * LAB_WEIGHTS)[None], axis=2).min(1) for k in kits],
        axis=1,
    )


def assign_teams(df, team0_lab=None, team1_lab=None, ref_lab=None, ambiguous=None):
    """Assign each player track to team 0, team 1, or -1 (ambiguous / referee / keeper).
    If team0_lab and team1_lab are given, they seed KMeans (adapting to actual lighting/multi-colour kits
    while locking team 0 / team 1 ordering). If ref_lab is given, tracks closer to the ref cluster are -1."""
    global KITS
    amb = AMBIGUOUS if ambiguous is None else float(ambiguous)
    p = df[df.kind == "player"].dropna(subset=["L", "A", "B"])
    X = p.groupby("id")[["L", "A", "B"]].median()
    n = p.groupby("id").size().reindex(X.index)

    if len(X) == 0:
        df = df.copy()
        df["team"] = -1
        return df, np.zeros((2, 3), dtype=float)

    Xw = X.values * LAB_WEIGHTS

    if team0_lab is not None and team1_lab is not None:
        init_raw = [np.asarray(team0_lab, dtype=float), np.asarray(team1_lab, dtype=float)]
        if ref_lab is not None:
            init_raw.append(np.asarray(ref_lab, dtype=float))
        init_w = np.vstack(init_raw) * LAB_WEIGHTS
        if len(X) >= len(init_w):
            km = KMeans(n_clusters=len(init_w), init=init_w, n_init=1, max_iter=15, random_state=0).fit(
                Xw, sample_weight=n.values
            )
            centers_all = km.cluster_centers_ / LAB_WEIGHTS
        else:
            centers_all = np.vstack(init_raw)
        centers = centers_all[:2]
        KITS = [[centers[0]], [centers[1]]]
        d = _kit_dist(X.values, KITS)
        team = d.argmin(1)
        near, far = d.min(1), d.max(1)
        team[(near / np.maximum(far, 1e-6) > amb) | (n.values < 3)] = -1
        if ref_lab is not None:
            ref_c = centers_all[2] * LAB_WEIGHTS
            team[np.linalg.norm(Xw - ref_c, axis=1) < near] = -1
    else:
        n_cl = min(3, len(X))
        km = KMeans(n_cl, n_init=10, random_state=0).fit(Xw, sample_weight=n.values)
        centers_all = km.cluster_centers_ / LAB_WEIGHTS
        weight = pd.Series(n.values).groupby(km.labels_).sum().sort_values(ascending=False)
        centers = centers_all[list(weight.index[:2])] if n_cl >= 2 else np.vstack([centers_all[0], centers_all[0]])
        mixed = n_cl == 3 and (weight.iloc[2] / weight.sum() >= MIXED_SHARE)
        KITS = (
            [[centers_all[weight.index[0]]], [centers_all[weight.index[1]], centers_all[weight.index[2]]]]
            if mixed
            else [[c] for c in centers]
        )
        d = _kit_dist(X.values, KITS)
        team = d.argmin(1)
        near, far = d.min(1), d.max(1)
        team[(near / np.maximum(far, 1e-6) > amb) | (n.values < 3)] = -1
        if ref_lab is not None:
            ref_c = np.asarray(ref_lab, dtype=float) * LAB_WEIGHTS
            team[np.linalg.norm(Xw - ref_c, axis=1) < near] = -1
        elif THIRD_OUT and n_cl == 3 and not mixed:
            third = centers_all[weight.index[2]] * LAB_WEIGHTS
            team[np.linalg.norm(Xw - third, axis=1) < near] = -1

    df = df.copy()
    df["team"] = df.id.map(dict(zip(X.index, team))).fillna(-1).astype(int)
    df.loc[df.kind == "ball", "team"] = -1
    return df, centers


KIT_SPLIT = True
KIT_MIN_RUN = 25
KIT_RATIO = 0.7


def split_by_kit(df, centers):
    """Give a new id to each stretch of a track where the shirt colour stays with the other team's kit."""
    p = df[(df.kind == "player")].dropna(subset=["L", "A", "B"]).sort_values(["id", "frame"])
    d = _kit_dist(p[["L", "A", "B"]].values, KITS) if KITS is not None and len(KITS) == 2 else         np.linalg.norm((p[["L", "A", "B"]].values * LAB_WEIGHTS)[:, None] - (centers * LAB_WEIGHTS)[None], axis=2)
    vote = np.where(d[:, 0] < KIT_RATIO * d[:, 1], 0.0, np.where(d[:, 1] < KIT_RATIO * d[:, 0], 1.0, np.nan))
    lab = pd.Series(vote, index=p.index).groupby(p.id.values).transform(
        lambda v: v.ffill().bfill().rolling(KIT_MIN_RUN, center=True, min_periods=1).mean().round())
    new_id, nxt = {}, int(df.id.max()) + 1
    for pid, g in lab.groupby(p.id.values):
        v = g.values
        change = np.flatnonzero(np.r_[False, v[1:] != v[:-1]])
        if not len(change):
            continue
        bounds = np.r_[0, change, len(v)]
        for a, b in zip(bounds[1:-1], bounds[2:]):
            if b - a >= KIT_MIN_RUN:
                for ix in g.index[a:b]:
                    new_id[ix] = nxt
                nxt += 1
    if not new_id:
        return df
    df = df.copy()
    ix = pd.Index(list(new_id))
    df.loc[ix, "id"] = list(new_id.values())
    return df


def stitch(df):
    """Merge broken tracks: same team, one ends and the other starts shortly after, close by."""
    p = df[(df.kind == "player") & (df.team >= 0)].sort_values("t")
    g = p.groupby("id")
    tr = pd.DataFrame(dict(t0=g.t.first(), t1=g.t.last(), x0=g.x.first(), y0=g.y.first(), x1=g.x.last(), y1=g.y.last(),
                           h=(g.y1.median() - g.y0.median()), team=g.team.first()))
    root, taken = {}, set()
    for b, B in tr.sort_values("t0").iterrows():
        cand = tr[(tr.team == B.team) & (tr.t1 < B.t0) & (tr.t1 >= B.t0 - STITCH_GAP_S) & ~tr.index.isin(taken)]
        if cand.empty:
            continue
        dist = np.hypot(cand.x1 - B.x0, cand.y1 - B.y0)
        a = dist.idxmin()
        if dist[a] < STITCH_DIST_H * B.h:
            taken.add(a)
            root[b] = root.get(a, a)
    df = df.copy()
    df["id"] = df.id.map(lambda i: root.get(i, i))
    return df


def touches(df, teams_only=True):
    """Segments where one player is on the ball."""
    balls = ball_frames(df)
    kinks = kink_frames(balls)
    occl = occlusion_frames(balls, df)
    players = df[(df.kind == "player") & ((df.team >= 0) if teams_only else True)]
    nearest = []
    for frame, grp in players.groupby("frame"):
        if frame not in balls.index:
            continue
        b = balls.loc[frame]
        d = np.hypot(grp.x.values - b.x, grp.y1.values - b.y1)
        h = (grp.y1 - grp.y0).values
        j = int(np.argmin(d))
        is_kink = frame in kinks or frame in occl
        r_ok = OCC_R if frame in occl else KINK_R if frame in kinks else HOLD_R
        if d[j] < r_ok * h[j]:
            r = grp.iloc[j]
            nearest.append((r.t, int(r.id), int(r.team), r.x, r.y1, h[j], bool(getattr(r, "keeper", False)), is_kink,
                            getattr(r, "px", np.nan), getattr(r, "py", np.nan)))
    segs = []
    for t, pid, team, x, y, h, gk, kink, mx, my in nearest:
        if segs and segs[-1]["id"] == pid and t - segs[-1]["t1"] <= MAX_GAP_S:
            s = segs[-1]
            s.update(t1=t, n=s["n"] + 1, x1=x, y1=y, mx1=mx, my1=my, kink=s["kink"] or kink)
        else:
            segs.append(dict(id=pid, team=team, t0=t, t1=t, n=1, x0=x, y0=y, x1=x, y1=y, h=h, keeper=gk, kink=kink,
                             mx0=mx, my0=my, mx1=mx, my1=my))
    return [s for s in segs if s["kink"] or s["n"] >= max(MIN_TOUCH_FRAMES, HOLD_ONLY_MIN_N)]


HOLD_R = 0.5
MIN_PASS_H = 3.0
HOLD_ONLY_MIN_N = 1
KEEPER_END_SHARE = 0.6
KINK_R = 1.3
KINK_DEG = 35
KINK_SPEED = 2.5
KINK_MIN_MOVE = 0.05
FILL_FRAMES = 8

OCC_R = 1.5
OCC_MAX_S = 3.0
OCC = True


def occlusion_frames(b, df):
    if not OCC or len(b) < 2:
        return set()
    t = b.t.values
    gap = np.diff(t)
    step = np.median(gap)
    idx = np.where((gap > 1.5 * step) & (gap <= OCC_MAX_S))[0]
    return set(b.index[idx]) | set(b.index[idx + 1])


def ball_frames(df):
    b = df[df.kind == "ball"].drop_duplicates("frame").set_index("frame")[["t", "x", "y1"]]
    if b.empty:
        return b
    allf = np.array(sorted(df.frame.unique()))
    b = b.reindex(allf)
    t = df.groupby("frame").t.first().reindex(allf)
    filled = b[["x", "y1"]].interpolate(limit=FILL_FRAMES, limit_area="inside")
    return filled.assign(t=t).dropna()


def kink_frames(b, k=2):
    if len(b) < 2 * k + 1:
        return set()
    xy = b[["x", "y1"]].values
    before, after = xy[k:-k] - xy[:-2 * k], xy[2 * k:] - xy[k:-k]
    nb, na = np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1)
    scale = KINK_MIN_MOVE * (b.x.max() - b.x.min() + 1) / 10
    moving = (nb > scale) | (na > scale)
    cos = (before * after).sum(1) / (nb * na + 1e-9)
    bend = (cos < np.cos(np.radians(KINK_DEG))) & (nb > scale) & (na > scale)
    speed = (np.maximum(nb, na) / (np.minimum(nb, na) + 1e-9) > KINK_SPEED) & moving
    return set(b.index[k:-k][bend | speed])


def assign_keepers(df):
    segs = touches(df, teams_only=False)
    votes = {}
    for a, b in zip(segs, segs[1:]):
        if a["team"] == -1 and b["team"] >= 0 and b["t0"] - a["t1"] <= MAX_GAP_S:
            votes.setdefault(a["id"], []).append(b["team"])
    team_of = {pid: max(set(v), key=v.count) for pid, v in votes.items() if len(v) >= 2}
    p = df[df.kind == "player"]
    rank = p.groupby("frame").x.rank(pct=True)
    end_share = ((rank <= 0.15) | (rank >= 0.85)).groupby(p.id).mean()
    team_of = {pid: t for pid, t in team_of.items() if end_share.get(pid, 0) >= KEEPER_END_SHARE}
    df = df.copy()
    m = df.id.isin(team_of.keys()) & (df.kind == "player")
    df.loc[m, "team"] = df.loc[m, "id"].map(team_of)
    df["keeper"] = m
    return df


MAX_BALL_V = 25.0


def _speed(a, b):
    return dist_h(a, b) / max(b["t0"] - a["t1"], 1e-3)


DEPTH_K = 2.0
PLAYER_M = 1.8


def dist_h(a, b):
    m = np.hypot(b.get("mx0", np.nan) - a.get("mx1", np.nan), b.get("my0", np.nan) - a.get("my1", np.nan))
    if np.isfinite(m):
        return m / PLAYER_M
    return np.hypot(b["x0"] - a["x1"], DEPTH_K * (b["y0"] - a["y1"])) / a["h"]


def drop_jumps(segs):
    out = []
    for i, s in enumerate(segs):
        prev = out[-1] if out else None
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        if prev is not None and nxt is not None and _speed(prev, s) > MAX_BALL_V and _speed(s, nxt) > MAX_BALL_V:
            continue
        out.append(s)
    return out


def clean(segs):
    keep, blips = [], []
    segs = drop_jumps(segs)
    for i, s in enumerate(segs):
        prev = segs[i - 1] if i > 0 else None
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        sandwiched = (prev is not None and nxt is not None and prev["team"] == nxt["team"] != s["team"]
                      and nxt["t0"] - prev["t1"] <= MAX_GAP_S)
        (blips if sandwiched and s["t1"] - s["t0"] < CONFIRM_S else keep).append(s)
    return keep, blips


MIN_RUN = 3


def possessions(kept):
    runs = []
    for s in kept:
        if runs and runs[-1][0]["team"] == s["team"]:
            runs[-1].append(s)
        else:
            runs.append([s])
    return [r for r in runs if len(r) >= MIN_RUN]


def events(segs):
    kept, blips = clean(segs) if CLEAN else (segs, [])
    ev = [dict(t=b["t0"], kind="contested", team=1 - b["team"], frm=-1, to=b["id"], to_team=b["team"],
               duration=0.0, length_h=0.0) for b in blips]
    for a, b in zip(kept, kept[1:]):
        gap = b["t0"] - a["t1"]
        if gap > MAX_GAP_S or a["id"] == b["id"]:
            continue
        moved = dist_h(a, b)
        if _speed(a, b) > MAX_BALL_V:
            continue
        if a["team"] != b["team"] or moved < MIN_PASS_H:
            continue
        ev.append(dict(t=a["t1"], kind="pass", team=a["team"], frm=a["id"], to=b["id"], to_team=b["team"],
                       duration=gap, length_h=moved, t_end=b["t0"], u0=a["x1"], v0=a["y1"], u1=b["x0"], v1=b["y0"]))
    runs = possessions(kept)
    for r1, r2 in zip(runs, runs[1:]):
        if r1[0]["team"] != r2[0]["team"]:
            a, b = r1[-1], r2[0]
            ev.append(dict(t=b["t0"], kind="turnover", team=a["team"], frm=a["id"], to=b["id"], to_team=b["team"],
                           duration=b["t0"] - a["t1"], length_h=dist_h(a, b),
                           t_end=b["t0"], u0=a["x1"], v0=a["y1"], u1=b["x0"], v1=b["y0"]))
    out = pd.DataFrame(ev, columns=["t", "kind", "team", "frm", "to", "to_team", "duration", "length_h",
                                    "t_end", "u0", "v0", "u1", "v1"])
    return out.sort_values("t").reset_index(drop=True)


CLEAN = True
STILL_BALL_H = 0.3
STILL_WIN = 30


def still_times(df):
    b = ball_frames(df)
    if len(b) < STILL_WIN:
        return np.array([])
    p = df[df.kind == "player"].sort_values(["id", "frame"])
    p = p.assign(dx=p.groupby("id").x.diff(), dy=p.groupby("id").y1.diff(), h=p.y1 - p.y0)
    g = p.groupby("frame")
    b = b.join(g[["dx", "dy"]].median()).join(g.h.median())
    v = np.hypot(b.x.diff() - b.dx, b.y1.diff() - b.dy) / b.t.diff() / b.h
    still = v.rolling(STILL_WIN, center=True, min_periods=STILL_WIN // 3).median() < STILL_BALL_H
    return np.sort(b.t[still].values)


def live(segs, goal_list, df):
    dead = [(g["t"], g["restart_t"]) for g in goal_list]
    st = still_times(df)

    def stopped(t):
        i = np.searchsorted(st, t)
        return any(abs(st[j] - t) < 0.15 for j in (i - 1, i) if 0 <= j < len(st))

    return [s for s in segs if not any(a < s["t0"] < b for a, b in dead) and not stopped(s["t0"])]


POSS_RULE = "control"


def dead_intervals(goal_list, df):
    dead = [(g["t"], g["restart_t"]) for g in goal_list]
    st = still_times(df)
    if len(st):
        breaks = np.where(np.diff(st) > 0.3)[0]
        starts, ends = np.r_[st[0], st[breaks + 1]], np.r_[st[breaks], st[-1]]
        dead += list(zip(starts - 0.2, ends + 0.2))
    return sorted(dead)


def _minus(a, b, dead):
    out = []
    for d0, d1 in dead:
        if d1 <= a or d0 >= b:
            continue
        if d0 > a:
            out.append((a, d0))
        a = max(a, d1)
    if b > a:
        out.append((a, b))
    return out


def possession_timeline(segs, end_t, dead=()):
    if CLEAN:
        segs = clean(segs)[0]
    runs = possessions(segs)
    rows = []
    if POSS_RULE == "control":
        starts = [r for i, r in enumerate(runs) if i == 0 or runs[i - 1][0]["team"] != r[0]["team"]]
        for a, b in zip(starts, starts[1:] + [None]):
            for t0, t1 in _minus(a[0]["t0"], b[0]["t0"] if b else end_t, dead):
                rows.append(dict(team=a[0]["team"], t0=t0, t1=t1))
    else:
        segs = [s for r in runs for s in r]
        for a, b in zip(segs, segs[1:] + [None]):
            t_end = min(b["t0"] if b else end_t, a["t1"] + MAX_GAP_S)
            for t0, t1 in _minus(a["t0"], t_end, dead):
                rows.append(dict(team=a["team"], t0=t0, t1=t1))
    return pd.DataFrame(rows, columns=["team", "t0", "t1"])


SHAPE_RELATIVE = False
SHAPE_MIN_PLAYERS = 6
SHAPE_SMOOTH = 45
SHAPE_ON_PITCH = True


def possession_by_shape(df, dead=()):
    p = df[(df.kind == "player") & (df.team >= 0) & df.px.notna() & ~df.get("keeper", False)]
    if SHAPE_ON_PITCH:
        from .pitch import L, W
        p = p[(p.py > 0.5) & (p.py < W - 0.5) & (p.px > 0) & (p.px < L)]
    g = p.groupby(["frame", "team"])
    n = g.size().unstack()
    spread = np.sqrt(g.px.var() + g.py.var()).unstack().where(n >= SHAPE_MIN_PLAYERS)
    t = p.groupby("frame").t.first().reindex(spread.index)
    if spread.shape[1] < 2:
        return pd.DataFrame(columns=["team", "t0", "t1"])
    if SHAPE_RELATIVE:
        spread = spread - spread.median()
    d = (spread[0] - spread[1]).rolling(SHAPE_SMOOTH, center=True, min_periods=SHAPE_SMOOTH // 4).median()
    ok = d.notna().values
    team, tt = np.where(d.values > 0, 0, 1)[ok], t.values[ok]
    rows = []
    step = np.median(np.diff(tt)) if len(tt) > 1 else 0.1
    start = 0
    for i in range(1, len(tt) + 1):
        if i == len(tt) or team[i] != team[start] or tt[i] - tt[i - 1] > 3 * step:
            for a, b in _minus(tt[start], tt[i - 1] + step, sorted(dead)):
                rows.append(dict(team=int(team[start]), t0=a, t1=b))
            start = i
    return pd.DataFrame(rows, columns=["team", "t0", "t1"])


def zone_passes(ev, df):
    from .goals import own_goals
    p = ev[(ev.kind == "pass")].dropna(subset=["x0", "x1"]) if "x1" in ev else ev.iloc[:0]
    if p.empty:
        return {}
    sides = own_goals(df)
    own = np.array([sides(t).get(tm, 0.0) for t, tm in zip(p.t, p.team)])
    from .pitch import L, W
    x0 = np.where(own == 0.0, p.x0, L - p.x0)
    x1, y1 = np.where(own == 0.0, p.x1, L - p.x1), np.where(own == 0.0, p.y1, W - p.y1)
    third = 2 * L / 3
    f3 = (x1 >= third) & (x0 < third)
    box = (x1 >= L - P.MARK["box_d"]) & (np.abs(y1 - W / 2) <= P.MARK["box_w"] / 2)
    prog = (x1 - x0) >= 10
    return {
        int(k): dict(
            final_third_entries=int(f3[p.team.values == k].sum()),
            passes_into_box=int(box[p.team.values == k].sum()),
            progressive_passes=int(prog[p.team.values == k].sum()),
        )
        for k in (0, 1)
    }


SHAPE_MARGIN_M = 0.0
FILTER_SPARE_FINAL_THIRD = True
FILTER_MAX_X = 35.0
FILTER_KINDS = ("pass", "turnover")
SHAPE_LAG_S = 0.0


def shape_margin(df):
    p = df[(df.kind == "player") & (df.team >= 0) & df.px.notna() & ~df.get("keeper", False)]
    if SHAPE_ON_PITCH:
        from .pitch import L, W
        p = p[(p.py > 0.5) & (p.py < W - 0.5) & (p.px > 0) & (p.px < L)]
    g = p.groupby(["frame", "team"])
    n = g.size().unstack()
    spread = np.sqrt(g.px.var() + g.py.var()).unstack().where(n >= SHAPE_MIN_PLAYERS)
    t = p.groupby("frame").t.first().reindex(spread.index)
    if spread.shape[1] < 2:
        return np.array([]), np.array([])
    if SHAPE_RELATIVE:
        spread = spread - spread.median()
    d = (spread[0] - spread[1]).rolling(SHAPE_SMOOTH, center=True, min_periods=SHAPE_SMOOTH // 4).median()
    ok = d.notna().values
    return t.values[ok], d.values[ok]


def keep_in_possession(ev, df):
    tt, d = shape_margin(df)
    if ev.empty or not len(tt):
        return ev
    when = ev.t.values + SHAPE_LAG_S
    i = np.clip(np.searchsorted(tt, when), 0, len(tt) - 1)
    near = np.abs(tt[i] - when) < 1.0
    dm = np.where(near, d[i], 0.0)
    holder = np.where(dm > SHAPE_MARGIN_M, 0, np.where(dm < -SHAPE_MARGIN_M, 1, -1))
    bad = np.isin(ev.kind.values, FILTER_KINDS) & (holder >= 0) & (holder != ev.team.values)
    if "x0" in ev and FILTER_SPARE_FINAL_THIRD:
        from .goals import own_goals
        sides = own_goals(df)
        own = np.array([sides(t).get(tm, 0.0) for t, tm in zip(ev.t.values, ev.team.values)])
        from .pitch import L
        ax0 = np.where(own == 0.0, ev.x0.values, L - ev.x0.values)
        ax1 = np.where(own == 0.0, ev.x1.values, L - ev.x1.values)
        bad &= (ax0 < FILTER_MAX_X * L / 105) & (ax1 < 2 * L / 3)
    return ev[~bad].reset_index(drop=True)


PRESS_R_M = 3.0
PRESS_CLOSE_M = 2.5


def pressures(df, segs):
    p = df[(df.kind == "player") & (df.team >= 0) & df.px.notna()]
    out = []
    for s in segs:
        w = p[(p.t >= s["t0"] - 0.2) & (p.t <= s["t1"] + 0.2)]
        c = w[w.id == s["id"]].set_index("frame")[["px", "py"]]
        o = w[(w.team == 1 - s["team"]) & w.frame.isin(c.index)]
        if c.empty or o.empty:
            continue
        cc = c.loc[o.frame]
        d = pd.Series(np.hypot(o.px.values - cc.px.values, o.py.values - cc.py.values), index=o.index).groupby(o.id.values)
        if ((d.min() < PRESS_R_M) & (d.first() - d.min() >= PRESS_CLOSE_M)).any():
            out.append((s["t0"], 1 - s["team"]))
    return out
