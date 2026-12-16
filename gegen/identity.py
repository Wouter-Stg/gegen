"""One identity per real player for the whole match, from hundreds of tracker fragments.

Each team is a fixed squad: 10 outfield people + 1 keeper. Every fragment (tracker id after stitching) is given to one
person, longest fragments first, then a few passes re-placing each fragment with all others fixed. Hard rules: a person
is never in two places at once, and never has to run faster than a human between the end of one of his fragments and
the start of the next. Soft cost: how often the fragment's per-frame formation role (roles.role_frame) disagrees with the
person's role. Fragments that fit nobody stay unassigned (person -1): substitutes, spectators, tracker junk.
Optional appearance term: each fragment's mean look-alike fingerprint (unit vectors); a person's look is the
length-weighted mean of his fragments', and a fragment unlike it costs more.
"""
import numpy as np
import pandas as pd

MAX_RUN_MS = 8.5      # fastest a player covers the gap between two of his fragments (sprints ~9 m/s, over a gap less)
SLACK_M = 3.0         # plus this much for pitch-mapping error at fragment ends
OVERLAP_S = 0.2       # fragments of one person may overlap this much (tracker hand-over)
END_S = 0.5           # fragment start/end position = median over its first/last this many seconds
REFINE_PASSES = 3
LOOK_W = 1.0          # weight of 1 - cosine(fragment look, person look) per row, vs role disagreement (0..1 per row);
                      # Sunday team 1 vs shirt numbers read by eye: no look 64%, w=1 77%, w=2 73%, w=8 69% of rows right
SQUAD = 11            # roles 0..9 outfield, 10 = keeper (roles.N_ROLES)


def fragments(df):
    """One row per (team, tracker id): times, end positions, per-role frame counts."""
    p = df[(df.kind == "player") & (df.team >= 0) & df.px.notna()].sort_values("t")
    rows = []
    for (team, fid), g in p.groupby(["team", "id"]):
        t = g.t.values
        a, z = g[t <= t[0] + END_S], g[t >= t[-1] - END_S]
        roles = np.bincount(g.role_frame.clip(-1, SQUAD - 1).values + 1, minlength=SQUAD + 1)[1:]
        rows.append(dict(team=int(team), id=fid, t0=t[0], t1=t[-1], n=len(g), x0=a.px.median(), y0=a.py.median(),
                         x1=z.px.median(), y1=z.py.median(), keeper=bool(g.keeper.mean() > 0.5) if "keeper" in g else False,
                         roles=roles))
    return pd.DataFrame(rows)


def _fits(f, others):
    """Can fragment f join a person already holding fragments `others` (rows sorted by t0)? Returns the junction cost
    (metres of unexplained running) or None when impossible."""
    cost = 0.0
    for o in others:
        if o.t0 < f.t1 - OVERLAP_S and f.t0 < o.t1 - OVERLAP_S:
            return None   # two places at once
    before = [o for o in others if o.t1 <= f.t0 + OVERLAP_S]
    after = [o for o in others if o.t0 >= f.t1 - OVERLAP_S]
    for a, b in ([(before[-1], f)] if before else []) + ([(f, after[0])] if after else []):
        gap, d = max(b.t0 - a.t1, 0.0), np.hypot(b.x0 - a.x1, b.y0 - a.y1)
        if d > SLACK_M + MAX_RUN_MS * gap:
            return None
        cost += d / (1.0 + gap)   # quick, short reappearances near the last sighting are the surest joins
    return cost


def _role_cost(f, k):
    seen = f.roles.sum()
    return 1.0 - f.roles[k] / seen if seen else 0.5


def assign_team(fr, looks=None):
    """fr: one team's fragments. looks: {fragment id: unit vector} or None. Returns {fragment id: person 0..10 or -1}."""
    people = {k: [] for k in range(SQUAD)}

    def look_cost(f, held):
        if looks is None or f.id not in looks:
            return 0.0
        v = [looks[o.id] * o.n for o in held if o.id in looks]
        if not v:
            return 0.0
        m = np.sum(v, 0)
        return 1.0 - float(looks[f.id] @ m / (np.linalg.norm(m) + 1e-9))
    owner = {}
    order = fr.assign(dur=fr.t1 - fr.t0).sort_values("dur", ascending=False)

    def best(f, skip=None):
        ks = [SQUAD - 1] if f.keeper else range(SQUAD - 1)
        scored = []
        for k in ks:
            held = sorted((o for o in people[k] if o.id != skip), key=lambda o: o.t0)
            j = _fits(f, held)
            if j is not None:
                scored.append(((_role_cost(f, k) + LOOK_W * look_cost(f, held)) * f.n + 0.05 * j, k))
        return min(scored)[1] if scored else -1

    for f in order.itertuples():
        k = best(f)
        owner[f.id] = k
        if k >= 0:
            people[k].append(f)
    for _ in range(REFINE_PASSES):
        moved = 0
        for f in order.itertuples():
            k0 = owner[f.id]
            if k0 >= 0:
                people[k0] = [o for o in people[k0] if o.id != f.id]
            k = best(f)
            owner[f.id] = k
            if k >= 0:
                people[k].append(f)
            moved += k != k0
        if not moved:
            break
    return owner


LEFTOVER_MIN_SIM = 0.0  # a leftover fragment joins a person only if it looks at least this alike (cosine)
                        # (tried: evicting clashing pieces for a better-fitting leftover, splitting pieces at look changes: no gain)
HEIGHT_W = 0.2          # similarity lost per HEIGHT_SD of relative-height difference (Sunday key: 0 -> 81/69, 0.2 -> 98/76 prec/recall)
HEIGHT_SD = 0.02
REFINE = True
ROLE_W = 0.0          # weight of formation-role agreement in the clustering similarity (look cosine is 0..1)
OUTFIELD = SQUAD - 1


def _feasible(frags):
    """frags sorted by t0: never two places at once, never faster than a human between consecutive ones."""
    end = None
    for a, b in zip(frags, frags[1:]):
        if b.t0 < a.t1 - OVERLAP_S or (end is not None and b.t0 < end - OVERLAP_S):
            return False
        end = max(end or a.t1, a.t1)
        gap, d = max(b.t0 - a.t1, 0.0), np.hypot(b.x0 - a.x1, b.y0 - a.y1)
        if d > SLACK_M + MAX_RUN_MS * gap:
            return False
    return True


def tallness(df):
    """Relative height per fragment: box height / the height players have at that image row in that frame (a line
    fitted per frame over everyone), median over the fragment. Same player ~2% spread, players ~5% apart (Sunday)."""
    p = df[(df.kind == "player") & (df.team >= 0)]
    h = (p.y1 - p.y0).values
    rel = np.full(len(p), np.nan)
    for f, ix in p.groupby("frame").indices.items():
        if len(ix) < 5:
            continue
        A = np.c_[np.ones(len(ix)), p.y1.values[ix]]
        coef = np.linalg.lstsq(A, h[ix], rcond=None)[0]
        rel[ix] = h[ix] / (A @ coef)
    s = pd.Series(rel, index=p.id.values)
    return s[(s > 0.6) & (s < 1.5)].groupby(level=0).median().to_dict()


def cluster_team(fr, looks, target=OUTFIELD, tall=None):
    """Appearance-first: start with one cluster per fragment, repeatedly merge the two most alike clusters that can be
    one person (hard rules above), until `target` remain. Look = rows-weighted mean fingerprint of a cluster."""
    fr = fr.reset_index(drop=True)
    rows = list(fr.itertuples())
    members = {i: [i] for i in range(len(rows))}
    vec = {i: looks[r.id] * r.n if r.id in looks else np.zeros_like(next(iter(looks.values()))) for i, r in enumerate(rows)}
    role = {i: r.roles.astype(float) for i, r in enumerate(rows)}
    tall = tall or {}
    hsum = {i: (tall[r.id] * r.n, r.n) if r.id in tall else (0.0, 0) for i, r in enumerate(rows)}
    hgt = lambda c: hsum[c][0] / hsum[c][1] if hsum[c][1] else None
    def sim(a, b):
        va, vb = vec[a], vec[b]
        s = float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))
        ha, hb = hgt(a), hgt(b)
        if HEIGHT_W and ha is not None and hb is not None:
            s -= HEIGHT_W * abs(ha - hb) / HEIGHT_SD
        if ROLE_W:
            ra, rb = role[a], role[b]
            s += ROLE_W * float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-9))
        return s
    act = list(members)
    S = {(a, b): sim(a, b) for i, a in enumerate(act) for b in act[i + 1:]}
    banned = set()
    while len(members) > target:
        cand = [(v, k) for k, v in S.items() if k not in banned]
        if not cand:
            break
        _, (a, b) = max(cand)
        frags = sorted((rows[i] for i in members[a] + members[b]), key=lambda r: r.t0)
        if not _feasible(frags):
            banned.add((a, b))
            continue
        members[a] += members.pop(b); vec[a] = vec[a] + vec.pop(b); role[a] = role[a] + role.pop(b)
        hb_ = hsum.pop(b); hsum[a] = (hsum[a][0] + hb_[0], hsum[a][1] + hb_[1])
        S = {k: v for k, v in S.items() if b not in k}
        for c in members:
            if c != a:
                S[(min(a, c), max(a, c))] = sim(a, c)
        banned = {k for k in banned if b not in k and a not in k} | {k for k in banned if a in k}   # a's bans still hold
    keep = sorted(members, key=lambda c: -sum(rows[i].n for i in members[c]))[:target]
    owner = {r.id: -1 for r in rows}
    for k, c in enumerate(keep):
        for i in members[c]:
            owner[rows[i].id] = k
    # leftovers (clusters that clashed with every kept one): each fragment on its own to the most alike person it fits
    held = {k: sorted((rows[i] for i in members[c]), key=lambda r: r.t0) for k, c in enumerate(keep)}
    kv = {k: vec[c] / (np.linalg.norm(vec[c]) + 1e-9) for k, c in enumerate(keep)}
    kh = {k: hgt(c) for k, c in enumerate(keep)}
    def like(r, k):
        if r.id not in looks:
            return -1.0
        s = float(looks[r.id] @ kv[k])
        if HEIGHT_W and r.id in tall and kh[k] is not None:
            s -= HEIGHT_W * abs(tall[r.id] - kh[k]) / HEIGHT_SD
        return s
    for r in sorted((r for r in rows if owner[r.id] < 0), key=lambda r: -r.n):
        for k in sorted(held, key=lambda k: -like(r, k)):
            if like(r, k) < LEFTOVER_MIN_SIM:
                break
            frags = sorted(held[k] + [r], key=lambda q: q.t0)
            if _feasible(frags):
                held[k], owner[r.id] = frags, k
                break
    # correction passes (constrained k-means): each piece out, then back to the person it now looks most like and fits;
    # unwinds early wrong merges, which made results swing with the look-alike's training seed (Sunday 85-98% precision)
    def refresh(k):
        vs = [looks[q.id] * q.n for q in held[k] if q.id in looks]
        if vs:   # else emptied (its only piece is out being re-placed): keep its look, so that piece can come back
            v = np.sum(vs, 0)
            kv[k] = v / (np.linalg.norm(v) + 1e-9)
        hs = [(tall[q.id] * q.n, q.n) for q in held[k] if q.id in tall]
        kh[k] = sum(a for a, _ in hs) / sum(b for _, b in hs) if hs else None
    for _ in range(REFINE_PASSES if REFINE else 0):
        moved = 0
        for r in sorted(rows, key=lambda r: -r.n):
            k0 = owner[r.id]
            if k0 >= 0:
                held[k0] = [q for q in held[k0] if q.id != r.id]
                refresh(k0)
            best = -1
            for k in sorted(held, key=lambda k: -like(r, k)):
                if like(r, k) < LEFTOVER_MIN_SIM:
                    break
                if _feasible(sorted(held[k] + [r], key=lambda q: q.t0)):
                    best = k
                    break
            if best >= 0:
                held[best] = sorted(held[best] + [r], key=lambda q: q.t0)
                refresh(best)
            owner[r.id] = best
            moved += best != k0
        if not moved:
            break
    return owner


def assign_clustered(df, looks):
    """Like assign(), but appearance-first clustering per team (keepers: their own single cluster)."""
    fr = fragments(df)
    tall = tallness(df)
    owner = {}
    for team, g in fr.groupby("team"):
        out = cluster_team(g[~g.keeper], looks, tall=tall)
        if g.keeper.any():
            out.update({fid: (OUTFIELD if k == 0 else -1) for fid, k in cluster_team(g[g.keeper], looks, 1, tall).items()})
        for fid, k in out.items():
            owner[(team, fid)] = team * 100 + k if k >= 0 else -1
    df = df.copy()
    df["person"] = [owner.get(k, -1) if kind == "player" else -1 for k, kind in zip(zip(df.team, df.id), df.kind)]
    return df


def assign(df, looks=None):
    """Adds 'person' to player rows: team*100 + 0..10 (10 = keeper), -1 = nobody's. Needs team, id, px, py, role_frame.
    looks: optional {tracker id: unit look-alike vector}."""
    fr = fragments(df)
    owner = {}
    for team, g in fr.groupby("team"):
        for fid, k in assign_team(g, looks).items():
            owner[(team, fid)] = team * 100 + k if k >= 0 else -1
    df = df.copy()
    key = list(zip(df.team, df.id))
    df["person"] = [owner.get(k, -1) if kind == "player" else -1 for k, kind in zip(key, df.kind)]
    return df
