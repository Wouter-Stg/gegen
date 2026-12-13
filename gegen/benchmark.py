"""Score a run against StatsBomb open event data.

Usage: python -m gegen.benchmark RUN_DIR STATSBOMB_EVENTS.json [--period 1]

Matches our events to StatsBomb's in time (after fitting the video→match-clock offset) and reports
precision (how many of ours are real) and recall (how many real ones we found) per event type,
plus team totals. StatsBomb data: https://github.com/hudl/open-data (attribution required if published).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PASS_TOL_S = 1.5
SHOT_TOL_S = 3.0
GOAL_TOL_S = 30.0
DEAD_S = 5.0


def clock(ts):
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def load_statsbomb(path, period):
    ev = [e for e in json.load(open(path)) if e["period"] == period]
    for e in ev:
        e["t"] = clock(e["timestamp"])
    passes = pd.DataFrame([dict(t=e["t"], team=e["team"]["name"], complete="outcome" not in e["pass"])
                           for e in ev if e["type"]["name"] == "Pass"])
    shots = pd.DataFrame([dict(t=e["t"], team=e["team"]["name"], outcome=e["shot"]["outcome"]["name"])
                          for e in ev if e["type"]["name"] == "Shot"])
    # possession: time from each event to the next, credited to the team in possession
    pos = pd.DataFrame([dict(t=e["t"], team=e["possession_team"]["name"], possession=e["possession"]) for e in ev])
    # gaps over DEAD_S are dead ball (celebrations, injuries, set-piece waits), not possession
    pos["dt"] = (pos.t.shift(-1).fillna(pos.t.iloc[-1]) - pos.t).clip(upper=DEAD_S)
    # turnover = possession sequence changes hands
    seq = pos.drop_duplicates("possession")
    turn = seq[seq.team != seq.team.shift()].iloc[1:]
    turnovers = pd.DataFrame(dict(t=turn.t.values, team=seq.team.shift()[turn.index].values))  # team that lost it
    return passes, shots, pos, turnovers


def match(ours, truth, tol):
    """Greedy one-to-one time matching. Returns number of matched pairs."""
    used, hits = set(), 0
    tt = truth.t.values
    for t in sorted(ours):
        j = np.argsort(np.abs(tt - t))
        for k in j:
            if abs(tt[k] - t) > tol:
                break
            if k not in used:
                used.add(k)
                hits += 1
                break
    return hits


def pr(hits, n_ours, n_truth):
    p = hits / n_ours if n_ours else float("nan")
    r = hits / n_truth if n_truth else float("nan")
    return round(100 * p, 1), round(100 * r, 1)


def fit_offset(our_t, truth_t):
    """Video time = match time + offset. Pick the offset that lines up the most passes."""
    best = max(np.arange(-60, 120, 0.25), key=lambda o: match(our_t - o, pd.DataFrame(dict(t=truth_t)), 1.0))
    return float(best)


def fit_offsets(our_t, truth_t, block_s=300, start=6.75, max_step=25):
    """Piecewise offsets for recordings with small time jumps (live-stream captures drop/repeat seconds).
    Each block's offset is searched within ±max_step of the previous block's. Returns t -> offset."""
    truth = pd.DataFrame(dict(t=truth_t))
    edges = np.arange(0, our_t.max() + block_s, block_s)
    offs, prev = [], start
    for lo in edges:
        w = our_t[(our_t >= lo) & (our_t < lo + block_s)]
        if len(w) < 10:
            offs.append(prev)
            continue
        prev = max(np.arange(prev - max_step, prev + max_step, 0.25), key=lambda o: (match(w - o, truth, 1.0), -abs(o - prev)))
        offs.append(prev)
    return lambda t: np.asarray(offs)[np.clip((np.asarray(t) // block_s).astype(int), 0, len(offs) - 1)]


def team_names(stats, names):
    """Our team 0/1 → real names. Brighter kit = the team whose name is given as 'light' (e.g. France in white)."""
    lum = [cv2.cvtColor(np.uint8([[[int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)]]]), cv2.COLOR_BGR2Lab)[0, 0, 0]
           for h in stats["team_colors"]]
    light, dark = names
    return {int(np.argmax(lum)): light, int(np.argmin(lum)): dark}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("events", type=Path)
    ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--from-min", type=float, default=0, help="score only match minutes in [from, to)")
    ap.add_argument("--to-min", type=float, default=1e9)
    ap.add_argument("--quiet", action="store_true", help="print one summary line instead of the tables")
    ap.add_argument("--light", default="France", help="team in the lighter kit")
    ap.add_argument("--dark", default="Spain", help="team in the darker kit")
    a = ap.parse_args()

    stats = json.loads((a.run / "stats.json").read_text())
    ev = pd.read_csv(a.run / "events.csv")
    shots = pd.read_csv(a.run / "shots.csv") if (a.run / "shots.csv").stat().st_size > 1 else pd.DataFrame(columns=["t", "team", "outcome"])
    sb_pass, sb_shot, sb_pos, sb_turn = load_statsbomb(a.events, a.period)
    name = team_names(stats, (a.light, a.dark))

    off_at = fit_offsets(ev[ev.kind == "pass"].t.values, sb_pass[sb_pass.complete].t.values)
    offset = float(np.median(off_at(ev.t.values)))
    lo, end = a.from_min * 60, min(stats["duration_min"] * 60 - offset, a.to_min * 60)
    win = lambda d, col="t": d[(d[col] >= lo) & (d[col] < end)]
    sb_pass, sb_shot, sb_pos, sb_turn = (win(d) for d in (sb_pass, sb_shot, sb_pos, sb_turn))
    ev = win(ev.assign(mt=ev.t - off_at(ev.t.values), team_name=ev.team.map(name)), "mt")
    shots = win(shots.assign(mt=shots.t - off_at(shots.t.values), team_name=shots.team.map(name)), "mt")
    goals = pd.DataFrame(stats.get("goals", []))

    rows = []

    def add(label, ours, truth, tol):
        hits = match(ours.mt.values if "mt" in ours else ours, truth, tol)
        p, r = pr(hits, len(ours), len(truth))
        rows.append(dict(stat=label, ours=len(ours), truth=len(truth), matched=hits, precision=p, recall=r))

    for team in (a.dark, a.light):
        add(f"completed passes · {team}", ev[(ev.kind == "pass") & (ev.team_name == team)],
            sb_pass[sb_pass.complete & (sb_pass.team == team)], PASS_TOL_S)
    add("completed passes · both", ev[ev.kind == "pass"], sb_pass[sb_pass.complete], PASS_TOL_S)
    add("turnovers (possession changes)", ev[ev.kind == "turnover"], sb_turn, PASS_TOL_S * 2)
    add("shots", shots, sb_shot, SHOT_TOL_S)
    if len(goals):
        goals = win(goals.assign(mt=goals.minute.map(lambda m: int(m[:2]) * 60 + int(m[3:]))).pipe(lambda g: g.assign(mt=g.mt - off_at(g.mt.values))), "mt")
    add("goals", goals if len(goals) else pd.DataFrame(dict(mt=[])), sb_shot[sb_shot.outcome == "Goal"], GOAL_TOL_S)

    sb_poss = sb_pos.groupby("team").dt.sum()
    sb_poss = (100 * sb_poss / sb_poss.sum()).round(1)
    our_poss = {name[int(k)]: v["possession_pct"] for k, v in stats["teams"].items()}
    sb_completion = {t: round(100 * g.complete.mean(), 1) for t, g in sb_pass.groupby("team")}
    our_completion = {name[int(k)]: v["pass_completion_pct"] for k, v in stats["teams"].items()}

    table = pd.DataFrame(rows)
    if a.quiet:
        r = table.set_index("stat")
        f1 = lambda k: round(2 * r.loc[k, "precision"] * r.loc[k, "recall"] / max(r.loc[k, "precision"] + r.loc[k, "recall"], 1e-9), 1)
        print(f"offset {offset:+.2f}  passes P{r.loc['completed passes · both','precision']} R{r.loc['completed passes · both','recall']} F1 {f1('completed passes · both')}"
              f"  turnovers F1 {f1('turnovers (possession changes)')}  shots {r.loc['shots','matched']}/{r.loc['shots','truth']} (ours {r.loc['shots','ours']})"
              f"  goals {r.loc['goals','matched']}/{r.loc['goals','truth']} (ours {r.loc['goals','ours']})"
              f"  passes {r.loc['completed passes · both','ours']}/{r.loc['completed passes · both','truth']}"
              + "".join(f"  {t[:6]} poss {our_poss.get(t)}/{sb_poss.get(t)} compl {our_completion.get(t)}/{sb_completion.get(t)}"
                        for t in (a.dark, a.light)))
        return
    out = [f"# Benchmark: {a.run.name} vs StatsBomb (period {a.period})", "",
           f"Video→match offset: ~{offset:+.2f} s (fitted per 5 min) · compared window: match minutes {lo / 60:.0f}–{end / 60:.0f}", "",
           table.to_markdown(index=False), "",
           "Possession / completion below are for the whole video, not the window.", "",
           "| team | possession % (ours) | possession % (StatsBomb) | pass completion % (ours) | pass completion % (StatsBomb) |",
           "|---|---|---|---|---|"]
    for t in (a.dark, a.light):
        out.append(f"| {t} | {our_poss.get(t)} | {sb_poss.get(t)} | {our_completion.get(t)} | {sb_completion.get(t)} |")
    out += ["", "Goals (ours): " + (", ".join(f"{g['minute']} {name[g['team']]}" for g in stats.get("goals", [])) or "none"),
            "Goals (StatsBomb): " + ", ".join(f"{int(r.t // 60):02d}:{int(r.t % 60):02d} {r.team}" for r in sb_shot[sb_shot.outcome == "Goal"].itertuples())]
    z = {name[int(k)]: v for k, v in stats["teams"].items() if "final_third_entries" in v}
    if z:
        out += ["", "| team | passes into final third (ours / real) | passes into box (ours / real) |", "|---|---|---|"]
        for t in (a.dark, a.light):
            sp = [e for e in json.loads(a.events.read_text()) if e["period"] == a.period and e["type"]["name"] == "Pass"
                  and e["team"]["name"] == t and "outcome" not in e["pass"]
                  and lo <= e["minute"] * 60 + e["second"] < end]
            en = np.array([e["pass"]["end_location"] for e in sp] or np.zeros((0, 2))) * [105 / 120, 68 / 80]
            st = np.array([e["location"] for e in sp] or np.zeros((0, 2))) * [105 / 120, 68 / 80]
            f3 = int(((en[:, 0] >= 70) & (st[:, 0] < 70)).sum())
            bx = int(((en[:, 0] >= 88.5) & (en[:, 1] >= 13.84) & (en[:, 1] <= 54.16)).sum())
            out.append(f"| {t} | {z[t]['final_third_entries']} / {f3} | {z[t]['passes_into_box']} / {bx} |")
        out.append("(ours: whole video)")
    text = "\n".join(out)
    (a.run / "benchmark.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
