# Overnight benchmark log — Spain v France (Euro 2024 SF), tactical camera vs StatsBomb

Ground truth: StatsBomb open data, match 3942752, first half. Tuning window = match minutes 0–20,
held-out window = minutes 20–40. All numbers below are produced by `python -m gegen.tune` / `gegen.benchmark`.

## What changed overnight (in order)

1. Detection cache keeps every ball candidate + low-threshold players → later stages re-run in seconds.
2. Ball path (Viterbi): one ball per frame chosen by confidence + physically possible motion; bonus for
   candidates at a player's feet.
3. Touches from path kinks (one-touch play) as well as "ball held at feet"; short ball gaps interpolated.
4. Blip cleaning: a single brief opposing touch between two touches of the same team = contested, not a turnover.
5. Goals: kickoff = teams split into halves **and** players standing still; goal time = when intense play last
   stopped before it; scoring team = longest run of touches before that. 3/3 goals right on the pro match,
   1/1 on the amateur match.
6. Keepers must stand at the end of the field of players (stops the referee being made a "keeper").
7. Benchmark fixes: StatsBomb possession now excludes dead-ball time (was making truth look like 43% Spain,
   real is 55%); video→match offset fitted per 5-min block (the stream recording drifts by up to ~15 s).
8. High-resolution detection (1120 px): pass recall 43%→55%.
9. Fine-tuned football detector (RF-DETR Medium on a CC BY 4.0 football dataset, 15 epochs, mAP50 0.88), run at 1344 px.
   Ball found at the passer's feet at real pass moments: Spain 46%→92%, **France 31%→79%** (the white-ball problem).
10. Ball-jump filter: a touch the ball would have to "teleport" into and out of (>25 player-heights/s ≈ 45 m/s,
    faster than any real ball) is a false ball (boots, heads), and a "pass" faster than that is rejected.
    Without it the better detector *over*-counted (Spain 257 passes vs 104 real); with it counts are close.

## Root cause found

At real pass moments a ball candidate is at the passer's feet 58% of the time for Spain (red) but only 37% for
France (white): the white ball disappears against white socks. This drives France's under-counted passes and the
Spain-leaning possession in minutes where France has the ball.

## Results

Tuning window = match minutes 0–20; **held-out = minutes 20–40** (never tuned on). Pass match = within ±2 s of a
StatsBomb completed pass. Reproduce: `python -m gegen.benchmark runs/bench_sf5 data/bench/events_3942752.json --from-min 20 --to-min 40`.

### Completed passes (both teams)

| setup | 0–20 P / R / F1 | 20–40 (held-out) P / R / F1 |
|---|---|---|
| start of night (576 px, hold-only touches) | — / 14 / — | — |
| 576 px + ball path + kinks | 43.7 / 43.2 / 43 | 29 / 38 / 33 |
| 1120 px | 48.8 / 54.6 / 52 | 39.9 / 48.9 / 44 |
| **fine-tuned 1344 px + jump filter (now)** | **62.7 / 57.3 / 60** | **50.8 / 69.9 / 59** |

### Counts vs real (final setup)

| stat | 0–20 ours | 0–20 real | 20–40 ours | 20–40 real |
|---|---|---|---|---|
| Spain completed passes | 119 | 104 | 108 | 81 |
| France completed passes | 50 | 81 | 79 | 55 |
| Spain possession % | 68 | 55 | 61 | 57 |
| goals (time) | 2 | 1 | 2 | 2 |
| turnovers | 110 | 26 | 103 | 16 |

### Honest verdict: not "almost identical" yet

- **Good:** pass detection roughly doubled in quality overnight and holds on the held-out window (F1 59 vs 60 —
  no overfitting). Totals are in the right range. Goal *times* 3/3.
- **Per-team pass counts swing ±30–40%** between windows (France under in 0–20, over in 20–40): touches in crowds
  still get credited to the wrong player/team.
- **Turnovers are bad** (precision 6–11%): same cause — a touch credited to a nearby opponent creates a fake turnover.
  Longer confirmation windows did not help (tested 0.5–∞ s). Needs better ball-owner attribution, not thresholds.
- **Possession** over-credits Spain by 4–13 points.
- **Goals:** times right, but the *scoring team* is wrong on 2 of 3 (the "longest touch run before the goal" rule is
  weak). With the fine-tuned detector a throw-in stoppage at ~6:40 also looks like a kickoff → 1 false goal.
  Every fix tried for it (stillness, ball position, kickoff length) broke the amateur goal, so it is left as is.
- **Shots** not scored here (OWLv2 goal finder needs the video pass; run without `--no-shots` on the GPU PC).

### Amateur match (no ground truth)
Jump filter cut the inflated passes 549 → 235 in 15 min (plausible); the one real goal is still found. Not yet
re-detected with the fine-tuned model.

### What would move the numbers next (in order)
1. **Ball-owner attribution:** pick the toucher using the ball's motion (who it moves away from / towards) rather
   than nearest feet in the image; players overlap in a wide shot.
2. **Pitch homography** (pitch lines → 2D): distances in metres instead of player-heights; fixes far-side players.
3. **Goal scorer** from the last shot (OWLv2 shots) instead of the touch run; reject kickoffs without a shot before.
4. Re-detect the amateur match with the fine-tuned model.

Fine-tuned checkpoint: `models/football/checkpoint_best_total.pth` on both machines (gitignored). Use it with
`python -m gegen.run VIDEO --resolution 1344 --weights models/football/checkpoint_best_total.pth`.

## Iteration 2 (morning)

| change | effect |
|---|---|
| **Goal scorer = opposite of the team that kicks off** (football rule: the conceding team restarts) | goal teams 1/3 → **3/3** correct; amateur goal still correct |
| **Possession = 3+ touches in a row** (StatsBomb counts established control, not every loose touch) | pass completion now close to real (table below); turnovers 110 → 51 (real 26) |
| Owner path with switch penalty (Viterbi over who has the ball) | no gain — owner flicker was not the problem; removed |
| "Goal needs a shot before it" | not used: shot detector found no shot before any real goal |

Pass completion % (ours / StatsBomb):

| window | Spain | France |
|---|---|---|
| 0–20 | 82 / 87 | 67 / 83 |
| 20–40 (held-out) | 83 / 83 | 75 / 81 |

Goals (0–40): ours 06:33 France ✗ (throw-in stoppage), 08:14 France ✓, 20:33 Spain ✓, 24:38 Spain ✓ — real: 08:01 France,
20:15 Spain, 24:23 Spain.

Still open, in order of payoff:
1. **Shots**: 1 of 7 matched. The fast-straight-ball + goal-mouth detector misses most shots (blocked shots in crowds,
   goal mouth often off-screen). This is now the weakest stat.
2. **France touches still under-detected** in some windows → possession leans Spain by 6–13 points.
3. **Turnover timing**: count is in range (51 vs 26) but only ~10% line up in time with StatsBomb's.
4. One false goal from a long throw-in stoppage.

## Iteration 3

| change | 0–20 pass F1 | 20–40 pass F1 (held-out) |
|---|---|---|
| start of iteration 3 | 59.9 | 58.6 |
| drop touches between a goal and its kickoff (celebration, ball walked back) | 60.9 | 61.1 |
| **depth correction**: vertical image distance ×2 (camera looks down at the pitch, so passes "into" the picture looked too short and were dropped as tracker id switches) | 65.3 | 61.9 |
| **dead-ball filter**: ignore touches while the ball sits still ~2 s (waiting for a throw-in / free kick). Half the false passes in 20–40 were players knocking the ball about during stoppages | **66.5** | **63.7** |

Tried and dropped (no gain, code removed): splitting tracks where shirt colour flips (tracker id swaps — real, but
fixing them made possession worse), velocity-matched owner choice, owner-switch penalty, longer blip runs,
pass only inside a possession run, kink-sharpness thresholds, motion-based dead time.

Current numbers (`python -m gegen.benchmark runs/bench_sf5 …`):

| | 0–20 ours / real | 20–40 ours / real |
|---|---|---|
| Spain completed passes | 113 / 104 | 109 / 82 |
| France completed passes | 48 / 81 | 74 / 55 |
| pass precision / recall | 71 / 62 | 56 / 75 |
| turnovers | 37 / 26 | 43 / 16 |
| goals (time, team) | 2 / 1 (1 false: throw-in stoppage) | 2 / 2 ✓ |

Diagnosis of what's left:
- **Possession leans Spain** (70–76% vs 55% in 0–20). Measured: during France's real possession in 0–20, Spain players
  are nearest the ball ~45% of the time — Spain press high, so the presser's feet are as close to the ball as the
  carrier's. Image-space proximity can't tell carrier from presser; needs pitch coordinates + who moves the ball.
- **Shots**: real shots are found as fast-ball candidates, but the goal-mouth check rejects them (goal often off
  screen, blocked shots barely move). Needs pitch calibration to know where the goal is.
- Both of those point to the same next big step: **pitch homography** (image → metres).

Amateur match (fine-tuned detector, `runs/am_ft`): goal still correct; 93 passes vs 233 with the generic detector —
no ground truth to say which is right; the fine-tuned model was trained on pro footage.

## Possession definition (product)

Possession now follows one explicit rule (`events.POSS_RULE = "control"`):
1. A team **gains** possession when it clearly controls the ball: 3 touches in a row (a pass + control, or a
   player dribbling).
2. It **keeps** possession until the other team clearly controls it — no timeout.
3. **50/50s and loose balls** don't change possession: it stays with whoever had it.
4. **Dead time counts for nobody**: ball waiting still for a restart, goal → kickoff.

Same accuracy as the old "until the next touch" rule on the benchmark (Spain 75% / 62% vs real 55% / 57%), but
it is explainable. The remaining gap is detection, not the rule: during Spain's high press the ball is often
nearest a Spain player even while France has it, so France touches are under-counted.

## Iteration 4: pitch calibration (image → metres)

New `gegen/pitch.py`: the camera sits at one spot in the stands and only pans/tilts/zooms. One frame calibrated from
7 landmarks gives the camera position; the rest of the match is followed by chaining frame-to-frame motion (ORB
features, 5×/s) and re-aligning the projected pitch markings to the detected white lines once a second.
40 minutes calibrated, **98% of the time locked** (median line error 7 half-res px). Split across both machines.

What pitch coordinates unlocked:

| | before | now |
|---|---|---|
| goals (time + team), 0–40 | 3/3 + 1 false (throw-in stoppage) | **3/3, no false goal** (kickoff must restart from the centre spot / teams in own halves) |
| shots matched (StatsBomb 7) | 1 (goal-mouth detector) | **4** (fast ball towards the attacked goal from ≤ 25 m, central) — but 21 flagged, precision 19% |
| pass F1 0–20 / 20–40 | 66.5 / 63.7 | 67.2 / 62.4 (distances in metres instead of a depth factor — same quality, no magic constant) |
| pass completion Spain / France (real 85 / 82) | 82 / 69 | **85.5 / 76** |
| per-player passes (Spain, rank correlation with StatsBomb) | — | **0.81** (France 0.23) |

New product features: **per-player cards** in the report — heat map, pass map (lost passes red), shot map,
distance covered, top speed. Players = formation roles (`gegen/roles.py`): 359 tracker fragments merged into
~11 per team by where each sits in the team's shape.

Limits: calibration needs one landmark frame per video for now (`--landmarks`); automatic first-frame search
works only near a known view. Possession still leans Spain (70% vs 56%). France per-player matching is loose.

### Per-player passes vs StatsBomb (0–40 min, our formation role ↔ real player by average position)

Keepers are now found by place (a track that lives in its own penalty area), which stopped Spain's keeper being
merged into a centre-back. Rank correlation of passes per player: **Spain 0.89, France 0.40**.
Examples (ours / real): Laporte 39/36, Nacho 32/25, Cucurella 29/24, Navas 8/9, Olmo 13/15, Fabián 20/16,
Yamal 15/12, Upamecano 11/11, Mbappé 10/9, Kanté 9/11. Misses: Rodri 34/21, Morata 11/3, Kolo Muani 14/5.
Reproduce: `python -m gegen.bench_players runs/bench_sf5 data/bench/events_3942752.json`.
Sample cards: `reports/player_cards_sample.png`.

## Possession from team shape

Football principle: with the ball a team spreads out ("make the pitch big"), without it it squeezes together.
With pitch coordinates we measure each team's outfield spread every frame; the wider team (smoothed ~3 s) has the
ball. Frame by frame this agrees with StatsBomb **88%** of the time vs 70% for the touch-based rule — it doesn't
need to see the ball, which is exactly where touches failed (high press, white ball on white kit).

| | 0–20 | 20–40 | 0–40 |
|---|---|---|---|
| Spain possession, touch-based | 75% | 62% | 70% |
| **Spain possession, shape-based** | **60%** | **58%** | **58.3%** |
| StatsBomb | 55% | 57% | 55.8% |

Used automatically when the camera is calibrated (`events.possession_by_shape`); touch-based remains the fallback.

## Iteration 5

- **Goal scorer with pitch coords**: the kickoff touch is the first one on the centre spot (a stray touch elsewhere
  had flipped goal 3). Goals 3/3, right teams, no false goal.
- **Goals attach to their strike**: the goal time is when play stopped; the strike is the team's last shot up to
  15 s before. Removed double-counted goal shots: shots now 19 flagged (real 7), 4 matched.
- **Annotated video minimap**: a live 2D pitch with every player and the ball (bottom-left).
- Tried: shape-based turnovers (counts close: 21/26, 19/16, but timing doesn't line up), shape prior for touch
  attribution (no gain). Both removed.

### Per-player matching, fairer comparison

StatsBomb locations are where a player touched the ball; our role positions averaged every frame (off-ball
positions sit more central), so wide players were mismatched. Matching roles to players by **where each role
touched the ball** (like for like): rank correlation of passes per player **Spain 0.85, France 0.66** (was 0.40).
France (ours/real): Saliba 20/19, Rabiot 14/15, Theo 14/14, Tchouaméni 12/14, Dembélé 10/12, Mbappé 10/9,
Upamecano 14/11, Kanté 9/11, Kolo Muani 10/5, Koundé 11/18.

Not attempted: amateur (Veo) footage calibration — low side camera on a multi-sport pitch of unknown size with
extra coloured lines; needs its own work and has no ground truth.

## After-match analysis views

- **Tactical view video** (`python -m gegen.tactical RUN [--from-s --to-s]`, also `tactical.mp4` in every calibrated
  run): the match from above — players with role numbers, 2 s trails, each team's outline, ball, possession.
- **Team shape** in the report: average formation with and without the ball, back-four line height, team length
  and width. Spain v France 0–40': Spain line 49 m from own goal with the ball / 34 m without; width 39 / 30 m.
  France 45 / 33 m; width 38 / 29 m. (No ground truth for these; they are consistent with the footage.)
- **Pass networks** per team in the report (`maps.pass_network`): roles at their average on-ball position, edges
  by passes between each pair. Sample: `reports/pass_networks.png`.
- Tactical view keeps off-camera players at their last known spot (faded, up to 10 s) so both shapes stay whole.

## Fast detector (`--fast`): half precision, compiled

3× faster on the RTX 3060 Ti (40-min benchmark detection ~35 min instead of ~100; a 90-min match ≈ 75 min).
Team-level numbers unchanged or slightly better: pass F1 65.9 (vs 64.9), possession Spain 57.3% (vs 58.3%, real
55.8%), completion 84.9/75.8, goals 3/3, shots 4/7.
Per-player rank correlation moved a lot (Spain 0.85 → 0.73, France 0.66 → 0.16) with only slightly different
tracking — so **the per-player numbers are unstable**: small tracking changes re-split fragments into roles.
Treat per-player figures as indicative until player identity is more robust (jersey numbers / appearance re-ID).

### Per-moment roles (stabler per-player stats)

Passes, shots and positions are now credited to the role the player held *at that moment* (per-frame optimal
matching), not to his tracker fragment's majority role. Rank correlation of passes per player with StatsBomb:

| run | per-fragment (old) Spain / France | **per-moment (now)** Spain / France |
|---|---|---|
| normal detector | 0.85 / 0.66 | 0.58 / 0.58 |
| fast detector | 0.73 / 0.16 | 0.70 / 0.82 |

Worst case 0.58 instead of 0.16, and better on average: the number no longer collapses when tracking splits
differently. Used in player cards, pass networks and shot maps.

### Passes into the final third / box (new stat, 0–40')

| team | into final third (ours / real) | into box (ours / real) |
|---|---|---|
| Spain | 18 / 20 | 6 / 6 |
| France | 10 / 13 | 4 / 5 |

In the report's team table and printed by `gegen.benchmark`.
Progressive passes (10 m+ forward), ours / real: Spain 46 / 47, France 30 / 39 — added to the report.
Long passes (≥ 30 m) are **not** reported: Spain 28 / 13, France 8 / 17 — a missed middle touch turns two passes
into one long one, and France's lofted balls are hard to see.

### Shots: a shot stops play

A shot usually ends play within seconds (goal kick, corner, keeper's hands, goal); a cross or cut-back usually
doesn't. Keeping only candidates followed by a stoppage within 6 s: **10 flagged (was 19), still 4 of 7 found**,
precision 40% (was 21%). Risk: a blocked shot where play continues is dropped.

xG (simple distance/angle model) vs StatsBomb: France 0.36 vs 0.38 (3 vs 3 shots), Spain 0.84 vs 0.37 (7 vs 5).
Not in the report yet — Spain's extra shots still double its xG.

## Iteration 6: fixing Spain's pass over-count

Over 0–40 France's pass count was right (135/136) but Spain's was +31% (242/185). 53 of Spain's 98 false passes
happened while France had the ball (by team shape). Locating the passes such a filter would remove showed where
the shape signal is trustworthy: in the passing team's **own defensive third** almost all of them are fake
(Spain 28 fake / 2 real, France 18 / 4 — blocks and clearances under attack strung into "passes"); further up
it removes as many real passes as fake ones. Rule: a pass or turnover starting in a team's own third, while that
team clearly doesn't have the ball by shape, is dropped (`events.keep_in_possession`).

| fast run, 0–40 | before | after | real |
|---|---|---|---|
| passes total | 377 | **325** | 321 |
| pass F1 (0–20 / 20–40) | 68.8 / 62.5 | **68.5 / 66.2** | — |
| Spain / France | 242 / 135 | 212 / 113 | 185 / 136 |
| completion Spain / France | 85 / 76 | 86.5 / 75.8 | 84.9 / 81.9 |
| into final third / box (Spain) | 18 / 6 | 18 / 6 | 20 / 6 |

Normal-detector run: pass F1 64.9 → 66.4, turnover F1 19.1 → 21.4.
Rejected: filtering everywhere (France lost 35 real passes), team-relative shape (possession collapses to ~50%),
shape lag (no gain).

### Shots: speed floor and one shot per attack

A shot leaves the foot at 12 m/s or more (slower candidates were crosses / passes, ~9 m/s), and strikes by one
team within 10 s are one attack. Both runs: **7 flagged, 4 of 7 matched (precision 57%, was 40%)**;
Spain 5 shots (real 5), France 2 (real 3). xG with the simple model: Spain 0.61 vs 0.37, France 0.26 vs 0.38 —
still not in the report.

### Automatic first-frame calibration: tried, not shipped

Goal: drop the 4-click landmark step. Tried (in order): grid of plausible camera positions behind the halfway
line + pan/tilt/zoom search + joint refinement of position and view; coarse-to-fine line matching; random restarts;
height / visibility constraints (stopped "ground-level" degenerate answers); three frames sharing one camera
position. Best result: camera 10 m too far back (52, 128, -30 vs hand-calibrated 51.5, 118, -28); even started
from the right view, that position fits worse (line error 11.0 vs 7.9). Line matching alone leaves distance /
height / zoom too loosely tied together. A wrong calibration silently corrupts every pitch stat, so the click tool
stays. Proper fix: a learned pitch-keypoint detector, which needs footage from several stadiums.

## Second match: Brazil 4–1 South Korea (World Cup 2022, round of 16, first half) — no tuning

Different stadium (Stadium 974), different camera (high, behind one goal, looking along the pitch), different
kits (yellow v red), upload re-framed by the uploader (SCOUTear watermark). StatsBomb match 3869253.

### Image-only pipeline (no calibration), untouched settings

| | ours | real |
|---|---|---|
| pass F1 | **76.7** (P 82, R 72) | — |
| pass completion Brazil / Korea | 87.5% / 87.6% | 88.9% / 86.5% |
| turnover precision / recall | 36 / 43 | — |
| possession Brazil (touch-based) | 50% | 55% |

Better than Spain v France on passes: the high angle separates players better.

Goals were 1/4: the image-only kickoff test assumed a side camera (teams split left/right in the image). Now it
uses pitch length when calibrated, else either image axis → 3/4 matched (plus 2 false: a penalty stoppage and
a missed first kickoff). Spain v France unchanged (3/3).

### Calibration on a re-framed upload

- Camera model (fixed pan/tilt/zoom) fit the landmark frame only after adding a principal point (the upload is
  cropped: lens centre at (1003, 807), not the image centre) — line error 4.6. But tracking drifted within ~30 s.
- Found two reasons: (1) frame-to-frame motion from features everywhere is biased on this upload; (2) the
  correction against the lines wasn't strong enough to pull back. Fixes: motion from grass only, automatic
  detection of burnt-in overlays (pixels that never change across the video), and **homography mode** — one
  homography per frame, corrected every 0.4 s, coarse-to-fine. That holds lock (line error 4.4–7.7 through pans
  and zooms) at ~12x real time, so the video is calibrated in parallel segments around several landmark frames.
- Productised: `--calib-mode homography` (default), landmark tool and pipeline accept several frames.

### Calibrated pipeline on both matches (same settings)

Goal detection reworked with pitch coordinates: **a goal puts the ball in a goal mouth.** The last ball-in-goal
episode before a kickoff gives the goal time (instead of "end of intense play", which long celebrations
delay) and the scorer (the team attacking that goal); kickoffs with no ball in a goal are stoppages, not goals.
Kickoff test in metres: each team's median at least 2 m into its own half (strict per-player halves failed on
the end-on camera). Penalties (no touches before) allowed.

| | Brazil v South Korea (untuned) | Spain v France |
|---|---|---|
| goals (time + team) | **4/4** (06:29, 12:16, 28:04, 36:03 vs 06:41, 12:18, 28:13, 35:45) | **3/3** (08:09, 20:23, 24:21 vs 08:01, 20:15, 24:23) |
| completed passes total | 420 / 530 | **319 / 321** |
| pass F1 | **74.7** | 66.9 |
| pass completion | 87.4 / 87.2 vs 88.9 / 86.5 | 86.1 / 76.0 vs 84.9 / 81.9 |
| possession (Brazil / Spain) | 49% vs 55% | 57% vs 56% |
| per-player passes (rank corr.) | 0.78 / 0.41 | 0.65 / 0.78 |
| shots matched | 2 / 14 | 3 / 7 |

Shape possession is 82% right frame by frame on Brazil v Korea (88% on Spain v France), but its errors there
don't cancel: Brazil spells read as Korea 21% of the time, Korea as Brazil 15% → 49% instead of 55%.
Brazil attacked the far end all half (80–110 m from the camera): Brazil pass recall 57% vs Korea 72%, and most
of the 14 shots were far-end.

Shot rules swept on both matches together: speed cap 40 → 80 m/s finds one more Spain v France shot (4/8,
same 7 flagged), no change on Brazil v Korea. Looser stoppage / speed-floor rules add as many false shots as
real ones. Brazil v Korea stays at 2–4 of 14: most shots were at the far end where the ball path is noisy.

Tried and dropped: **tiled detection** (also running the detector on crops of the far end). On a 30 s clip it
found 8% more players and a confident ball candidate in 99% of frames (vs 94%), but on the full match it made
the analysis worse (Brazil passes 209 → 136, a goal lost) — the merged crop detections disturb tracking / team
assignment. Code removed.

## Night 2 (2026-11-30): fast loop, decoy balls, possession fix

**Iteration speed.** `python -m gegen.iterate` re-scores both matches from cached tracks in ~1 min
(`--rebuild` redoes ball path / teams / roles in ~3.5 min; `--save` makes that the new cache). `gegen.sweep` runs
`--set module.NAME=v1,v2` grids over both matches in parallel; both machines run sweeps (GPU PC ~140 s per rebuild).
A cached `own_goals` lookup that was recomputed ~700k times per run was memoised (~2 min saved per full run).

**Decoy balls (kept).** Mapping every ball candidate to the pitch over the whole match shows fixed spots that look
like a ball all match: a spare ball on the far goal line in Brazil v Korea (one 1 m cell holds a candidate in 1,300 of
3,000 s; a normal cell ~4 s), balls by the touchline, penalty spots. The ball path jumped to them whenever the real
ball was hard to see, which made fake "ball in the goal mouth" moments and hid real shots. `ball.drop_decoys` flags
low-confidence candidates in cells occupied > 3% of the match (and > 3 m off the pitch); shots and goal-mouth logic
skip flagged frames. Blanking them outright was worse (the gaps turn into fake passes: Spain v France +30 passes).
Shots: Brazil v Korea 2/14 → 5/14, Spain v France 4/7 → 3/7, same number flagged (12). Passes/possession unchanged.

**Possession: people off the pitch (kept).** Team shape over-credited the dark-kit team by ~5 points on both
matches. Team 0 had 10x more "players" standing off the pitch (assistant referees, bench staff in dark kits)
whose distance from the team inflated its spread. Shape now uses only people on the pitch (`SHAPE_ON_PITCH`):
Brazil v Korea possession 49.6 / 50.4 → **55.5 / 44.5 (real 55.2 / 44.8)**, pass F1 74.7 → 75.4; Spain v France unchanged.

Tried and dropped tonight: ball-trajectory shot finder (ball arriving at a goal mouth, traced back to the strike) —
adds no real shots on top of the touch-based finder; third colour cluster (referees) removed from teams — Brazil v
Korea possession worse (47.4 vs 44.8).

More tried and dropped (night 2), each measured on both matches:
- **Turnovers from shape-possession flips**: Spain v France turnover F1 18 → 27 but Brazil v Korea 39 → 24.
- **Completion from "kicked" turnovers only** (lost ball travelled ≥ 3 m): total completion error over the four
  teams 9.5 → 8.7 points: noise-level; France stays ~5 points low.
- **Shot stoppage window** 6 → 20 s: +1 real shot, +3 false.
- **Finer benchmark time alignment** (60 s blocks, dynamic programming): no extra real matches (216 = 216), so the
  Spain v France pass errors are not a clock artefact. Null test: random pass times match 36% of StatsBomb passes at
  ±1.5 s (dense events), so pass precision should be read against that baseline.
- **Set pieces** (throw-ins / corners / goal kicks) from still-ball stretches or ball-out-of-play: 0/14 throw-ins on
  Spain v France, 118 "throw-ins" for 12 real on Brazil v Korea — a ball held overhead or in the air projects off the
  pitch. Needs a cleaner ball first.
- **Possession-aware touch attribution** (touch goes to the team that has the ball by shape when its player is
  nearly as close as the opponent): Brazil v Korea pass F1 +0.6, Spain v France −0.5. Removed.
- Shape smoothing 25/45/75 frames × min players 5/6/7: flat (possession within 1 point, pass F1 within 0.5) — the
  current setting sits on a plateau.

Why real passes are still missed (both matches, per missed pass): the receiving touch is credited to the other team
(a presser beside the receiver) ~40%, no touch detected near the pass ~25% (Brazil v Korea far end), removed by the
possession filter ~15%, touch dropped as dead ball / no receiver seen the rest.

**Kit-switch track splitting (kept) — the biggest gain tonight.** ~15% of player rows sat in tracks whose shirt
colour flips between the two kits: the tracker swapped a player of one team for one of the other (crossing runs,
pressing). The whole track then carried one team, so receivers were credited to the opponent. `split_by_kit` gives
a new id to every stretch of ≥ 25 analysed frames (~2 s) whose colour clearly matches the other kit (closer by
ratio 0.7), then teams are re-assigned. Swept run 6/12/25 × ratio 0.7/0.85 on both matches; 25/0.7 is best on both.

| | before | after |
|---|---|---|
| Spain v France pass F1 | 67.0 | **69.7** |
| Spain v France possession (real 55.8 / 44.2) | 58.0 / 42.0 | **55.8 / 44.2** |
| Brazil v Korea pass F1 | 75.4 | **79.4** |
| Brazil v Korea possession (real 55.2 / 44.8) | 55.5 / 44.5 | **55.4 / 44.6** |
| Brazil v Korea turnovers F1 | 39.3 | 42.0 |
| Spain completion (real 84.9) | 86.8 | 90.7 (worse) |

**Ball-only tiles (dropped).** Zoomed crops of the far side's upper picture band (2x pixels per object), ball
candidates only, ~1 h GPU per match. Coordinates line up (0.6 px median against full-frame balls), but ~30% of
confident tile candidates are heads/socks: added as-is, Brazil v Korea pass F1 79.4 → 71.1 and a goal lost; only in
frames without a confident full-frame ball and at reduced confidence: 79.4 → 79.5 (noise). Not worth an extra GPU hour.
Far-end players stay the limit; that needs a detector trained on small far players, not crops.

**Detector at native resolution (dropped).** 1792 px input instead of 1344 (the video is 1920 wide, so 1344
downscales): on the 30 s far-end clip the same far players (17.5 vs 17.6 per frame) and far ball frames (84% both),
3x slower. Resolution is not the far-end limit.

**New stat: pressures (approximate, kept).** StatsBomb logs a Pressure when a defender closes down the player on
the ball. Ours: one per live touch where an opponent ends within 3 m of the player on the ball, having closed in by
2.5 m (swept radius 2–5.5 m × closing 0–3.5 m on both matches). Team totals: Spain v France 40 / 55 (real 49 / 67),
Brazil v Korea Korea 75 (real 85), Brazil 84 (real 55). About 25% off on average; single pressure moments match
poorly (F1 ~0.35). Shown in the report as "Pressures on the ball (approx.)".

**Touch-free kick finder for shots (dropped).** Ball accelerating towards a goal mouth from within 20–30 m, no touch
needed: adds only false shots (combined shot F1 0.50 → 0.41 at best).

**Touch radii re-tuned on both matches (kept).** Hold radius 0.6 → 0.5 player-heights, kink radius 1.0 → 1.3
(grid 0.4–0.8 × 0.8–1.3 on both; 0.4–0.5 × 1.0–1.3 is a plateau within ±0.5 F1, picked a point inside it).
Pass F1 Spain v France 69.7 → 71.8, Brazil v Korea 79.4 → 79.9; goals, possession, shots unchanged.
No effect / not kept: occlusion radius 1.0–2.0 (no change), minimum pass 2 player-heights (+0.2 F1 but Spain v
France over-counts 360 vs 321), possession-filter zone/margin (Brazil v Korea prefers a 2 m margin, Spain v France 0).
Detector resolution and per-player role assignment on the pitch only: no gain (logged above).

**xG per shot (kept, per shot only).** Logistic model on distance and goal-mouth angle, fitted on 2,694 non-penalty
shots from StatsBomb open data (Euro 2024 + World Cup 2022, both benchmark matches excluded). 5-fold CV AUC 0.74
(StatsBomb's own xG, with body part / defenders / situation: 0.81), correlation with StatsBomb xG 0.71, average xG
equals the goal rate. Each detected shot gets `xg` in shots.csv; player shot maps size markers by xG. Team xG totals
are **not** reported: with ~40% of shots found they come out far too low (Brazil 0.44 vs real 2.47).

**Kickoff timing from the ball (dropped).** Post-goal dead time is 9–25 s off in 3 of 7 goals (play resumes
earlier/later than our "teams in their halves and still" stretch ends). Using the moment the ball leaves the
centre spot: Spain v France pass F1 71.8 → 70.7 (after one goal the broadcast showed a replay, the ball is never
on the spot in our path), Brazil v Korea unchanged. Dropped.

**Decoys inside the ball path (dropped).** 14 of Brazil v Korea's "no touch near the pass" misses have the path
parked on a decoy while the real ball is in play. Making decoy candidates cheaper to skip (confidence x 0.5 … 0.1),
alone or with a cheaper "no ball" state (NONE 1.5 / 2.0): always worse — pass F1 Brazil v Korea 79.9 → 71.5–80.2,
Spain v France 71.8 → 65–71, extra false goals. With the decoy gone the path picks other low-confidence junk; the
decoy is a useful "parking spot". Current ball-path costs stay.

**Keepers from unassigned tracks (kept).** A keeper's kit matches neither team, so the keeper often stays
unassigned (Brazil v Korea: 33,840 unassigned player rows inside the penalty areas, only 15 keeper touches all half).
An unassigned track that spends ≥ 80% of its time in one penalty area now becomes that goal's keeper.
Brazil v Korea pass F1 79.9 → 80.8, turnovers 43.7 → 45.5; Spain v France pass F1 71.8 = 71.8, turnovers 18.4 → 20.2.
Keeper-touch shot evidence (an opponent's touch 5–25 m out followed by a keeper touch) was tried before this and
added only false shots.

**Keepers re-teamed by the box they live in (kept).** France's keeper's kit is closer to Spain's colours, so he was
"Spain's keeper" standing in France's box (Spain had 8x more keeper rows than France): every Spain cross he caught
became a completed Spain pass into the box. A track living ≥ 80% of the time in one penalty area now belongs to
the team defending that goal, whatever its colour says. Spain passes into the box 15 → 10 (real 6), keeper rows
balanced; pass F1 Spain v France 71.8 → 72.1, Brazil v Korea 80.8 → 81.1; Spain completion 89.9 → 88.6 (real 84.9).

Also tried (night 2, dropped): possession-run length 2/3/4 × blip confirm 0.5/1/2 s (current 3 / 0.5 s best on
Brazil v Korea, turnovers 46; completion moves ±7 points either way); goal time from the *first* ball-in-goal
episode before the kickoff instead of the last (fixes one goal's time, breaks two: goals 7/7 → 5/7).

### Calibration speed (5-min stress test, 2400–2700 s)
| setting | time | median / p90 error vs stored calibration |
|---|---|---|
| refine 0.4, clips (20, 8) (old default) | 11.5× real time | 0.15 m / 0.66 m |
| refine 0.8, clip (8) only | 4.5× | 0.26 m / 1.64 m — dropped (loses lock after drift) |
| refine 0.8, clips (20, 8) | 6.8× | 0.17 m / 0.63 m — **kept, new default** |

### Shot detection follow-up (dropped)
Traced every real shot (7 + 14) through the shot finder. Misses split three ways:
- **No ball or no touch at the strike (about half):** the ball isn't seen, or the strike isn't registered as a touch,
  so there is nothing to tune. Examples: Spain 2417 and France 1104 have no ball rows at all; Brazil 399 and 737 have no touch near the strike.
- **Just under the thresholds (about a third):** speed 9–11 m/s (floor 12), 26–29 m out (limit 25), or the ball 3.1–3.6 m from the foot (limit 3).
- **Rejected by the last check (Brazil 2712):** a save where play went on for 16 s, so the "play stops within 6 s" check failed.

Swept on both matches (24 combinations each, split across both machines): min speed 9 / 10.5 / 12, max distance
25 / 30 m, window 0.6 / 1.0 s, foot distance 3 / 4 m. Best was +1 real shot on Brazil v Korea (6/14), but it cost
+4 false on Spain v France (11 flagged for 7 real). A second test let a keeper touch by the other team
within 2–3.5 s stand in for "play stopped": +0 real, +1 false. Both dropped; the defaults are unchanged.
Shot recall is limited by the ball path at the strike, not by the rules.

### More ball candidates per frame (dropped)
The detector kept only the top 5 ball candidates per frame, and near the goal fixed objects (the post, the corner
flag area, an off-pitch spot) take 3–4 of those slots. Re-detected Brazil v Korea on the GPU PC keeping 15
(37,518 frames, ~35 min), swapped in only the ball candidates and rebuilt. Each row is compared with the baseline
(shots 5/14, pass F1 81.1, turnovers 46.4):
| candidates | shots | pass F1 | turnovers F1 |
|---|---|---|---|
| 15 per frame, confidence ≥ 0.05 | 4/14 | 80.6 | 42.0 |
| 15 per frame, confidence ≥ 0.1 | 4/14 | 80.6 | 43.0 |
| same + measure shots from the foot over a 1.5 s gap | 4/14 | 80.6 | 43.0 |
More candidates only give the path more junk to pick. Not run on Spain v France; the gap option was removed.
Next idea: detect the ball at full frame rate (stride 1) only in windows near the goals, because the struck ball is
blurred across 2–3 m between frames at stride 2.

### Trajectory shots (kept)
Your idea: if team A had the ball, and it then travels in a straight line towards team B's goal and into the box,
count a shot. This differs from the two dropped trajectory finders by requiring possession and a straight path.
The standalone scorer computed the path features once and swept 864 settings on both matches. Rule kept:
- the attacking team made the last touch, within 3 s;
- the ball's path over 1.2 s is a straight line (rms ≤ 0.5 m) at ≥ 8 m/s;
- it starts ≤ 30 m from goal and ends within the box depth (≤ 16.5 m from the goal line);
- the line crosses the goal line within 7 m of the goal centre.
It only adds shots the touch-based finder missed (none within 3 s of an existing shot), one per attack.

| | before | after |
|---|---|---|
| Brazil v Korea shots | 5/14 found (6 flagged) | **7/14 (9 flagged)** |
| Spain v France shots | 3/7 (5 flagged) | 3/7 (5 flagged): no setting finds more; its misses have no ball path |

Passes, turnovers, possession and goals are unchanged. Neighbouring settings give 6 of 7 flagged on Brazil v Korea,
so the result isn't one lucky point. With 21 real shots in total, though, this is still a small sample.

### Missed-shot rules (2 kept, 1 dropped)
Traced the 11 still-missed shots. Their causes: goal shots timed at the wrong moment (3), blocked or saved at
once so the ball looks slow (4), too far out or inside a stretch marked as dead play (2), ball not seen (3), and no
footage of the shot (1). These counts overlap: Brazil 06:41 is both a mistimed goal and inside a dead stretch.
- **Goal shot at the scoring team's last touch (kept):** previously, when no shot was found before a goal, it was
  logged when the ball reached the goal mouth, up to 5 s after the strike. Now it's the scoring team's last touch
  within 6 s before that. Spain v France 3/7 → 4/7, no extra flags.
- **Blocked / saved at once (kept, strict):** an attacker's touch within 20 m of goal, an opponent touches it within
  0.5 s nearer the goal, and the line from kicker to blocker crosses the goal line within 3 m of the centre (a pass
  across the box doesn't). Brazil v Korea 7/14 → 8/14 (9 → 10 flagged); Spain v France 4/7 with 5 → 7 flagged.
  Shot-match F1 over both matches 0.629 → 0.632; shot totals move closer to the real ones (10 vs 14, 7 vs 7).
  Looser versions (aim 5–7 m, from 25–30 m, gap 1 s) flagged up to 23 on Spain v France.
- **Dead-ball grace (dropped):** let a shot start in the first 2 s of a dead stretch. No change on either match.

Still missed, needing better video data or human review: France 18:16 (ball only on decoys), Brazil 48:08 and 48:09
(save and rebound, ball mostly on decoys), Spain 39:59 (no ball or touches in view: replay/close-up), plus slow
long-range efforts with no block or save in range.
Shots now: Spain v France 4/7 (7 flagged), Brazil v Korea 8/14 (10 flagged), up from 3/7 and 5/14 this morning.

## External tools, measured on our matches (2026-11-30 / 12-01)

| Tool | What it does | Result on our footage | Verdict |
|---|---|---|---|
| Expected threat (xT, public 12x8 grid as in socceraction) | value passes by how much they raise the chance of scoring | positions 3-5 m from StatsBomb's; pass xT correlation 0.38 (Spain v France), 0.71 (Brazil v Korea); team ranking right but totals 3-15x too low (we miss passes near the box) | usable as a relative per-player metric only; socceraction itself pins numpy<2 and broke our environment, so use the grid directly |
| SigLIP + UMAP + KMeans teams (roboflow/sports) | team assignment from image embeddings of player crops | agreement with our kit-colour teams by player time: 51% with 2 clusters on both matches (splits by something else); 95% with 3 clusters on Spain v France, 50% on Brazil v Korea (screen capture, small players) | dropped: no gain where it works, fails where our method works |
| PnLCalib (keypoint + line model) + our line refinement | automatic first calibration | Spain v France: 80% of sampled frames clean, 20 anchors median 0.98 m from the hand calibration; worst anchor 33 m → 13.8 m after the camera-position agreement filter; Sunday league (Veo): 9% clean, median 7 m; Brazil v Korea (high tactical camera; re-checked 12-01: proposals are garbage even at looser thresholds, focal 0 to 10^9 px): 0% | kept as gegen/autocalib.py: automatic when the fits are clean, otherwise the dashboard asks for pitch points |
| box2boxcam ball detector (YOLO26s, amateur night footage) | ball detection | on its own held-out test match (219 balls): finds 100 (46%), 56 of 149 tiny, 101 false at conf 0.25, 29 ms/frame. Our RF-DETR at 1344 px finds 145 (66%), 90 tiny, 269 false, 183 ms/frame; equal at an equal false-alarm count. Our RF-DETR at 576 px: 75 found | not an upgrade for our offline pipeline; its 4,700 amateur training frames are worth adding to ours |
| OpenSportsLib ball-action spotter (12 classes, SoccerNet 2025) | events straight from video | 3 min of Spain v France: max pass confidence 0.39-0.43; at best 4-5 of 22 real passes, below random times (6.1). Same at its exact 398x224 input size. It samples ~2 frames/s | dropped as packaged; would need SoccerNet-style preprocessing or retraining |

Our own pipeline on the same 3 minutes: 12 of 22 passes (completed passes only, F1 57%).

## Night 3 (2026-12-01): ball detector retrained with box2boxcam's amateur images

**Training.** Our RF-DETR Medium detector continued from its current weights (lr 5e-5, 896 px, 10 epochs, ~55 min
on the GPU PC) on our Roboflow set + box2boxcam's 2,361 amateur night-match images (`data/ft2`: 2,532 train /
535 valid / 526 test; his held-out match stays in test only). Validation (ball + player) mAP50 0.852 → 0.863.

**His held-out match (396 frames, 219 balls, 149 of them ≤ 16 px), same 1344 px input as the pipeline:**

| threshold | old: found / false | new: found / false |
|---|---|---|
| 0.25 | 145 / 269 | **151 / 165** |
| 0.35 | 130 / 182 | **143 / 128** |
| 0.45 | 113 / 143 | **126 / 114** |

Same speed (170 ms/frame unbatched). The gain is mostly fewer false balls (−39% at 0.25), not more found balls.
The match-level test (ball candidates swapped, everything else from the same caches) follows below.

**On our matches it is worse (dropped as default; kept as `models/football_v2` on the GPU PC).** Ball candidates
swapped (same fp16 settings: an fp16 re-run of the old model reproduces the cache exactly), everything else from the
same caches; the baseline re-run with today's code reproduces the cached numbers exactly.

| | old detector | new detector | both models' candidates |
|---|---|---|---|
| Brazil v Korea pass F1 | **81.1** | 78.3 | 80.0 |
| Brazil v Korea shots found (of 14) | **8** | 5 | 7 |
| Brazil v Korea goals (of 4) | **4** | 3 (+1 false) | 3 |
| Brazil v Korea turnovers F1 | **46.4** | 38.3 | 44.3 |
| Spain v France pass F1 | **72.1** | 68.2 | – |
| Spain v France turnovers F1 | 21.0 | **28.3** | – |
| Spain v France shots / goals | 4/7, 3/3 | 4/7, 3/3 | – |
| Sunday league: human-confirmed shots kept (of 6) | **6** | 2 (+ the 1 rejected) | – |

Why: in frames where the two models disagree, the new model is confident on balls lying still (spare balls by the
touchline, typical of his training footage) and less confident on the ball in play among players; the ball path then
parks on the still balls more often. His test match improves mostly because false alarms drop, but our ball path
already filters most false alarms through motion, so it gains nothing there and loses in-play balls.
In the dashboard as "… · new ball detector" (matches 4–6) for side-by-side viewing.

**Also tried tonight (dropped):**
- *New model as a second opinion:* old candidates kept, those the new model doesn't also see get confidence × 0.7.
  Brazil v Korea pass F1 81.1 = 81.1, shots 8/14 =, turnovers 46.4 → 42.3. No gain.
- *PnLCalib on Brazil v Korea with looser thresholds* (keypoints 0.15, lines 0.5): proposals now come back but are
  garbage (camera 40–200 m away, focal 0 … 10^9 px; best line-fit cost 9, clean is ≤ 6). The camera is a high
  tactical one, not a screen capture as logged before. The dashboard asking for points stays the right call there.
  Sunday league is a 3G pitch with orange/blue lines for other sports and extra goals, which a broadcast-trained
  keypoint model can't separate.
- *Every frame instead of every second one* (the "next idea" for shots): not a config switch. About a dozen
  ball/event/possession rules count analysed frames (touch length, gap filling, shape smoothing, still-ball windows)
  and were tuned at 15 analysed fps; at 30 they would all mean half the time. Needs those rules moved to seconds
  first, then a re-tune. Not started.

**Dashboard (kept):**
- Team stats tab: "Compare with another analysis" table when the same fixture was analysed more than once
  (e.g. the new-ball-detector versions): every team stat side by side, differences highlighted.
- Match list: each row shows its title (so versions are told apart) and how many shots still need review.

**Goal visits the ball path jumped into (kept).** Traced Brazil v Korea's six missed shots: at every one the ball path
has a ball in every analysed frame (so "every frame instead of every second" would not help), 3 sit on decoy spots,
2 are saves the rules don't catch, and the 35:45 goal was timed at 36:03. There the ball goes in at 35:43, is
carried towards midfield, then the path jumps 44 m in one step onto the spare ball on that goal line; "last
goal-mouth visit before the kickoff" picked the jump. Goal-mouth visits entered by a jump of > 25 m from the previous
ball position (within 1 s) are now skipped when choosing the goal moment (an entry speed test can't separate them:
the path is noisy just before the real goal too, 44 vs 45 m/s; jump size is 4.9 m vs 43.7 m).
Brazil v Korea: goal 36:03 → **35:42** (real 35:45), shots **8/14 → 9/14** (9 of 10 flagged are real); Spain v France
and the Sunday league goal unchanged; passes / possession / turnovers unchanged. Test in tests/test_events.py.
The dashboard's Brazil v Korea entry was not re-imported (it would replace the goal shot you confirmed with an
unreviewed one at the new time).

## Night 3, second half (2026-12-01, early morning): six ideas measured, none kept

Baseline (unchanged at the end): Spain v France pass F1 72.1, turnovers 21.0, shots 4/7, goals 3/3;
Brazil v Korea pass F1 81.1, turnovers 46.4, shots 9/14, goals 4/4.

- **Re-appearance speed limit in the ball path** (after "no ball", a candidate can only be picked if it is reachable
  from where the ball was last seen at ≤ 20 / 35 m/s + 5 m). Aim: stop the path hopping onto spare balls (Brazil v
  Korea 48:08, two missed shots: the marker sits on a ball by the corner flag while the shot happens in the box).
  Much worse: pass F1 81.1 → 63, 72.1 → 63–69, goals lost. The "no ball" state remembers one last position; when
  that one is wrong the real ball is locked out. Removed.
- **Still, lonely path stretches removed and the path re-run** (path still within 1 m for 1.5 / 4 s with nobody
  within 3 player-heights). Flags ~21% of Brazil v Korea's path seconds (dead balls by the touchline, spare balls).
  Brazil v Korea pass F1 81.1 → 79.2 / 79.7 and a false goal; Spain v France unchanged. Same lesson as the earlier
  decoy test: without the parking spot the path picks other junk. Removed.
- **Learned pass filter** (gradient boosting over consecutive touch pairs: distance, gap, speed, touch lengths,
  team pattern, pitch position), trained on one match, tested on the other. Below the hand rules both ways:
  Spain v France 69.2 → 67.2, Brazil v Korea 82.1 → 65.9–75.9 (pre-possession-filter numbers). Two matches are
  not enough to learn from; the rules stay.
- **Ambiguous touches re-credited** (a touch between two touches of the other team, with a player of that team
  almost as close to the ball, goes to that player). Ratio 1.2 / 1.5 / 2.0: pass F1 unchanged on both (the case is
  rarer than the "receiver credited to the presser" estimate suggested), turnovers ±2. Removed.
- **One shot per attack window** 3 / 5 / 10 s (StatsBomb counts a rebound 2 s later as a second shot): no change on
  either match; the second strike is never detected in the first place.
- **Still-ball (dead play) thresholds** 20/30/45 frames × 0.2/0.3/0.5 player-heights/s: the current 30 / 0.3 is
  best or tied on both matches.

Also checked, no change made: turnovers are still the definition gap measured earlier (StatsBomb set-piece
possessions start at the restart; ours at the first touch, often the player fetching the ball); pass timing has no
bias (median offset +0.07 s / +0.03 s); the three Spain v France "shots" StatsBomb doesn't have are a ball looping
out of a crowded box into the keeper's hands after corners, borderline calls best left to the shot review.

**Dashboard (kept):** average-position names no longer overlap. Each name goes below its dot, or above / beside it
when that covers less of the other dots and names; in the crowded both-teams view a name with no room is hidden
(hover or keyboard focus still shows it). Shot review table: the Edit button was cut off at the panel's right edge
on a 1400 px window; tighter cell padding, and the table scrolls sideways on narrow screens instead of clipping.
Tactical view: the drawing toolbar (centred on the player) ran over the options rows at the top when the player is
small; it now sits between the options and the controls and wraps into a second column if there isn't room.

## Day 4 (2026-12-01 afternoon): new amateur matches, pitch size for any format

Five new amateur clips, run as a new user would (no hand points, default settings): Eltham 9-a-side (night 3G,
several pitches painted on one surface), Sands United v Armthorpe U20 (low touchline camera, park grass),
AFC Woodside v Sarisbury Reserves (Veo, pale park grass), Andover Town v Whiteley Wanderers (Veo, 40 min) and
Andover Town v Laverstock & Ford Reserves (15 min). Each exposed something the broadcast benchmarks never did.

**Fixes (kept; Spain v France and Brazil v Korea re-scored after all of them: pass F1 72.1 / 81.1, shots, goals,
possession all unchanged):**
- *Tracking at night and on yellow grass.* The "standing on the pitch" colour test assumed daylight green grass.
  Eltham (floodlit 3G, saturation ~33) kept 5 of 15 detected players per frame, Woodside (sunny, hue ~26) 2 of 24.
  The test now learns each video's pitch colour from the ground under confident players, only when the default
  band rejects most of them (track.pitch_green); floodlit pitches also look at a player-wide patch (shadows). Eltham
  5 -> 12 players per frame, Woodside 2 -> 21, Sands 13 -> 17. Benchmarks keep the default band exactly.
- *Bibs v mixed clothes.* A third shirt-colour cluster this big (28% at Eltham; referees/staff are 7-11%) means one
  side wears bibs and the other anything: team 1 = everyone not in the bib colour (events.MIXED_SHARE).
- *False goals without a pitch map.* The kickoff test also accepted a top/bottom team split (for cameras behind a
  goal); on low side cameras far v near players (plus coaches by the camera) split that way in open play: fake
  goals at Eltham 2:57 and Sands 3:43, both gone with left/right only (goals.IMAGE_AXES). Without pitch maps the
  benchmarks keep their kickoffs except one Brazil v Korea candidate; with pitch maps (normal for broadcast) unused.
- *Small-sided crash-proofing.* Importing a match with no pitch map, formation roles with too few players seen
  together, and shape-based possession (needs 6+ outfield players per team in view: falls back to touches when it
  covers < 30% of the match) no longer crash or give 0% / 0%.
- *Pitch markings are no longer hard-wired to 11-a-side.* pitch.set_pitch(L, W, marks): box sizes, goal width,
  circle; shots, xG, keeper boxes and passes-into-the-box use them; saved per run as pitch.json.

**Ground truth at amateur level.** Andover Town 2-0 Whiteley Wanderers (SofaScore, data/bench3): goals 19' and 28'.
Gegen found one goal on its own at match minute 20.1 (kickoff at 6:15 in the clip), confirmed by the celebration in
the video. The second goal is not in the first 43 minutes at all (the stream's scoreboard stays 1-0, no kickoff),
so SofaScore's 28' is probably wrong.

**Pitch size for any format: not solved yet.**
- PnLCalib's broadcast keypoint model + a joint fit with all sizes free (gegen/anysize.py) gave plausible numbers
  on Eltham (camera 5.3 m on a 5.2 m tripod, goals 4.6 m) but the overlay was wrong: it reported a centre circle
  where there is none. Lesson: always draw the result on frames before trusting numbers.
- Refining against the white lines (sizes free, alternating per-frame camera / shared sizes): on Sunday the centre
  circle, halfway line and far touchline land on the real lines, but the near touchline (never in view) and the
  boxes are guessed; Woodside's faint park lines give the fit almost nothing to hold on to.
- "Share of the drawn pitch on white pixels" is not an absolute score: Sunday's good hand calibration scores 15%.
- Now: fine-tuning the keypoint model on amateur pitches (gegen/kp_synth.py: 6,000 rendered pitches of every
  format + 878 real frames from verified calibrations; gegen/kp_train.py, single GPU). After 1 of 6 epochs it is
  not yet better than the original on Woodside / Sands (gegen/kp_eval.py side-by-side images).
- **Keypoint fine-tune stopped after 2 of 6 epochs: worse than the original.** On unseen Whiteley / Woodside frames
  it finds fewer points and loses the goal posts the original finds (reports/kpe2_*.jpg). 6,000 rendered pitches v
  878 real frames: it forgets real footage faster than the renders teach it. Next attempt needs mostly real amateur
  labels: each match mapped from clicks gives thousands of labelled frames (camera followed through the video).
- **Click-based sizing works (kept).** Points marked on the standard diagram with the size left "auto"
  (landmarks "pitch": "auto"): every clicked point is named by its diagram position, the camera and all pitch sizes
  are fitted to them, and player heights give metres (anysize.from_clicks, used by run.py). Eltham from the user's
  4 frames: 55.5 x 30.9 m, penalty box 8.2 x 16.8 m, camera 5.4 m up (the video says a 5.2 m tripod). Markings no
  one clicked get typical sizes for the pitch length. The dashboard dialog doesn't offer "auto" yet.

## Night 4 (2026-12-02): fully automatic pitch mapping for supported setups

Product decision (with the user): Gegen supports three recording setups — fixed wide shot, panorama, and a camera
that stays in one place and only turns/zooms (Veo follow cam, panned tripod). Everything else gets a warning.

**What works now (gegen/autofit.py, no clicks, no typed size):**
1. Pitch keypoints every second from the amateur-tuned point model (models/kp_amateur3, threshold 0.1).
2. One fixed camera + every pitch size free (anysize.fit), using only far-side points (a camera on the near touchline
   rarely sees the near side; most mislabels are there). Several starting sizes, and a second stage with standard
   11-a-side markings when the pitch measures 80 m+ long.
3. A judge picks the candidate: the per-frame line fit on the candidate's own frames (the camera may adjust per
   frame, the pitch may not), counting only white lines inside the proposed pitch; penalties for covering few frames
   or an impossible shape (length/width outside 1.3-1.9).
4. The best frames become anchors for the camera follower (pitch.calibrate_video) -> normal analysis.

**Line finder fixes (pitch.line_mask, used everywhere):** grass hue range widened for pale/yellow park grass
(Woodside had 2% "grass"); paint must be whiter than the grass around it; specks smaller than 20 half-res px dropped
(close-up grass texture on low cameras). Tests pass; benchmark calibrations are cached so scores don't move.

**Scorecard (overlays in reports/af*_*.jpg):**
| match | automatic size | verdict |
|---|---|---|
| Spain v France (TV) | 102 x 67 m (real 105 x 68) | correct: every line and both boxes on the paint |
| Sunday league (3G, Veo) | 86 x 60 m | correct in the middle and far half; full chain run, in the dashboard ("fully automatic pitch"), lost-pitch share 2.3% (hand calibration 7.4%) |
| FESA v NASA (US youth, Veo, new) | 98 x 68 m | mostly correct |
| OFFSIDE FC (Singapore 3G, Veo, new) | 88 x 64 m | mostly correct |
| Woodside (park, Veo) | 102 x 76 m | close: halfway line + far touchline right, width too big |
| Sands (low touchline camera) | 108 x 58 m | close: halfway line + circle right, too narrow; judge says not confident |
| Whiteley, Volsungur, Eltham, Andover, Brazil v Korea | - | fail (judge rejects): faint lines / low winter sun (Andover), multi-pitch night 3G (Eltham), too few named points |

**Tried and dropped tonight:** whole-match mosaic + fitting on it (the map's ~13 px error is bigger than the 2-3 px
painted lines, so no judge on the map could rank the right pitch first); bundle adjustment of the mosaic (made it
worse: keyframes already agreed to 1.4 px); RANSAC over named points on the map; size grid scan with the middle fixed.

**Morning update (follow the camera through the match):** the existing homography follower was confidently wrong on
Woodside (low cost, nonsense pitch). New pieces: gegen/follow.py (per-second camera from keypoints with the camera
position fixed from autofit; several starting angles incl. planar PnP), gegen/follow_merge.py (line follower where it
is confident AND its geometry keeps the camera in place, within 8 m; keypoint camera elsewhere). Mapped share of the
match, honest frames only: Sunday 98% (line follower alone was fine), Woodside 67%, FESA 56%, OFFSIDE 42%.
Dropped: per-second line snapping (faint lines rarely pass), camera-model follower seeded by autofit (55% lost on
Woodside), line check on keypoint seconds (cut coverage, didn't remove the line follower's wrong frames).
In the dashboard: Sunday (12), Woodside (13), FESA (15), OFFSIDE (16), all "fully automatic".
