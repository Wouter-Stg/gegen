# Gegen — football match analysis from a single video

Upload one wide-angle match video, get back match stats, per-player heat / pass / shot maps, and an annotated
video with a live 2D minimap. Runs on one consumer GPU (built and tested on an RTX 3060 Ti 8 GB).

## What it measures (benchmarked against StatsBomb)

Two matches, two stadiums, two camera angles, compared with StatsBomb's human-annotated event data. The first
settings were developed on Spain v France alone (Brazil v South Korea then scored pass F1 75 untuned); later
changes were only kept if they held on both matches, so a third match is the next honest test.

| | Spain v France (Euro 2024 SF, side tactical cam, 0–40') | Brazil v South Korea (WC 2022 R16, behind-goal cam, 1st half) |
|---|---|---|
| Goals (time + scoring team) | **3 / 3** | **4 / 4** |
| Possession (ours / real) | **55.8 / 55.8 %** | **55.4 / 55.2 %** |
| Completed passes (ours / real) | 342 / 321 | 491 / 530 |
| Passes found at the right moment (F1) | 72 | 81 |
| Pass completion (ours / real) | Spain 89 / 85 %, France 78 / 82 % | Brazil 88 / 89 %, Korea 87 / 87 % |
| Passes into final third (ours / real) | Spain 20 / 20, France 11 / 13 | Korea 20 / 16, Brazil 12 / 18 |
| Pressures on the ball (ours / real, approx.) | Spain 41 / 49, France 52 / 67 | Korea 77 / 85, Brazil 83 / 55 |
| Passes per player (rank correlation) | Spain 0.74, France 0.69 | Brazil 0.85, Korea 0.72 |
| Shots found | 4 of 7 (7 flagged) | 9 of 14 (10 flagged) — most of the rest have the ball path on a spare ball |

Reproduce: `python -m gegen.benchmark RUN events.json` and `python -m gegen.bench_players RUN events.json`.
Development loop: `python -m gegen.iterate` re-scores both matches from cached tracks in ~1 min (`--rebuild` ~3.5 min); `python -m gegen.sweep --set module.NAME=a,b` sweeps settings over both.
Details and every experiment (kept and dropped) are in `reports/overnight_benchmark.md`.

## How it works

1. **Detect** players and ball (RF-DETR, optionally fine-tuned for small white balls) — cached.
2. **Track** players (BoT-SORT with camera-motion compensation), **teams** from shirt colour; a track whose
   shirt colour switches to the other kit (the tracker swapped two players) is split.
3. **Ball path**: one physically possible ball per frame (Viterbi over all candidates). Fixed objects that look
   like a ball all match (a spare ball by the goal, penalty spots) are found by mapping every candidate to the pitch
   and are ignored for shots and goals.
4. **Pitch calibration**: the camera only pans/tilts/zooms from one spot, so one calibrated frame gives its
   position; every frame is then followed by frame-to-frame motion and re-aligned to the white pitch lines.
5. **Touches, passes, turnovers** from the ball path (holds, kinks, occlusions), cleaned of physically impossible
   ball jumps and of touches while play is stopped.
6. **Possession from team shape**: the team with the ball spreads out, the team without it squeezes together
   (people standing off the pitch — assistant referees, bench staff — are left out).
7. **Goals** from kickoffs (both teams in their own halves, ball on the centre spot); scorer = the team that does
   *not* restart. **Shots**: a fast ball heading for the goal a team attacks, or (when the kick itself is not seen) the ball flying in a straight line into the box right after that team had it.
8. **Players** = positions in the team's formation (tracker fragments merged by role), with maps per player.

## Run it

```bash
pip install -r requirements.txt
# 1. one-time per video: mark 4+ pitch landmarks on a few frames (an HTML page, no server needed).
#    One frame is enough for a raw broadcast feed; for long or re-framed uploads mark one every ~10 minutes.
python -m gegen.landmarks match.mp4 --t 60 --t 900 --t 1800 --out landmarks.html   # -> download landmarks.json
# 2. analyse (detection is the slow GPU step; everything after it is cached and re-runs in minutes)
python -m gegen.run match.mp4 --out runs/match --landmarks landmarks.json --resolution 1344 \
    --weights models/football/checkpoint_best_total.pth --fast --dark-team Spain --light-team France
# open runs/match/report.html, runs/match/annotated.mp4 and runs/match/tactical.mp4 (top-down view)
```

Calibration modes: `--calib-mode homography` (default; one homography per frame, robust to cropped or
re-framed uploads, ~7x real time split across CPU cores) or `--calib-mode camera` (fixed pan/tilt/zoom camera,
~3x real time, fine for raw broadcast feeds). Overlays burnt into the picture (logos, watermarks) are found and
ignored automatically.

Without `--landmarks` it still runs, in image space only: no maps, touch-based possession, goal-mouth shot finder.
Fine-tune the detector on your own footage with `python -m gegen.train_ball DATASET`.

## Match history (web app)

**Add a match from the app:** drop a video on the Matches page. Gegen processes it in the background (detection, tracking, pitch, stats, tactical board, review video) and shows each step with a progress bar; the match appears when it's done. Contributors and agents: read [AGENTS.md](AGENTS.md) first.

A local web app over every analysed match: score and goals (click to watch), original / annotated / tactical
video, team stats side by side, each team's average positions on its own pitch, and a player pop-up with stats,
heat map, pass map and shot map. Type a player's name and shirt number there; they stay on re-import.
The shots panel lists every detected shot with a Watch button: confirm or reject each one, Edit its time (to the
video's current moment), team, player or outcome (Reset undoes that), and add the ones the detector missed. Shot
totals, maps and the score follow these reviews: the score counts goal shots that aren't rejected. Reviews, edits
and added shots survive re-analysis. When the same match was analysed more than once (e.g. with another detector),
the Team stats tab compares the analyses stat by stat; the match list shows each analysis and its shots left to review.

```bash
python -m gegen.db import runs/match --title "Brazil v South Korea" --date 2022-12-05 --light Brazil --dark "South Korea"
(cd web && npm install && npm run build)   # once, and after changing the web app
python -m gegen.api                        # http://127.0.0.1:8000
```

Backend: FastAPI + SQLite (`data/gegen.db`, via SQLAlchemy; videos and caches stay in the run folder).
Frontend: React + Vite + TypeScript in `web/` (`npm run dev` there proxies `/api` to port 8000).
"Players" are the pipeline's formation roles per team, not identified people: one role can occasionally mix
two players (substitutions, tracking swaps).

## Film from high up: this matters more than anything else

**Put the camera as high as you safely can (6 m or more if possible) and close to the pitch.** A camera that is low,
or far back from the touchline, looks along the grass, so the far half of the pitch gets squashed into a thin strip a few pixels tall. Then:

- a player on the far side covers a few pixels, so Gegen can't tell where they stand to within a few metres;
- the ball is often too small to see, so boots and water bottles get picked instead;
- the far touchline sits almost on top of the centre circle, so the pitch lines can't be placed accurately, by
  Gegen or by you.

How much height helps, for a 9v9 pitch with the camera 3 m behind the near touchline (how tall one metre of grass
at the far touchline appears):

| camera height | far side looks |
|---|---|
| 2 m (handheld, short tripod) | 1× |
| 4 m | 2× bigger |
| 7 m (full mast) | 3.5× bigger |

Also:

- Set up on the halfway line, a few metres behind the near touchline.
- Keep the whole pitch in view, both goals included. Raise the camera rather than moving it further back:
  every 10 m further back costs about as much as losing 2 m of height.
- Keep it still: a fixed spot all match (no walking along the line).

No software can recover what the camera never saw. A low camera caps how accurate every map and stat can be.

## Limits (honest)

- Two matches benchmarked (two stadiums, two camera angles). More matches are needed before trusting the
  numbers on other cameras or levels.
- Calibration needs one landmark frame per video; fully automatic first-frame calibration is not done yet.
- Player identity is by formation role, not jersey number: players who swap roles get mixed, and per-player
  numbers shift noticeably with small tracking changes. Team-level numbers are much more stable.
- Shots are the weakest stat (about half found, mostly missed at the far end); turnovers are counted but their
  timing is rough; pressures are approximate team totals.
- Amateur footage works (goal found on a 15-min Sunday-league clip) but has no ground truth to score against.

## License

Gegen is free software under the **GNU Affero General Public License v3.0** (`LICENSE`): use it, change it and
host it, including commercially; if you run a modified version as a network service, offer its source to the
people using it. Contributions need the short contributor licence agreement in `CONTRIBUTING.md`.

Third-party parts keep their own licences: RF-DETR (Apache-2.0), supervision and mplsoccer (MIT), among others in
`requirements.txt`. Match footage and StatsBomb open data are not part of this repository; StatsBomb data requires
attribution when results based on it are published.
