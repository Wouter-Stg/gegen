# Football analysis — project plan

Goal: the free, open-source alternative to Veo/Hudl analytics for amateur football.
Upload match footage → get possession, passes, per-player stats, tactics charts and a written match summary.
Runs locally on a consumer GPU (target: RTX 3060 Ti 8 GB).

Background research: `reports/Open source football video analysis.md`.

## Pipeline

```
video ─► 1 detect ─► 2 track ─► 3 teams ─► 4 pitch map ─► 5 events ─► 6 stats ─► 7 report (+ 8 AI summary)
                                                              ▲
                                               9 coach correction UI (feeds training data back)
```

| # | Stage | v0 (now) | Later |
|---|---|---|---|
| 1 | Detect players + ball | RF-DETR (Apache-2.0), COCO `person` + `sports ball` | Fine-tune on our own labelled amateur frames; ball-specific model (tiling / TrackNet-style) |
| 2 | Track | ByteTrack (`supervision`) | Deep-EIoU + OSNet re-ID, offline tracklet linking (SoccerNet 2025 winners' recipe) |
| 3 | Teams | Jersey colour (HSV torso crop) + KMeans k=2, outliers = ref/GK | SigLIP embeddings; goalkeeper by position; jersey-number OCR for real player IDs |
| 4 | Pitch mapping | **Skipped** — Veo footage pans; v0 works in image space | Pitch-keypoint model → per-frame homography → 2D minimap, distances, heatmaps |
| 5 | Events | Possession = nearest player to ball; pass = possession moves to teammate; turnover = moves to opponent | Shots/goals (ball → goal-mouth), action-spotting model (T-DEED) fused with tracking |
| 6 | Stats | Possession %, passes, pass accuracy, turnovers, per-track touches, pass network | kloppy export → socceraction (xT/VAEP), mplsoccer pitch plots |
| 7 | Report | Self-contained HTML: stats, charts, timeline, annotated video | Interactive web app |
| 8 | AI summary | Optional: feed stats JSON to an LLM (Claude API or local Ollama) | Grounded summaries with fact checks |
| 9 | Correction UI | — | Coach confirms/fixes events → our own open dataset + benchmark |

## Milestones

- **M0 (this build):** stages 1–3, 5–7 on a 15-min Veo clip. Proves the end-to-end loop.
- **M1:** pitch mapping (stage 4) + minimap, distance covered, heatmaps.
- **M2:** better tracking/re-ID, jersey numbers → real per-player stats.
- **M3:** shots/goals detection, kloppy export, xT.
- **M4:** correction UI + open amateur benchmark dataset. Public launch + demo video.

## Later: player identity (parked 2026-11-30)

Names typed in the web app attach to a team's formation slot ("left mid"), not to a person: `roles.assign_roles`
re-matches visible players to 10 outfield slots every frame (`role_frame`), and each track fragment takes its
majority slot (`role`). It holds for keepers and players who keep their position. It breaks on:
- **position swaps** (wingers switching flanks, overlapping full-backs, rotating midfielders): the name follows
  the position, so labels jump between players in the tactical view and per-player stats/maps mix two people;
- **crowded moments** (corners, scrambles, most of a team off camera): per-frame matching can trade labels briefly;
- **substitutions**: the sub inherits the slot, its name and stats.
Seen in practice: Brazil v Korea "left forward" heat map spans the whole top half; three "centre mid" dots overlap.

Two fixes, in order:
1. **Steadier labels + substitutions (small):** label each track by its majority slot instead of per-frame matching
   (stops the flicker), and let the user mark substitutions ("from 62:00 this slot is X") so names and stats split there.
   Swaps between slots still mix.
2. **Real identity (M2, big):** shirt-number recognition (OCR on torso crops) + appearance re-ID to link track
   fragments into people; name a player once by number. Numbers are often unreadable on wide single-camera
   footage, so it needs option 1 as the fallback.

## Known limits of v0

- Ball detection with a generic COCO model on wide shots misses many frames; passes are inferred only where the ball is seen.
- Player identities are tracker IDs that break when players are occluded or leave the frame — per-player stats are per-track, not per-person.
- No pitch coordinates: no distances, no heatmaps on a pitch diagram yet.
- Spectators/subs near the touchline may be detected; we filter to people on the green pitch area.

## Running

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv -r requirements.txt
.venv/bin/python -m gegen.run data/raw/match.mp4 --out runs/match
```

Test footage in `data/` is for local testing only — never published.
