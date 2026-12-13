# Open-source end-to-end football video analysis tools (video in -> stats/report/minimap out), as of 27 Nov 2026

Method note: stars, last-push dates and licences were read directly from the GitHub REST API (api.github.com/repos/...) on 2026-11-27. "Last push" means the newest push to any branch, not necessarily a meaningful feature commit. Licence "None" means GitHub detected no licence file, so legally it is all rights reserved, even if the README calls it open source.

## Q1. Which projects take raw match video and output analysis?

### Takeaway
Only a small set of projects are both widely used and real end-to-end pipelines: roboflow/sports (5.5k stars, a demo, not a product), abdullahtarek/football_analysis (1k stars, a tutorial, abandoned since 2024, no licence), SoccerNet/sn-gamestate (472 stars, a research baseline with a minimap and jersey IDs, GPL-3.0), nreHieW/Eagle (broadcast to tracking CSV, no licence) and mradovic38/football-analysis (187 stars, MIT, stale since Jan 2025). Beyond these sits a long tail of 2025-2026 clones with 0 to 80 stars. Nearly all of them reuse the same YOLO + ByteTrack + team clustering (KMeans, or SigLIP/UMAP) + keypoint homography recipe.

### Cited Findings

**Tier 1: the reference projects**

| Repo | Stars | Last push | Licence | Outputs | Input | Status |
|---|---|---|---|---|---|---|
| roboflow/sports (examples/soccer) | 5,518 | 2026-11-25 | MIT (but YOLOv8 weights are AGPL via Ultralytics) | Modes: PITCH_DETECTION, PLAYER_DETECTION, BALL_DETECTION, PLAYER_TRACKING, TEAM_CLASSIFICATION, RADAR (minimap). No possession, speed or events on main | Broadcast clips (trained on DFL Bundesliga Kaggle data) | Main branch is barely maintained |
| abdullahtarek/football_analysis | 1,032 | 2024-04-23 | None | Tracking, team by shirt colour (KMeans), ball possession %, camera-motion compensation (optical flow), perspective transform, speed and distance | Broadcast clip | Abandoned tutorial |
| SoccerNet/sn-gamestate | 472 | 2026-05-02 | GPL-3.0 | Minimap game state: pitch position, role, team, jersey number per player | Single moving broadcast camera | Research baseline, maintained |
| nreHieW/Eagle | 58 | 2026-05-13 | None | Per-frame player and ball pitch coordinates (tracking data), minimap, Voronoi, pass plot and trajectory example scripts | Broadcast, "works directly on broadcast data" | Low activity |
| mradovic38/football-analysis | 187 | 2025-01-14 | MIT | Detection and tracking, keypoints, club assignment, real-world positions, Voronoi, possession, speed, tracking data storage | Broadcast | Stale; you must train the models yourself and need a Roboflow API key |
| tryolabs/soccer-video-analytics | 307 | 2023-12-20 | MIT | Ball possession and pass counting overlay (demo) | Broadcast | Abandoned |
| TrackingLaboratory/tracklab (sn-gamestate's framework) | 259 | 2026-05-01 | MIT | Modular MOT framework | n/a | Maintained |

- roboflow/sports soccer pipeline: YOLOv8 for players and pitch keypoints, then SigLIP + UMAP + KMeans for team classification. The README's own TODO lists "Add smoothing to eliminate flickering in RADAR mode". — [roboflow/sports soccer README](https://github.com/roboflow/sports/tree/main/examples/soccer)
- roboflow/sports commits on main: 2024-07/08, then 2025-05-27 (dataset links), then 2026-11-25 ("adapt changed InferenceSlicer API", a compatibility fix). Community PRs that add possession analytics (#36, 2025-06), a DISTANCE mode (#63, 2026-07) and PASS_NETWORK possession/pass overlays (#66, 2026-07) were all still open and unmerged on 2026-11-27. — [GitHub API commits](https://api.github.com/repos/roboflow/sports/commits); [PR #36](https://github.com/roboflow/sports/pull/36); [PR #63](https://github.com/roboflow/sports/pull/63); [PR #66](https://github.com/roboflow/sports/pull/66)
- Issue #8 asks for a two-camera input because "TV broadcast videos often miss players who are off-screen". — [roboflow/sports issue #8](https://github.com/roboflow/sports/issues/8)
- abdullahtarek/football_analysis: YOLO (v5 weights on Google Drive), KMeans shirt colour, optical-flow camera motion, perspective transform, speed and distance. — [README](https://github.com/abdullahtarek/football_analysis)
- sn-gamestate: from a single moving camera, it tracks and identifies players "to construct a video game-like minimap". The pipeline covers pitch localization and camera calibration, detection, tracking, re-ID, team affiliation and jersey number recognition, built on TrackLab. It ships a 200-clip annotated dataset and the GS-HOTA metric. It added PnLCalib and "No Bells, Just Whistles" calibration options (2024-07), and a 2026-05-01 update to TrackLab 1.3.24 fixed GS-HOTA evaluation. — [sn-gamestate README](https://github.com/SoccerNet/sn-gamestate); [paper arXiv 2404.11335](https://arxiv.org/abs/2404.11335)
- GSR accuracy: SoccerNet 2025 GSR challenge baseline 29.01 GS-HOTA, winner KIST-GSR 63.90 GS-HOTA. — [SoccerNet 2025 Challenges Results, arXiv 2508.19182](https://arxiv.org/html/2508.19182v1). A separate 2025 paper is titled "From Broadcast to Minimap: Achieving State-of-the-Art SoccerNet Game State Reconstruction". — [arXiv 2504.06357](https://arxiv.org/html/2504.06357v1)
- Eagle: uses custom-trained models to get player and ball coordinates from each broadcast frame. A GPU is "highly recommended", and it defaults to the medium detector on CPU. The num_homography and num_keypoint_detection parameters trade speed against accuracy. Its stated limitation: "not 100% accurate especially when dealing with irregular camera angles or heavy occlusion", and the author recommends checking annotated.mp4 before using the data. — [Eagle README](https://github.com/nreHieW/Eagle)
- mradovic38/football-analysis features: object tracking, field keypoints, club assignment (you configure club colours by hand), real-world mapping, Voronoi, possession, speed, live preview, tracking data storage. Models must be trained from the provided notebooks. — [README](https://github.com/mradovic38/football-analysis)
- Calibration components often reused: mguti97/PnLCalib (116 stars, push 2026-10-26, licence NOASSERTION); mguti97/No-Bells-Just-Whistles (61 stars, 2024-10); SoccerNet/sn-calibration (113 stars, 2024-06); evs-broadcast/BroadTrack (26 stars, WACV 2025). — GitHub API; [BroadTrack](https://github.com/evs-broadcast/BroadTrack)

**Tier 2: smaller but notable (all checked via GitHub API)**
- rustyneuron01/Real-Time-Football-Detection: 77 stars, 2026-03-13, MIT. Real-time player/ball/referee tracking plus pitch keypoints (YOLO, HRNet, OSNet, ByteTrack). — [repo](https://github.com/rustyneuron01/Real-Time-Football-Detection)
- TrishamBP/football_analysis_yolo: 48 stars, 2026-10-25, no licence. Claims tracking, "key events" and performance reports. — [repo](https://github.com/TrishamBP/football_analysis_yolo)
- Darkmyter/Football-Players-Tracking: 70 stars, 2025-02, no licence. YOLOv8 + ByteTrack tracking only. — [repo](https://github.com/Darkmyter/Football-Players-Tracking)
- SkalskiP/sports: 560 stars, 2023-12. The predecessor experiments to roboflow/sports; stale. — [repo](https://github.com/SkalskiP/sports)
- FootballAnalysis/FootballAnalysis: 224 stars, 2022-08; abandoned. — GitHub API
- Tony-Luna/soccer-video-analytics: 23 stars, 2025-01, AGPL-3.0. YOLO tracking plus computed stats. — [repo](https://github.com/Tony-Luna/soccer-video-analytics)
- Mhmdwael77/ai-football-analytics: 12 stars, 2026-09-20. Detection, tracking, dynamic teams and roles, pitch calibration. — [repo](https://github.com/Mhmdwael77/ai-football-analytics)
- DesusLove/Football-PitchVision: 4 stars, 2026-07-12, MIT. A fork/derivative of roboflow/sports (YOLOv8 + SigLIP/UMAP/KMeans + Supervision, 32 pitch keypoints, tactical radar). JSON/CSV export, multi-camera homography and a web UI are listed as planned. — [repo](https://github.com/DesusLove/Football-PitchVision)
- BlazeWild/MatchVision-AI: 6 stars, 2026-06, MIT. Broadcast to synchronized 2D tactical view (YOLO + ByteTrack + PnLCalib homography with validation). — [repo](https://github.com/BlazeWild/MatchVision-AI-Sports-Video-Analytics-Tracking-Pipeline)
- 2026 zero-star clones with the same recipe: Contactashmeetsingh/motioncast (minimap, possession, distance and speed), akshay131996/soccer-analytics, Kenzuu/soccer-digital-twin, varbelaiz/FULBO (AGPL), vyom-nikhra/PitchIQ (pitch control, role discovery, MIT), sjapanjots/Soccer-Ananlytics-Computer-Vision (MIT), Roozbeho/Football-Vision-Analytics. — GitHub search API results 2026-11-27
- arturbuszka/PitchWise.Lab: 0 stars, created/pushed 2026-11-26, GPL-3.0. A ".NET port of SoccerNet Game State Reconstruction" with an Avalonia desktop app. Very new and unproven. — [repo](https://github.com/arturbuszka/PitchWise.Lab)
- OmerAyash33/FinalProject: AGPL-3.0, 2026-11. Chest-mounted first-person camera footage turned into possession, passes, shots and highlights. — [repo](https://github.com/OmerAyash33/FinalProject)
- himshxrmx/football-ai-analysis: AGPL-3.0, 2026-10. YOLO26 + ByteTrack + Streamlit. Heatmaps, pitch calibration, "coaching insights", "Runs on a laptop CPU". — [repo](https://github.com/himshxrmx/football-ai-analysis)

### Inferences
- No project in this space is a maintained "product". The most-starred one (roboflow/sports) is a demo whose main branch has had essentially no feature work since mid-2024. Possession, distance and pass features exist only in unmerged PRs and forks.
- Licensing is a trap. Many popular repos have no licence file, and anything that bundles Ultralytics YOLO weights inherits AGPL-3.0 obligations, regardless of the repo's MIT label.
- sn-gamestate is the most rigorous option (it has a benchmark and a metric), but it is research code tuned for SoccerNet broadcast clips (30 s clips), not full 90-minute matches.

### Gaps
- No README for these tools gives verified throughput (FPS) or VRAM figures. I found no published benchmark of any of them on an RTX 3060 Ti 8GB. Inference: YOLOv8 detection plus ByteTrack fits easily in 8 GB. SigLIP team embeddings and the sn-gamestate multi-model pipeline (detector + re-ID + jersey OCR + calibration) are heavier, will likely run but slowly, and may need smaller batch sizes. This is unverified.
- I found no project trained or validated specifically on wide fixed amateur cameras (Veo-style panoramic, or a tripod at the halfway line). All the tier-1 tools are trained on broadcast footage.
- The Hugging Face Spaces and Papers-with-Code (now redirected to HF) catalogues were not systematically checked. One HF Space, ixxan/football-vision-analytics, appeared in search but was not inspected.

## Q2. Input type, outputs and known limits (broadcast vs amateur)

### Takeaway
Everything mainstream is trained on TV broadcast footage. Users report these tools degrade badly on casual youth/amateur footage, and the hard technical problems are the same everywhere: identity switches/re-ID, ball tracking, and homography from partially visible pitch lines.

### Cited Findings
- A blogger applying YOLO to youth matches found the model "performs poorly" on casual youth footage but reasonably well on TV broadcasts. The reasons given: broadcasts have better angles, clear field boundaries and fewer spectators. The fixes suggested were wider coverage (ideally a drone), visible boundaries and less clutter (July 2024). — [moloxiao blog](https://moloxiao.github.io/posts/use-yolo-to-analyze-youth-football-matches)
- Eagle: inaccurate with irregular camera angles and heavy occlusion; wider scouting-feed angles are preferred. — [Eagle README](https://github.com/nreHieW/Eagle)
- roboflow/sports radar flickers (the README TODO asks for smoothing); off-screen players are missing from broadcast. — [README](https://github.com/roboflow/sports/tree/main/examples/soccer); [issue #8](https://github.com/roboflow/sports/issues/8)
- A Chalmers thesis reports promising player tracking but notes that "challenges remain for the ball". — [Chalmers ODR thesis](https://odr.chalmers.se/bitstreams/2d749454-53fd-47ed-b19b-dc8646171bd2/download)
- Modulo a Farfalla (a grassroots tool) states that AI accuracy, precision and recall on amateur footage are "not established". — [repo](https://github.com/valiokei/modulo-a-farfalla)

### Inferences
- For amateur fixed-camera footage, expect to fine-tune the detector and keypoint models on your own frames. A static camera actually simplifies homography: one manual calibration replaces per-frame keypoint detection. This is an engineering inference, not a cited result.

### Gaps
- I found no quantitative accuracy numbers for any open tool on amateur footage.

## Q3. Is there ANY tool that outputs event data (passes, shots, goals) automatically from video? How accurate?

### Takeaway
Partially. The research-grade path is SoccerNet Ball Action Spotting (12 classes including Pass, Shot and Cross; T-DEED baseline; OpenSportsLib). The 2025 winner reached 60.03 Team-mAP@1, so roughly 4 in 10 events are missed or mis-timed or misattributed at 1-second tolerance. Hobby pipelines derive "passes" heuristically from possession changes in tracking, and none of them publish accuracy figures. No open tool produces reliable StatsBomb-style event data from raw video.

### Cited Findings
- SoccerNet 2025 Team Ball Action Spotting: 12 classes including Pass, Shot and Cross. Models must also say which team (left or right) did each action. Baseline 51.72 Team-mAP@1; winner (team "dudek") 60.03, built by re-implementing the T-DEED baseline in the open-source dude.k framework. — [arXiv 2508.19182](https://arxiv.org/html/2508.19182v1)
- Spotting code: arturxe2/T-DEED (42 stars, 2026-01, GPL-3.0); jhong93/spot (E2E-Spot, 89 stars, 2023, BSD-3); SoccerNet/sn-spotting (108 stars, 2024-02). — GitHub API; [T-DEED](https://github.com/arturxe2/T-DEED)
- OpenSportsLib (PyPI `opensportslib`, Python 3.12+): action classification, localization/spotting, retrieval and captioning for soccer. Dual AGPL-3.0/commercial licence; pretrained weights on Hugging Face. The older OSL-ActionSpotting (`oslactionspotting`) bundles AvgPool, NetVLAD, CALF and E2E-Spot. — [PyPI opensportslib](https://pypi.org/project/opensportslib/); [OSL-ActionSpotting paper](https://arxiv.org/html/2407.01265v1)
- PathCRF (KDD 2026): ball-free event detection from player trajectories by inferring possession paths. 26 stars, 2026-06, MPL-2.0. It needs tracking data as input, not video. — [hyunsungkim-ds/pathcrf](https://github.com/hyunsungkim-ds/pathcrf)
- PassNet (DaniloSorano): pass detection on broadcast video, 23 stars, 2023; stale. — [repo](https://github.com/DaniloSorano/PassNet)
- Hobby repos claiming events: TrishamBP/football_analysis_yolo ("detects key events"), DGT-INT/soccer_video_to_data (coordinates + event data, MIT, 1 star), VarnoxL/ball-tracker (pass and possession), OmerAyash33/FinalProject (passes and shots), Rohan-Kumar-V/Football-Clip-Generator (event detection, clip dashboard, MIT). — GitHub API/search
- Unmerged roboflow/sports PR #66 adds possession/pass/turnover scanning. — [PR #66](https://github.com/roboflow/sports/pull/66)

### Inferences
- Practical route: run action spotting (T-DEED/OpenSportsLib) for event timestamps, combine it with tracking (sn-gamestate/roboflow) to attribute player and location, and keep a human in the loop to accept or reject. Modulo a Farfalla already uses exactly this accept/reject UX.
- Goals specifically are easier: they are a classic SoccerNet action-spotting class with strong audio and visual cues, and replays follow them. But "goal" vs "shot on target" from a fixed amateur camera with no replays is unvalidated.

### Gaps
- I found no published per-class precision/recall for passes or shots on amateur footage, and no accuracy reports from any hobby repo.

## Q4. Self-hosted free desktop/web apps for coaches (not just scripts)

### Takeaway
There are very few. Mature free apps (Kinovea, and historically LongoMatch) are manual review and tagging tools with no automatic tracking. Apps with AI are brand-new single-maintainer projects: Modulo a Farfalla v1.0 (source-available, Windows/AppImage/Docker, AI action-spotting suggestions), MyFootballLens (MIT, local browser UI), PitchWise.Lab (Avalonia desktop GSR port, created Nov 2026) and Streamlit wrappers.

### Cited Findings
- Kinovea: 523 stars, push 2026-11-12, GPL-2.0, actively maintained. Capture, compare, annotate and measure. Technique analysis, not match tagging or tracking. — [Kinovea GitHub](https://github.com/Kinovea/Kinovea); [kinovea.org](https://www.kinovea.org/)
- LongoMatch: described as an open-source cross-platform sports video analysis tool (2017 article). Its GitHub repo was not found under the former owner paths, so treat it as stale or commercialised. — [gHacks 2017](https://www.ghacks.net/2017/03/05/longomatch-open-source-video-analysis-tool/)
- Modulo a Farfalla: v1.0.0, 0 stars, pushed 2026-10-22. Windows 10/11 installer, Linux AppImage, Docker Compose server with PostgreSQL. Outputs: manual event tagging, clips, highlights, coach stats, pitch map, CSV/JSON export. Optional AI action spotting (server only, via an OpenSportsLib model) produces suggestions the coach accepts or rejects. Automatic player tracking is "groundwork", not functional. The licence is source-available (free for personal, educational and grassroots use; not OSI), and the model card is AGPL-3.0. — [repo](https://github.com/valiokei/modulo-a-farfalla)
- MyFootballLens: MIT, 0 stars, 2026-11. Tag, clip, draw, measure; local FastAPI plus browser UI. — [repo](https://github.com/as13af/MyFootballLens)
- PitchWise.Lab: GPL-3.0, Avalonia desktop app for reviewing and tuning GSR output, created 2026-11-26. — [repo](https://github.com/arturbuszka/PitchWise.Lab)
- Streamlit apps: himshxrmx/football-ai-analysis (CPU-capable), PyaMaster/FootballTacticalMap (MIT, 2025-06), Rohan-Kumar-V/Football-Clip-Generator (local dashboard). — GitHub API

### Inferences
- A gap exists for a polished, free, self-hosted coach app that combines automatic tracking/minimap with event suggestions. Today a coach would chain a research pipeline with a tagging tool.

### Gaps
- I did not verify the current LongoMatch status or any fork of it.

## Q5. Natural-language match summaries with LLMs

### Takeaway
No established open-source tool goes from raw match video to an LLM-written match report. There are research models for commentary generation (MatchTime, UniSoccer) and a handful of 0 to 2 star 2026 hobby repos that feed tracking-derived events into an LLM.

### Cited Findings
- jyrao/MatchTime (EMNLP 2024 Oral, automatic soccer commentary generation): 108 stars, last push 2025-01, no licence. — [repo](https://github.com/jyrao/MatchTime)
- jyrao/UniSoccer (CVPR 2025, "Towards Universal Soccer Video Understanding"): 237 stars, 2025-09, MIT. — [repo](https://github.com/jyrao/UniSoccer)
- SoccerNet/sn-caption (dense video captioning devkit): 42 stars, 2024-04. — GitHub API
- Hobby video-to-LLM-commentary repos: martinjolif/football-game-tracking (AGPL, 2 stars, 2026-03), gibinb/CASTER-Football-Commentary (YOLOv8 + event classification + LLM play-by-play, 2026-11), YoushaLashari/ai-football-commentary (2026-03), FiveElders/football-analysis-ai (2025-04). — GitHub API/search
- Live Football Commentary (INLG 2025): LLM baselines fed with tracking data as text and/or pitch images, using 40 J1 League matches; transcripts and evaluation code released. — [ACL Anthology](https://preview.aclanthology.org/credits/2025.inlg-main.13/)
- A RAG system for post-match tactical reports from match statistics (not video), with open code. — [Substack](https://ricardoheredia.substack.com/p/building-a-rag-system-that-generates)

### Inferences
- Producing a report is the easy last step: pass JSON stats (possession, distance, spotted events) to a local or remote LLM. The output quality is bounded by the upstream event accuracy covered in Q3.

### Gaps
- I could not find any evaluation of LLM summary factuality when the input is noisy CV-derived events.
- Commercial contrast (Veo, Hudl, Trace, Spiideo, Track160 and similar offer automated tracking, events and highlights for amateur fixed cameras) was not researched in depth here.
