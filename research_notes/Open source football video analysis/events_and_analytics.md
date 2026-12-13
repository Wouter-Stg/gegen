# Open-source EVENT and ANALYTICS layer for football (video/tracking -> events -> stats, tactics, summaries)

Research date: 2026-11-27. About 16 tool calls. Items marked "unverified" in Gaps come from background knowledge and were not confirmed with a source in this session.

## (a) Video action spotting: SoccerNet action spotting / (team) ball action spotting, baselines, winners, classes, accuracy, licenses, amateur-footage usability

### Takeaway
Ball action spotting from broadcast video is an established open benchmark. The best 2025 Team Ball Action Spotting (TBAS) entry scored 60.03 Team-mAP@1 (1-second tolerance) on 12 ball-action classes, up from 51.72 for the T-DEED baseline. T-DEED is open source and won 2024. Every model is trained on professional broadcast footage (English Football League), so whether it carries over to amateur single-camera video is unproven.

### Cited Findings
- SoccerNet Ball Action Spotting uses 12 classes: Pass, Drive, Header, High Pass, Out, Cross, Throw In, Shot, Ball Player Block, Player Successful Tackle, Free Kick, Goal (from the official sn-spotting repo). The 2025 team variant uses the same 12. — [SoccerNet sn-spotting](https://github.com/soccernet/sn-spotting); [SoccerNet 2025 Challenges Results](https://arxiv.org/html/2508.19182)
- TBAS 2025 task: spot ball actions in broadcasts and assign each to a team. 77 annotated English Football League games, plus 22 held-out challenge games. Many teams also used the original 500-game SoccerNet Action Spotting set. Metric: Team-mAP@1 (1 s tolerance). — [SoccerNet 2025 Challenges Results](https://arxiv.org/html/2508.19182)
- TBAS 2025 results:
  - Baseline T-DEED: 51.72.
  - 1st, TBAS-1 (Kamil Czarnogórski / int8.io): 60.03. Re-implemented T-DEED with one unified head over joint team+action classes, pre-trained on 500+ matches, fine-tuned, with Bayesian hyperparameter tuning.
  - 2nd, Intellindust-AI-Lab: 56.78 (class mapping, dataset mixing, team-alignment post-processing).
  - 3rd, KIST-BAS: 56.08.
  - 16 teams, 67 submissions.
  — [SoccerNet 2025 Challenges Results](https://arxiv.org/html/2508.19182); winner write-up: [int8.io blog](https://int8.io/team-ball-action-spotting-challenge-2025)
- The winner built on the "dude.k" framework, which is published on PyPI. — [Moonlight review of 2025 results](https://www.themoonlight.io/en/review/soccernet-2025-challenges-results); [dude.k on PyPI](https://pypi.org/project/dude.k/0.1.0/)
- T-DEED (Temporal-Discriminability Enhancer Encoder-Decoder) has official PyTorch code on GitHub and won the 2024 SoccerNet Ball Action Spotting challenge. The license was not visible in the search snippet. — [T-DEED GitHub](https://github.com/arturxe2/T-DEED); [T-DEED paper](https://arxiv.org/abs/2404.05392)
- An earlier winning ball-action-spotting solution is open source at lRomul/ball-action-spotting. — [lRomul/ball-action-spotting](https://github-redirect.dependabot.com/lRomul/ball-action-spotting)
- OSL-ActionSpotting is a unified open library for action spotting methods on SoccerNet. — [OSL-ActionSpotting paper](https://arxiv.org/html/2407.01265v1)
- Other 2025 SoccerNet tasks relevant to the pipeline:
  - Game State Reconstruction (2D top-view positions of identified players from broadcast). Winner KIST-GSR: 63.90 GS-HOTA vs 29.01 baseline.
  - Multi-View Foul Recognition. Winner: 52.22% combined balanced accuracy.
  - The 5th edition had 280+ participants across four tasks.
  — [SoccerNet 2025 Challenges Results](https://arxiv.org/html/2508.19182)
- SoccerTrack v2 is a full-pitch panoramic video dataset for game state reconstruction and ball action spotting. It is a non-broadcast camera setup, so it is closer to fixed-camera amateur footage. — [SoccerTrack v2 arXiv](https://arxiv.org/pdf/2508.01802)
- A 2026 paper proposes "player-centric" ball action spotting (entity-aware sequence transduction), which links actions to individual players, not just teams. — [arXiv 2608.01696](https://arxiv.org/pdf/2608.01696)
- License of the challenge report itself: CC BY 4.0. Dataset terms are on soccer-net.org and github.com/SoccerNet and were not shown on the abstract page. — [arXiv abstract 2508.19182](https://arxiv.org/abs/2508.19182)

### Inferences
- Even the best models get only about 60 Team-mAP@1 on professional broadcast. Expect much lower accuracy on amateur footage: a single wide camera, low resolution, no broadcast cuts or replays, and a different visual domain. Fine-tuning on a small amount of locally labelled footage would likely be needed.
- The classes are "ball actions" (pass, drive, shot, etc.). There are no possession segments, and there is no player identity. The team label exists only in the 2025 TBAS variant. A usable event log still needs tracking, team ID and jersey ID from another stage.
- The original SoccerNet-v2 action spotting labels (17 classes: goal, card, substitution, foul, corner, etc.) are broadcast/editorial events, not dense ball events.

### Gaps
- Exact licenses of the T-DEED, dude.k and lRomul repos were not confirmed. SoccerNet video access normally requires signing an NDA (unverified in this session).
- E2E-Spot (Hong et al., 2022, "Spotting Temporally Precise, Fine-Grained Events in Video") is the predecessor T-DEED builds on. Its license and details were not verified this session.
- No published benchmark tests ball action spotting on amateur or grassroots footage.
- Scores for the 2025 classic action spotting task (if run) were not captured.

## (b) Deriving events from tracking data (tracking -> passes/possession/shots), and event-tracking synchronisation

### Takeaway
Two related families exist. (1) Synchronisation of provider event data with tracking: databallpy, ETSY and ELASTIC are mature-ish and open. (2) True event detection from tracking alone: a few research codes, such as rule-based Vidal-Codina et al. 2022 (+90% detection rate), SoccER/ETALIS (Prolog), and the 2026 PathCRF (passes/ball controls from player tracks, no ball). No maintained, general-purpose "tracking -> full event log" library exists. This is a major gap.

### Cited Findings
- databallpy (MIT):
  - Loads and synchronises tracking and event data. The headline feature is "smart" synchronisation using Needleman-Wunsch alignment that keeps event order, and it is the default since v0.4.1.
  - Called via `match.synchronise_tracking_and_event_data()`.
  - Published in JOSS (paper under CC BY 4.0).
  - Its docs note there is "no 'perfect' dataset" to benchmark sync methods against.
  — [databallpy GitHub](https://github.com/alek050/databallpy); [PyPI](https://pypi.org/project/databallpy); [sync docs](https://databallpy.readthedocs.io/en/main/getting_started/synchronisation_page.html); [JOSS paper](https://joss.theoj.org/papers/10.21105/joss.10223)
- ETSY (KU Leuven) is a rule-based event and tracking synchronisation algorithm. Apache license, installable from GitHub. — [ETSY blog](https://dtai.cs.kuleuven.be/sports/blog/etsy:-a-rule-based-approach-to-event-and-tracking-data-synchronization); [ML-KULeuven/ETSY](https://uithub.com/ML-KULeuven/ETSY)
- ELASTIC (KAIST, arXiv 2508.09238, 2025) aligns event data to tracking without annotated event locations. It builds on ETSY preprocessing and ships code with a Sportec Open Dataset tutorial. — [ELASTIC arXiv](https://arxiv.org/abs/2508.09238v1); [code](https://github.com/hyunsungkim-ds/elastic)
- PathCRF (arXiv 2602.12080, 2026):
  - Detects on-ball events (ball controls, passes) from player tracking only, without ball tracking. It infers possession paths using a neural backbone and a dynamic masked CRF.
  - Evaluated on the Sportec Open DFL Dataset.
  - Code public. Accuracy numbers were not on the abstract page.
  — [PathCRF arXiv](https://arxiv.org/abs/2602.12080); [code](https://github.com/hyunsungkim-ds/pathcrf)
- Sportec Open DFL Dataset (Bassek et al., 2025): event plus tracking data for 7 matches of Bundesliga 1 and 2. It is the standard public benchmark for tracking-to-event work. — [PathCRF HTML](https://arxiv.org/html/2602.12080v1); [ELASTIC](https://arxiv.org/html/2508.09238v1)
- Vidal-Codina et al. (arXiv 2202.00804) give a rule-based, decision-tree event detector from tracking data. It reaches a "+90% detection rate" in most event categories vs manual Sportec annotations. — [arXiv 2202.00804](https://arxiv.org/abs/2202.00804v1)
- SoccER / "Slicing and dicing soccer" (2020) is a two-stage detector of atomic and complex events (e.g., passes) from positions using the open-source ETALIS Prolog library, with a synthetic dataset. Code: gitlab.com/grains2/slicing-and-dicing-soccer. — [arXiv 2004.04147](https://arxiv.org/html/2004.04147); [SoftwareX paper](https://www.sciencedirect.com/science/article/pii/S2352711020303253)
- OpenSTARLab (arXiv 2502.02785, 2025) has three parts:
  - preprocessing, which unifies event and tracking data into "Unified and Integrated Event Data" and State-Action-Reward formats;
  - event modeling, which is deep-learning event prediction, not detection (`pip install openstarlab-event`);
  - RLearn.
  It also has an STE video labelling tool. The preprocessing repo is reportedly Apache-2.0 (from an aggregator, unverified). Its supported providers include StatsBomb, Wyscout, Opta, DataStadium, and FIFA WC 2022 in PFF format. — [arXiv](https://web3.arxiv.org/abs/2502.02785); [openstarlab-event PyPI](https://pypi.org/project/openstarlab-event/0.1.16); [docs](https://openstarlab.readthedocs.io/en/latest/Pre_Processing/Sports/Event_data/Data_Provider/index.html)
- kloppy standardises event and tracking data across providers. It does not detect events itself. — [kloppy GitHub](https://github.com/PySport/kloppy)
- Metrica sample data has tracking and event data already synchronised, which makes it a ready-made ground truth for testing tracking-to-event methods. — [metrica-sports/sample-data](https://github.com/metrica-sports/sample-data)

### Inferences
- For a video pipeline (detect, track, 2D positions), the shortest route to an event log is: rule-based possession/pass detection on ball and player positions, in the style of Vidal-Codina, or the PathCRF approach when the ball is often missed. Validate on Sportec Open DFL or Metrica.
- Synchronisation tools (databallpy, ETSY, ELASTIC) assume you already have provider event data. They do not create events, so they matter less for amateur footage that has no event feed.

### Gaps
- No maintained pip-installable library outputs a full SPADL-style event stream (passes, shots, tackles, possession) from raw tracking. floodlight and databallpy were not confirmed to have event-detection modules (unverified).
- PathCRF and ELASTIC licenses and accuracy numbers were not checked.
- Shot and tackle detection from tracking is less covered than passes and possession. Vidal-Codina covers several categories, but its code availability was not verified.

## (c) Analytics libraries on events/tracking (kloppy, socceraction VAEP/xT, mplsoccer, floodlight, databallpy, unravelsports, pressing, formations, pitch control)

### Takeaway
The analytics layer is well served and permissively licensed, and it was actively maintained into late 2025 / early 2026. kloppy (BSD) handles loading and standardisation. socceraction (MIT) does SPADL plus VAEP/xT. mplsoccer (MIT) does visualisation. floodlight (MIT) is a general framework. databallpy (MIT) handles sync and features. unravelsports adds GNNs and pressing intensity.

### Cited Findings
- From the PySport open-source index:

  | Library | Purpose | License | Version | Last commit | Contributors |
  |---|---|---|---|---|---|
  | kloppy | Standardise tracking and event data | BSD | 3.18.0 | Jan 2026 | 30 |
  | socceraction | Event stream to SPADL; value on-ball actions | MIT | 1.5.3 | Jan 2026 | 17 |
  | mplsoccer | Pitch plots | MIT | 1.6.1 | Nov 2025 | 19 |
  | floodlight | General sports data framework | MIT | 1.1.0 | Nov 2025 | 7 |

  — [PySport Opensource Overview](https://opensource.pysport.org/?sports=Soccer)
- unravelsports:
  - Converts kloppy tracking data into graph structures for GNN training (Spektral).
  - Includes a PressingIntensity model. The pressing-intensity paper builds on components of Spearman's pitch control and says the full implementation is open source in unravelsports.
  - The license name was not visible.
  — [unravelsports docs](https://unravelsports.readthedocs.io/en/stable/getting_started/quickstart.html); [Pressing Intensity arXiv 2501.04712](https://arxiv.org/html/2501.04712v2); [PyPI](https://pypi.org/project/unravelsports/1.2.0/); [GNN counterattack paper](https://arxiv.org/html/2411.17450v2)
- databallpy also provides analysis features beyond sync (MIT). — [databallpy GitHub](https://github.com/alek050/databallpy)
- SkillCorner open data includes dynamic events with EPV and pressure measures, plus phases of play. These are precomputed analytics outputs, useful as a reference. — [SkillCorner opendata](https://github.com/SkillCorner/opendata)
- The awesome-soccer-analytics curated list is a broad index of further resources. — [awesome-soccer-analytics](https://github.com/matiasmascioto/awesome-soccer-analytics)

### Inferences
- Once you have an event stream in a provider-like format (via kloppy) or SPADL, the stats, xT/VAEP, pass networks and visualisation steps are essentially solved by existing MIT/BSD libraries. The gap is upstream: producing those events from video.

### Gaps
- The following were not verified with a source this session (background knowledge, unverified):
  - Laurie Shaw's Friends of Tracking code (LaurieOnTracking: Metrica loading, Spearman-style pitch control, EPV);
  - Friends of Tracking repos, including the William Spearman pitch control tutorial;
  - formation-detection open code (e.g., Bialkowski-style role assignment; the SoccerCPD formation/role change-point detection repo from Kim et al.).
  Their licenses and activity are unknown.
- unravelsports' license is not confirmed. Star counts were not collected.

## (d) LLM-generated match commentary / summaries from events or video

### Takeaway
On the video side, there are research datasets and models: SoccerNet-Caption, MatchTime (re-aligned commentary), GOAL, SoccerNet-Echoes, and 2025-2026 streaming commentary papers. On the event-data side, there are only hobby-grade GitHub projects (StatsBomb plus LLM/RAG/agents) and StatsBomb's 2023 TacticalGPT research. No mature, benchmarked open tool turns an event log into grounded match reports. This is a clear gap.

### Cited Findings
- GOAL benchmark (THU-KEG): knowledge-grounded video captioning for real-time commentary.
  - More than 8.9k clips, 22k sentences and 42k knowledge triples, from 80 English-narrated full games in SoccerNet-v2.
  - Labels follow SoccerNet-v2's 17 event types.
  - A later paper describes a different YouTube-sourced "GOAL" split (358/86/192 videos). The two descriptions conflict.
  — [GOAL arXiv 2303.14655](https://arxiv.org/html/2303.14655); [Commentary Generation for Soccer Highlights](https://arxiv.org/html/2508.07543)
- SoccerNet-Caption is reported to have "significant temporal misalignment" between clips and commentary. MatchTime commentary is used as the corrected source in later work. — [arXiv 2508.07543](https://arxiv.org/html/2508.07543); [StreamSoccer arXiv 2608.19723](https://arxiv.org/pdf/2608.19723)
- LLaMA-3 70B was used to turn MatchTime commentary into event labels, with 98% accuracy on a 2% manual sample. — [Beyond Audio: SoccerNet-Echoes + LLMs](https://www.researchgate.net/publication/396868613_Beyond_Audio_Enhancing_SoccerNet-Echoes_with_Multimodal_Event_Extraction_Using_LLMs)
- SoccerNet-Echoes is an audio commentary dataset (ASR transcripts of SoccerNet games). — [arXiv 2405.07354](https://arxiv.org/pdf/2405.07354)
- StreamSoccer (2026) does event-driven, memory-based streaming commentary using SoccerNet videos, action timestamps and MatchTime text. — [arXiv 2608.19723](https://arxiv.org/pdf/2608.19723)
- "Towards Universal Soccer Video Understanding" (2024) is a multimodal soccer foundation model and dataset effort covering commentary. — [arXiv 2412.01820](https://arxiv.org/pdf/2412.01820)
- SOCCER (text-only) has more than 135k time-stamped goal.com commentary pieces and 31k in-match events, for discourse state tracking. — [arXiv 2106.01972](https://arxiv.org/pdf/2106.01972)
- There is a survey and datasheet repository of AI game-commentary datasets. — [arXiv 2506.17294](https://arxiv.org/html/2506.17294v1)
- StatsBomb TacticalGPT (2023) fine-tuned an LLM on text generated from event data to predict tactical decisions. It is research, not a report tool. — [TacticalGPT PDF](https://blogarchive.statsbomb.com/uploads/2023/10/TacticalGPT-Uncovering-the-Potential-of-LLMs-for-Predicting-Tactical-Decisions-in-Professional-Football.pdf)
- Event-data LLM projects (small, individual repos; activity and licenses not checked):
  - arnabberawork/football-analysis-with-ai: LangGraph agentic RAG over StatsBomb events, with a deterministic stats agent so numbers are grounded.
  - majinchandu/Agentic_AI_Football_Coach: StatsBomb events plus 360, with an LLM tactical summary.
  - aditya-018/LLM-Football: xG, clustering, and Ollama llama3 reports.
  - itzmore-mph/football-match-report: non-LLM report CLI.
  - match-report MCP server: StatsBomb data exposed to MCP clients.
  — [arnabberawork](https://github.com/arnabberawork/football-analysis-with-ai); [majinchandu](https://github.com/majinchandu/Agentic_AI_Football_Coach); [aditya-018](https://github.com/aditya-018/LLM-Football); [itzmore-mph](https://github.com/itzmore-mph/football-match-report); [match-report MCP](https://glama.ai/mcp/servers/miguelmolina95/match-report)

### Inferences
- The practical approach for reports is: compute stats deterministically (kloppy/socceraction), then have an LLM write prose over a structured JSON summary. The arnabberawork "deterministic stats agent" pattern avoids hallucinated numbers. No standard benchmark scores factual accuracy of event-grounded reports.

### Gaps
- MatchTime's own paper, repo and license were not fetched directly. It is known only via citing papers.
- No peer-reviewed 2025-2026 paper was found that evaluates LLM match reports generated from event data.

## (e) Open event/tracking datasets and licenses

### Takeaway
Open football data is free but rarely truly open-licensed.
- StatsBomb: custom user agreement, attribution plus logo, restrictions on redistribution and commercial use.
- Metrica: no named license, "acknowledge the source".
- SkillCorner: repo listed as MIT, with a request to credit.
- PFF WC2022: free access, license terms not found.
- Sportec Open DFL: 7 matches with synchronised event and tracking data.

### Cited Findings
- StatsBomb open data:
  - Free under the StatsBomb User Agreement, a custom license that is not OSI.
  - Published work must cite StatsBomb and use its logo.
  - No editing, redistribution or reproduction to third parties.
  - Commercial use: one source says it is barred, another says only resale is barred. The primary LICENSE.pdf was not checked.
  - A GitHub issue discusses publication license requirements.
  — [Hivebook summary](https://hivebook.wiki/wiki/statsbomb-open-football-data-and-the-statsbombpy-package); [SoccerAnalytics tutorial](https://socceranalytics.net/articles/getting-started-with-statsbomb-open-data.html); [open-data issue #47](https://github.com/statsbomb/open-data/issues/47)
- StatsBomb 360 conflict: one aggregator claims 360 data is not in the open data and is available only to subscribers. — [sportsdatastack](https://sportsdatastack.com/tools/statsbomb-open-data/). This conflicts with the Agentic AI Football Coach repo, which loads "three-sixty" data from the open JSON files. — [majinchandu repo](https://github.com/majinchandu/Agentic_AI_Football_Coach). The aggregator claim is likely outdated; see Gaps.
- StatsBomb released free 2022 World Cup data. — [StatsBomb blog](https://blogarchive.statsbomb.com/news/statsbomb-release-free-2022-world-cup-data/)
- Metrica sample data:
  - 3 anonymised games with synchronised tracking and events.
  - Games 1 and 2 are CSV. Game 3 is EPTS FIFA format plus JSON events, read via kloppy.
  - Coordinates are 0-1; pitch is 105x68 m.
  - No named license, just "please be responsible" and "acknowledge the source".
  - Last dated update: 2021-04-15.
  — [metrica-sports/sample-data](https://github.com/metrica-sports/sample-data)
- SkillCorner open data:
  - 10 matches from the 2024/25 Australian A-League.
  - Broadcast-derived tracking (computer vision from broadcast) at 10 fps, extrapolated.
  - Dynamic events CSV (with EPV and pressure) and phases of play.
  - Season aggregates.
  - Body pose (29 joints, 25 fps) for 2 matches on Hugging Face.
  - Repo listed as MIT; credit requested.
  — [SkillCorner/opendata](https://github.com/SkillCorner/opendata)
- PFF FC 2022 World Cup dataset (events plus tracking) is free access, with an enhanced restructured version. No license terms were found. It is now also branded under Gradient Sports. — [PFF blog](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data); [enhanced dataset](https://www.blog.fc.pff.com/blog/enhanced-2022-world-cup-dataset); [Gradient Sports](https://www.gradientsports.com/blog/pff-fc-release-2022-world-cup-data)
- Sportec Open DFL Dataset (Bassek et al., 2025): 7 Bundesliga 1/2 matches with event plus tracking data. — [PathCRF](https://arxiv.org/html/2602.12080v1)

### Inferences
- For building and benchmarking a video-to-event pipeline, the most useful ground truth is datasets with both synchronised events and tracking: Sportec Open DFL, Metrica, PFF WC2022 and SkillCorner. For commercial products, every dataset's terms need legal review. Only SkillCorner's repo carries a standard license (MIT), and that may cover the repo rather than the data rights.

### Gaps
- Exact StatsBomb 360 open coverage was not verified this session. Background knowledge says it covers Euro 2020, WC 2022, Euro 2024 and others. PFF and Sportec licenses were not verified (Sportec is reportedly CC BY 4.0, unverified).

## Summary of where the gaps are (cross-cutting)
1. **Amateur-footage event detection.** All SoccerNet spotting models are trained and evaluated on professional broadcast. There is no public amateur or grassroots benchmark. SoccerTrack v2 (panoramic, fixed camera) is the closest. — [SoccerTrack v2](https://arxiv.org/pdf/2508.01802)
2. **Player-level attribution.** TBAS 2025 adds team attribution only. Player-centric spotting is only at the research stage (2026). — [arXiv 2608.01696](https://arxiv.org/pdf/2608.01696)
3. **Tracking-to-full-event-log library.** Only research code exists (PathCRF, Vidal-Codina rules, SoccER Prolog). The maintained libraries (databallpy, ETSY, ELASTIC) synchronise existing events rather than create them.
4. **Linking video spotting to tracking.** No open project fuses SoccerNet-style spotted actions with GSR tracking to produce a SPADL/kloppy-compatible event stream (none found).
5. **Grounded LLM reports from events.** Only hobby repos exist. There is no benchmark for the factual accuracy of event-grounded reports.
6. **Data licensing.** Open datasets are mostly custom or "acknowledge source" terms, which limits commercial reuse.
