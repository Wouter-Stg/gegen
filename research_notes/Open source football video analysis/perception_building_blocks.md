# Open-source perception building blocks for football video (detection, tracking, team ID, jersey numbers, pitch calibration)

## Q1. Best detectors for players and the small ball, and their licenses

### Takeaway
RF-DETR (Apache 2.0 for the Nano/Small/Medium sizes) is now the cleanest-licensed strong detector and shows up in SoccerNet 2025 top entries. YOLO11/YOLOv8 are still the most common choice in practice, but they are AGPL-3.0, and that extends to the models you train. Ball detection stays the weak link everywhere. The usual fixes are tiling/slicing (SAHI-style InferenceSlicer), temporal heatmap models (the TrackNet family) and simple temporal filters.

### Cited Findings
- RF-DETR license split: the `rfdetr` package and Apache-designated weights are Apache 2.0. The "Plus" components (RF-DETR-XL/2XL) are under a separate PML 1.0 license, so they are NOT Apache. — [rf-detr mirror README](https://github.com/Boulaouaney/rf-detr); [Roboflow RF-DETR N/S/M post](https://roboflow.com/blog/rf-detr-nano-small-medium)
- RF-DETR COCO AP50:95: Nano 48.4, Small 53.0, Medium 54.7. T4 TensorRT FP16 latency: 2.3 / 3.5 / 4.4 ms. RF100-VL AP: 57.7 / 60.2 / 61.2. These come from a fork of the official repo and were not checked against the official one. — [rf-detr mirror README](https://github.com/Boulaouaney/rf-detr)
- I found no small-object metric (AP_small) for RF-DETR in what I searched. — [Roboflow RF-DETR blog](https://blog.roboflow.com/rf-detr/)
- Ultralytics YOLO (YOLOv8/YOLO11) is AGPL-3.0 by default. "All Ultralytics YOLO trained models fall under the AGPL-3.0 License by default." Closed-source or for-profit use needs an Enterprise License. Roboflow is an authorised relicensor when you deploy through Roboflow. — [Ultralytics license page](https://ultralytics.com/license); [Roboflow/Ultralytics](https://roboflow.com/ultralytics); [Ultralytics community thread](https://community.ultralytics.com/t/yolov11-agpl-license-for-on-premises-use/1529)
- Detectors used by SoccerNet GSR 2025 top teams: winner KIST used YOLOX, 3rd place lianyou used YOLOv12 plus a custom RT-DETR (for field lines), 4th place Playbox & MIXI used RF-DETR, and UTokyo used a fine-tuned YOLOv8x. — [SoccerNet 2025 Challenges Results](https://arxiv.org/html/2508.19182v1)
- The SoccerNet GSR 2024 winner (Constructor Tech) used a fine-tuned YOLOv5m. — [Broadcast to Minimap, CVPRW 2025](https://arxiv.org/html/2504.06357v1)
- SoccerTrack Challenge 2025 winner (GTATrack, static fisheye 4096x1080 footage): fine-tuned YOLOv11x plus pseudo-labelling on unlabeled frames to raise recall on small or distorted distant players. — [GTATrack arXiv 2602.00484](https://arxiv.org/html/2602.00484v1)
- Roboflow's ball recipe (Aug 2024): YOLOv8x trained on DFL Bundesliga frames split into 2x2 tiles at 640x640, reaching mAP50 0.925 and mAP50-95 0.57. Inference uses supervision `InferenceSlicer` with slices of about half the frame plus 100 px overlap, then NMS at IoU 0.1. A `BallTracker` keeps the last 10 centres and picks the detection nearest the centroid, assuming a single ball. The post admits the model "still often makes mistakes, especially false negatives," and that slicing costs speed. — [Roboflow ball tracking blog](https://roboflow.com/blog/tracking-ball-sports-computer-vision)
- TrackNet (2019) takes several consecutive frames and outputs a heatmap. It was built for tiny, blurry, sometimes invisible tennis or badminton balls. TrackNetV4 (2024) adds motion attention maps. — [TrackNet arXiv](https://arxiv.org/abs/1907.03698); [TrackNetV4 arXiv](https://arxiv.org/pdf/2409.14543)
- A 2024 Chalmers thesis tested TrackNetV3 for football ball trajectories. It found ball tracking harder because of the ball's small size and speed. — [Chalmers thesis](https://odr.chalmers.se/bitstreams/2d749454-53fd-47ed-b19b-dc8646171bd2/download)
- A Feb 2026 broadcast pipeline (YOLO plus ByteTrack) reports strong results on players and officials, with ball detection as the main weakness. — [arXiv 2602.18504](https://arxiv.org/abs/2602.18504)

### Inferences
- For a commercial or closed project, the safe default is RF-DETR N/S/M (Apache), or RT-DETR or YOLOX, which I believe are Apache 2.0 but did not verify this session. Ultralytics models force AGPL obligations on network-served products.
- On amateur wide-angle footage the ball is often only a few pixels wide. Expect to need tiling at high resolution, a temporal model (TrackNet-style heatmap over 3+ frames) or an interpolation/Kalman filter, and fine-tuning on your own footage. No off-the-shelf football ball model was shown to work well on amateur video.

### Gaps
- No verified licenses this session for YOLOX, RT-DETR (lyuwenyu/PaddleDetection), D-FINE or DEIM. Check their repos.
- No football-specific TrackNet repo or pretrained football ball heatmap model found. No AP_small numbers for RF-DETR vs YOLO on football.

## Q2. Trackers suited to football, and how they handle occlusion and re-ID

### Takeaway
The dominant recipe is tracking-by-detection with an appearance re-ID model (Deep-EIoU or BoT-SORT plus OSNet or CLIP-ReID), followed by offline tracklet linking/splitting (GTA-Link). Both SoccerNet GSR 2025 and SoccerTrack 2025 were won this way. ByteTrack, via the `supervision` library, is the easy baseline but has no appearance model.

### Cited Findings
- Deep-EIoU (WACVW 2024) is an online tracker that replaces the Kalman filter with iterative scale-up Expansion IoU plus deep features, aimed at the non-linear motion of athletes. It scores 77.2 HOTA on SportsMOT and 85.4 HOTA on SoccerNet-Tracking. Code: github.com/hsiangwei0903/Deep-EIoU. — [Deep-EIoU paper](https://arxiv.org/pdf/2306.13074); [WACVW open access](https://openaccess.thecvf.com/content/WACV2024W/RWS/html/Huang_Iterative_Scale-Up_ExpansionIoU_and_Deep_Features_Association_for_Multi-Object_Tracking_WACVW_2024_paper.html)
- SoccerNet GSR 2025 winner KIST-GSR (63.90 GS-HOTA) used Deep-EIoU with OSNet re-ID, plus post-processing by majority vote within tracklets and filtering of unreliable trajectories. 4th place used BoT-SORT with CLIP-ReID features and GTA tracklet linking. 3rd place used Kalman tracking aided by Farneback optical flow, with CLIP-ReIdent. UTokyo used GTA-Link refinement. hjkim capped identities at 24 (22 players + 2 referees). — [SoccerNet 2025 results](https://arxiv.org/html/2508.19182v1)
- The GSR 2024 winner used DeepSORT-based tracking with re-ID, orientation prediction and jersey-number recognition. — [Broadcast to Minimap](https://arxiv.org/html/2504.06357v1)
- SoccerTrack 2025 winner GTATrack used YOLOv11x, OSNet, Deep-EIoU (Hungarian matching, no motion model) and the GTA-Link Connector to merge fragmented tracklets. It scored HOTA 0.60, AssA 0.47 and DetA 0.76 on one RTX 3090. Code: github.com/ron941/GTATrack-STC2025, license not stated. — [GTATrack](https://arxiv.org/html/2602.00484v1)
- Roboflow's Football AI course uses ByteTrack through supervision. ByteTrack needs no training, so detectors can be swapped freely. — [Football AI course listing](https://classcentral.com/classroom/youtube-football-ai-tutorial-from-basics-to-advanced-stats-with-python-308247); [arXiv 2602.18504](https://arxiv.org/abs/2602.18504)
- A 2023 SoccerNet entry used YOLOv5m with a tuned ByteTrack and Kalman filter for real-time player and ball tracking. — [SoccerNet 2023 results](https://arxiv.org/pdf/2309.06006)
- Long-term identity work using graph hierarchies and domain-specific features (jersey number, team) is an active direction. — [arXiv 2502.21242](https://arxiv.org/html/2502.21242v1)

### Inferences
- Identity across long occlusions is solved less by the online tracker than by offline post-processing: tracklet linking, then voting on team and jersey number within each tracklet, then constraining to roughly 22+3 identities. That suits amateur post-match analysis, where offline processing is acceptable.
- Same-kit players make appearance re-ID weak. Jersey numbers and pitch position (after homography) are the strongest identity cues.

### Gaps
- Licenses for Deep-EIoU, GTA-Link, BoT-SORT and the supervision library were not verified this session.
- No HOTA numbers found for amateur, low-resolution single-camera footage beyond SoccerTrack's fisheye setting.

## Q3. Team classification and jersey number recognition

### Takeaway
Unsupervised team assignment via SigLIP embeddings of player crops, then UMAP, then KMeans(k=2) is the Roboflow reference approach and is widely copied. Simple jersey-colour clustering is still used by top challenge teams. Jersey numbers are the hardest GSR sub-task. The best open pipeline is Koshkina et al. (pose-guided torso crop, then a scene-text recogniser, then tracklet aggregation). 2025 top teams increasingly use vision-language models (LLaMA-3.2-Vision, Qwen2-VL), or PARSeq/CLIP.

### Cited Findings
- roboflow/sports repo: MIT license, about 5.5k stars, no pip package ("We don't have a Python package yet"). It links Roboflow Universe datasets for soccer players, ball and pitch keypoints. It lists ball tracking, jersey reading, re-ID and calibration as open challenges, and has 33 open issues and 20 open PRs. — [roboflow/sports](https://github.com/roboflow/sports)
- The Roboflow Football AI course covers YOLOv8 detection, ByteTrack, team clustering with SigLIP + UMAP, and YOLOv8x-pose for pitch keypoints. — [course listing](https://classcentral.com/classroom/youtube-football-ai-tutorial-from-basics-to-advanced-stats-with-python-308247)
- Roboflow's later basketball pipeline uses RF-DETR (players and jersey numbers), SAM2 tracking and SigLIP + UMAP + KMeans team clustering, and says the approach first came from Football AI. — [Roboflow basketball blog](https://blog.roboflow.com/identify-basketball-players/)
- Community repos copy the SigLIP + UMAP + KMeans approach. — [Football-PitchVision](https://github.com/DesusLove/Football-PitchVision); [HF team-classifier (MIT)](https://huggingface.co/7gonzalodm/team-classifier/blob/main/README.md)
- SoccerNet 2025 team methods: KIST used jersey-colour clustering for left/right teams. lianyou used KMeans. Jersey numbers came from LLaMA-3.2-Vision (KIST), ViT-L/14 CLIP (lianyou), ViTPose torso crops plus PARSeq OCR (Playbox & MIXI), and Qwen2-VL with a "zoom" tool (eidos.ai). UTokyo applied DeblurGAN-v2 and a blur filter before recognition. The report calls jersey numbers the hardest part. — [SoccerNet 2025 results](https://arxiv.org/html/2508.19182v1)
- Koshkina et al. (CVPRW 2024) needs no jersey bounding-box labels and uses pose to localise the torso. It reaches 87.4% accuracy on soccer tracklets and 91.4% on hockey images, with code, models and data at github.com/mkoshkina/jersey-number-pipeline. — [arXiv 2405.13896](https://arxiv.org/html/2405.13896v1)
- The SoccerNet Jersey Number dataset has 2,853 player tracklets taken from the SoccerNet tracking videos (`jersey-2023` task). — [SoccerNet/sn-jersey](https://github.com/SoccerNet/sn-jersey)
- A 2024 GSR entry trained a jersey digit detector on public data plus about 1,000 custom-annotated SoccerNet frames, then merged the digits. — [SoccerNet 2025 results / GSR summaries](https://arxiv.org/pdf/2508.19182)

### Inferences
- On amateur footage, numbers are often unreadable: low resolution, distance, motion blur, and kits that may lack numbers. Treat numbers as an opportunistic identity cue aggregated over a tracklet, not a per-frame output. VLMs cost a lot of VRAM on an 8 GB GPU. PARSeq or the Koshkina pipeline on sampled frames is the cheaper path.
- SigLIP clustering needs separate handling for goalkeepers and referees. Roboflow's approach assigns goalkeepers by proximity to the team centroid (from the course; details not re-verified).

### Gaps
- License of mkoshkina/jersey-number-pipeline not verified. No published accuracy for SigLIP+UMAP+KMeans vs colour histograms on amateur footage.

## Q4. Pitch keypoints, camera calibration and homography (broadcast vs amateur wide-angle/panoramic)

### Takeaway
State-of-the-art open calibration is NBJW / PnLCalib: an HRNet keypoint and line heatmap model, then DLT/homography, with PnLCalib adding points-and-lines refinement. Both are used by SoccerNet 2025 GSR teams, usually with optical-flow temporal smoothing. Roboflow's YOLOv8-pose 32-keypoint model is the simplest option. All of these are trained and evaluated on broadcast footage. For a fixed amateur wide-angle or panoramic camera, nothing evaluated off-the-shelf was found, but a static camera can also be calibrated once by hand.

### Cited Findings
- PnLCalib (extended version of "No Bells, Just Whistles"; arXiv 2404.08401, v5 March 2026): its code is GPL-2.0-or-later (with the HRNet file under MIT), and its weights are CC BY 4.0. The base models were trained on SoccerNet-Calibration under a research agreement that has since expired. Weights are provided for single-view (base plus fine-tuned on WC14, TS-WorldCup and WorldPose) and multi-view. `inference.py` accepts video or image, with optional `--pnl_refine`. The repo was updated 2025-06 and 2026-03. It does not discuss non-broadcast footage. — [PnLCalib GitHub](https://github.com/mguti97/PnLCalib); [arXiv](https://arxiv.org/html/2404.08401v5)
- NBJW uses a minimalist DLT without refinement. Code: github.com/mguti97/No-Bells-Just-Whistles. — [NBJW GitHub](https://github.com/mguti97/No-Bells-Just-Whistles)
- SoccerNet 2025 calibration practice: lianyou corrected radial distortion, then ran PnLCalib with temporal smoothing. Playbox & MIXI used BroadTrack propagated by optical flow. Leipzig used U-Net pitch segmentation plus NBJW plus Lucas-Kanade keypoint tracking with RANSAC updates. KIST used a multi-frame keypoint model. — [SoccerNet 2025 results](https://arxiv.org/html/2508.19182v1)
- The GSR 2024 winner used a SegFormer-based camera parameter estimator. — [Broadcast to Minimap](https://arxiv.org/html/2504.06357v1)
- Roboflow trains a YOLOv8-pose model to detect 32 characteristic pitch points for homography. Community copies exist on Hugging Face. — [HF football-field-detection](https://huggingface.co/Simon9/football-field-detection-roboflow); [Roboflow camera calibration blog](https://roboflow.com/blog/camera-calibration-sports-computer-vision)
- Known failure mode: central broadcast views with few visible markings shift player positions. — [arXiv 2504.20052](https://arxiv.org/pdf/2504.20052)
- A video-based sequential Bayesian homography method models keypoint uncertainty from frame to frame. — [arXiv 2311.10361](https://arxiv.org/html/2311.10361v2)
- SoccerTrack v2 (2025/2026) provides fixed-camera 4K panoramic full-pitch video of 10 university-level matches (932 min), with metric pitch coordinates, jersey numbers, IDs, roles and 12 ball-action classes per frame. GS-HOTA drops as sequences get longer. It argues broadcast datasets leave off-screen players unobserved. — [SoccerTrack v2](https://arxiv.org/abs/2508.01802)

### Inferences
- Amateur cameras (Veo-, Spiideo- or phone-on-tripod-style) differ from broadcast in four ways: strong lens distortion, the far touchline at very low resolution, partial or worn line markings, and a fixed or slowly panning view. Undistort first (lianyou's radial-distortion step), then fine-tune keypoint models on your own frames. For a fully static camera, one manual 4+ point homography per session, possibly with a distortion model, can beat any learned model.
- PnLCalib's GPL-2.0 code would copyleft a distributed product. Its CC BY 4.0 weights are permissive, but they derive from SoccerNet data under an expired research agreement, so legal status for commercial use is uncertain.

### Gaps
- No paper found that benchmarks NBJW, PnLCalib or the Roboflow keypoints on amateur, fisheye or panoramic footage. No numeric SoccerNet-Calibration scores fetched for PnLCalib.

## Q5. Public datasets and their licenses

### Takeaway
SoccerNet (tracking, GSR, calibration, jersey) is the main broadcast benchmark. Labels download freely, but videos are NDA-gated and effectively research-only. SoccerTrack v1/v2 and the SoccerTrack Challenge are the closest to amateur fixed wide-angle footage. Roboflow Universe has many small football datasets with per-project licenses.

### Cited Findings
- SoccerNet: labels and calibration files download without a password via the `SoccerNet` pip SDK. Videos need an NDA password. Hugging Face mirrors (SN-Calibration-2023, sn-tracking) are access-gated. Explicit license terms were not visible. — [SoccerNet PyPI](https://pypi.org/project/SoccerNet); [sn-spotting](https://github.com/soccernet/sn-spotting)
- PnLCalib's README says SoccerNet-Calibration use was under a "research agreement", which supports research-only status. — [PnLCalib GitHub](https://github.com/mguti97/PnLCalib)
- SoccerNet Jersey: 2,853 tracklets. — [sn-jersey](https://github.com/SoccerNet/sn-jersey)
- SoccerTrack v1 (CVPRW 2022) has 8K fisheye (Z CAM E2-F8) and 4K drone (DJI Mavic 3) video, with bounding boxes plus GNSS (STATSPORTS 10 Hz). Repo: github.com/AtomScott/SoccerTrack. License not found in search. — [SoccerTrack CVPRW](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/html/Scott_SoccerTrack_A_Dataset_and_Tracking_Algorithm_for_Soccer_With_Fish-Eye_CVPRW_2022_paper.html); [PwC dataset](https://cs.paperswithcode.com/dataset/soccertrack-dataset)
- SoccerTrack Challenge 2025 uses static fisheye video at 4096x1080, about 6,000 frames per video, with 22 identities. — [GTATrack](https://arxiv.org/html/2602.00484v1)
- SoccerTrack v2: 4K panoramic, 10 university matches, full GSR labels plus ball actions, with a fixed split and eval tooling released. Dataset license not stated on the abstract page. — [SoccerTrack v2](https://arxiv.org/abs/2508.01802)
- Roboflow Universe datasets for football players, ball and pitch keypoints are linked from roboflow/sports. There are many community variants, such as football-players-detection. — [roboflow/sports](https://github.com/roboflow/sports); [Universe example](https://universe.roboflow.com/niels-rogge-hpnsd/football-players-detection-ixsvd)
- The Roboflow ball model was trained on frames from the DFL Bundesliga Data Shootout (a Kaggle competition). — [Roboflow ball blog](https://roboflow.com/blog/tracking-ball-sports-computer-vision)

### Inferences
- Treat SoccerNet video, and any weights trained on it, as research-only unless confirmed otherwise. For a commercial amateur product, plan to annotate your own footage. Bootstrapping with pseudo-labels, as GTATrack did, is a proven way to cut labelling effort.

### Gaps
- No explicit license text found for SoccerNet, SoccerTrack v1/v2 or the DFL Kaggle data. Individual Roboflow Universe dataset licenses vary and were not checked one by one.

## Q6. Speed and VRAM on an RTX 3060 Ti 8 GB class GPU

### Takeaway
No source reported numbers on a 3060 Ti. The available data points are T4 latencies for RF-DETR, a 3090 for GTATrack, and a self-reported 3080 figure for YOLO11 plus ByteTrack. An 8 GB card should run a small or medium detector plus ByteTrack in real time at reduced resolution. Slicing for the ball, heavy re-ID, VLM jersey reading and offline linking push it toward offline processing.

### Cited Findings
- RF-DETR N/S/M runs at 2.3 / 3.5 / 4.4 ms on a T4 with TensorRT FP16. — [rf-detr mirror](https://github.com/Boulaouaney/rf-detr)
- A YOLO11 + ByteTrack football project self-reports about 30 FPS on an RTX 3080 (batch) and about 4 GB VRAM at 1080p. — [Football-Analysis-System](https://github.com/AmmarMohamed0/Football-Analysis-System)
- GTATrack experiments ran on one RTX 3090 (24 GB). — [GTATrack](https://arxiv.org/html/2602.00484v1)
- Slicing multiplies inference passes per frame, for example 4+ tiles for the ball. — [Roboflow ball blog](https://roboflow.com/blog/tracking-ball-sports-computer-vision)

### Inferences
- A T4 is roughly comparable to or slower than a 3060 Ti for FP16 inference, so RF-DETR-S at 560-640 px should exceed 100 FPS for detection alone with TensorRT (an extrapolation, not measured). Budget the 8 GB as roughly: detector under 2 GB, OSNet re-ID under 1 GB, keypoint HRNet about 1-2 GB. A 7B+ VLM for jersey numbers would not fit alongside them without quantisation.

### Gaps
- No measured end-to-end FPS or VRAM for any football pipeline on an RTX 3060 Ti or 3060.
