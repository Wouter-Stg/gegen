# Map the pitch by hand (agent)

Use this when automatic processing left the match unmapped ("asks for 4 pitch points"), or when the drawn pitch misses
the painted lines: low camera, darkness, lots of zoom and panning, extra lines from other sports.

The idea: you (the agent) read pitch points off a few video frames, one fixed camera and the pitch size are fitted to
them, the camera is then followed through the whole video, and the fit is improved from the frames where the paint is
clearest. Last, the match is re-run from the new camera.

Inputs, all in the match's run folder (`runs/<name>/`; the app's uploads are `runs/up_<id>/`):
`players_tracked.parquet`, the video (path in `meta.json`), and later `camera.parquet`, `camera_C.npy`, `pitch.json`.

## 1. Pick frames and read pitch points

1. Make contact sheets across the whole match and pick 4–8 frames where pitch markings are clear, spread over
   different parts of the pitch (kickoff, both boxes, both touchlines):
   `python tools/sheet.py VIDEO sheet.jpg 10,300,600,900,...`
2. For each chosen frame, open the full-size frame and note the pixel (u, v) at 1920×1080 of every marking point you can
   see exactly. Only these points are accepted, written in **105 × 68 template metres** (whatever the real pitch size;
   the fit finds the size):

   | Point | x, y |
   |---|---|
   | Corners | 0,0 · 105,0 · 0,68 · 105,68 |
   | Halfway line meets touchline | 52.5,0 · 52.5,68 |
   | Centre spot | 52.5,34 |
   | Centre circle meets halfway line | 52.5,24.85 · 52.5,43.15 |
   | Centre circle, left / right on the long axis | 43.35,34 · 61.5,34 |
   | Penalty box corners on the goal line | 0,13.84 · 0,54.16 · 105,13.84 · 105,54.16 |
   | Penalty box front corners | 16.5,13.84 · 16.5,54.16 · 88.5,13.84 · 88.5,54.16 |
   | Penalty box front line, middle | 16.5,34 · 88.5,34 |
   | Six-yard box on the goal line | 0,24.84 · 0,43.16 · 105,24.84 · 105,43.16 |
   | Six-yard box front corners | 5.5,24.84 · 5.5,43.16 · 99.5,24.84 · 99.5,43.16 |
   | Goal posts (ground) | 0,30.34 · 0,37.66 · 105,30.34 · 105,37.66 |

   The full list is `gegen.anysize._KP` (ids with `world_fn(id)` not None); use those exact numbers.
   Left (x = 0) is the goal on the left of the camera. At least 4 points per frame; more is better.
3. Write `landmarks.json`:
   ```json
   {"pitch": "auto", "frames": [{"t": 9.0, "points": [[52.5, 34.0, 853.7, 395.0], [52.5, 24.85, 854.9, 369.2], ...]}]}
   ```
   `t` is seconds into the video. (This is the same file the app's calibration dialog writes.)
4. Check them: `python tools/pitch/anchors.py landmarks.json VIDEO anchors/` draws the pitch from each frame's own
   points. Every red line must sit on paint. Fix or drop points that don't.

## 2. First camera fit

```
PYTHONPATH=. python tools/pitch/seed.py landmarks.json RUN/players_tracked.parquet 0 999999 work/
```
Prints the pitch size, camera height and error per frame (aim for a few px). Writes `work/fit.pkl`, `work/kp.pkl` and
`work/players_tracked.parquet`.

## 3. Follow the camera through the video

```
GEGEN_KEYFRAMES=1 GEGEN_KF_GROW=1 PYTHONPATH=. python -m gegen.steady work/fit.pkl work/kp.pkl VIDEO work/r1
```
(copy `work/players_tracked.parquet` into `work/r1/` first). On a long match run parts side by side, each in its own
folder with `GEGEN_T_RANGE=0,1000`, `1000,2000`, ... and merge them:
```python
d = pd.concat([pd.read_parquet(f"parts/{p}/camera.parquet") for p in "ABCDEF"]).sort_values("t").drop_duplicates("t")
d.to_parquet("work/r1/camera.parquet")   # + copy camera_C.npy and pitch.json from any part
```

## 4. Score it and look at the worst frames

```
PYTHONPATH=. python tools/pitch/score.py work/r1 VIDEO RUN/players_tracked.parquet 10
PYTHONPATH=. python tools/pitch/overlay.py work/r1 VIDEO worst.jpg <times of the worst frames>
```
`score.py` prints the share of frames where ≥ 60% of the visible paint lies on the drawn pitch, the mean, and the worst
frames; it writes `score.csv` (used by step 5). Look at the worst frames in `worst.jpg`. Typical problems: the pitch
size is off (lines drift towards the far end), or one stretch of the camera follow lost the pitch.

## 5. Improve the fit from the paint, then follow again

```
PYTHONPATH=. python tools/pitch/gfit.py work/fit.pkl landmarks.json work/r1 VIDEO RUN/players_tracked.parquet work/gfit.pkl 40
```
Fits one camera position and the pitch size to the painted lines of the 40 frames with the most paint plus your points;
frames whose lines then sit on paint become keyframes. Run step 3 again with `work/gfit.pkl`, score again. Repeat once
more with more frames (e.g. 90) from the new run if the worst frames are still off. Stop when the worst frames look
right; add landmark frames (step 1) where they don't.

## 6. Put it in the match

1. Back up the run's `camera.parquet`, `camera_C.npy`, `pitch.json`, `tracks.parquet`, `stats.json` (e.g. into
   `RUN/bad_map/`) and `data/gegen.db`.
2. Copy the final `camera.parquet`, `camera_C.npy`, `pitch.json` into the run folder.
3. Re-run the match from them: [reprocess.md](reprocess.md) (`stats people review import`).
