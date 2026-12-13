"""Annotated video: team-coloured markers, ball, player on the ball, running possession bar."""
import cv2
import numpy as np


def hex_bgr(h):
    return tuple(int(h[i:i + 2], 16) for i in (5, 3, 1))


MINI_W = 240   # minimap width (px); 105 x 68 m pitch


def pitch_image(w=MINI_W):
    """Plain pitch diagram for the minimap."""
    from .pitch import LINES, L, W
    k = w / L
    img = np.full((int(W * k), w, 3), (40, 110, 50), np.uint8)
    for pl in LINES:
        cv2.polylines(img, [np.round(pl * k).astype(np.int32)], False, (225, 225, 225), 1, cv2.LINE_AA)
    return img, k


def render(video, df, segs, poss, colors, out, width=960):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = width / W
    frames = sorted(df.frame.unique())
    step = frames[1] - frames[0] if len(frames) > 1 else 1
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (width, int(H * s)))
    by_frame = dict(tuple(df.groupby("frame")))
    holder_at = {}
    for sg in segs:
        holder_at.update({round(t, 2): sg["id"] for t in np.arange(sg["t0"], sg["t1"] + 1e-6, step / fps)})
    team_bgr = {0: hex_bgr(colors[0]), 1: hex_bgr(colors[1]), -1: (200, 200, 200)}
    poss_t = np.zeros(2)
    mini = "px" in df and df.px.notna().any()
    if mini:
        base, k = pitch_image()
    pi = 0
    p = poss.sort_values("t0").reset_index(drop=True)
    wanted = set(frames)
    for fr in range(frames[-1] + 1):
        if not cap.grab():
            break
        if fr not in wanted:
            continue
        _, f = cap.retrieve()
        f = cv2.resize(f, None, fx=s, fy=s)
        t = fr / fps
        while pi < len(p) and p.t0[pi] <= t:
            pi += 1
        done = p.iloc[:pi]
        poss_t = (done.t1.clip(upper=t) - done.t0).clip(lower=0).groupby(done.team).sum().reindex([0, 1], fill_value=0).values
        holder = holder_at.get(round(t, 2))
        for r in by_frame.get(fr, df.iloc[:0]).itertuples():
            if r.kind == "ball":
                cx, cy = int(r.x * s), int(r.y0 * s)
                cv2.drawMarker(f, (cx, cy - 6), (0, 255, 255), cv2.MARKER_TRIANGLE_DOWN, 12, 2)
                continue
            c = team_bgr[r.team]
            cx, cy, w = int(r.x * s), int(r.y1 * s), int((r.x1 - r.x0) * s)
            cv2.ellipse(f, (cx, cy), (max(w // 2, 6), 4), 0, -45, 235, c, 2)
            if r.id == holder:
                cv2.circle(f, (cx, int(r.y0 * s) - 8), 5, (255, 255, 255), -1)
            cv2.putText(f, str(r.id), (cx - 8, cy + 14), cv2.FONT_HERSHEY_SIMPLEX, .35, c, 1)
        if mini:   # 2D view of everyone on the pitch, bottom-left
            m = base.copy()
            for r in by_frame.get(fr, df.iloc[:0]).itertuples():
                if r.px != r.px:
                    continue
                q = (int(r.px * k), int(r.py * k))
                if r.kind == "ball":
                    cv2.circle(m, q, 3, (0, 255, 255), -1)
                else:
                    cv2.circle(m, q, 4, team_bgr[r.team], -1)
                    cv2.circle(m, q, 4, (20, 20, 20), 1)
            mh, mw = m.shape[:2]
            y0 = f.shape[0] - mh - 10
            f[y0:y0 + mh, 10:10 + mw] = cv2.addWeighted(f[y0:y0 + mh, 10:10 + mw], 0.15, m, 0.85, 0)
        tot = poss_t.sum()
        a = poss_t[0] / tot if tot else .5
        cv2.rectangle(f, (10, 10), (10 + int(200 * a), 26), team_bgr[0], -1)
        cv2.rectangle(f, (10 + int(200 * a), 10), (210, 26), team_bgr[1], -1)
        cv2.putText(f, f"A {100 * a:.0f}%  B {100 * (1 - a):.0f}%   {int(t // 60):02d}:{int(t % 60):02d}",
                    (220, 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        writer.write(f)
    writer.release()
    cap.release()
