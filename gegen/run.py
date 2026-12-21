"""End to end: video in -> tracks, events, stats.json, report.html, annotated.mp4 out.

Usage: python -m gegen.run VIDEO --out runs/NAME [--stride 2] [--no-video] [--summary]
"""
import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd

from . import events as E
from . import report as R


SHAPE_MIN_COVER = 0.3


def build_tracks(dets, players, cam_df=None, C=None, team0_lab=None, team1_lab=None, ref_lab=None, ambiguous=None):
    """Cached detections + player tracks -> one frame-by-frame table: ball path, teams, keepers, pitch metres, roles."""
    from . import ball
    if cam_df is not None:
        from .pitch import on_pitch
        players = players[on_pitch(players.t.values, players.x.values, players.y1.values, cam_df, C)]
    dets = ball.drop_decoys(dets, cam_df, C)
    balls = ball.path(dets, players)
    if cam_df is not None:
        balls["decoy"] = False
    df = pd.concat([players, balls], ignore_index=True).sort_values(["frame", "kind"]).reset_index(drop=True)
    df, centers = E.assign_teams(df, team0_lab=team0_lab, team1_lab=team1_lab, ref_lab=ref_lab, ambiguous=ambiguous)
    if E.KIT_SPLIT:
        df, centers = E.assign_teams(
            E.split_by_kit(df, centers),
            team0_lab=team0_lab, team1_lab=team1_lab, ref_lab=ref_lab, ambiguous=ambiguous,
        )
    df = E.stitch(df)
    df = E.assign_keepers(df)
    if cam_df is not None:
        from . import pitch as P, roles as RO
        df = RO.assign_roles(P.add_pitch(df, cam_df, C))
    return df, centers


def write_qa_per_minute(out, dets, players_raw, df, cam_df=None):
    """Write per-minute preprocessing quality check to qa_per_minute.csv and print worst minutes."""
    rows = {}

    def _agg_series(df_in, col_name, fn):
        if df_in is None or len(df_in) == 0 or "t" not in df_in.columns:
            return
        m = (df_in["t"] // 60).astype(int)
        for k, v in fn(df_in.assign(_min=m).groupby("_min")).items():
            rows.setdefault(int(k), {})[col_name] = round(float(v), 2) if np.isfinite(v) else np.nan

    _agg_series(dets[dets["kind"] == "player"] if "kind" in dets.columns else dets, "det", lambda g: g.size() / g["frame"].nunique())
    _agg_series(players_raw, "trk", lambda g: g.size() / g["frame"].nunique())
    pl = df[df["kind"] == "player"] if "kind" in df.columns else df
    _agg_series(pl, "kept", lambda g: g.size() / g["frame"].nunique())
    _agg_series(pl, "t_neg1_pct", lambda g: 100.0 * g["team"].apply(lambda s: (s == -1).mean()))
    if cam_df is not None and "cost" in cam_df.columns:
        _agg_series(cam_df, "a_med", lambda g: g["cost"].median())
        _agg_series(cam_df, "a_p90", lambda g: g["cost"].quantile(0.9))

    if not rows:
        return None
    qa = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    qa.index.name = "min"
    if "kept" in qa.columns and "trk" in qa.columns:
        qa["kept_pct"] = (100.0 * qa["kept"] / qa["trk"].replace(0, np.nan)).round(1)
    else:
        qa["kept_pct"] = np.nan
    bad = pd.Series(False, index=qa.index)
    if "kept_pct" in qa.columns:
        bad |= qa["kept_pct"] < 90.0
    if "a_p90" in qa.columns:
        bad |= qa["a_p90"] > 5.0
    qa["bad"] = bad
    qa = qa.reset_index()
    qa_path = Path(out) / "qa_per_minute.csv"
    qa.to_csv(qa_path, index=False)
    bad_rows = qa[qa["bad"]].sort_values(["kept_pct", "a_p90"], ascending=[True, False])
    if len(bad_rows):
        print(f"QA: {len(bad_rows)} slechte minuten (kept_pct < 90% of a_p90 > 5.0):")
        print(bad_rows.head(10).to_string(index=False))
    else:
        print(f"QA: alle {len(qa)} minuten binnen de norm (qa_per_minute.csv)")
    return qa


def analyse(df, cam_df, C, colors, out, light="Team B", dark="Team A", video=None, no_shots=True):
    from . import pitch as P, roles as RO
    from . import goals as G
    segs = E.touches(df)
    goal_list = G.goals(G.kickoffs(df), segs, df, C)
    segs = E.live(segs, goal_list, df)
    ev = E.events(segs)
    end_t = df.t.max()
    dead = E.dead_intervals(goal_list, df)
    poss = E.possession_by_shape(df, dead) if cam_df is not None else None
    if poss is None or (poss.t1 - poss.t0).sum() < SHAPE_MIN_COVER * end_t:
        poss = E.possession_timeline(segs, end_t, dead)
    ev.to_csv(out / "events.csv", index=False)
    if cam_df is not None:
        shot_list = G.shots_metres(df, segs, goal_list, cam_df, C)
        ev = E.keep_in_possession(P.event_metres(ev, cam_df, C), df)
        ev["frm_role"] = RO.role_at(df, ev.frm.values, ev.t.values)
        ev["to_role"] = RO.role_at(df, ev.to.values, ev.t_end.fillna(ev.t).values)
        ev.to_csv(out / "events.csv", index=False)
    else:
        shot_list = [] if no_shots else G.shots(video, df, segs, goal_list)
    shots_df = pd.DataFrame(shot_list, columns=["t", "team", "player", "speed", "outcome", "u", "v", "x", "y", "end_y"])
    if cam_df is not None and len(shots_df):
        shots_df["role"] = RO.role_at(df, shots_df.player.fillna(-1).astype(int).values, shots_df.t.values)
        sides = G.own_goals(df)
        gx = [P.L - sides(t).get(int(tm), 0.0) for t, tm in zip(shots_df.t, shots_df.team)]
        shots_df["xg"] = G.xg(shots_df.x.values, shots_df.y.values, np.array(gx)).round(3)
    shots_df.to_csv(out / "shots.csv", index=False)
    stats = R.compute_stats(df, segs, ev, poss, end_t, goal_list, shot_list)
    stats["team_colors"] = colors
    stats["pitch"] = [P.L, P.W]
    stats["pitch_marks"] = P.MARK
    from .benchmark import team_names
    tn = team_names(stats, (light, dark))
    names = [tn[0], tn[1]]
    stats["team_names"] = names
    for k, z in E.zone_passes(ev, df).items():
        stats["teams"][k].update(z)
    if cam_df is not None:
        pr = [tm for _, tm in E.pressures(df, segs)]
        for k in (0, 1):
            stats["teams"][k]["pressures"] = pr.count(k)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats, segs, ev, poss, shots_df, end_t, names


DEFAULT_WEIGHTS = str(Path(__file__).resolve().parent.parent / "models/football/gegen-detector.pth")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=2, help="analyse every Nth frame")
    ap.add_argument("--no-video", action="store_true", help="skip the annotated video")
    ap.add_argument("--no-shots", action="store_true", help="skip shot detection")
    ap.add_argument("--resolution", type=int, default=None)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS if Path(DEFAULT_WEIGHTS).exists() else None)
    ap.add_argument("--dark-team", default="Team A", help="name of the team in the darker kit")
    ap.add_argument("--light-team", default="Team B", help="name of the team in the lighter kit")
    ap.add_argument("--team0-color", default=None, help="optional RGB hex seed colour for team 0 (e.g. #1b4d2e)")
    ap.add_argument("--team1-color", default=None, help="optional RGB hex seed colour for team 1 (e.g. #c81d25)")
    ap.add_argument("--ref-color", default=None, help="optional RGB hex seed colour for referee (mapped to -1)")
    ap.add_argument("--ambiguous", type=float, default=None, help="override events.AMBIGUOUS ratio (default 0.5)")
    ap.add_argument("--fast", action="store_true", help="half-precision compiled detector")
    ap.add_argument("--retrack", action="store_true", help="re-run player tracking instead of using the cache")
    ap.add_argument("--detect-only", action="store_true", help="stop after detection + tracking (GPU machine)")
    ap.add_argument("--summary", action="store_true", help="write an AI match summary (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--calib-mode", default="homography", choices=["homography", "camera", "motion"])
    ap.add_argument("--camera-C", type=Path, default=None, help="optional camera_C.npy to reuse fixed tripod position C")
    ap.add_argument("--pitch-ref", type=Path, default=None, help="optional reference run dir with pitch.json + camera_C.npy")
    ap.add_argument("--no-cam-clean", action="store_true", help="skip automatic cam_clean jump/island filtering")
    ap.add_argument("--no-auto-calib", action="store_true")
    ap.add_argument("--landmarks", type=Path, default=None)
    a = ap.parse_args()

    if a.weights and a.resolution is None:
        a.resolution = 1344
    a.out.mkdir(parents=True, exist_ok=True)

    det_path, meta_path = a.out / "detections.parquet", a.out / "meta.json"
    if det_path.exists():
        dets = pd.read_parquet(det_path)
        meta = json.loads(meta_path.read_text())
    else:
        from .track import detect
        dets, fps, motion = detect(a.video, stride=a.stride, resolution=a.resolution, weights=a.weights, fast=a.fast)
        dets.to_parquet(det_path)
        np.save(a.out / "motion.npy", motion)
        meta = {"fps": fps, "stride": a.stride, "video": str(a.video), "resolution": a.resolution, "weights": a.weights}
        meta_path.write_text(json.dumps(meta))

    trk_path = a.out / "players_tracked.parquet"
    if trk_path.exists() and not a.retrack:
        players = pd.read_parquet(trk_path)
    else:
        from .track import track
        mo = a.out / "motion.npy"
        players = track(a.video, dets, meta["fps"], meta["stride"], motion=np.load(mo) if mo.exists() else None)
        players.to_parquet(trk_path)
    if a.detect_only:
        return

    from . import pitch as P
    fixed_C = None
    if a.pitch_ref is not None:
        ref_pitch = a.pitch_ref / "pitch.json"
        ref_c = a.pitch_ref / "camera_C.npy"
        if ref_pitch.exists():
            pz = json.loads(ref_pitch.read_text())
            P.set_pitch(pz["L"], pz["W"], pz.get("marks"))
        if ref_c.exists():
            fixed_C = np.load(ref_c)
    if a.camera_C is not None and a.camera_C.exists():
        fixed_C = np.load(a.camera_C)

    cam_df, C = None, None
    cam_path, c_path, pitch_path = a.out / "camera.parquet", a.out / "camera_C.npy", a.out / "pitch.json"
    if cam_path.exists():
        cam_df, C = pd.read_parquet(cam_path), np.load(c_path)
        if pitch_path.exists():
            pz = json.loads(pitch_path.read_text())
            P.set_pitch(pz["L"], pz["W"], pz.get("marks"))
        if (a.out / "pitchmap_edit.json").exists() or (a.out / "pitch_paint.json").exists():
            from .panofit import bend_for
            P.BEND = bend_for(a.out)
    else:
        landmarks = json.loads(a.landmarks.read_text()) if a.landmarks else None
        if landmarks is None and not a.no_auto_calib:
            from .autocalib import auto_landmarks
            landmarks, report = auto_landmarks(a.video, players.t.max(), log=print)
            if landmarks is None:
                from .anysize import auto_landmarks as any_size
                landmarks, report2 = any_size(a.video, players, log=print)
                report = dict(broadcast=report, any_size=report2, reason=report2.get("reason"))
            (a.out / "calibration_report.json").write_text(json.dumps(report, indent=1))
            if landmarks:
                (a.out / "landmarks_auto.json").write_text(json.dumps(landmarks, indent=1))
            else:
                print(f"pitch not mapped automatically: {report.get('reason')}. Set pitch points in the dashboard (Pitch map).")
        if landmarks and str(landmarks.get("pitch")).lower() == "auto":
            from .anysize import from_clicks
            landmarks = from_clicks(landmarks, players)
            (a.out / "landmarks_sized.json").write_text(json.dumps(landmarks, indent=1))
        if landmarks and not landmarks.get("frames", [landmarks])[0:1]:
            print("pitch mapping gave no anchor frames: no pitch map")
            landmarks = None
        if landmarks:
            if landmarks.get("pitch"):
                Lp, Wp = (float(v) for v in str(landmarks["pitch"]).lower().split("x"))
                P.set_pitch(Lp, Wp, landmarks.get("marks"))
            pitch_path.write_text(json.dumps(dict(L=P.L, W=P.W, marks=P.MARK)))
            cam_df, C = P.calibrate_video(
                a.video, landmarks, players.t.max(),
                log=print, mode=a.calib_mode, fixed_C=fixed_C, players=players,
            )
            if a.calib_mode == "camera" and not a.no_cam_clean:
                cam_df.to_parquet(a.out / "camera_raw.parquet")
                cam_df = P.clean_camera_track(cam_df, C, log=print)
            cam_df.to_parquet(cam_path)
            np.save(c_path, C)

    team0_lab = E.hex_to_lab(a.team0_color) if a.team0_color else None
    team1_lab = E.hex_to_lab(a.team1_color) if a.team1_color else None
    ref_lab = E.hex_to_lab(a.ref_color) if a.ref_color else None

    df, centers = build_tracks(
        dets, players, cam_df, C,
        team0_lab=team0_lab, team1_lab=team1_lab, ref_lab=ref_lab, ambiguous=a.ambiguous,
    )
    df.to_parquet(a.out / "tracks.parquet")
    write_qa_per_minute(a.out, dets, players, df, cam_df)

    colors = [R.lab_to_hex(c) for c in centers]
    stats, segs, ev, poss, shots_df, end_t, names = analyse(df, cam_df, C, colors, a.out, a.light_team, a.dark_team, a.video, a.no_shots)

    summary = None
    if a.summary:
        from .summary import summarise
        summary = summarise(stats, ev)
        (a.out / "summary.md").write_text(summary, encoding="utf-8")

    video_name = "annotated.mp4" if (a.out / "annotated.mp4").exists() else None
    if not a.no_video:
        from .render import render
        raw = a.out / "annotated_raw.mp4"
        render(a.video, df, segs, poss, colors, raw)
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(raw),
             "-c:v", "libx264", "-preset", "fast", "-crf", "26", "-pix_fmt", "yuv420p",
             str(a.out / "annotated.mp4")],
            check=True,
        )
        raw.unlink()
        video_name = "annotated.mp4"
    if cam_df is not None:
        from .tactical import render as tactical
        tactical(a.out, a.out / "tactical.mp4")

    imgs = R.charts(ev, poss, end_t, colors, names)
    thumbs = R.thumbnails(a.video, df, [p["id"] for p in stats["players"][:30]])
    cards, team_imgs = [], []
    if cam_df is not None:
        from .maps import player_cards, team_card, pass_network
        cards = player_cards(df, ev, shots_df, colors, names)
        for k in (0, 1):
            pn = pass_network(df, ev, k, colors[k], names[k])
            if pn:
                team_imgs.append(pn)
            tc = team_card(df, poss, k, colors[k], names[k])
            if tc:
                team_imgs.append(tc[0])
                stats["teams"][k]["shape"] = {ph: m for ph, (_, m) in tc[1].items()}
        (a.out / "stats.json").write_text(json.dumps(stats, indent=2))
    R.write_html(a.out / "report.html", stats, imgs, thumbs, colors, summary, video_name, cards, team_imgs)
    print(json.dumps(stats["teams"], indent=2))
    print(f"report: {a.out / 'report.html'}")


if __name__ == "__main__":
    main()
