"""Match history import: a tiny fake run folder goes into a throwaway SQLite database."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from gegen import db


def _fake_run(d):
    rows = []
    for f in range(40):   # team 0 left half (keeper role 10 near x=5), team 1 right half
        t = f * 0.08
        for team, base in ((0, 30.0), (1, 75.0)):
            for role in (0, 10):
                x = (5.0 if team == 0 else 100.0) if role == 10 else base + f * 0.1
                rows.append(dict(frame=f, t=t, kind="player", id=team * 10 + role, team=team, role=role, role_frame=role,
                                 px=x, py=34.0))
    pd.DataFrame(rows).to_parquet(d / "tracks.parquet")
    pd.DataFrame([dict(t=1.0, kind="pass", team=0, frm=0, to=10, frm_role=0, to_role=10, x0=30, y0=34, x1=5, y1=34),
                  dict(t=2.0, kind="turnover", team=0, frm=0, to=11, frm_role=0, to_role=-1, x0=31, y0=34, x1=np.nan, y1=np.nan)]
                 ).to_csv(d / "events.csv", index=False)
    pd.DataFrame([dict(t=2.5, team=1, role=0, outcome="goal", x=95.0, y=34.0, xg=0.3)]).to_csv(d / "shots.csv", index=False)
    (d / "stats.json").write_text(json.dumps(dict(duration_min=1.0, team_colors=["#ff0000", "#ffffff"], team_names=["Reds", "Whites"],
                                                  teams={"0": dict(goals=0), "1": dict(goals=1)})))


def test_import_run_and_keep_names():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run, "Reds v Whites")
        with Session(db.engine) as s:
            m = s.get(db.Match, mid)
            assert [t.name for t in m.teams] == ["Reds", "Whites"]
            p = {(x.side, x.role): x for x in m.players}
            assert p[(0, 10)].position == "goalkeeper"
            assert p[(0, 0)].stats["passes"] == 1 and p[(0, 0)].stats["lost"] == 1
            assert p[(1, 0)].stats["goals"] == 1
            p[(0, 0)].name, p[(0, 0)].number = "Someone", 9
            s.commit()
        assert db.import_run(run, "Reds v Whites") == mid   # re-import keeps the id...
        with Session(db.engine) as s:
            again = {(x.side, x.role): x for x in s.get(db.Match, mid).players}
            assert (again[(0, 0)].name, again[(0, 0)].number) == ("Someone", 9)   # ...and typed names


def test_shot_reviews_survive_reimport():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run)
        with Session(db.engine) as s:
            m = s.get(db.Match, mid)
            m.shots[0].review = "rejected"
            m.shots.append(db.Shot(t=1.5, side=0, role=0, outcome="saved", source="human", review="confirmed"))
            s.commit()
            assert db.shot_totals(m.shots) == dict(shots=1, shots_on_target=1, goals=0, xg=0.0)   # the rejected goal is out
        pd.DataFrame([dict(t=3.5, team=1, role=0, outcome="goal", x=95.0, y=34.0, xg=0.3)]).to_csv(run / "shots.csv", index=False)
        db.import_run(run)   # re-detected 1 s later: same shot, verdict kept; the hand-added one stays
        with Session(db.engine) as s:
            got = sorted((x.t, x.source, x.review) for x in s.get(db.Match, mid).shots)
            assert got == [(1.5, "human", "confirmed"), (3.5, "detector", "rejected")]


def test_shot_edits_survive_reimport():
    """A person moved a detected shot's time and changed its outcome: re-detection finds the same shot, the edit stays."""
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run)
        with Session(db.engine) as s:
            x = s.get(db.Match, mid).shots[0]
            x.original = dict(t=x.t, side=x.side, role=x.role, outcome=x.outcome)
            x.t, x.outcome, x.review = 20.0, "saved", "confirmed"
            s.commit()
        db.import_run(run)
        with Session(db.engine) as s:
            (x,) = s.get(db.Match, mid).shots
            assert (x.t, x.outcome, x.review, x.original["t"]) == (20.0, "saved", "confirmed", 2.5)
            assert db.shot_totals([x])["goals"] == 0   # the score follows the edit


def test_detected_shot_next_to_a_hand_added_one_is_not_doubled():
    """A person added a shot the detector missed; a later run detects it too: the match keeps one shot, theirs."""
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        pd.DataFrame(columns=["t", "team", "role", "outcome", "x", "y", "xg"]).to_csv(run / "shots.csv", index=False)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run)
        with Session(db.engine) as s:
            m = s.get(db.Match, mid)
            m.shots.append(db.Shot(t=10.0, side=1, role=-1, outcome="saved", source="human", review="confirmed"))
            s.commit()
        pd.DataFrame([dict(t=11.0, team=1, role=0, outcome="blocked", x=95.0, y=34.0, xg=0.1)]).to_csv(run / "shots.csv", index=False)
        db.import_run(run)
        with Session(db.engine) as s:
            (x,) = s.get(db.Match, mid).shots
            assert (x.source, x.t, x.outcome) == ("human", 10.0, "saved")


def test_reviewed_detected_shot_next_to_a_hand_added_one_stays():
    """A person confirmed a detected shot and added another right next to it (a block, then the goal): both stay."""
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run)   # detector shot at 2.5 s, team 1
        with Session(db.engine) as s:
            m = s.get(db.Match, mid)
            m.shots[0].review = "confirmed"
            m.shots.append(db.Shot(t=1.6, side=1, role=-1, outcome="goal", source="human", review="confirmed"))
            s.commit()
        db.import_run(run)
        with Session(db.engine) as s:
            got = sorted((x.source, x.t, x.review) for x in s.get(db.Match, mid).shots)
            assert got == [("detector", 2.5, "confirmed"), ("human", 1.6, "confirmed")]
