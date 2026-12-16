# Re-run a match from its run folder

After a run's camera or pitch files change (a new pitch map, see [map-the-pitch.md](map-the-pitch.md)), redo the stages
that depend on them. Detection is not repeated.

```
python tools/mapjob.py MATCH_ID stats people review import
```
Run it from the Gegen folder (the repo, or the installed app folder; `GEGEN_HOME` overrides). For a run that isn't in
the database yet pass the run folder instead of the id and set `TITLE`, `PLAYED` (YYYY-MM-DD), `LIGHT`, `DARK` (team
names: light and dark kit).

| Step | Does |
|---|---|
| `stats` | `gegen.run --no-video`: tracks, events, shots, goals, `stats.json` from the camera files already there |
| `people` | `gegen.people`: who is who across the match, the dots on the tactical board |
| `review` | `gegen.review`: the Review video (slow; skip it if nobody needs it) |
| `import` | `gegen.db.import_run`: replaces the match in the database, keeping typed player names |

Progress goes to `RUN/mapjob.log`. Before `import`: back up `data/gegen.db`. Shots a person reviewed in the app are
replaced by the new automatic ones, so ask before re-importing a reviewed match.

Check afterwards in the app: the score, a few shots, the tactical board, the pitch check dialog.
