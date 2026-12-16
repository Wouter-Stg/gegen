# Guides for AI agents

Gegen is meant to be fully automatic, but it's still early: some matches come out with no pitch map, the wrong
goals, or a thin tactical board. These guides show how a coding agent (Claude Code, Codex, ...) can fix a match by
hand with the tools in this repo. They are the exact steps the maintainer's agent used on real matches.

| Guide | When |
|---|---|
| [map-the-pitch.md](map-the-pitch.md) | The match has no pitch map, or the drawn lines miss the paint |
| [check-goals.md](check-goals.md) | The score or the shots look wrong |
| [reprocess.md](reprocess.md) | Camera or pitch files changed: redo stats, tactical board, review video, database |
| [share-site.md](share-site.md) | Put chosen matches on a read-only website (optionally with made-up club names) |

## Rules for every guide

- **Work on copies.** Back up `data/gegen.db` and any run file before overwriting it
  (`cp data/gegen.db data/gegen_before_X.db`). Matches whose shots a person reviewed are not re-processed without asking.
- **Look at pictures, not only numbers.** Every step has a script that draws the result on video frames
  (`tools/sheet.py`, `tools/pitch/overlay.py`, `tools/pitch/anchors.py`). Open them and check them.
- **Judge by the worst frames.** A pitch map is good when the drawn lines sit on the paint in the *worst* frames, not
  on average (`tools/pitch/score.py` prints both).
- **Memory.** One heavy job at a time. On Linux cap it:
  `systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 .venv/bin/python ...`. Stage big files outside a
  RAM-backed `/tmp`.
- **Kill processes by exact PID**, never `pkill -f` a pattern your own shell also contains.
- **Never commit footage or frames** from a match.

Run everything from the repo (or install) root with `PYTHONPATH=.` and the project's Python (`.venv/bin/python`,
on Windows `.venv\Scripts\python.exe`). A CUDA GPU makes `gegen.steady` and `gegen.people` much faster; on a long
match split `gegen.steady` into time ranges and run them side by side (see map-the-pitch.md).
