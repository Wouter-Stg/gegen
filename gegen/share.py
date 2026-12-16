"""Export matches as a read-only static site: python -m gegen.share OUT MATCH_ID[=TITLE]...

Writes OUT/data/... (every API answer the share build of the web app asks for, at the file names web/src/api.ts
`src()` maps them to). Build the app with `VITE_SHARE=1 npm run build -- --outDir OUT`. Videos are not copied:
serve OUT/data/matches/ID/video/KIND.mp4 yourself for each KIND in GEGEN_SHARE_MEDIA (tactical needs no file)."""
import json, math, os, sys
from pathlib import Path

from fastapi.testclient import TestClient

from .api import TRACK_WINDOW_S, app

SHOW = os.environ.get("GEGEN_SHARE_MEDIA", "review,original,tactical").split(",")   # videos the site will host


def save(out: Path, url: str, body: bytes):
    path, _, q = url.partition("?")
    f = out / "data" / (path[len("/api/"):] + ("@" + q if q else ""))
    if not Path(path).suffix:
        f = f.with_name(f.name + ".json")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(body)


def export(out: Path, ids: list[int], titles: dict[int, str] | None = None):
    titles = titles or {}
    c = TestClient(app)
    def get(url):
        r = c.get(url)
        r.raise_for_status()
        return r
    ms = [m for m in get("/api/matches").json() if m["id"] in ids]
    assert len(ms) == len(ids), f"missing matches: {set(ids) - {m['id'] for m in ms}}"
    for m in ms:
        m["to_review"] = 0
        m["title"] = titles.get(m["id"], m["title"])
    save(out, "/api/matches", json.dumps(ms).encode())
    assert TRACK_WINDOW_S >= 60   # web/src/TacticalView.tsx asks for 60 s chunks
    for mid in ids:
        m = get(f"/api/matches/{mid}").json()
        m["media"] = [k for k in SHOW if k in m["media"]]
        m["title"] = titles.get(mid, m["title"])
        save(out, f"/api/matches/{mid}", json.dumps(m).encode())
        for url in (f"/api/matches/{mid}/events", f"/api/matches/{mid}/report.pdf", f"/api/matches/{mid}/report.xlsx"):
            save(out, url, get(url).content)
        for k in range(math.ceil(m["duration_min"]) + 1):
            url = f"/api/matches/{mid}/tracking?t0={k * 60}&t1={(k + 1) * 60}"
            save(out, url, get(url).content)
        for p in m["players"]:
            for url in (f"/api/players/{p['id']}", f"/api/players/{p['id']}/heat?nx=42&ny=28",
                        *(f"/api/players/{p['id']}/map/{k}.png" for k in ("heat", "passes", "shots"))):
                save(out, url, get(url).content)
        print("exported", mid, m["title"], len(m["players"]), "players", flush=True)


if __name__ == "__main__":
    args = [a.partition("=") for a in sys.argv[2:]]
    export(Path(sys.argv[1]), [int(i) for i, _, _ in args], {int(i): t for i, _, t in args if t})
