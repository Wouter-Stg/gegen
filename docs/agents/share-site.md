# Share matches as a read-only website

A static copy of chosen matches: Overview, Stats, Lineups, player cards, reports, the Review/Original video and the
tactical board. Visitors can draw on the board; drawings stay in their own browser (localStorage). No uploads, no
editing, no server code: any static web server works.

## 1. Export the data

```
GEGEN_SHARE_MEDIA=review,tactical python -m gegen.share site 30="Sunday league" 28 3
```
Writes `site/data/...`: every API answer the app needs, as files. `ID=Title` overrides the title. `GEGEN_SHARE_MEDIA`
lists the videos you will host (`review`, `original`; `tactical` needs no file).

## 2. Build the app into the same folder

```
cd web && VITE_SHARE=1 npm run build -- --outDir ../site
```

## 3. Add the videos

For each match and kind: `site/data/matches/ID/video/KIND.mp4` (KIND = `review` or `original`). Re-encode to keep the
site small, e.g. 960×540:
```
ffmpeg -i RUN/review.mp4 -vf scale=960:540 -c:v libx264 -preset slow -crf 28 -maxrate 650k -bufsize 1300k \
  -c:a aac -b:a 48k -ac 1 -movflags +faststart site/data/matches/ID/video/review.mp4
```

## 4. Serve it

Any static server **with HTTP Range support** (nginx, Caddy, a CDN) so the video can seek. `python -m http.server`
has no Range support: the video plays but can't jump. Minimal nginx:
```nginx
server { listen 80; server_name gegen.example.org; root /var/www/gegen; location / { try_files $uri $uri/ /index.html; } }
```

## Made-up club names

To hide the clubs, export from a **copy** of the database with the names changed, never the real one:
```python
import shutil, sqlite3
shutil.copyfile("data/gegen.db", "anon.db")
c = sqlite3.connect("anon.db")
c.execute("update team set name='Riverside Rovers' where match_id=3 and side=1")
c.execute("update match set title='Riverside Rovers v Kingsbridge Athletic' where id=3"); c.commit()
```
then run the export with `gegen.db.engine` pointed at it (before `gegen.api` is imported):
```python
import gegen.db, sqlalchemy; gegen.db.engine = sqlalchemy.create_engine("sqlite:///anon.db")
from gegen.share import export   # export(Path("site"), [3])
```
The PDF and Excel reports pick the names up too. Check with `pdftotext site/data/matches/3/report.pdf - | head`.
