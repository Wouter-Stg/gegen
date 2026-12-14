"""Self-check for the match report downloads: tables leave out rejected shots, the workbook is valid XML, the PDF renders."""
import zipfile, io, xml.dom.minidom
from gegen import export

m = dict(title="Test <match> & co", played_on=None,
         teams=[dict(side=0, name="Reds", color="#7d2b1c", stats=dict(goals=1, shots=2)), dict(side=1, name="Blues", color="#9e7513", stats=dict(goals=0, shots=0))],
         players=[dict(id=1, side=0, role=3, name=None, position="left mid", x=80, y=30, stats=dict(touches=5, xg=0.1))],
         shots=[dict(t=75.5, side=0, role=3, outcome="goal", x=95, y=34, xg=0.1, review="confirmed"),
                dict(t=90, side=0, role=-1, outcome="saved", x=None, y=None, xg=None, review="rejected")])
t = export.tables(m)
assert t["Shots"][1:] == [["1:15", "Reds", "left mid", "goal", 0.1, "yes"]], t["Shots"]
assert t["Teams"][1] == ["Goals", 1, 0], t["Teams"]
z = zipfile.ZipFile(io.BytesIO(export.xlsx(m)))
for n in z.namelist():
    xml.dom.minidom.parseString(z.read(n))
assert len([n for n in z.namelist() if "worksheets/" in n]) == 3
assert export.pdf(m).startswith(b"%PDF")
heat = [[0.0] * 42 for _ in range(28)]
heat[10][30], heat[12][31] = 0.6, 0.4
maps = {1: dict(heat=heat, passes=[dict(kind="pass", x0=70, y0=30, x1=85, y1=20), dict(kind="turnover", x0=60, y0=40, x1=75, y1=50)])}
assert export.pdf(m, maps).startswith(b"%PDF")
assert export.flips(m, 105) == [True, False]   # Reds' only player stands in the right half
print("ok")
