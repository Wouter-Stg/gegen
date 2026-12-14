"""Match report downloads: the stats as an Excel workbook or a PDF, built from the same data the match page shows."""
import io
import zipfile
from xml.sax.saxutils import escape

TEAM_ROWS = [("possession_pct", "Possession %"), ("goals", "Goals"), ("shots", "Shots"), ("shots_on_target", "Shots on target"),
             ("passes", "Passes completed"), ("pass_completion_pct", "Pass accuracy %"), ("final_third_entries", "Passes into final third"),
             ("passes_into_box", "Passes into the box"), ("progressive_passes", "Progressive passes"), ("turnovers", "Ball lost"),
             ("pressures", "Pressures (approx.)"), ("touches", "Touches")]
PLAYER_COLS = [("minutes_on_camera", "Minutes seen"), ("touches", "Touches"), ("passes", "Passes"), ("pass_completion_pct", "Pass %"),
               ("received", "Received"), ("lost", "Ball lost"), ("shots", "Shots"), ("goals", "Goals"), ("xg", "xG"),
               ("distance_km", "Distance km"), ("top_speed_kmh", "Top speed km/h")]


def clock(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def tables(m):
    """The report as named tables (header row first), from the dict gegen.api.match returns. Rejected shots are left out."""
    team = [t["name"] for t in m["teams"]]
    who = {(p["side"], p["role"]): p["name"] or p["position"] for p in m["players"]}
    teams = [["", *team]] + [[label, *(t["stats"].get(k, "") for t in m["teams"])]
                             for k, label in TEAM_ROWS if any(k in t["stats"] for t in m["teams"])]
    players = [["Team", "Player", "Position", *(label for _, label in PLAYER_COLS)]] + [
        [team[p["side"]], p["name"] or "", p["position"], *(p["stats"].get(k, "") for k, _ in PLAYER_COLS)]
        for p in sorted(m["players"], key=lambda p: (p["side"], p["role"]))]
    shots = [["Time", "Team", "Player", "Outcome", "xG", "Checked by you"]] + [
        [clock(s["t"]), team[s["side"]], who.get((s["side"], s["role"]), "unknown"), s["outcome"], s["xg"] if s["xg"] is not None else "",
         "yes" if s["review"] == "confirmed" else "no"]
        for s in m["shots"] if s["review"] != "rejected"]
    return {"Teams": teams, "Players": players, "Shots": shots}


def _cell(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return f'<c t="inlineStr"><is><t>{escape(str(v))}</t></is></c>'
    return f"<c><v>{v}</v></c>"


def xlsx(m):
    """A minimal .xlsx (one sheet per table) written with the standard library, so no spreadsheet package is needed."""
    sheets = tables(m)
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   + "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                             for i in range(1, len(sheets) + 1)) + "</Types>")
        z.writestr("_rels/.rels", f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="r1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", f'<?xml version="1.0" encoding="UTF-8"?><workbook {ns} xmlns:r="{rel}"><sheets>'
                   + "".join(f'<sheet name="{n}" sheetId="{i}" r:id="r{i}"/>' for i, n in enumerate(sheets, 1)) + "</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(f'<Relationship Id="r{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(sheets) + 1))
                   + "</Relationships>")
        for i, rows in enumerate(sheets.values(), 1):
            widths = [max(len(str(r[c])) for r in rows) + 2 for c in range(len(rows[0]))]
            z.writestr(f"xl/worksheets/sheet{i}.xml", f'<?xml version="1.0" encoding="UTF-8"?><worksheet {ns}><cols>'
                       + "".join(f'<col min="{c}" max="{c}" width="{w}" customWidth="1"/>' for c, w in enumerate(widths, 1))
                       + "</cols><sheetData>" + "".join("<row>" + "".join(map(_cell, r)) + "</row>" for r in rows)
                       + "</sheetData></worksheet>")
    return out.getvalue()


# the dashboard's look (web/src/index.css, PlayerModal.tsx, Pitch.tsx)
PITCH, LINE, MUTED = "#0f1a14", (1, 1, 1, .16), "#6b727d"
HEAT = ["#184f95", "#256abf", "#3987e5", "#86b6ef", "#cde2fb"]   # few -> most visits
HEAT_FLOOR = 0.12   # share of the busiest zone below which a zone is not drawn
ON_TARGET = ("goal", "saved", "on target / unclear")


def kit_shade(hex_):
    """A kit colour brightened like the dashboard's kitShade (App.tsx); returns (colour, hue or None)."""
    import colorsys
    r, g, b = (int(hex_.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    if s < 0.18 or max(r, g, b) == min(r, g, b):
        return ("#e6e8eb" if l > 0.6 else "#8b95a3"), None
    return colorsys.hls_to_rgb(h, 0.58, max(s, 0.6)), h * 360


def team_colours(teams):
    (a, ha), (b, hb) = (kit_shade(t.get("color") or "#888888") for t in teams)
    gap = None if ha is None or hb is None else min(abs(ha - hb), 360 - abs(ha - hb))
    return ["#e5533d", "#f2bf3a"] if (gap is not None and gap < 35) or (ha is None and hb is None and a == b) else [a, b]


def flips(m, L):
    """Each team attacks left to right: mirror the team whose keeper (or average player) sits on the right."""
    out = []
    for side in (0, 1):
        ps = [p for p in m["players"] if p["side"] == side]
        gk = next((p for p in ps if p["role"] == 10), None)
        out.append((gk["x"] if gk else sum(p["x"] for p in ps) / max(len(ps), 1)) > L / 2)
    return out


def draw_pitch(ax, L, W, pad=2):
    from matplotlib.patches import Circle, Rectangle
    ax.add_patch(Rectangle((-pad, -pad), L + 2 * pad, W + 2 * pad, color=PITCH, zorder=0))
    kw = dict(fill=False, ec=LINE, lw=0.6, zorder=3)
    ax.add_patch(Rectangle((0, 0), L, W, **kw))
    ax.plot([L / 2, L / 2], [0, W], color=LINE, lw=0.6, zorder=3)
    ax.add_patch(Circle((L / 2, W / 2), 9.15, **kw))
    for right in (False, True):
        for depth, width in ((16.5, 40.32), (5.5, 18.32), (-1.2, 7.32)):
            ax.add_patch(Rectangle((L - depth if right else 0, (W - width) / 2), depth, width, **kw))
    for x in (11, L / 2, L - 11):
        ax.add_patch(Circle((x, W / 2), 0.45, color=LINE, zorder=3))
    ax.set_xlim(-pad, L + pad)
    ax.set_ylim(W + pad, -pad)   # y = 0 at the far touchline, as in the pipeline and the dashboard
    ax.set_aspect("equal")
    ax.axis("off")


def draw_heat(ax, cells, L, W, flip):
    """Quantile steps over the visited zones, so a few hot zones don't wash the rest out (as PlayerModal.tsx)."""
    import numpy as np
    from matplotlib.colors import to_rgba
    c = np.asarray(cells, float)
    if not c.size or c.max() <= 0:
        return
    keep = c > HEAT_FLOOR * c.max()
    vals = np.sort(c[keep])
    edges = [vals[min(len(vals) - 1, int(q * len(vals)))] for q in np.arange(1, len(HEAT)) / len(HEAT)]
    step = (c[..., None] > np.array(edges)).sum(-1)
    img = np.array([to_rgba(HEAT[k], 0.9) for k in step.ravel()]).reshape(*c.shape, 4)
    img[~keep] = 0
    if flip:
        img = img[::-1, ::-1]
    from scipy.ndimage import gaussian_filter
    up = 8   # px per zone; the dashboard blurs by 1.1 m (feGaussianBlur in PlayerModal.tsx)
    img = img.repeat(up, 0).repeat(up, 1)
    sigma = 1.1 / (L / c.shape[1]) * up
    a = gaussian_filter(img[..., 3], sigma)
    rgb = np.stack([gaussian_filter(img[..., k] * img[..., 3], sigma) for k in range(3)], -1) / np.maximum(a, 1e-6)[..., None]
    ax.imshow(np.dstack([rgb.clip(0, 1), a]), extent=(0, L, W, 0), interpolation="bilinear", zorder=1)


def draw_passes(ax, passes, colour, L, W, flip):
    f = (lambda x, y: (L - x, W - y)) if flip else (lambda x, y: (x, y))
    for e in passes:
        (x0, y0), (x1, y1), ok = f(e["x0"], e["y0"]), f(e["x1"], e["y1"]), e["kind"] == "pass"
        c = colour if ok else MUTED
        ax.plot([x0, x1], [y0, y1], color=c, lw=1, alpha=0.9 if ok else 0.8, solid_capstyle="round", zorder=4)
        ax.plot(x1, y1, "o", ms=3, color=c, mec=PITCH, mew=0.6, zorder=5)


def draw_shots(ax, shots, colour, L, W, flip):
    from matplotlib.patches import Circle
    for x in shots:
        sx, sy = (L - x["x"], W - x["y"]) if flip else (x["x"], x["y"])
        r, filled = 1.1 + 3.2 * (x["xg"] if x["xg"] is not None else 0.05) ** 0.5, x["outcome"] in ON_TARGET
        ax.add_patch(Circle((sx, sy), r, fc=colour if filled else "none", ec=PITCH if filled else colour, lw=1, zorder=5))
        if x["outcome"] == "goal":
            ax.text(sx, sy, "G", ha="center", va="center", fontsize=6, weight="bold", color="white", zorder=6)


def pdf(m, maps=None):
    """An A4 match report: score and team stats, players and shots, then each player's heat, pass and shot maps drawn
    like the dashboard's player card (maps: player id -> dict(heat=zone shares, passes=pass/turnover events))."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    t = tables(m)
    a, b = m["teams"]
    out = io.BytesIO()

    def page(title):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.95, title, fontsize=16, weight="bold")
        fig.text(0.06, 0.93, "  ·  ".join(filter(None, [m["title"], m["played_on"], "Made with Gegen"])), fontsize=9, color="#666")
        return fig

    def table(fig, rows, top, height, font=9):
        ax = fig.add_axes([0.06, top - height, 0.88, height])
        ax.axis("off")
        tb = ax.table(cellText=[[str(v) for v in r] for r in rows[1:]] or [["none"] + [""] * (len(rows[0]) - 1)],
                      colLabels=rows[0], loc="upper center", cellLoc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(font)
        tb.auto_set_column_width(range(len(rows[0])))
        for (r, _), c in tb.get_celld().items():
            c.set_edgecolor("#ddd")
            if r == 0:
                c.set_text_props(weight="bold")
                c.set_facecolor("#f2f2f2")

    with PdfPages(out) as doc:
        fig = page("Match report")
        fig.text(0.5, 0.84, f"{a['name']}   {a['stats'].get('goals', 0)}  –  {b['stats'].get('goals', 0)}   {b['name']}",
                 ha="center", fontsize=22, weight="bold")
        table(fig, t["Teams"], 0.78, 0.4, font=11)
        doc.savefig(fig)
        plt.close(fig)
        fig = page("Players and shots")
        table(fig, t["Players"], 0.9, 0.5, font=7)
        fig.text(0.06, 0.36, "Shots", fontsize=12, weight="bold")
        table(fig, t["Shots"][:21], 0.34, 0.3, font=8)   # shortcut: first 20 shots only, add pages if matches get more
        doc.savefig(fig)
        plt.close(fig)
        per_page = 4
        L, W = m.get("pitch") or (105, 68)
        L, W = L or 105, W or 68
        flip, colours = flips(m, L), team_colours(m["teams"])
        for side, team in enumerate(m["teams"]):
            ps = [p for p in sorted(m["players"], key=lambda p: p["role"]) if p["side"] == side and (maps or {}).get(p["id"])]
            for i in range(0, len(ps), per_page):
                fig = page(f"{team['name']}: player maps")
                fig.text(0.94, 0.95, "attacking direction →", ha="right", fontsize=8, color="#666")
                for j, p in enumerate(ps[i:i + per_page]):
                    shots = [x for x in m["shots"] if x["side"] == side and x["role"] == p["role"] and x["review"] != "rejected"
                             and not x.get("edited") and x["x"] is not None and x["y"] is not None]
                    top, st = 0.9 - j * 0.215, p["stats"]
                    fig.text(0.06, top, p["name"] or p["position"].capitalize(), fontsize=11, weight="bold")
                    fig.text(0.06, top - 0.015, f"{st.get('touches', 0)} touches  ·  {st.get('passes', 0)} passes  ·  "
                             f"{st.get('shots', 0)} shots  ·  {st.get('distance_km', 0)} km  ·  top speed {st.get('top_speed_kmh', 0)} km/h",
                             fontsize=8, color="#444")
                    d, done = maps[p["id"]], sum(e["kind"] == "pass" for e in maps[p["id"]]["passes"])
                    for k, label in enumerate(("Heat map", f"Passes ({done}/{len(d['passes'])} completed)", f"Shots ({len(shots)})")):
                        ax = fig.add_axes([0.06 + k * 0.3, top - 0.195, 0.28, 0.17])
                        draw_pitch(ax, L, W)
                        [lambda: draw_heat(ax, d["heat"], L, W, flip[side]),
                         lambda: draw_passes(ax, d["passes"], colours[side], L, W, flip[side]),
                         lambda: draw_shots(ax, shots, colours[side], L, W, flip[side])][k]()
                        ax.set_title(label, fontsize=8, loc="left")
                doc.savefig(fig)
                plt.close(fig)
    return out.getvalue()
