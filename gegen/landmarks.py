"""Click-to-calibrate: writes a self-contained HTML page to mark 4+ pitch landmarks on one video frame.

Usage: python -m gegen.landmarks VIDEO [--t 60 --t 900 ...] [--out landmarks.html]
Open the page, click a point on the frame, then the same marking on the pitch diagram (it snaps to corners,
box corners, the centre circle ...). Repeat for 4+ points spread over the image, press Download, then run:
    python -m gegen.run VIDEO --out runs/NAME --landmarks landmarks.json
"""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from .pitch import L, W


def snap_points():
    """Named pitch points (metres) the diagram snaps to."""
    pts = {"corner far left": (0, 0), "corner far right": (L, 0), "corner near left": (0, W), "corner near right": (L, W),
           "halfway far end": (L / 2, 0), "halfway near end": (L / 2, W), "centre spot": (L / 2, W / 2),
           "centre circle far": (L / 2, W / 2 - 9.15), "centre circle near": (L / 2, W / 2 + 9.15)}
    for x0, side, name in ((0, 1, "left"), (L, -1, "right")):
        for depth, width, box in ((16.5, 40.32, "penalty box"), (5.5, 18.32, "goal box")):
            for y, edge in ((W / 2 - width / 2, "far"), (W / 2 + width / 2, "near")):
                pts[f"{name} {box} {edge} goal-line corner"] = (x0, y)
                pts[f"{name} {box} {edge} front corner"] = (x0 + side * depth, y)
        pts[f"{name} penalty spot"] = (x0 + side * 11, W / 2)
        dy = np.sqrt(9.15 ** 2 - 5.5 ** 2)
        pts[f"{name} arc far end"] = (x0 + side * 16.5, W / 2 - dy)
        pts[f"{name} arc near end"] = (x0 + side * 16.5, W / 2 + dy)
    return {k: (round(float(v[0]), 2), round(float(v[1]), 2)) for k, v in pts.items()}


PAGE = """<!doctype html><meta charset=utf-8><title>Pitch landmarks</title>
<style>body{font-family:system-ui;margin:1em;background:#111;color:#eee} #wrap{display:flex;gap:1em;align-items:flex-start}
#frame{max-width:68vw;cursor:crosshair} svg{background:#2d6a3e;cursor:crosshair} li{margin:2px 0} button{font-size:1em;padding:.4em 1em}</style>
<h2>Click a point on the frame, then the same marking on the pitch. 4+ pairs per frame, spread out.</h2>
<p>Frame: <select id=pick></select> <span style="color:#aaa">(mark several frames from different parts of the match for long or re-framed videos)</span></p>
<div id=wrap><div style="position:relative"><img id=frame src=""><svg id=marks style="position:absolute;left:0;top:0;pointer-events:none;background:none"></svg></div>
<div><svg id=pitch width=420 height=272 viewBox="-3 -3 111 74"></svg><ol id=list></ol>
<button id=undo>Undo</button> <button id=dl>Download landmarks.json</button></div></div>
<script>
const FRAMES=__FRAMES__, SNAP=__SNAP__, NW=__NW__, NH=__NH__, L=__L__, W=__W__;
const all=FRAMES.map(()=>[]); let cur=0, pairs=all[0], pending=null;
const pick=document.getElementById('pick');
FRAMES.forEach((f,i)=>{const o=document.createElement('option');o.value=i;o.textContent=f.t+' s';pick.appendChild(o)});
pick.onchange=()=>{cur=+pick.value;pairs=all[cur];pending=null;img.src='data:image/jpeg;base64,'+FRAMES[cur].img;draw()};
const svg=document.getElementById('pitch'), ns='http://www.w3.org/2000/svg';
function el(n,a){const e=document.createElementNS(ns,n);for(const k in a)e.setAttribute(k,a[k]);return e}
const g=el('g',{stroke:'#eee','stroke-width':.4,fill:'none'});svg.appendChild(g);
const lines=__LINES__; for(const pl of lines){g.appendChild(el('polyline',{points:pl.map(p=>p.join(',')).join(' ')}))}
for(const [k,p] of Object.entries(SNAP)){svg.appendChild(el('circle',{cx:p[0],cy:p[1],r:.9,fill:'#ffd54f'}))}
const img=document.getElementById('frame'), marks=document.getElementById('marks');
img.src='data:image/jpeg;base64,'+FRAMES[0].img;
img.onload=()=>{marks.setAttribute('width',img.width);marks.setAttribute('height',img.height)};
img.onclick=e=>{const r=img.getBoundingClientRect();pending=[(e.clientX-r.left)*NW/r.width,(e.clientY-r.top)*NH/r.height];
 draw()};
svg.onclick=e=>{if(!pending)return;const pt=svg.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;
 const p=pt.matrixTransform(svg.getScreenCTM().inverse());let best=null,bd=1e9;
 for(const [k,q] of Object.entries(SNAP)){const d=Math.hypot(q[0]-p.x,q[1]-p.y);if(d<bd){bd=d;best=[k,q]}}
 const name=bd<6?best[0]:'free point', xy=bd<6?best[1]:[+p.x.toFixed(2),+p.y.toFixed(2)];
 pairs.push({name,pitch:xy,image:pending.map(v=>Math.round(v))});pending=null;draw()};
document.getElementById('undo').onclick=()=>{pairs.pop();draw()};
document.getElementById('dl').onclick=()=>{const frames=all.map((ps,i)=>({t:FRAMES[i].t,points:ps.map(p=>[p.pitch[0],p.pitch[1],p.image[0],p.image[1]])})).filter(f=>f.points.length>=4);
 if(!frames.length){alert('Need at least 4 points on one frame');return}
 const data={frames};
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
 a.download='landmarks.json';a.click()};
function draw(){document.getElementById('list').innerHTML=pairs.map(p=>`<li>${p.name} (${p.pitch}) ↔ px ${p.image}</li>`).join('')+(pending?'<li><i>now click the pitch…</i></li>':'');
 marks.innerHTML='';const s=img.width/NW;for(const [i,p] of pairs.entries()){const c=el('circle',{cx:p.image[0]*s,cy:p.image[1]*s,r:6,fill:'#ffd54f'});marks.appendChild(c);
 const t=el('text',{x:p.image[0]*s+8,y:p.image[1]*s-8,fill:'#ffd54f','font-size':16});t.textContent=i+1;marks.appendChild(t)}
 if(pending)marks.appendChild(el('circle',{cx:pending[0]*s,cy:pending[1]*s,r:6,fill:'none',stroke:'#fff','stroke-width':2}))}
</script>"""


def main():
    from .pitch import LINES
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--t", type=float, action="append", help="seconds into the video (repeatable); frames with many lines visible")
    ap.add_argument("--out", type=Path, default=Path("landmarks.html"))
    a = ap.parse_args()
    cap = cv2.VideoCapture(str(a.video))
    frames = []
    for t in a.t or [60.0]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * cap.get(cv2.CAP_PROP_FPS)))
        ok, f = cap.read()
        if not ok:
            raise SystemExit(f"could not read a frame at {t}s")
        frames.append(dict(t=t, img=base64.b64encode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()))
    page = (PAGE.replace("__FRAMES__", json.dumps(frames)).replace("__SNAP__", json.dumps(snap_points()))
            .replace("__NW__", str(f.shape[1])).replace("__NH__", str(f.shape[0])).replace("__L__", str(L)).replace("__W__", str(W))
            .replace("__LINES__", json.dumps([np.round(pl, 2).tolist() for pl in LINES])))
    a.out.write_text(page, encoding="utf-8")
    print(f"open {a.out} in a browser, mark 4+ points, download landmarks.json")


if __name__ == "__main__":
    main()
