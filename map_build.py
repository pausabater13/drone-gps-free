#!/usr/bin/env python3
"""map_build.py - camera-only 3D map of a place + where the drone link is good or bad.

Purpose : build a 3D point map and the camera path from recorded drone frames (structure from
          motion, COLMAP via pycolmap), then colour the path by link quality logged at the same
          time (phone<->drone RSSI, ping, share of complete frames). Scale is unknown (one camera,
          no IMU): the map has the right shape at an arbitrary size unless --scale-cm is given.
Inputs  : logs/<time>_frames/  (JPEGs named <arrival unix time>.jpg, from drone_video.py --record)
          logs/<time>_video_stats.csv (same session; one row per second with rssi_dbm, ping_ms,
          complete_pct)
Outputs : logs/<time>_map/ : COLMAP database + model, map_points.csv, map_path.csv (camera centre
          per frame + link quality), map_view.html (rotate with the mouse, no internet needed)
Run     : python3 map_build.py logs/<time>_frames [--every 2] [--max 400]
Notes   : camera intrinsics are estimated by COLMAP (one shared camera, SIMPLE_RADIAL); slow,
          smooth motion and textured surroundings work best; blank walls do not map.
"""
import argparse, bisect, csv, glob, json, os, shutil, sys
import numpy as np


def link_series(stats_csv):
    rows = []
    for r in csv.DictReader(open(stats_csv)):
        f = lambda k: float(r[k]) if r.get(k) not in (None, "", "None") else None
        rows.append((float(r["time"]), f("rssi_dbm"), f("ping_ms"), f("complete_pct"), f("fps")))
    return rows


def nearest(rows, t):
    ts = [r[0] for r in rows]; i = bisect.bisect_left(ts, t)
    c = [j for j in (i - 1, i) if 0 <= j < len(rows)]
    return min((rows[j] for j in c), key=lambda r: abs(r[0] - t)) if c else None


def build(frames_dir, every, maxn, out):
    import pycolmap
    imgs = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))[::every][:maxn]
    work = os.path.join(out, "images"); os.makedirs(work, exist_ok=True)
    for p in imgs:
        shutil.copy(p, work)
    db = os.path.join(out, "database.db")
    if os.path.exists(db):
        os.remove(db)
    ro = pycolmap.ImageReaderOptions(); ro.camera_model = "SIMPLE_RADIAL"
    pycolmap.extract_features(db, work, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro)
    pycolmap.match_sequential(db)
    recs = pycolmap.incremental_mapping(db, work, os.path.join(out, "sparse"))
    if not recs:
        sys.exit("no reconstruction (too little texture or motion?)")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    print(rec.summary())
    return rec, len(imgs)


def export(rec, out, stats_csv, scale):
    pts = [(p.xyz * scale, p.color) for p in rec.points3D.values() if p.track.length() >= 3]
    with open(os.path.join(out, "map_points.csv"), "w") as f:
        f.write("x,y,z,r,g,b\n")
        for xyz, c in pts:
            f.write("%.4f,%.4f,%.4f,%d,%d,%d\n" % (*xyz, *c))
    rows = link_series(stats_csv) if stats_csv else []
    path = []
    for im in rec.images.values():
        t = float(os.path.splitext(im.name)[0])
        C = im.projection_center() * scale
        L = nearest(rows, t) if rows else None
        path.append((t, *C, *(L[1:4] if L else (None, None, None))))
    path.sort()
    with open(os.path.join(out, "map_path.csv"), "w") as f:
        f.write("t,x,y,z,rssi_dbm,ping_ms,complete_pct\n")
        for r in path:
            f.write(",".join("" if v is None else ("%.4f" % v if isinstance(v, float) else str(v)) for v in r) + "\n")
    return pts, path


VIEW = """<!doctype html><meta charset="utf-8"><title>Drone 3D map</title><style>body{margin:0;background:#0d0f12;color:#ccd;font:13px system-ui}
#i{position:fixed;left:10px;top:8px}canvas{display:block}</style><div id="i"></div><canvas id="c"></canvas><script>
const P=__POINTS__, C=__PATH__, unit="__UNIT__";
const cv=document.getElementById('c'),x=cv.getContext('2d');let W,H;function rs(){W=cv.width=innerWidth;H=cv.height=innerHeight;draw()}
let ay=0.6,ax=-0.4,zoom=1,drag=null;const all=P.map(p=>p.slice(0,3)).concat(C.map(c=>c.slice(1,4)));
const mid=[0,1,2].map(k=>all.reduce((s,p)=>s+p[k],0)/all.length);const ext=Math.max(...all.map(p=>Math.hypot(p[0]-mid[0],p[1]-mid[1],p[2]-mid[2])))||1;
function pr(p){let X=p[0]-mid[0],Y=p[1]-mid[1],Z=p[2]-mid[2];let a=X*Math.cos(ay)-Z*Math.sin(ay),b=X*Math.sin(ay)+Z*Math.cos(ay);X=a;Z=b;
a=Y*Math.cos(ax)-Z*Math.sin(ax);b=Y*Math.sin(ax)+Z*Math.cos(ax);Y=a;Z=b;const s=zoom*Math.min(W,H)*0.45/ext;return[W/2+X*s,H/2+Y*s,Z]}
function col(c){const q=c[6]??null,r=c[4]??null;let v=q!=null?(q-50)/45:(r!=null?(r+80)/40:0.5);v=Math.max(0,Math.min(1,v));
return `rgb(${Math.round(255*(1-v))},${Math.round(200*v+40)},80)`}
function draw(){x.fillStyle='#0d0f12';x.fillRect(0,0,W,H);for(const p of P){const q=pr(p);x.fillStyle=`rgb(${p[3]},${p[4]},${p[5]})`;x.fillRect(q[0],q[1],2,2)}
let prev=null;for(const c of C){const q=pr(c.slice(1,4));if(prev){x.strokeStyle=col(c);x.lineWidth=3;x.beginPath();x.moveTo(prev[0],prev[1]);x.lineTo(q[0],q[1]);x.stroke()}prev=q}}
cv.onmousedown=e=>drag=[e.clientX,e.clientY];onmouseup=()=>drag=null;onmousemove=e=>{if(!drag)return;ay+=(e.clientX-drag[0])*0.01;ax+=(e.clientY-drag[1])*0.01;drag=[e.clientX,e.clientY];draw()};
cv.onwheel=e=>{zoom*=e.deltaY<0?1.1:0.9;draw()};onresize=rs;
document.getElementById('i').innerHTML=`${P.length} map points · ${C.length} camera positions · units: ${unit}<br>path colour = link quality (green good → red bad: complete frames, else RSSI) · drag to rotate, scroll to zoom`;rs()
</script>"""


def view(out, pts, path, scaled):
    P = [[round(float(v), 4) for v in xyz] + [int(c) for c in col] for xyz, col in pts]
    C = [[r[0]] + [round(float(v), 4) for v in r[1:4]] + list(r[4:]) for r in path]
    html = VIEW.replace("__POINTS__", json.dumps(P)).replace("__PATH__", json.dumps(C)).replace(
        "__UNIT__", "cm" if scaled else "unknown (shape only)")
    p = os.path.join(out, "map_view.html"); open(p, "w").write(html); return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames"); ap.add_argument("--every", type=int, default=2); ap.add_argument("--max", type=int, default=400)
    ap.add_argument("--stats"); ap.add_argument("--scale-cm", type=float, default=0)
    a = ap.parse_args()
    out = a.frames.rstrip("/").replace("_frames", "_map"); os.makedirs(out, exist_ok=True)
    stats = a.stats
    if not stats:                                     # the stats CSV whose start is closest before the frames
        cands = sorted(glob.glob(os.path.join(os.path.dirname(a.frames.rstrip("/")), "*_video_stats.csv")))
        stamp = os.path.basename(a.frames.rstrip("/")).split("_frames")[0]
        before = [c for c in cands if os.path.basename(c)[:15] <= stamp]
        stats = before[-1] if before else None
    rec, n = build(a.frames, a.every, a.max, out)
    pts, path = export(rec, out, stats, a.scale_cm or 1.0)
    print(f"frames used {n}, registered {len(path)}, points {len(pts)}, link log {stats}")
    print("view:", view(out, pts, path, bool(a.scale_cm)))
