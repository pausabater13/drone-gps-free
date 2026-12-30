#!/usr/bin/env python3
"""cam_calib.py - measure the drone camera's focal length and lens distortion without printing.

Purpose : replace the ASSUMED f = 457 px (70 deg view) in floor_track.py / live_slam.py by a
          measured value. The Mac screen shows a checkerboard; point the drone camera at it from
          ~15 different angles (drone OFF the ground by hand, motors off).
Inputs  : JPEG frames from the local panel (drone_video.py, http://127.0.0.1:8770/stream) or a
          folder of saved frames; fallback: one frame of an object of known width and distance.
Outputs : calib/frames_<camera>_<time>/  saved views + meta.json
          calib/status.json              {"n","target","msg","running"} for /calib_status
          calib/camera_<name>.json       f_px {value,label "M",source}, fx, fy, cx, cy,
                                         dist [k1,k2,p1,p2,k3], rms_px
          calib/checker.html             ('html' command)
Run     : python3 cam_calib.py html                      then open calib/checker.html full screen
          python3 cam_calib.py run [--name front]        capture 20 views, then calibrate
          python3 cam_calib.py capture [--out DIR]       capture only
          python3 cam_calib.py calibrate DIR [--name X]
          python3 cam_calib.py object IMG --distance 0.60 [--width 0.297 --height 0.210]
          python3 cam_calib.py --selftest                synthetic views, no drone, no network
Integrator: checker_html() -> page for /checker; calib_status() -> dict for /calib_status.
Notes   : the physical size of a square is NOT needed for the intrinsics (it only sets the scale
          of the board poses). Calibrate each camera separately, with the same image-flip setting
          used in flight (a 180 deg flip moves cx, cy to 639-cx, 479-cy).
"""
import argparse, datetime, glob, json, math, os, sys, tempfile, threading, time, urllib.request
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(HERE, "calib")
PANEL = "http://127.0.0.1:8770"
F_ASSUMED = 457.0                     # 320 / tan(35 deg), as in floor_track.py


def checker_html(cols=9, rows=6):
    """Full-window checkerboard of cols x rows SQUARES (inner corners cols-1 x rows-1), white margin
    of one square, and a frame counter that polls /calib_status when the server provides it."""
    black = "".join(f'<rect x="{i + 1}" y="{j + 1}" width="1" height="1"/>'
                    for j in range(rows) for i in range(cols) if (i + j) % 2 == 0)
    w, h = cols + 2, rows + 2
    return f"""<!doctype html><meta charset="utf-8"><title>Camera calibration</title><style>
html,body{{margin:0;height:100%;background:#fff;overflow:hidden;font:600 4vh -apple-system,system-ui}}
#bar{{height:12vh;display:flex;gap:3vw;align-items:center;justify-content:center;color:#000}}
#n{{font-size:10vh;font-variant-numeric:tabular-nums}}svg{{display:block;width:100vw;height:88vh}}</style>
<div id="bar"><span id="n"></span><span id="m">click for full screen</span></div>
<svg viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid meet" shape-rendering="crispEdges">
<rect width="{w}" height="{h}" fill="#fff"/><g fill="#000">{black}</g></svg>
<script>
document.body.onclick=()=>document.documentElement.requestFullscreen();
async function tick(){{try{{const r=await fetch('/calib_status');if(r.ok){{const j=await r.json();
document.getElementById('n').textContent=(j.n??0)+' / '+(j.target??'?');
document.getElementById('m').textContent=j.msg??''}}}}catch(e){{}}}}
setInterval(tick,500);tick();
</script>"""


def calib_status(path=None):
    try:
        with open(path or os.path.join(CALIB, "status.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"n": 0, "target": None, "msg": "capture not started", "running": False}


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- checkerboard + capture
def find_board(gray, pattern=(8, 5)):
    """Inner corners (N,2) float32 or None."""
    ok, c = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
    return c.reshape(-1, 2).astype(np.float32) if ok else None


def _view(c, pattern, shape):
    """Outer 4 corners (normalised by image width), tilt vector, board area fraction."""
    nx, ny = pattern
    q = c[[0, nx - 1, nx * ny - 1, nx * (ny - 1)]]
    if (q[1] - q[0])[0] < 0:          # same order whether the detector started at either end
        q = q[[2, 3, 0, 1]]
    top, right, bot, left = (np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4))
    tilt = np.array([math.log(right / left), math.log(bot / top)])
    area = cv2.contourArea(q) / (shape[0] * shape[1])
    return q / shape[1], tilt, area


def _is_new(view, saved, min_shift=0.06, min_tilt=0.12):
    return all(np.linalg.norm(view[0] - s[0], axis=1).mean() > min_shift or
               np.linalg.norm(view[1] - s[1]) > min_tilt for s in saved)


def _guide(view, saved, shape):
    """What the user should do next."""
    if view is not None and view[2] < 0.10:
        return "move closer"
    n_tilted = sum(np.linalg.norm(s[1]) > 0.10 for s in saved)
    if len(saved) >= 3 and n_tilted < len(saved) / 2:
        return "tilt more (look at the screen from the side / above / below)"
    covered = np.zeros((3, 3), bool)
    aspect = shape[0] / shape[1]
    for s in saved:
        hull = cv2.convexHull((s[0] * 300).astype(np.float32))
        for j in range(3):
            for i in range(3):
                p = (50 + 100 * i, (50 + 100 * j) * aspect)
                covered[j, i] |= cv2.pointPolygonTest(hull, p, False) >= 0
    for j, i in ((0, 0), (0, 2), (2, 0), (2, 2), (1, 0), (1, 2), (0, 1), (2, 1), (1, 1)):
        if saved and not covered[j, i]:
            where = f"{('top', 'middle', 'bottom')[j]}-{('left', 'centre', 'right')[i]}"
            return f"aim so the board appears {where} in the picture"
    return "change angle or distance"


def _frames(url, timeout_s):
    """Newest JPEG bytes from an MJPEG stream or a snapshot URL."""
    r = urllib.request.urlopen(url, timeout=5)
    end = time.time() + timeout_s
    if "multipart" not in r.headers.get("Content-Type", ""):
        while time.time() < end:
            yield r.read()
            time.sleep(0.2)
            r = urllib.request.urlopen(url, timeout=5)
        return
    cond, latest, stop = threading.Condition(), [None, 0, False], threading.Event()

    def pump():
        buf = b""
        try:
            while not stop.is_set():
                d = r.read1(65536)
                if not d:
                    break
                buf += d
                b = buf.rfind(b"\xff\xd9")
                a = buf.rfind(b"\xff\xd8", 0, max(b, 0))
                if a >= 0 and b > a:
                    with cond:
                        latest[0] = buf[a:b + 2]; latest[1] += 1; cond.notify()
                    buf = buf[b + 2:]
        except OSError:
            pass
        with cond:
            latest[2] = True; cond.notify()

    threading.Thread(target=pump, daemon=True).start()
    seen = 0
    try:
        while time.time() < end:
            with cond:
                cond.wait_for(lambda: latest[1] != seen or latest[2], timeout=1)
                if latest[1] == seen:
                    if latest[2]:
                        return
                    continue
                jpeg, seen = latest[0], latest[1]
            yield jpeg
    finally:
        stop.set()


def _camera_name():
    try:
        with urllib.request.urlopen(PANEL + "/panel", timeout=1) as r:
            cam = str(json.load(r).get("camera", "")).lower()
        return next((n for n in ("front", "belly") if cam.startswith(n)), None)
    except (OSError, ValueError, AttributeError):
        return None


def capture(url=PANEL + "/stream", out_dir=None, n=20, pattern=(8, 5), timeout_s=600,
            frames=None, status_path=None, name=None):
    """Save up to n frames that show the whole board, held still, from views that differ.
    frames: optional iterable of JPEG bytes (instead of url). Returns out_dir."""
    if name is None and frames is None:
        name = _camera_name()
    name = name or "unknown"
    out_dir = out_dir or os.path.join(CALIB, f"frames_{name}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(out_dir, exist_ok=True)
    _write_json(os.path.join(out_dir, "meta.json"), {"camera": name, "pattern": list(pattern), "source": url})
    status_path = status_path or os.path.join(CALIB, "status.json")
    saved, prev, said, got = [], None, "", 0

    def say(msg, running=True):
        nonlocal said
        _write_json(status_path, {"n": got, "target": n, "msg": msg, "running": running, "t": time.time()})
        if msg != said:
            print(f"[{got}/{n}] {msg}", flush=True); said = msg

    say("show the whole checkerboard to the camera")
    try:
        for jpeg in (frames if frames is not None else _frames(url, timeout_s)):
            g = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            c = find_board(g, pattern)
            if c is None:
                prev = None; say("board not found: show all of it, with the white margin"); continue
            view = _view(c, pattern, g.shape)
            still = prev is not None and np.linalg.norm(view[0] - prev, axis=1).mean() * g.shape[1] < 3
            prev = view[0]
            if not _is_new(view, saved):
                say(_guide(view, saved, g.shape)); continue
            if not still:
                say("hold still"); continue
            with open(os.path.join(out_dir, f"view_{got:03d}.jpg"), "wb") as f:
                f.write(jpeg)
            saved.append(view); got += 1
            print(f"saved view {got}/{n}", flush=True)
            say("captured. " + _guide(view, saved, g.shape))
            if got >= n:
                break
    except KeyboardInterrupt:
        print("stopped by user")
    except OSError as e:
        print(f"stream error: {e} (is drone_video.py running?)")
    say(f"done: {got} views", running=False)
    return out_dir


# ---------------------------------------------------------------- calibration
def calibrate(frames_dir, pattern=(8, 5), name=None, out_dir=CALIB, min_views=8):
    """Returns the result dict and writes out_dir/camera_<name>.json."""
    nx, ny = pattern
    obj = np.zeros((nx * ny, 3), np.float32)
    obj[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2)          # unit squares: size not needed
    files, pts, size = [], [], None
    for p in sorted(glob.glob(os.path.join(frames_dir, "*.jpg"))):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None or (size and g.shape[::-1] != size):
            continue
        c = find_board(g, pattern)
        if c is not None:
            size = g.shape[::-1]; files.append(os.path.basename(p)); pts.append(c)
    if len(pts) < min_views:
        raise ValueError(f"only {len(pts)} usable views in {frames_dir}; need at least {min_views}")
    dropped = []
    while True:
        rms, K, dist, _, _, std, _, err = cv2.calibrateCameraExtended(
            [obj] * len(pts), pts, size, None, None)
        err = err.ravel()
        if rms <= 1.0 or len(pts) <= min_views:
            break
        i = int(np.argmax(err))
        dropped.append(files.pop(i)); pts.pop(i)
    if name is None:
        try:
            with open(os.path.join(frames_dir, "meta.json")) as f:
                name = json.load(f)["camera"]
        except (OSError, ValueError, KeyError):
            name = os.path.basename(os.path.normpath(frames_dir))
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    f = (fx + fy) / 2
    res = {"f_px": {"value": round(f, 2), "label": "M",
                    "source": f"cam_calib {datetime.date.today():%Y-%m-%d} {len(pts)} views {rms:.2f} px RMS"},
           "fx": round(fx, 2), "fy": round(fy, 2), "cx": round(cx, 2), "cy": round(cy, 2),
           "dist": [round(float(v), 5) for v in dist.ravel()[:5]], "rms_px": round(float(rms), 3),
           "f_std_px": round(float(std.ravel()[:2].mean()), 2), "size": list(size), "ok": bool(rms <= 1.0),
           "per_view_px": {k: round(float(v), 3) for k, v in zip(files, err)}, "dropped": dropped}
    out = os.path.join(out_dir, f"camera_{name}.json")
    _write_json(out, res)
    hfov = 2 * math.degrees(math.atan(size[0] / (2 * fx)))
    ref = F_ASSUMED * size[0] / 640
    print(f"views {len(pts)} (dropped {len(dropped)}), RMS {rms:.3f} px, per view max {err.max():.3f} px")
    print(f"f = {f:.1f} +- {res['f_std_px']:.1f} px (fx {fx:.1f}, fy {fy:.1f}), centre {cx:.1f}, {cy:.1f}")
    print(f"dist k1 k2 p1 p2 k3 = {res['dist']}")
    print(f"assumed f = {ref:.0f} px (70 deg): measured is {100 * (f / ref - 1):+.1f} %; "
          f"horizontal view {hfov:.1f} deg before distortion")
    if not res["ok"]:
        print("WARNING: RMS > 1 px, do not trust; capture again (sharper, still, more angles)")
    print("wrote", out)
    return res


# ---------------------------------------------------------------- one-frame fallback
def _find_rect(gray, aspect):
    """4 corners of the bright rectangle whose side ratio best matches aspect (long/short)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cs, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    best = None
    for c in cs:
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if area < 0.01 * gray.size or x <= 1 or y <= 1 or x + w >= gray.shape[1] - 1 or y + h >= gray.shape[0] - 1:
            continue
        q = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        q = q.reshape(4, 2).astype(np.float32)
        s = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
        a, b = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
        score = abs(math.log(max(a, b) / min(a, b) / aspect)) if aspect else 0
        key = (score > 0.15, -area)
        if best is None or key < best[0]:
            best = (key, q)
    if best is None:
        return None
    q = best[1].reshape(-1, 1, 2).copy()
    cv2.cornerSubPix(gray, q, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    return q.reshape(4, 2)


def focal_from_known_object(frame, distance_m, width_m=0.297, height_m=0.210, distance_err_m=0.01,
                            corners=None, dist=None, K=None):
    """f [px] from one frame of a flat rectangle FACING the camera (default A4 landscape) at
    distance_m from the lens. frame: path or grayscale/BGR array. corners: optional 4 points in
    order around the rectangle if the automatic search fails. dist + K: optional known distortion.
    Returns {"f_px", "err_px", "label": "M", ...}."""
    g = cv2.imread(frame, cv2.IMREAD_GRAYSCALE) if isinstance(frame, str) else frame
    if g is None:
        raise ValueError(f"cannot read {frame}")
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    aspect = max(width_m, height_m) / min(width_m, height_m) if height_m else None
    q = np.asarray(corners, np.float32) if corners is not None else _find_rect(g, aspect)
    if q is None:
        raise ValueError("no rectangle found: use a plain dark background, or pass corners")
    if dist is not None and K is not None:
        q = cv2.undistortPoints(q.reshape(-1, 1, 2), np.asarray(K, float), np.asarray(dist, float),
                                P=np.asarray(K, float)).reshape(4, 2)
    s = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    pairs = [((s[0] + s[2]) / 2, abs(s[0] - s[2])), ((s[1] + s[3]) / 2, abs(s[1] - s[3]))]
    d0 = q[1] - q[0]
    if height_m:                      # longer image side = longer real side
        a, b = sorted(pairs, key=lambda p: -p[0])
        big, small = max(width_m, height_m), min(width_m, height_m)
        est = [a[0] * distance_m / big, b[0] * distance_m / small]
    else:                             # width = the more horizontal pair of sides
        a = pairs[0] if abs(d0[0]) >= abs(d0[1]) else pairs[1]
        est = [a[0] * distance_m / width_m]
    f = float(np.mean(est))
    rel_px = 1.5 / min(p[0] for p in pairs)                     # corner error, assumed 1.5 px
    skew = max(p[1] / p[0] for p in pairs)                      # opposite sides differ = tilted
    rel_shape = abs(est[0] - est[-1]) / f / 2
    rel_lens = 0.0 if dist is not None else 0.01                # uncorrected distortion, assumed 1 %
    rel = math.sqrt((distance_err_m / distance_m) ** 2 + rel_px ** 2 + (skew / 2) ** 2 +
                    rel_shape ** 2 + rel_lens ** 2)
    return {"f_px": round(f, 1), "err_px": round(f * rel, 1), "label": "M", "tilt_warning": bool(skew > 0.06),
            "source": f"cam_calib object {datetime.date.today():%Y-%m-%d} at {distance_m} m",
            "corners": [[round(float(v), 1) for v in p] for p in q]}


# ---------------------------------------------------------------- selftest
def _rays(K, dist, size, ss=3):
    """Undistorted normalised ray for every supersampled pixel (computed once per camera)."""
    w, h = size
    u, v = np.meshgrid((np.arange(w * ss) + 0.5) / ss - 0.5, (np.arange(h * ss) + 0.5) / ss - 0.5)
    k1, k2, p1, p2, k3 = dist
    xd, yd = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    x, y = xd.copy(), yd.copy()
    for _ in range(40):                                         # invert the distortion model
        r2 = x * x + y * y
        rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        x, y = ((xd - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / rad,
                (yd - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / rad)
    return np.stack([x, y, np.ones_like(x)], -1)


def _render(rays, size, R, t, colour, rng):
    """colour(x, y) on the plane z=0 of the object frame -> noisy JPEG q70 bytes."""
    d = rays @ R                                                # ray directions in object frame
    o = -R.T @ t
    s = -o[2] / d[..., 2]
    im = colour(o[0] + s * d[..., 0], o[1] + s * d[..., 1])
    im = np.where(s > 0, im, 100).astype(np.float32)
    im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    im = np.clip(im + rng.normal(0, 2, im.shape), 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()


def _board_colour(cols=9, rows=6):
    def f(x, y):                                                # origin = first inner corner, unit squares
        i, j = np.floor(x + 1), np.floor(y + 1)
        inside = (i >= 0) & (i < cols) & (j >= 0) & (j < rows)
        margin = (i >= -1) & (i <= cols) & (j >= -1) & (j <= rows)
        return np.where(inside & ((i + j) % 2 == 0), 20, np.where(margin, 230, 100))
    return f


def selftest(seed=1):
    rng = np.random.default_rng(seed)
    size = (640, 480)
    K = np.array([[500, 0, 318], [0, 500, 243], [0, 0, 1]], float)
    dist = np.array([-0.25, 0.08, 0, 0, 0], float)
    rays, board = _rays(K, dist, size), _board_colour()
    centre = np.array([3.5, 2.0, 0])
    outer = np.array([[x, y, 0] for x in (-1, 8) for y in (-1, 5)], float)
    views = []
    while len(views) < 20:
        rv = rng.uniform(-1, 1, 3) * [0.65, 0.65, 0.3]
        R = cv2.Rodrigues(rv)[0]
        z = rng.uniform(8, 15)
        c = np.array([rng.uniform(-.45, .45) * z, rng.uniform(-.33, .33) * z, z])
        t = c - R @ centre
        p = cv2.projectPoints(outer, rv, t, K, dist)[0].reshape(-1, 2)
        if (p > 4).all() and (p < np.array(size) - 4).all():
            views.append((R, t))
    fails = []

    def check(ok, msg):
        print(("OK   " if ok else "FAIL ") + msg)
        if not ok:
            fails.append(msg)

    with tempfile.TemporaryDirectory() as tmp:
        jpegs = [_render(rays, size, R, t, board, rng) for R, t in views]
        # capture: every view shown 3 times; repeats must not be saved twice
        d = capture(frames=[j for j in jpegs for _ in range(3)], out_dir=os.path.join(tmp, "f"), n=20,
                    status_path=os.path.join(tmp, "status.json"), name="synthetic")
        n = len(glob.glob(os.path.join(d, "*.jpg")))
        check(14 <= n <= 20 and calib_status(os.path.join(tmp, "status.json"))["n"] == n,
              f"capture kept {n} distinct views of 20 (60 frames)")
        r = calibrate(d, out_dir=tmp)
    check(abs(r["f_px"]["value"] / 500 - 1) < 0.01, f"f {r['f_px']['value']} vs 500 (1 %)")
    check(math.hypot(r["cx"] - 318, r["cy"] - 243) < 3, f"centre {r['cx']}, {r['cy']} vs 318, 243 (3 px)")
    check(abs(r["dist"][0] + 0.25) < 0.03, f"k1 {r['dist'][0]} vs -0.25 (0.03)")
    # A4 fallback: 0.297 x 0.210 m facing the camera at 0.60 m, slightly off centre
    a4 = lambda x, y: np.where((abs(x) < 0.1485) & (abs(y) < 0.105), 225, 40)
    jp = _render(rays, size, np.eye(3), np.array([0.03, -0.02, 0.60]), a4, rng)
    o = focal_from_known_object(cv2.imdecode(np.frombuffer(jp, np.uint8), 0), 0.60)
    check(abs(o["f_px"] / 500 - 1) < 0.03, f"A4 f {o['f_px']} +- {o['err_px']} vs 500 (3 %)")
    html = checker_html()
    check(html.count("<rect x=") == 27 and "/calib_status" in html, "checker page 9x6, 27 black squares")
    print("SELFTEST OK" if not fails else f"SELFTEST FAILED ({len(fails)})")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=["html", "run", "capture", "calibrate", "object"])
    ap.add_argument("path", nargs="?", help="frames folder (calibrate) or image (object)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--url", default=PANEL + "/stream")
    ap.add_argument("--out")
    ap.add_argument("--name")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--distance", type=float, help="lens to object, m")
    ap.add_argument("--width", type=float, default=0.297)
    ap.add_argument("--height", type=float, default=0.210)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.cmd == "html":
        os.makedirs(CALIB, exist_ok=True)
        with open(os.path.join(CALIB, "checker.html"), "w") as f:
            f.write(checker_html())
        print("open", os.path.join(CALIB, "checker.html"))
    elif a.cmd in ("run", "capture"):
        d = capture(a.url, a.out, a.n, name=a.name)
        if a.cmd == "run":
            calibrate(d, name=a.name)
    elif a.cmd == "calibrate" and a.path:
        calibrate(a.path, name=a.name)
    elif a.cmd == "object" and a.path and a.distance:
        print(json.dumps(focal_from_known_object(a.path, a.distance, a.width, a.height), indent=1))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
