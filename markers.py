#!/usr/bin/env python3
"""markers.py - GPS-free camera pose from printed or hand-drawn ArUco floor markers (DICT_4X4_50), belly camera.

Purpose : absolute position, height, yaw and tilt of the drone from markers lying flat on the floor.
Inputs  : grayscale frames (numpy uint8, 640x480), marker size in metres, markers/layout.json
          {"id": {"x", "y", "yaw_deg", "size_m"}} (marker centres on the floor, metres).
Outputs : markers/markers_sheets.pdf, markers/pad_sheet.pdf, markers/hand_draw.txt, markers/layout.json
          (example, never overwritten); detect()/camera_pose()/relative_to_pad() results.
Run     : python3 markers.py --make-sheets | --detect <image> | --selftest
Frames  : floor x right, y forward, z up (z = 0 floor). Image top = drone forward, image right = drone
          right. yaw_deg is counter-clockwise seen from above (+ = turned LEFT); 0 = drone forward
          along floor +y. A marker with yaw_deg = 0 has the top of its printed pattern towards +y.
          relative_to_pad: dx_m, dy_m = where the CAMERA is relative to the pad, along the drone's own
          right and forward axes (to fly over the pad, move by -dx, -dy).
ASSUMED : focal length F_PX = 457 px (70 deg HFOV), centre (320, 240), no lens distortion, until the
          belly camera is calibrated. Flat floor, camera taken as rigidly looking down. The selftest is
          synthetic with the SAME K, so it does not include calibration error.
"""
import argparse, json, math, os, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "markers")
LAYOUT = os.path.join(OUT, "layout.json")
def _calibrated_f(camera, default):
    """Focal length from cam_calib.py's calib/camera_<camera>.json when it exists (M), else the assumed value."""
    import json as _j, os as _o
    p = _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "calib", f"camera_{camera}.json")
    try:
        v = _j.load(open(p))["f_px"]; return float(v["value"] if isinstance(v, dict) else v)
    except (OSError, KeyError, ValueError, TypeError):
        return default


F_PX = 457.0                                                   # ASSUMED, see header
F_PX = _calibrated_f("belly", F_PX)     # measured value replaces the assumption once calibrated
K = np.array([[F_PX, 0, 320.0], [0, F_PX, 240.0], [0, 0, 1]])   # ASSUMED
DIST = np.zeros(5)                                             # ASSUMED
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PAD_ID, PAD_SIZE_M = 0, 0.18
DPI = 300


def _detector():
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 4
    p.cornerRefinementMinAccuracy = 0.01
    p.cornerRefinementMaxIterations = 60
    # OpenCV's default candidate grouping merges the paper edge with the black square (marker missed)
    p.minMarkerDistanceRate = 0.05
    p.minGroupDistance = 0.05
    return cv2.aruco.ArucoDetector(DICT, p)


DETECTOR = _detector()


# ---------------------------------------------------------------- sheets
def _grid(i):
    return cv2.aruco.generateImageMarker(DICT, int(i), 6)


def _page(mid, size_cm, title):
    px = lambda cm: int(round(cm / 2.54 * DPI))
    pg = Image.new("L", (px(21.0), px(29.7)), 255)
    d = ImageDraw.Draw(pg)
    font = ImageFont.load_default(size=px(0.55))
    side = px(size_cm)
    m = Image.fromarray(_grid(mid)).resize((side, side), Image.NEAREST)
    x0, y0 = (pg.width - side) // 2, px(4.5)
    pg.paste(m, (x0, y0))
    d.text((px(1.5), px(1.0)), f"{title}  id {mid}  (DICT_4X4_50)  side {size_cm:g} cm", fill=0, font=font)
    d.text((px(1.5), px(1.9)), "Print at 100% / Actual size. Keep the white border. Top of marker: this edge.",
           fill=0, font=font)
    y = y0 + side + px(3.0)
    bx = (pg.width - px(10)) // 2
    d.line([(bx, y), (bx + px(10), y)], fill=0, width=6)
    for k in range(11):
        h = px(0.5 if k % 5 == 0 else 0.25)
        d.line([(bx + px(k), y - h), (bx + px(k), y)], fill=0, width=5)
    d.text((bx, y + px(0.3)), "Scale bar: exactly 10 cm. Check with a ruler.", fill=0, font=font)
    return pg


def make_sheets(out_dir=OUT, ids=range(0, 8), size_cm=15):
    """A4 PDFs at 300 dpi (exact scale when printed at 100%), pad sheet and hand-drawing grids."""
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(HERE, out_dir)
    os.makedirs(out_dir, exist_ok=True)
    pages = [_page(i, size_cm, "Floor marker") for i in ids]
    sheets = os.path.join(out_dir, "markers_sheets.pdf")
    pages[0].save(sheets, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])
    pad = os.path.join(out_dir, "pad_sheet.pdf")
    _page(PAD_ID, PAD_SIZE_M * 100, "LANDING PAD").save(pad, "PDF", resolution=DPI)
    hand = os.path.join(out_dir, "hand_draw.txt")
    with open(hand, "w") as f:
        f.write("Hand-drawn markers (DICT_4X4_50). '#' = black, '.' = white.\n"
                "Draw a square of 6 x 6 equal cells (e.g. 2.5 cm cells = 15 cm side), fill solid black.\n"
                "The outer ring is all black. Leave at least one cell of white paper around the square.\n"
                "MEASURE the drawn outer black side and use that as size_m. The first row is the marker top.\n")
        for i in ids:
            f.write(f"\nid {i}\n")
            for row in _grid(i):
                f.write("  " + " ".join("#" if v < 128 else "." for v in row) + "\n")
    lay = os.path.join(out_dir, "layout.json")
    if not os.path.exists(lay):                                 # example only; edit with measured values
        with open(lay, "w") as f:
            json.dump(EXAMPLE_LAYOUT, f, indent=1)
    return [sheets, pad, hand, lay]


EXAMPLE_LAYOUT = {str(i): {"x": x, "y": y, "yaw_deg": 0, "size_m": 0.15}
                  for i, x, y in ((1, -0.3, 0.3), (2, 0.3, 0.3), (3, -0.3, -0.3), (4, 0.3, -0.3))}


# ---------------------------------------------------------------- pose
def _square(s):
    h = s / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


def _solve(obj, img, K, dist, flag):
    """Planar PnP (object points on z = 0). Picks the lowest-error solution; if the two IPPE solutions
    are nearly equal, the one with the smaller tilt (a hovering drone is close to level)."""
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, K, dist, flags=flag)
    cands = []
    for r, t in zip(rvecs[:n], tvecs[:n]):
        r, t = cv2.solvePnPRefineLM(obj, img, K, dist, r.copy(), t.copy())
        proj, _ = cv2.projectPoints(obj, r, t, K, dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        R = cv2.Rodrigues(r)[0]
        tilt = math.degrees(math.acos(min(1.0, abs(R[2, 2]))))
        if np.all((obj @ R.T + t.ravel())[:, 2] > 0):
            cands.append((err, tilt, r, t))
    if not cands:
        return None
    best = min(c[0] for c in cands)
    err, _, r, t = min((c for c in cands if c[0] <= 1.3 * best + 0.1), key=lambda c: c[1])
    return r, t, err


def _corners(gray):
    corners, ids, _ = DETECTOR.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return []
    return [(int(i), c.reshape(4, 2).astype(np.float64)) for i, c in zip(ids.ravel(), corners)]


def detect(gray, K=K, dist=DIST, size_m=0.15):
    """All markers in the image, each with its pose in the camera frame (marker side size_m)."""
    out = []
    for mid, c in _corners(gray):
        s = _solve(_square(size_m), c, K, dist, cv2.SOLVEPNP_IPPE_SQUARE)
        if s is None:
            continue
        r, t, err = s
        out.append({"id": mid, "corners": c, "rvec": r.ravel(), "tvec": t.ravel(),
                    "dist_m": float(np.linalg.norm(t)), "reproj_px": err})
    return out


def load_layout(path=LAYOUT):
    with open(path) as f:
        return json.load(f)


def _world_corners(m):
    a = math.radians(m.get("yaw_deg", 0))
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return _square(m["size_m"]) @ R.T + [m["x"], m["y"], 0]


def camera_pose(detections_or_gray, layout, K=K, dist=DIST):
    """Camera pose in floor coordinates from ALL visible layout markers in one solvePnP; None if none."""
    if isinstance(detections_or_gray, np.ndarray):
        found = _corners(detections_or_gray)
    else:
        found = [(d["id"], d["corners"]) for d in detections_or_gray]
    lay = {int(k): v for k, v in layout.items()}
    found = [(i, c) for i, c in found if i in lay]
    if not found:
        return None
    obj = np.vstack([_world_corners(lay[i]) for i, _ in found])
    img = np.vstack([c for _, c in found])
    # IPPE wants the plane points centred near the origin
    o = obj.mean(axis=0)
    s = _solve(obj - o, img, K, dist, cv2.SOLVEPNP_IPPE)
    if s is None:
        return None
    r, t, err = s
    R = cv2.Rodrigues(r)[0]
    C = -R.T @ t.ravel() + o
    fwd = R.T @ [0, -1, 0]                                      # image-up direction in the floor frame
    axis = R.T @ [0, 0, 1]
    return {"x": float(C[0]), "y": float(C[1]), "z": float(C[2]),
            "yaw_deg": math.degrees(math.atan2(-fwd[0], fwd[1])),
            "tilt_deg": math.degrees(math.acos(float(np.clip(-axis[2], -1, 1)))),
            "n_markers": len(found), "ids": [i for i, _ in found], "reproj_px": err}


def relative_to_pad(gray, pad_id=PAD_ID, size_m=PAD_SIZE_M, K=K, dist=DIST):
    """(dx_m right, dy_m forward, h_m, yaw_deg) of the camera relative to one pad marker; None if unseen."""
    p = camera_pose(gray, {str(pad_id): {"x": 0, "y": 0, "yaw_deg": 0, "size_m": size_m}}, K, dist)
    if p is None:
        return None
    a = math.radians(p["yaw_deg"])
    dx = p["x"] * math.cos(a) + p["y"] * math.sin(a)
    dy = -p["x"] * math.sin(a) + p["y"] * math.cos(a)
    return dx, dy, p["z"], p["yaw_deg"]


# ---------------------------------------------------------------- selftest
def _floor(rng, layout, half, ppm):
    n = int(2 * half * ppm)
    tex = np.zeros((n, n), np.float32)
    for cells, amp in ((12, 30), (80, 20), (500, 14)):
        tex += amp * cv2.resize(rng.standard_normal((cells, cells)).astype(np.float32), (n, n))
    tex = np.clip(tex + 110, 0, 255).astype(np.uint8)
    for k, m in layout.items():
        side = int(round(m["size_m"] * ppm))
        q = int(round(side / 6))                                # one white cell of quiet zone
        mk = cv2.resize(cv2.aruco.generateImageMarker(DICT, int(k), 6), (side, side), interpolation=cv2.INTER_NEAREST)
        mk = np.where(mk > 128, 225, 25).astype(np.uint8)
        mk = cv2.copyMakeBorder(mk, q, q, q, q, cv2.BORDER_CONSTANT, value=225)
        w = mk.shape[0]
        a = math.radians(m.get("yaw_deg", 0))
        c, s = math.cos(a), math.sin(a)
        cu, cv_ = (m["x"] + half) * ppm - 0.5, (half - m["y"]) * ppm - 0.5
        h = (w - 1) / 2
        M = np.float32([[c, s, cu - c * h - s * h], [-s, c, cv_ + s * h - c * h]])
        cv2.warpAffine(mk, M, (n, n), dst=tex, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    return tex


def _true_pose(x, y, h, yaw, tilt, tilt_az):
    a = math.radians(yaw)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    ax = math.radians(tilt_az)
    Rt = cv2.Rodrigues(np.array([math.cos(ax), math.sin(ax), 0]) * math.radians(tilt))[0]
    Rwc = Rz @ np.diag([1.0, -1.0, -1.0]) @ Rt                  # camera -> floor
    R = Rwc.T
    return R, -R @ np.array([x, y, h])


def _visible(layout, R, t):
    """ids whose whole marker plus half a cell of border lies inside the image."""
    out = []
    for k, m in layout.items():
        big = dict(m, size_m=m["size_m"] * 7 / 6)
        p = _world_corners(big) @ R.T + t
        uv = (p @ K.T)[:, :2] / p[:, 2:3]
        if np.all(p[:, 2] > 0) and np.all(uv > 2) and np.all(uv < [637, 477]):
            out.append(int(k))
    return out


def _render(tex, half, ppm, R, t, rng, blur):
    S = 3                                                       # supersampling against aliasing
    Ks = np.array([[F_PX * S, 0, 320 * S + (S - 1) / 2], [0, F_PX * S, 240 * S + (S - 1) / 2], [0, 0, 1]])
    tex2floor = np.array([[1 / ppm, 0, -half + 0.5 / ppm], [0, -1 / ppm, half - 0.5 / ppm], [0, 0, 1]])
    H = Ks @ np.column_stack([R[:, 0], R[:, 1], t]) @ tex2floor
    img = cv2.warpPerspective(tex, H, (640 * S, 480 * S), flags=cv2.INTER_LINEAR, borderValue=110)
    img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
    if blur:
        L = int(rng.integers(3, 8))
        kern = np.zeros((9, 9), np.float32)
        a = rng.uniform(0, math.pi)
        d = np.array([math.cos(a), math.sin(a)]) * (L - 1) / 2
        cv2.line(kern, tuple(int(v) for v in np.round(4 - d)), tuple(int(v) for v in np.round(4 + d)), 1.0, 1)
        img = cv2.filter2D(img, -1, kern / kern.sum())
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_GRAYSCALE)


def _run(layout, tex, half, ppm, rng, n, hmin, hmax, min_vis):
    """n random poses (heights hmin-hmax, offsets +-0.4 m, yaw +-40, tilt <= 10) with >= min_vis markers in view."""
    pos, hp, yw, det, total, seen, k = [], [], [], 0, 0, 0, 0
    while k < n:
        x, y = rng.uniform(-0.4, 0.4, 2)
        h, yaw = rng.uniform(hmin, hmax), rng.uniform(-40, 40)
        R, t = _true_pose(x, y, h, yaw, rng.uniform(0, 10), rng.uniform(0, 360))
        vis = _visible(layout, R, t)
        if len(vis) < min_vis:
            continue
        k += 1
        img = _render(tex, half, ppm, R, t, rng, blur=rng.random() < 0.3)
        found = {i for i, _ in _corners(img)}
        det += len(found & set(vis)); total += len(vis)
        p = camera_pose(img, layout)
        if p is None:
            continue
        seen += 1
        pos.append(100 * math.hypot(p["x"] - x, p["y"] - y))
        hp.append(100 * abs(p["z"] - h) / h)
        yw.append(abs((p["yaw_deg"] - yaw + 180) % 360 - 180))
    med = lambda v: float(np.median(v))
    return {"n": n, "det": det / total, "frames": seen / n, "pos": med(pos), "pos95": float(np.percentile(pos, 95)),
            "h": med(hp), "yaw": med(yw)}


def selftest():
    rng = np.random.default_rng(1)
    ppm, half = 1000, 1.6
    ok = True
    pad = {str(PAD_ID): {"x": 0, "y": 0, "yaw_deg": 0, "size_m": PAD_SIZE_M}}
    for name, lay, vis in (("pad 18cm", pad, 1), ("4x15cm", EXAMPLE_LAYOUT, 1)):
        tex = _floor(rng, lay, half, ppm)
        for lo, hi in ((0.3, 1.0), (1.0, 1.5)):
            r = _run(lay, tex, half, ppm, rng, 120, lo, hi, vis)
            line = (f"{name} h {lo}-{hi} m: det {100*r['det']:.0f}% pos med {r['pos']:.2f} cm (p95 {r['pos95']:.1f}) "
                    f"height {r['h']:.2f}% yaw {r['yaw']:.2f} deg")
            if hi <= 1.0:
                good = r["pos"] < 2 and r["h"] < 3 and r["yaw"] < 2 and r["det"] > 0.95
                ok &= good
                line += "  OK" if good else "  FAIL"
            print(line)
    # relative_to_pad convention check: camera 0.10 m right, 0.05 m ahead of the pad, turned 30 deg left
    tex = _floor(rng, pad, half, ppm)
    a = math.radians(30)
    x, y = 0.10 * math.cos(a) - 0.05 * math.sin(a), 0.10 * math.sin(a) + 0.05 * math.cos(a)
    R, t = _true_pose(x, y, 0.6, 30, 0, 0)
    rel = relative_to_pad(_render(tex, half, ppm, R, t, rng, False))
    good = rel is not None and np.allclose(rel[:3], (0.10, 0.05, 0.6), atol=0.02) and abs(rel[3] - 30) < 2
    ok &= bool(good)
    print("relative_to_pad convention", "OK" if good else f"FAIL {rel}")
    # maximum height for a 15 cm marker
    one = {"1": {"x": 0, "y": 0, "yaw_deg": 0, "size_m": 0.15}}
    ppm2, half2 = 500, 4.0
    tex = _floor(rng, one, half2, ppm2)
    rates = {}
    for h in np.arange(0.5, 4.01, 0.25):
        hit = k = 0
        while k < 60:                                          # only poses with the whole marker in view
            R, t = _true_pose(*rng.uniform(-0.2, 0.2, 2), h, rng.uniform(-40, 40), rng.uniform(0, 10), rng.uniform(0, 360))
            if not _visible(one, R, t):
                continue
            k += 1
            hit += bool(_corners(_render(tex, half2, ppm2, R, t, rng, blur=rng.random() < 0.3)))
        rates[float(h)] = hit / 60
    hmax = 0.0
    for h, v in rates.items():
        if v < 0.9:
            break
        hmax = h
    print("15 cm detection rate by height:", " ".join(f"{h:g}:{100*v:.0f}%" for h, v in rates.items()))
    print(f"max height with >=90% detection (15 cm): {hmax:g} m")
    print("SELFTEST", "OK" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--make-sheets", action="store_true")
    g.add_argument("--detect", metavar="IMAGE")
    g.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.make_sheets:
        print("\n".join(make_sheets()))
    elif a.detect:
        gray = cv2.imread(a.detect, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            sys.exit(f"cannot read {a.detect}")
        if gray.shape != (480, 640):
            print(f"warning: image is {gray.shape[1]}x{gray.shape[0]}, K assumes 640x480")
        layout = load_layout() if os.path.exists(LAYOUT) else EXAMPLE_LAYOUT
        sizes = {int(k): v["size_m"] for k, v in layout.items()}
        sizes[PAD_ID] = sizes.get(PAD_ID, PAD_SIZE_M)
        found = _corners(gray)
        for mid, _ in found:
            d = next(d for d in detect(gray, size_m=sizes.get(mid, 0.15)) if d["id"] == mid)
            print(f"id {mid}: dist {d['dist_m']:.3f} m, reproj {d['reproj_px']:.2f} px")
        print(f"{len(found)} marker(s)")
        print("camera_pose:", camera_pose(gray, layout))
        print("relative_to_pad:", relative_to_pad(gray, size_m=sizes[PAD_ID]))
    else:
        sys.exit(0 if selftest() else 1)


if __name__ == "__main__":
    main()
