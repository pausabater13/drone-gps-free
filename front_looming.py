"""front_looming.py - can the FRONT camera measure the take-off push? Offline analysis of a hand-carried test (no motors).

Purpose : the belly camera is blind until ~0.35 m (+1.5 s after T); the push is forward in 27/27 take-offs, i.e. along
          the front camera's axis, where it shows as image EXPANSION. Geometry (D): image scale s ~ 1/Z (Z = distance to
          the wall ahead), so d(ln s)/dt = v / Z and ln(s_end / s_start) = ln(Z_start / Z_end) -- no focal length needed.
          Sideways motion shows as image shift: v_side = shift_px/s * Z / f (f U: 540-780 px, depth-model estimate).
          This script measures, from recorded front frames: the frame-to-frame scale rate and shift rate (--list), and
          for a segment with tape-measured start/end distances, the total scale ratio and the looming speed (--seg).
Inputs  : a recording made by `python3 drone_video.py --record` (logs/<rec>_flight/frames/<epoch>_<camera>.jpg,
          events.csv).
Outputs : stdout table; --seg also writes <OUT_DIR>/<rec>_seg<t0>_v1.csv (per frame pair:
          t, scale step, ln s cumulative, shift px, inliers) unless that file exists (then _v2, ...).
How to run:
  python3 front_looming.py --selftest
  python3 front_looming.py --list logs/<rec>_flight [--camera front]          # find the motion segments
  python3 front_looming.py --seg logs/<rec>_flight T0 T1 --z0 3.0 --z1 1.0    # T0/T1 = epoch s or s from the first frame
  python3 front_looming.py --switch logs/<rec>_flight                          # camera switch latency (label + picture)
Labels  : scale ratio and shift are M (image measurement); speeds use tape distances (M) or f (U).
"""
import argparse, csv, glob, math, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "logs", "frontcam_looming")
F_ASSUMED = 600.0           # px, depth-model estimate (D; p10-p90 540-780) -- only for sideways speed
STEP = 2                    # compare frame i with i+STEP (~0.1 s at 20 fps): bigger scale step, less noise


def frames(rec, camera="front"):
    """[(epoch t, path)] sorted, for one camera label (the recorder writes <epoch>_<camera>.jpg)."""
    out = []
    for p in glob.glob(os.path.join(rec, "frames", f"*_{camera}.jpg")):
        try:
            out.append((float(os.path.basename(p).split("_")[0]), p))
        except ValueError:
            pass
    return sorted(out)


_orb = None


def pair(a, b):
    """Similarity a -> b from ORB matches + RANSAC: (scale, shift_x, shift_y, inliers) or None."""
    global _orb
    _orb = _orb or cv2.ORB_create(1500)
    ka, da = _orb.detectAndCompute(a, None)
    kb, db = _orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 20:
        return None
    pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inl is None or int(inl.sum()) < 15:
        return None
    s = math.hypot(M[0, 0], M[1, 0])
    c = np.array([a.shape[1] / 2, a.shape[0] / 2])
    sh = M[:, :2] @ c + M[:, 2] - c                      # where the image centre moved (px)
    return s, float(sh[0]), float(sh[1]), int(inl.sum())


def track(fr, t0=None, t1=None):
    """Per pair (i, i+STEP) in [t0, t1]: rows dict(t, dt, scale, lns, sx, sy, inl)."""
    sel = [x for x in fr if (t0 is None or x[0] >= t0) and (t1 is None or x[0] <= t1)]
    imgs = [(t, cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for t, p in sel]
    rows, lns = [], 0.0
    for i in range(0, len(imgs) - STEP, STEP):
        (ta, a), (tb, b) = imgs[i], imgs[i + STEP]
        if a is None or b is None:
            continue
        r = pair(a, b)
        if r is None:
            rows.append(dict(t=tb, dt=tb - ta, scale=float("nan"), lns=lns, sx=float("nan"), sy=float("nan"), inl=0))
            continue
        lns += math.log(r[0])
        rows.append(dict(t=tb, dt=tb - ta, scale=r[0], lns=lns, sx=r[1], sy=r[2], inl=r[3]))
    return rows


def out_path(rec, t0):
    base = os.path.join(OUT_DIR, f"{os.path.basename(rec.rstrip('/'))}_seg{t0:.1f}")
    n = 1
    while os.path.exists(f"{base}_v{n}.csv"):
        n += 1
    return f"{base}_v{n}.csv"


def seg(rec, t0, t1, z0, z1, camera="front"):
    fr = frames(rec, camera)
    if not fr:
        sys.exit(f"no {camera} frames in {rec}/frames")
    if t0 < 1e9:                                          # seconds from the first frame
        t0, t1 = fr[0][0] + t0, fr[0][0] + t1
    rows = track(fr, t0, t1)
    good = [r for r in rows if r["inl"]]
    if not good:
        sys.exit("no tracked pairs in the segment")
    ratio = math.exp(good[-1]["lns"])
    T = good[-1]["t"] - (good[0]["t"] - good[0]["dt"])
    v_tape = abs(z0 - z1) / T
    # looming speed per pair with the tape distance interpolated in time (uniform walk assumed, U)
    vs = []
    for r in good:
        z = z0 + (z1 - z0) * min(1.0, max(0.0, (r["t"] - t0) / max(1e-6, t1 - t0)))
        vs.append(z * math.log(r["scale"]) / r["dt"])
    v_loom = float(np.median(vs))
    print(f"segment {t1 - t0:.2f} s, {len(good)}/{len(rows)} pairs tracked")
    print(f"scale ratio {ratio:.3f} (M) vs tape Z0/Z1 {z0 / z1:.3f} -> error {100 * (ratio / (z0 / z1) - 1):+.1f} %")
    if v_tape > 0:
        print(f"looming speed median {v_loom:.2f} m/s (M image, tape Z) vs tape mean {v_tape:.2f} m/s "
              f"-> error {100 * (v_loom / v_tape - 1):+.1f} %")
    else:                                                 # sideways run: no distance change expected
        print(f"sideways run: scale drift {100 * (ratio - 1):+.1f} % (should be ~0: walked off the line if large)")
    sx = np.nanmedian([r["sx"] / r["dt"] for r in good]); sy = np.nanmedian([r["sy"] / r["dt"] for r in good])
    print(f"centre shift median ({sx:+.0f}, {sy:+.0f}) px/s -> sideways ~{abs(sx) * (z0 + z1) / 2 / F_ASSUMED:.2f} m/s "
          f"at mean Z, f {F_ASSUMED:.0f} px (U)")
    os.makedirs(OUT_DIR, exist_ok=True)
    p = out_path(rec, t0 - fr[0][0])
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
    print("wrote", p)
    return ratio, v_loom, v_tape


def list_rates(rec, camera="front"):
    fr = frames(rec, camera)
    if not fr:
        sys.exit(f"no {camera} frames in {rec}/frames")
    print(f"{len(fr)} {camera} frames, {fr[-1][0] - fr[0][0]:.1f} s; columns: s from first frame, dln s/dt (1/s = v/Z), "
          f"shift px/s, inliers")
    for r in track(fr):
        print(f"{r['t'] - fr[0][0]:7.2f}  {math.log(r['scale']) / r['dt'] if r['inl'] else float('nan'):+6.2f}  "
              f"{r['sx'] / r['dt'] if r['inl'] else float('nan'):+7.0f}  {r['inl']:4d}")


def _small(p):
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    return None if g is None else cv2.resize(g, (80, 60), interpolation=cv2.INTER_AREA).astype(np.float32)


def _ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def switch_content(rec, ncc_max=0.5):
    """Label-independent latency (M): for each camera-switch event in events.csv, the first frame after it whose picture
    no longer matches the frames just before the event (NCC < ncc_max on 80x60 grey) = the drone really switched.
    The recorder's label flips at the event, before the picture does, so label gaps understate the latency."""
    allf = []
    for p in glob.glob(os.path.join(rec, "frames", "*.jpg")):
        try:
            allf.append((float(os.path.basename(p).split("_")[0]), p))
        except ValueError:
            pass
    allf.sort()
    if not os.path.exists(os.path.join(rec, "events.csv")):
        print("no events.csv"); return []
    ev = [float(r["t"]) for r in csv.DictReader(open(os.path.join(rec, "events.csv")))
          if r["text"].startswith("/cam ->") or "camera switch" in r["text"].lower()]   # panel camera button
    out = []
    for te in ev:
        pre = [_small(p) for t, p in allf if te - 0.5 <= t < te][-5:]
        pre = [x for x in pre if x is not None]
        if not pre:
            continue
        for t, p in allf:
            if te <= t <= te + 6:
                x = _small(p)
                if x is not None and max(_ncc(x, q) for q in pre) < ncc_max:
                    out.append(t - te); print(f"switch at {te:.2f}: picture changed after {t - te:.2f} s"); break
        else:
            print(f"switch at {te:.2f}: no picture change within 6 s")
    if out:
        print(f"content latency median {np.median(out):.2f} s, max {max(out):.2f} s over {len(out)} switches (M)")
    return out


def switch_latency(rec):
    """From the frame stream: each change of camera label -> gap between the last frame of one camera and the first of
    the other (M, label only -- see switch_content for the real picture change). The panel's switch press time is in
    events.csv when logged."""
    allf = []
    for p in glob.glob(os.path.join(rec, "frames", "*.jpg")):
        b = os.path.basename(p)[:-4].split("_")
        try:
            allf.append((float(b[0]), b[1]))
        except (ValueError, IndexError):
            pass
    allf.sort()
    ev = []
    if os.path.exists(os.path.join(rec, "events.csv")):
        ev = [(float(r["t"]), r["text"]) for r in csv.DictReader(open(os.path.join(rec, "events.csv")))
              if "camera" in r["text"].lower()]
    gaps = []
    for (ta, ca), (tb, cb) in zip(allf, allf[1:]):
        if ca != cb:
            press = [t for t, _ in ev if t <= tb and tb - t < 5]
            gaps.append((ca, cb, tb - ta, (tb - press[-1]) if press else None))
            print(f"{ca} -> {cb}: frame gap {tb - ta:.2f} s" + (f", {tb - press[-1]:.2f} s after the switch event" if press else ""))
    if gaps:
        print(f"median frame gap {np.median([g[2] for g in gaps]):.2f} s over {len(gaps)} switches")
    return gaps


def selftest():
    rng = np.random.default_rng(0)
    tex = np.full((960, 1280), 128, np.uint8)               # a 'wall' of random shapes (corners for ORB)
    for _ in range(900):
        x, y, w = int(rng.integers(0, 1280)), int(rng.integers(0, 960)), int(rng.integers(6, 60))
        c = int(rng.integers(0, 256))
        if rng.random() < 0.5:
            cv2.rectangle(tex, (x, y), (x + w, y + int(rng.integers(6, 60))), c, -1)
        else:
            cv2.circle(tex, (x, y), w // 2, c, -1)
    # synthetic walk: Z 3.0 -> 1.0 m at constant speed over 2 s, 20 fps; image scale = Z0 / Z
    n, z0, z1 = 41, 3.0, 1.0
    zs = np.linspace(z0, z1, n)
    tmp = []
    for z in zs:
        s = z0 / z * 0.5                                   # start zoomed out so the end still fits the texture
        M = cv2.getRotationMatrix2D((640, 480), 0.0, s)
        img = cv2.warpAffine(tex, M, (1280, 960))[240:720, 320:960]
        tmp.append(img)
    lns = 0.0
    for i in range(0, n - STEP, STEP):
        r = pair(tmp[i], tmp[i + STEP])
        assert r is not None, i
        lns += math.log(r[0])
    ratio = math.exp(lns)
    assert abs(ratio / (z0 / z1) - 1) < 0.03, ratio
    a = tmp[0]; b = np.roll(a, 12, axis=1)
    r = pair(a, b); assert r and abs(r[1] - 12) < 1.0 and abs(r[0] - 1) < 0.01, r
    print(f"selftest OK (synthetic 3.0 -> 1.0 m walk: scale ratio {ratio:.3f} vs 3.000; shift 12 px -> {r[1]:.1f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--list", metavar="REC")
    ap.add_argument("--switch", metavar="REC")
    ap.add_argument("--seg", nargs=3, metavar=("REC", "T0", "T1"))
    ap.add_argument("--z0", type=float); ap.add_argument("--z1", type=float)
    ap.add_argument("--camera", default="front")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.list:
        list_rates(a.list, a.camera)
    elif a.switch:
        switch_latency(a.switch); switch_content(a.switch)
    elif a.seg:
        if a.z0 is None or a.z1 is None:
            sys.exit("--seg needs --z0 and --z1 (tape distances to the wall, m)")
        seg(a.seg[0], float(a.seg[1]), float(a.seg[2]), a.z0, a.z1, a.camera)
    else:
        ap.print_help()
