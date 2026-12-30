#!/usr/bin/env python3
"""upright.py - is the front camera picture upright or upside down (a 180 deg flip)? Ground check before take-off.

Purpose : nothing detected a 180 deg flip (drone_video.verify_flip has no callers). A flipped picture inverts the
          belly flow too, and the hold then pushes AWAY from its spot. cautious.PreTGate refuses T unless this says
          upright.
Physics : on the ground the front camera looks along the floor: the floor fills the bottom of the picture and is
          near (~5-30 cm), and depth grows upward to distant structure (metres). Upside down the order reverses:
          near at the top, far at the bottom. Depth from Depth Anything V2 Metric-Hypersim-Small (depth_model.py,
          used read-only), so no axis calibration is involved.
Score   : rows of the depth map -> per band median depth; m(img) = ln(median top band / median bottom band)
          (top = upper TOP_FRAC of the picture, bottom = lower BOT_FRAC). Upright m > 0, flipped m < 0.
          The network itself leans to "near at the bottom" (recorded flipped frames: m -0.37..-0.66 while
          their rot180 gives +1.85), so each frame is scored as a pair: margin = (m(img) - m(rot180 img)) / 2,
          which cancels that lean (a constant bias b adds to both) and is exactly antisymmetric under a flip.
          Decision per frame: upright if margin >= MARGIN_MIN, flipped if <= -MARGIN_MIN, else unsure.
          Several frames: all must agree (median margin decides, any disagreeing frame -> unsure).
Labels  : MARGIN_MIN U (set from a live test); depth model Doc; the "floor
          near at the bottom" premise D (camera on the ground, level within the drone's tilt).
Inputs  : BGR frames (any size). Outputs: check(frames) -> dict(state 'upright'|'flipped'|'unsure', margin, per-frame
          margins, ms).
Run     : python3 upright.py --selftest
          python3 upright.py --live [n]          (reads n frames from the panel's /frame, read-only, + rot180 copies)
          python3 upright.py --dir DIR [n]       (recorded frames, + rot180 copies)
"""
import glob, math, os, statistics, sys, time
import numpy as np, cv2

TOP_FRAC, BOT_FRAC = 0.30, 0.30
MARGIN_MIN = 0.35                      # ln units: top band >= 1.42x the bottom band's depth (U; from live margins)
_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        from depth_model import DepthModel
        _MODEL = DepthModel(short=266)
    return _MODEL


def margin_of(depth):
    h = depth.shape[0]
    top = float(np.median(depth[: int(h * TOP_FRAC)])); bot = float(np.median(depth[h - int(h * BOT_FRAC):]))
    return math.log(max(top, 1e-3) / max(bot, 1e-3))


def decide(margins):
    m = statistics.median(margins)
    sgn = [1 if x >= MARGIN_MIN else -1 if x <= -MARGIN_MIN else 0 for x in margins]
    if all(s == 1 for s in sgn):
        st = "upright"
    elif all(s == -1 for s in sgn):
        st = "flipped"
    else:
        st = "unsure"
    return st, m


def check(frames, depth_fn=None):
    """frames: list of BGR images (or grey, converted). Returns dict(state, margin, margins, ms)."""
    depth_fn = depth_fn or (lambda im: model().depth(im))
    t0 = time.perf_counter(); ms = []
    for f in frames:
        im = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) if f.ndim == 2 else f
        ms.append(0.5 * (margin_of(depth_fn(im)) - margin_of(depth_fn(np.ascontiguousarray(np.rot90(im, 2))))))
    st, m = decide(ms)
    return dict(state=st, margin=round(m, 2), margins=[round(x, 2) for x in ms],
                ms=round((time.perf_counter() - t0) * 1e3 / max(1, len(frames))))


def text(r):
    return f"{r['state']} (margin {r['margin']:+.2f}, need |m| >= {MARGIN_MIN:.2f}; frames {r['margins']})"


def live(n=8, url="http://127.0.0.1:8770"):
    """Read-only: GET /frame n times (never /cam, /flip or anything that sends)."""
    import urllib.request
    out, cams, t = [], [], 0.0
    for _ in range(n):
        r = urllib.request.urlopen(f"{url}/frame?after={t:.3f}", timeout=2.0)
        t = float(r.headers.get("X-Frame-T", t)); cams.append(r.headers.get("X-Camera"))
        out.append(cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)); time.sleep(0.3)
    return out, cams


def selftest():
    # synthetic depth: near at the bottom, far at the top -> upright; rot180 -> flipped; flat -> unsure
    h, w = 120, 160
    d = np.repeat(np.linspace(4.0, 0.2, h)[:, None], w, 1).astype(np.float32)
    def fake(im):                                       # stand-in network: near where the picture is bright
        a, b = float(im[: h // 2].mean()), float(im[h // 2:].mean())
        return d if b > a + 1 else (np.rot90(d, 2).copy() if a > b + 1 else np.ones_like(d))
    ramp = np.repeat(np.linspace(0, 200, h)[:, None], w, 1).astype(np.uint8)
    im = lambda v: np.dstack([ramp] * 3) if v == 1 else (np.dstack([ramp[::-1]] * 3) if v == 2 else
                                                       np.full((h, w, 3), 100, np.uint8))
    assert check([im(1)] * 3, fake)["state"] == "upright"
    assert check([im(2)] * 3, fake)["state"] == "flipped"
    assert check([im(3)] * 3, fake)["state"] == "unsure"
    assert check([im(1), im(1), im(3)], fake)["state"] == "unsure"
    assert 1.3 < check([im(1)], fake)["margin"] < 1.7      # ln(3.43 / 0.77) = 1.49 (D)
    print("selftest OK")


def _report(name, frames):
    r = check(frames); f = check([np.rot90(x, 2).copy() for x in frames])
    print(f"{name}: as seen -> {text(r)}  {r['ms']} ms/frame\n{name}: rot180  -> {text(f)}")
    return r, f


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    elif "--live" in a:
        n = int(a[a.index("--live") + 1]) if len(a) > a.index("--live") + 1 else 8
        fr, cams = live(n); print("cameras:", set(cams)); _report("live", fr)
    elif "--dir" in a:
        d = a[a.index("--dir") + 1]; n = int(a[a.index("--dir") + 2]) if len(a) > a.index("--dir") + 2 else 8
        files = sorted(glob.glob(os.path.join(d, "*.jpg")))
        pick = [files[int(i)] for i in np.linspace(0, len(files) - 1, n)]
        _report(d, [cv2.imread(p) for p in pick])
    else:
        print(__doc__)
