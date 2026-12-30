#!/usr/bin/env python3
"""floor_flow.py - live floor velocity from the belly camera, scale-free (pixels per second).

Purpose : real-time drift measurement for auto-trim. No map, no reference, no previous flight:
          each new belly frame is phase-correlated with the previous one (downscaled, Hann window),
          giving the floor's image shift in full-resolution pixels. Camera motion = -shift (sign
          measured on recorded flights: FloorMap pose (+225,+380) vs summed shift (-772,-1281)).
Inputs  : grayscale frames + epoch time, via FloorFlow.step(gray, t).
Outputs : dict {t, vx, vy (camera motion, px/s, image x right / y down), resp, ok, h_rel, run} or None.
          h_rel = height relative to the first floor frame of this run (from the zoom of the feature fallback,
          used while climbing/descending, where phase correlation fails); run changes after every reset;
          rot_deg = image rotation since the run started (features, every frame), + = clockwise on screen.
          h_climb = height relative to the run's first frame from the corner zoom of EVERY frame (climb.py:
          h_rel only integrates zoom on frames where phase correlation fails and missed most of the take-off climb
          in sim: 0.0-1.0 vs true 1.2-5.1 /s). Also on rejected frames. Logging only: the hold does not use it.
          Metres per second = px/s / F_PX * height (height unknown in flight -> auto-trim works in px/s).
Gates   : frame std < 5 (grey/blank: belly on the floor or camera switch) -> reset; response < RESP_MIN
          or shift > MAX_SHIFT (more than a third of the image) -> rejected frame; gap > MAX_GAP_S -> reset.
Run     : python3 floor_flow.py --selftest      |  python3 floor_flow.py --replay <session> HH:MM:SS HH:MM:SS
"""
import glob, math, os, sys
import numpy as np, cv2

W, H = 160, 120              # working size (full frames are 640x480 -> factor 4)
RESP_MIN = 0.25              # phase-correlation peak (160x120): one flight median 0.9, another indoor flight median 0.71 (M);
                             # wrong matches (+-1000 px/s one-frame spikes, indoor flight) had 0.4-0.7 -> also JUMP gate
JUMP_MAX = 600.0             # px/s change between consecutive frames: drone ~3 m/s^2 max (U) at 0.5 m = ~120 px/s per
                             # frame; larger jumps = wrong match -> rejected (accepted after JUMP_N in a row: real change)
JUMP_N = 3
MAX_ROT_DEG = 15.0           # per frame (yaw 345 deg/s at 23 fps): larger = wrong match
LK_MIN = 12                  # feature fallback (zoom during climb/descent): minimum agreeing corners
MAX_SHIFT = 0.33             # fraction of the image per frame
MAX_GAP_S = 0.25
EMA = 1.0                    # weight of the newest frame: no smoothing (smoothing = delay; sim grid: hold
                             # error 6.9 cm with 1.0 vs 13.2 cm with 0.6, D)


class FloorFlow:
    def __init__(self):
        self.prev = None; self.v = None; self.win = cv2.createHanningWindow((W, H), cv2.CV_32F)
        self.n_ok = self.n_rej = 0; self.n_jump = 0
        self.z, self.run = 1.0, 0        # cumulative zoom since the run started; run id (new after every reset)
        self.z_all = 1.0                 # cumulative zoom of every frame (h_climb, logging only)
        self.rot = 0.0                   # cumulative image rotation since the run started (deg)

    @staticmethod
    def _lk(a, b):
        """Shift of the image CENTRE between two working frames with zoom/rotation removed: corners tracked with
        pyramidal Lucas-Kanade, similarity transform by RANSAC. None when too few points agree."""
        a8 = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        b8 = cv2.normalize(b, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        p0 = cv2.goodFeaturesToTrack(a8, 80, 0.01, 6)
        if p0 is None or len(p0) < LK_MIN:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a8, b8, p0, None, winSize=(15, 15), maxLevel=2)
        ok = st.ravel() == 1
        if ok.sum() < LK_MIN:
            return None
        M, inl = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if M is None or inl is None or inl.sum() < LK_MIN:
            return None
        c = np.array([W / 2, H / 2]); m = M[:, :2] @ c + M[:, 2] - c
        return (float(m[0]), float(m[1]), float(math.sqrt(abs(np.linalg.det(M[:, :2])))),   # dx, dy, zoom,
                math.degrees(math.atan2(M[1, 0], M[0, 0])))                                # image rotation (deg)

    def reset(self):
        if self.prev is not None:
            self.run += 1
        self.prev = None; self.v = None; self.z = 1.0; self.rot = 0.0; self.z_all = 1.0

    def step(self, g, t):
        if g is None or g.std() < 5:
            self.reset(); return None
        k = g.shape[1] / W
        s = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        s -= s.mean()
        prev, self.prev = self.prev, (t, s)
        if prev is None or not (0 < t - prev[0] < MAX_GAP_S):
            self.v = None; return None
        (dx, dy), resp = cv2.phaseCorrelate(prev[1], s, self.win)
        dt = t - prev[0]
        lk = self._lk(prev[1], s)                    # every frame: rotation (yaw) + zoom; translation fallback
        if lk is not None and abs(lk[3]) < MAX_ROT_DEG:
            self.rot += lk[3]
            if abs(lk[2] - 1) < 0.15:
                self.z_all = max(0.1, min(10.0, self.z_all * lk[2]))                        # + = floor turns clockwise on screen = drone yaws anticlockwise
        if resp < RESP_MIN:                          # zoom (climb / descent) breaks phase correlation: use features
            if lk is not None and abs(lk[2] - 1) < 0.15:
                dx, dy, resp = lk[0], lk[1], RESP_MIN
                self.z = max(0.2, min(5.0, self.z * lk[2]))   # image grows (zoom > 1) = camera got closer
        if resp < RESP_MIN or math.hypot(dx / W, dy / H) > MAX_SHIFT:
            self.n_rej += 1
            return {"t": t, "vx": self.v[0] if self.v else None, "vy": self.v[1] if self.v else None,
                    "resp": round(resp, 3), "ok": False, "run": self.run, "h_climb": round(1.0 / self.z_all, 4)}
        vx, vy = -dx * k / dt, -dy * k / dt          # camera motion, full-res px/s
        if self.v is not None and math.hypot(vx - self.v[0], vy - self.v[1]) > JUMP_MAX and self.n_jump < JUMP_N - 1:
            self.n_jump += 1; self.n_rej += 1
            return {"t": t, "vx": self.v[0], "vy": self.v[1], "resp": round(resp, 3), "ok": False, "why": "jump",
                    "run": self.run, "h_climb": round(1.0 / self.z_all, 4)}
        self.n_jump = 0
        self.v = (vx, vy) if self.v is None else tuple(EMA * n + (1 - EMA) * o for n, o in zip((vx, vy), self.v))
        self.n_ok += 1
        return {"t": t, "vx": round(self.v[0], 1), "vy": round(self.v[1], 1), "resp": round(resp, 3), "ok": True,
                "h_rel": round(1.0 / self.z, 4), "run": self.run, "rot_deg": round(self.rot, 2),
                "h_climb": round(1.0 / self.z_all, 4)}


def selftest():
    rng = np.random.default_rng(2)
    base = cv2.GaussianBlur((rng.random((900, 1400)) * 255).astype(np.uint8), (0, 0), 3)
    ff = FloorFlow(); outs = []
    for i in range(30):                              # camera moves +12 px/frame in x, -6 in y at 25 fps
        x, y = 200 + 12 * i, 200 - 6 * i
        g = cv2.blur(base[y:y + 480, x:x + 640], (9, 1))   # horizontal motion blur
        o = ff.step(g, i * 0.04)
        if o and o["ok"]:
            outs.append((o["vx"], o["vy"]))
    v = np.array(outs); m = v.mean(0); worst = np.abs(v - (300, -150)).max()
    print(f"selftest flow mean {m.round(1)} worst single-frame error {worst:.0f} px/s; true vx 300 vy -150 px/s")
    assert len(outs) >= 25 and abs(m[0] - 300) < 10 and abs(m[1] + 150) < 10 and worst < 40
    assert ff.step(np.full((480, 640), 128, np.uint8), 1.3) is None and ff.prev is None
    print("selftest OK")


def replay(sess, a, b):
    import datetime as dt
    day = dt.date.fromtimestamp(float(os.path.basename(sorted(glob.glob(sess + "/frames/*.jpg"))[0]).split("_")[0]))
    ts = lambda h: dt.datetime.combine(day, dt.time(*map(int, h.split(":")))).timestamp()
    fs = sorted((float(os.path.basename(f).split("_")[0]), f) for f in glob.glob(sess + "/frames/*.jpg"))
    fs = [x for x in fs if ts(a) <= x[0] <= ts(b)]
    ff = FloorFlow(); last = 0; sx = sy = 0.0; pt = None
    for t, f in fs:
        r = ff.step(cv2.imread(f, 0), t)
        if r and r["ok"]:
            if pt: sx += r["vx"] * (t - pt); sy += r["vy"] * (t - pt)
            pt = t
            if t - last > 0.5:
                last = t; print(f"{dt.datetime.fromtimestamp(t):%H:%M:%S.%f}"[:-4], r)
        else:
            pt = None
    print(f"ok {ff.n_ok} rejected {ff.n_rej}; integrated camera motion {sx:.0f}, {sy:.0f} px")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--replay" in sys.argv:
        i = sys.argv.index("--replay"); replay(*sys.argv[i + 1:i + 4])
    else:
        print(__doc__)
