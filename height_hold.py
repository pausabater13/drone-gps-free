#!/usr/bin/env python3
"""height_hold.py - throttle control for the --cautious belly hold.

Purpose : with throttle left at 0x80 (centre) from lift-off to landing, the firmware take-off climb and its baro hold
          alone set the height: observed climb about 2-2.5 m (U), and then an upward drift of +4-13 % after the belly
          lock in every flight (h_rel_end 1.04-1.13, M).
          This module commands the throttle with what is measured, no absolute height needed:
            take-off (lift-off -> belly lock): a DOWN-ONLY loop on the front climb c (FrontClimb) and its
              rate v: thr = 500 + 500 (KH_TO (H_TO - c) - KV_TO v + I)/G_TO, capped to [THR_TO_MIN, 500]. The firmware
              lift-off runs at centre; the throttle pushes down as the climb nears / passes H_TO (a
              fixed 350 from T+1.1 kept the drone at 5-20 cm in ground effect, 3 m forward run, M video). Without a
              front climb (no front take-off): centre (the firmware's own climb). Sending 350 (0x5a) here climbed
              0.5-1 m (M frames) vs about 2-2.5 m with throttle centred (video, U); two flights, so U.
            hold (from the belly lock): keep the LOCK height. h = belly floor scale relative to the lock (flow h_climb;
              h_rel is fixed at 1.0 by the panel), chained across floor-run restarts (restarts at 1 every run). Climb-rate plant
              (front_hold6, U): dh/dt = G (thr - 500)/500 in lock-heights/s, G learned in flight by scalar RLS
              (start G0, kept in G_MIN..G_MAX); thr = 500 + 500 (KH_W (1 - h) + I)/G, I = integral of KI_W (1 - h), clipped to +-THR_CAP.
Why not absolute height: h = g|C|/k read 4x low vs the video (prior-anchored); the belly depth model
          jumps 40 % in 0.5 s; the front view has no floor; the ground-reference PnP finds 0-6 inliers; the front
          frame-chain's sign and timing do not match the video yet. None is trusted as a sensor (M).
Inputs  : step(now, airborne, locked, flow, landing) every packet; flow = the panel's belly flow dict (t, ok, h_climb, run).
Outputs : .thr (int stick value 0-1000) or None = leave the throttle alone; .msg (status line).
Run     : python3 height_hold.py --selftest   (seconds: toy climb-rate plant with an unknown G and an up-drift)
"""
import sys

THR_TO = 350          # earlier fixed take-off throttle (kept 5-20 cm, M video) - now only the selftest's reference
THR_TO_MIN = 300      # floor of the take-off loop (350 already held the drone near the floor, M)
KH_TO, KV_TO, KI_TO = 4.0, 0.8, 4.0   # 1/s, -, 1/s^2: take-off loop on the front climb (U). Chosen on a toy (firmware
                      # climb 1.2 m/s for 2.5 s, camera delay 0.16 s, G_true 2/4/8): peak 1.47/0.72/0.72 m vs 3 m untouched.
                      # The integral (down only, >= -0.6) cancels the firmware climb; the belly loop takes over at lock.
G_TO = 4.0            # m/s climb per full throttle offset during the take-off. D from M: 350 (offset -0.3) cancelled the
                      # firmware climb (5-20 cm) that reaches ~1.2 m/s at centre (0.82 m in 0.7 s,
                      # front climb; 2-2.5 m by video) -> G >= 1.2/0.3 = 4 (U: two flights)
V_LP = 0.3            # low-pass on the front climb rate per front frame
H_TO = 0.5            # m climbed (front climb) at which THR_TO ends -> throttle centre until the belly lock: the hold's
                      # design height H0_M 0.5 m (cautious.py); a lock at a few cm tripped SIGN (M) (U)
CLIMB_MIN_PTS = 30    # LK tracks needed for a front climb increment
TO_LOOP = True        # False (--height-hold-only): leave the take-off throttle to the firmware (0x80)
FIT_COND_MAX, FIT_HUBER_PX = 1e4, 1.0     # motion-field fit: refuse if cond > 1e4 (scaled columns); Huber knee 1 px (D: LK noise ~0.3-1 px)
KH_W = 0.8            # 1/s loop bandwidth in lock-heights (U: slow, so a wrong G cannot ring)
KI_W = 0.25           # 1/s^2 integral: cancels the firmware's slow up-drift (+1-4 cm/s after lock, M) (U)
I_MAX = 0.3           # lock-heights/s, integral clamp
G0, G_MIN, G_MAX = 0.6, 0.15, 3.0   # lock-heights/s at full throttle offset (U start; learned)
THR_CAP = 200         # max throttle offset from centre in the hold
H_LP = 0.3            # low-pass on h per flow frame (h_rel is noisy frame to frame, M climb.csv)
STALE_S = 0.4         # flow older than this: hold the last throttle offset decaying to centre
RLS_LAM, X_MIN = 0.98, 0.05
TAU_S = 0.15          # throttle -> climb delay used by the RLS (U, as the planar tau)


class FrontClimb:
    """Climb since lift-off from the front camera, frame to frame: dh = s * median(dv_i * Z_i) / F over the LK tracks
    (dv_i vertical flow, px; Z_i the depth model's metric depth at the track, m; F = 540 px). s = +1 for an upright
    picture (camera up -> scene moves DOWN, dv > 0), -1 when flipped: the gate lets a front take-off run only on the
    flipped picture (cautious.FRONT_EXPECTED, D). Checked on a flight (flipped): dv < 0 while the video shows the climb.
    (M): v1 used ONE distance Z0 (the depth model's centre distance on the ground = a nearby object,
    0.6 m) for every track, while most tracks sit on surfaces 1.3-5 m away: the climb read +0.32-0.40 m where the
    tracks' own depth gives +1.86-2.01 m by T+2.5 (three flights), matching the videos.
    Depth: depth_fn(bgr) (on the picture turned upright when flipped, map turned back) runs in a background thread on every new frame while it is idle (never blocks the packet
    loop); the newest map is used (<= a few frames old). Until the first map: Z0.
    Blurred frames (too few tracks) add nothing, so the climb is UNDER-read (safe side: the take-off loop pushes
    later). Pitch rotation also shifts the scene (f * dtheta), not removed (U).
    .x = sideways displacement from the same tracks (horizontal flow, same depths), for the front-phase roll."""
    def __init__(self, z0_m, flipped=True, f_px=540.0, depth_fn=None, sync=False):
        self.z0, self.s, self.f = float(z0_m), (-1.0 if flipped else 1.0), f_px
        self.prev, self.h, self.n_ok, self.n_skip = None, 0.0, 0, 0
        self.x = 0.0
        self.fwd, self.h_med, self.x_med, self.h_fit, self.n_fit, self.rot = 0.0, 0.0, 0.0, 0.0, 0, (0.0, 0.0, 0.0)
        self.depth_fn, self.sync, self.D, self.busy, self.z_med, self.n_depth = depth_fn, sync, None, False, None, 0

    def _depth(self, bgr):
        if self.depth_fn is None or bgr is None or self.busy:
            return
        def run():
            try:
                if self.s < 0:                       # flipped picture: the model sees it upright (as z0_from_depth)
                    import numpy as np
                    self.D = np.ascontiguousarray(self.depth_fn(np.ascontiguousarray(bgr[::-1, ::-1]))[::-1, ::-1])
                else:
                    self.D = self.depth_fn(bgr)
                self.n_depth += 1
            except Exception:
                pass
            self.busy = False
        self.busy = True
        if self.sync:
            run()
        else:
            import threading
            threading.Thread(target=run, daemon=True).start()

    def step(self, gray, bgr=None):
        import cv2, numpy as np
        self._depth(bgr)
        if self.prev is not None:
            p = cv2.goodFeaturesToTrack(self.prev, 300, 0.01, 8)
            if p is not None and len(p) >= CLIMB_MIN_PTS:
                q, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, p, None)
                ok = st[:, 0] == 1
                d, pts = (q - p)[ok][:, 0], p[ok][:, 0]
                if len(d) >= CLIMB_MIN_PTS:
                    D = self.D
                    if D is not None:
                        if D.shape[:2] != gray.shape[:2]:
                            D = cv2.resize(D, (gray.shape[1], gray.shape[0]))
                        z = D[np.clip(pts[:, 1].astype(int), 0, D.shape[0] - 1),
                              np.clip(pts[:, 0].astype(int), 0, D.shape[1] - 1)].astype(float)
                        z = np.clip(z, 0.2, 20.0)
                    else:
                        z = np.full(len(d), self.z0)
                    self.z_med = float(np.median(z))
                    dh_med = self.s * float(np.median(d[:, 1] * z)) / self.f
                    dx_med = -self.s * float(np.median(d[:, 0] * z)) / self.f
                    self.h_med += dh_med; self.x_med += dx_med; self.n_ok += 1
                    self.h += dh_med; self.x += dx_med       # live value: the v1 median (fit failed offline, below)
                    fit = self._fit(pts, d, z, gray.shape) if D is not None else None
                    if fit is not None:      # LOG ONLY. Replay (M): fit climb +2.8 m (A1) / +1.0 m (A2) while the
                        T, w = fit           # video shows < 0.2 m: worse than the median (1.78 / 0.14). Not used to fly.
                        self.h_fit += -self.s * T[1]; self.fwd += T[2]
                        self.rot = tuple(float(a) for a in w); self.n_fit += 1
                else:
                    self.n_skip += 1
            else:
                self.n_skip += 1
        self.prev = gray
        return self.h

    def _fit(self, pts, d, z, shape):
        """Motion-field equation (Longuet-Higgins & Prazdny 1980, doi:10.1098/rspb.1980.0057; Heeger & Jepson 1992
        doi:10.1007/BF00128130), pinhole x right, y down, Z forward, static scene, camera velocity T (m/frame) and
        rotation w (rad/frame); x, y in px from the image centre:
          u = (-f Tx + x Tz)/Z + (x y/f) wx - (f + x^2/f) wy + y wz
          v = (-f Ty + y Tz)/Z + (f + y^2/f) wx - (x y/f) wy - x wz
        Z per track from the depth model -> linear in (T, w): 2N equations, 6 unknowns, Huber IRLS (3 passes).
        (M): the v1 median read flying forward (floor tracks expand downward) and pitch as climb (1.8 m read,
        < 0.2 m true). Here forward = Tz and pitch = wx are separate unknowns. Returns None if ill-conditioned."""
        import numpy as np
        f = self.f
        x = pts[:, 0] - shape[1] / 2.0; y = pts[:, 1] - shape[0] / 2.0
        n = len(x); iz = 1.0 / z
        A = np.zeros((2 * n, 6)); b = np.concatenate([d[:, 0], d[:, 1]])
        A[:n, 0] = -f * iz; A[:n, 2] = x * iz; A[:n, 3] = x * y / f; A[:n, 4] = -(f + x * x / f); A[:n, 5] = y
        A[n:, 1] = -f * iz; A[n:, 2] = y * iz; A[n:, 3] = f + y * y / f; A[n:, 4] = -x * y / f; A[n:, 5] = -x
        cs = np.linalg.norm(A, axis=0) + 1e-12; An = A / cs        # column scaling: metres vs radians
        if np.linalg.cond(An) > FIT_COND_MAX:
            return None
        wts = np.ones(2 * n)
        for _ in range(3):
            sw = np.sqrt(wts)
            p_, *_ = np.linalg.lstsq(An * sw[:, None], b * sw, rcond=None)
            r = np.abs(b - An @ p_)
            wts = np.where(r <= FIT_HUBER_PX, 1.0, FIT_HUBER_PX / np.maximum(r, 1e-9))
        p_ = p_ / cs
        return p_[:3], p_[3:]


class HeightHold:
    def __init__(self):
        self.reset()

    def reset(self):
        self.phase, self.thr, self.msg = "ground", None, "height: ground"
        self.h, self.run, self.h_run0, self.h_prev, self.t_prev = None, None, 1.0, None, None
        self.G, self.P, self.sent, self.I = G0, 1.0, [], 0.0
        self.climb, self.to_done, self.c_prev, self.v_c, self.I_to = None, False, None, 0.0, 0.0

    @staticmethod
    def _hr(flow):
        """(M): the panel's flow h_rel is fixed at 1.0 (the hold's scale); the height change is
        floor_flow's h_climb (corner zoom of every frame, per run), as climb.py reads it."""
        return float(flow.get("h_climb", flow.get("h_rel")) or 1.0)

    def _h_from_flow(self, flow):
        hr, run = self._hr(flow), flow.get("run")
        if run != self.run:                         # new floor run: its h_rel restarts at 1 at the current height
            if self.run is not None and self.h is not None:
                self.h_run0 = self.h
            self.run = run
        return self.h_run0 * float(hr)

    def _learn(self, t, h):
        if self.h_prev is None or t - self.t_prev <= 0:
            return
        y = (h - self.h_prev) / (t - self.t_prev)
        old = [x for ts, x in self.sent if ts <= t - TAU_S]
        if not old or abs(old[-1]) < X_MIN:
            return
        x = old[-1]
        k = self.P * x / (RLS_LAM + x * self.P * x)
        self.G = min(G_MAX, max(G_MIN, self.G + k * (y - self.G * x)))
        self.P = (self.P - k * x * self.P) / RLS_LAM

    def step(self, now, airborne, locked, flow, landing=False):
        if not airborne or landing:
            if self.phase != "ground":
                self.reset()
            self.msg = "height: off (" + ("landing" if landing else "ground") + ")"
            return None
        if not locked and not TO_LOOP:
            self.phase, self.thr = "takeoff", None
            c = None if self.climb is None else self.climb.h
            self.msg = "height: take-off firmware (no loop)" + ("" if c is None else f" climb {c:+.2f} m")
            return None
        if not locked:
            c = None if self.climb is None else self.climb.h
            if c is None:
                self.thr = 500
            else:
                if self.c_prev is not None and now > self.c_prev[0]:
                    dt = min(0.25, now - self.c_prev[0])
                    self.v_c += V_LP * ((c - self.c_prev[1]) / (now - self.c_prev[0]) - self.v_c)
                    self.I_to = min(0.0, max(-0.6, self.I_to + KI_TO * (H_TO - c) * dt))
                self.c_prev = (now, c)
                off = 500.0 * (KH_TO * (H_TO - c) - KV_TO * self.v_c + self.I_to) / G_TO
                self.thr = int(round(500 + max(THR_TO_MIN - 500, min(0.0, off))))
                self.to_done = self.to_done or c >= H_TO
            self.phase = "takeoff"
            self.msg = (f"height: take-off thr {self.thr}" + ("" if c is None else f" climb {c:+.2f} m v {self.v_c:+.2f}")
                        + (" (H_TO reached)" if self.to_done else ""))
            self.sent.append((now, (self.thr - 500) / 500)); self.sent = self.sent[-60:]
            return self.thr
        fresh = bool(flow and flow.get("ok") and flow.get("t") is not None and now - flow["t"] < STALE_S)
        if self.phase != "hold":
            self.phase, self.h, self.run, self.h_run0 = "hold", None, None, 1.0
        if fresh and flow["t"] != self.t_prev:
            hm = self._h_from_flow(flow)
            if self.h is None:                      # first belly frame after the lock = the target height (1.0)
                self.h, self.h_run0 = 1.0, 1.0 / max(1e-3, self._hr(flow))
            else:
                self.h += H_LP * (hm - self.h)
            self._learn(flow["t"], self.h)
            if self.t_prev is not None:
                self.I = max(-I_MAX, min(I_MAX, self.I + KI_W * (1.0 - self.h) * min(0.25, flow["t"] - self.t_prev)))
            self.h_prev, self.t_prev = self.h, flow["t"]
            off = 500.0 * (KH_W * (1.0 - self.h) + self.I) / self.G
            self.thr = int(round(500 + max(-THR_CAP, min(THR_CAP, off))))
        elif self.thr is None or not fresh:
            self.thr = int(round(500 + 0.9 * ((self.thr or 500) - 500)))   # no fresh floor: back toward centre
        self.sent.append((now, (self.thr - 500) / 500)); self.sent = self.sent[-60:]
        self.msg = (f"height: hold h {'-' if self.h is None else f'{self.h:.3f}'} x lock  thr {self.thr}  "
                    f"G {self.G:.2f}/s")
        return self.thr


def selftest():
    import random
    random.seed(1)
    ok = True
    # 1) take-off phase sends THR_TO; ground/landing sends None
    H = HeightHold()
    assert H.step(0.0, False, False, None) is None
    assert H.step(0.1, True, False, None) == 500                      # no front climb: centre (firmware climb)
    # 2) hold: toy plant dh/dt = G_true x + drift (observed up-drift: +3 %/s), unknown G, flow h_rel noisy,
    #    with a floor-run restart at t=8 s (h_rel back to 1 at the current height)
    for G_true, drift in ((0.4, 0.03), (1.5, 0.03), (0.8, -0.02)):
        H = HeightHold(); h_true, run, h_run_start, t = 1.0, 1, 1.0, 0.0
        H.step(t, True, False, None); hist = []
        while t < 20.0:
            t += 0.04
            if abs(t - 8.0) < 0.02:
                run, h_run_start = 2, h_true
            flow = {"t": t - 0.02, "ok": True, "h_rel": 1.0, "run": run,              # live panel: h_rel fixed
                    "h_climb": h_true / h_run_start * (1 + random.gauss(0, 0.01))}
            thr = H.step(t, True, True, flow)
            x = (thr - 500) / 500
            h_true += (G_true * x + drift) * 0.04
            hist.append((t, h_true))
        end = [h for tt, h in hist if tt > 12]
        err = max(abs(h - 1.0) for h in end)
        print(f"G_true {G_true} drift {drift:+.2f}: |h-1| max after 12 s = {err:.3f}, G learned {H.G:.2f}")
        ok &= err < 0.06
    # 2b) take-off ends at H_TO from the front climb (synthetic flipped picture moving up 8 px/frame at Z0 1 m)
    import numpy as np, cv2
    rng = np.random.default_rng(0); base = (rng.random((600, 640)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 1.5)
    H2 = HeightHold(); H2.climb = FrontClimb(1.0, flipped=True, f_px=540.0)
    for i in range(60):
        H2.climb.step(base[min(110, 8 * i):min(110, 8 * i) + 480])     # window slides down = scene moves UP
        thr = H2.step(1.0 + 0.04 * i, True, False, None)
    print(f"front climb: {H2.climb.h:+.3f} m (truth +{110 / 540:.3f} m, flipped scene moving up 8 px/frame), thr {thr}")
    ok &= abs(H2.climb.h - 110 / 540) < 0.02
    H3 = HeightHold(); H3.climb = FrontClimb(4.0, flipped=True)
    for i in range(30):
        H3.climb.step(base[min(110, 8 * i):min(110, 8 * i) + 480]); thr3 = H3.step(1.0 + 0.04 * i, True, False, None)
    print(f"Z0 4 m: climb {H3.climb.h:+.2f} m -> thr {thr3} ({H3.msg})")
    ok &= thr3 < 500 and H3.to_done                                    # above H_TO: pushes down
    # 2c) take-off loop on a toy firmware climb: dh/dt = v_fw + G x (firmware climbs 1.2 m/s for 2.5 s = 3 m untouched,
    #     as observed in flight); the loop must stop near H_TO and never send above centre or below THR_TO_MIN
    for G_true in (2.0, 4.0, 8.0):
        H4 = HeightHold(); h, thrs, hist = 0.0, [], [0.0] * 5
        class C: pass
        H4.climb = C(); H4.climb.h = 0.0
        for i in range(int(2.5 / 0.04)):
            t = 1.0 + 0.04 * i; H4.climb.h = hist[-5]                  # 0.16 s camera delay
            thr = H4.step(t, True, False, None); thrs.append(thr)
            h = max(0.0, h + (1.2 + G_true * (thr - 500) / 500) * 0.04); hist.append(h)
        print(f"take-off loop G_true {G_true}: climb at T+2.5 {h:.2f} m, peak {max(hist):.2f} (untouched 3.0 m), thr {min(thrs)}..{max(thrs)}")
        ok &= max(thrs) <= 500 and min(thrs) >= THR_TO_MIN and (max(hist) <= 0.8 and h >= 0.2 if G_true >= 4.0 else max(hist) <= 1.6)
    # 3) landing hands the throttle back (None)
    assert H.step(21.0, True, True, None, landing=True) is None
    print("selftest", "PASS" if ok else "FAIL"); return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
