"""front_hold6.py - hold forward, sideways, height and yaw from the FRONT camera alone, from spin-up to motor stop.

Purpose : the earlier front hold (front_hold.FrontHoldKF) sees only scale (forward) and a pixel shift (sideways); it
          cannot tell yaw from a slide or height from tilt, and the throttle and yaw stay open-loop. Here the 6-axis
          front pose (front_pose.FrontPose: KLT points with fixed world 3-D coordinates + PnP) feeds four filters and
          four stick laws, so every axis is closed on the front picture the whole time the motors spin, landing too.
Inputs  : step(t, gray_raw, bgr_raw) on every new front frame (queued to a worker thread: the pose takes 7 ms median,
          58 ms max per frame on recorded frames, M, too long for the 25 Hz loop); tick(now) every control tick;
          note_sent(t, u, u_lat, u_yaw, thr) = the offsets that really went out (filter model input).
Outputs : .u (pitch, + = backwards: pitch = 500 - u), .u_lat (roll, + = right), .u_yaw (yaw offset), .thr (throttle stick
          or None = leave the firmware's), .msg, .ok, .t_meas, est() for the watchdog, .land_done.
Filters : forward and sideways = front_hold.FrontKF [p, v, push] in WORLD axes (take-off frame), model v' = a_in + push
          with a_in = K_NOM u(t - tau)/500 turned from body to world by the yaw; the laws act in BODY axes (the
          world errors turned by -yaw). Height = FrontKF with no model input (push = unmodelled acceleration); yaw = the pose value as measured.
          Measurements are pose positions, R = (1 cm)^2 100/inliers (front_hold.KF_SD_P, U), chi^2 gate 10.8; a
          measurement taken at frame time t_f is applied there and the control uses the estimate carried to now.
Laws    : pitch u = KP pb + KV vb + 500 fb/K_NOM, roll u_lat = -(KP yb + KV vyb + 500 fyb/K_NOM) (front_hold, D), cap CAP (FT_CAP; S_MAX 490 under --phys).
          Yaw: error e = yaw (deg, + = nose right); |e| > YAW_DB -> offset -sy sign(e) min(YAW_LIM, YAW_MIN + KYAW (|e| - YAW_DB))
          with sy = +1 when flip_yaw (stick > 500 = clockwise = nose right; autotrim.py). Numbers = autotrim's, from
          the measured yaw dead zone 40-70 units and gain 0.29-0.38 deg/s/unit (M, earlier flights).
          Height: the E88 throttle is a climb-rate command (U, firmware altitude hold): vh = G (thr - 500)/500. G is
          estimated in flight (recursive least squares on the sent throttle and the filter's vh, start G0 1 m/s U,
          kept in 0.3-3), so thr = 500 + 500 (KH_W (h_ref - h) + v_ref)/G: a first-order loop with time constant 1/KH_W.
          h_ref = H_TAKEOFF from lift-off; until the climb is over (h >= h_ref, climb stopped, or CLIMB_MAX_S) the throttle
          is held at THR_CLIMB (gentle take-off: the firmware climb blurs the camera and drifts; recorded frames, M). G is
          learned only from G_LEARN_S after lift-off. Pose updates are weighted by the frame's blur (R x blur^2).
Landing : start_land(t): h_ref ramps down at LAND_V with v_ref = -LAND_V (the feed-forward that a P loop on a rate plant
          lacks); .land_done when h < LAND_H, or no pose for LAND_LOST_S while low; the pilot then sends 0x02.
Lift-off: the pose rises > 3 cm or a frame is refused (the lift-off blur, M T+1.03-1.09 s); never by time alone;
          before it the sticks stay centred and the filters are not run (a stick does not move a drone on its legs).
Run     : python3 front_hold6.py --selftest  |  python3 front_hold6.py --replay <frames dir> <T epoch> [secs]
"""
import math
import sys
import threading
import numpy as np

from front_takeoff import FT_CAP, K_NOM
from front_hold import FrontKF, FH_KP, FH_KV, KF_TAU

YAW_MIN, KYAW, YAW_DB, YAW_LIM = 65.0, 3.0, 3.0, 200.0   # units, units/deg, deg, units (autotrim.py; M dead zone)
KH_W = 1.0                       # 1/s height loop bandwidth (U: slow, so a wrong G cannot ring)
G0, G_MIN, G_MAX = 1.0, 0.3, 3.0  # m/s climb rate at full throttle offset (U start; estimated in flight)
THR_CAP = 200.0                  # units around 500
LAND_V, LAND_H, LAND_LOST_S = 0.25, 0.12, 1.0   # m/s descent, m above the take-off height -> 0x02, s
AIR_UP = 0.03                    # m
CAP = FT_CAP                     # pitch/roll offset cap; drone_keys --front6 --phys sets the physical range (eff_indi.S_MAX
                                 # 490: braking at 220 gave only ~1.8 m/s^2 net, M)
PUSH_PRIOR = 1.1                 # m/s^2 forward (body) at lift-off (D, n=2: ~0.9 m/s 0.85 s after lift-off with no
                                 # brake; ~0.7 m/s after ~1 s against a 0.45 brake; pose metres U). Was cautious.B_PUSH 0.45
                                 # (U prior). The filter re-estimates it from the first poses of each flight. Direction:
                                 # D). The filter starts from it, so it predicts the blind drift and brakes before it is seen
H_TAKEOFF = 0.7                  # m: height target from lift-off (U, in the depth model's metres). Recorded frames (M):
                                 # the firmware climb went ~1-2 m up and ~1 m forward with the throttle centred
THR_CLIMB = 500.0                # centred = the firmware's own climb (held at 350 the drone skimmed 10-20 cm
                                 # above ground, frames smeared to ~8 % of ground sharpness and tracking died, M; the
                                 # free climb: current pose code holds 95/96 air frames, M replay). Was 350 (U whether
CLIMB_MAX_S = 2.0                # the firmware climb obeys it; Doc: the app's height-hold throttle is a climb-rate stick)
G_LEARN_S = 3.0                  # s after lift-off before the climb gain is learned (the firmware climb is not the stick's)


def _rot(a_deg, x, y):
    """(fwd, right) world -> body for yaw a (nose right +): body fwd = cos fwd + sin right; body right = cos right - sin fwd."""
    c, s = math.cos(math.radians(a_deg)), math.sin(math.radians(a_deg))
    return c * x + s * y, c * y - s * x


def _carry(kf, t, a_in):
    """The filter state carried from its last update to t (a copy; the filter itself is not changed)."""
    dt = min(max(t - kf.t, 0.0), 0.25)
    p, v, f = kf.x
    return p + v * dt + 0.5 * (a_in + f) * dt * dt, v + (a_in + f) * dt, f


class FrontHold6:
    def __init__(self, z0=None, pose=None, threaded=True, flip_yaw=True):
        if pose is None:
            from front_pose import FrontPose
            pose = FrontPose()
        self.fp, self.threaded, self.sy = pose, threaded, (1.0 if flip_yaw else -1.0)
        self.u = self.u_lat = self.u_yaw = 0.0
        self.thr = None
        self.ok, self.msg, self.t_meas, self.fresh = False, "front 6-axis: waiting for frames", None, False
        self.ulog, self.vlog = [], []                 # cautious._ft appends to ulog; vlog kept for its interface
        self.uhist = []                               # (t, u, u_lat, u_yaw, thr)
        self.t0 = self.t_air = None
        self.kf = None                                # dict fwd/right/up/yaw -> FrontKF
        self.h_ref, self.t_still, self.G, self.rls_P = None, None, G0, 1.0
        self.n_rej = dict(fwd=0, right=0, up=0)
        self.reached = False                          # h has reached h_ref once (end of the firmware climb's rise)
        self.landing, self.land_done, self.t_land = False, False, None
        self.n_frames = self.n_pose = 0
        self._lock = threading.Lock(); self._job = None; self._res = []; self._ev = threading.Event()
        if threaded:
            threading.Thread(target=self._worker, daemon=True).start()

    # ------------------------------------------------------------------ pose (worker)
    def _worker(self):
        while True:
            self._ev.wait(); self._ev.clear()
            with self._lock:
                job, self._job = self._job, None
            if job is not None:
                self._run_pose(*job)

    def _run_pose(self, t, gray, bgr):
        try:
            p = self.fp.step(t, gray, bgr)
        except Exception as e:                        # a vision bug must never stop the control loop
            p = None; self.fp.msg = f"front pose error {type(e).__name__}: {e}"
        with self._lock:
            self._res.append((t, None if p is None else dict(p), self.fp.msg))

    def step(self, t, gray, bgr=None):
        """A new front frame (raw panel orientation). Threaded: only queued; the newest frame wins."""
        self.n_frames += 1
        if self.t0 is None:
            self.t0 = t
        if self.threaded:
            with self._lock:
                self._job = (t, gray, bgr)
            self._ev.set()
        else:
            self._run_pose(t, gray, bgr)
        self.tick(t)

    # ------------------------------------------------------------------ filters + laws (control loop)
    def _sent(self, t, i):
        old = [x[i] for x in self.uhist if x[0] <= t - KF_TAU]
        return old[-1] if old else 0.0

    def _a_world(self, t):
        """Model acceleration from the delayed sent pitch/roll, turned body -> world (fwd, right)."""
        ab_f, ab_r = -K_NOM * self._sent(t, 1) / 500.0, K_NOM * self._sent(t, 2) / 500.0
        yaw = float(self.kf["yaw"].x[0]) if self.kf else 0.0
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        return c * ab_f - s * ab_r, s * ab_f + c * ab_r

    def note_sent(self, t, u, u_lat=0.0, u_yaw=0.0, thr=None):
        self.uhist.append((t, u, u_lat, u_yaw, thr)); self.uhist = self.uhist[-100:]

    def start_land(self, t):
        self.landing, self.t_land = True, t
        if self.h_ref is None and self.kf:
            self.h_ref = float(self.kf["up"].x[0])

    def est(self):
        if self.t_air is None or not self.kf or self.t_meas is None:   # no lock claimed through the lift-off blur
            return None
        f, r = self.kf["fwd"].x, self.kf["right"].x
        return float(f[0]), float(r[0]), float(f[1]), float(r[1])

    def _update(self, t, p, m):
        self.fp.msg = m
        if self.t_air is None:                        # still on the legs: watch for lift-off only
            up = p["up"] if p else None
            if p is None or up > AIR_UP:              # lift-off only when SEEN (no time fallback: some tries never
                                                      # lifted, and the fallback then sent throttle 700 on the ground)
                self.t_air = t
                b = p or self.fp.pose or dict(fwd=0.0, right=0.0, up=0.0, yaw_deg=0.0)
                self.kf = {k: FrontKF(t) for k in ("fwd", "right", "up", "yaw")}
                for k, key in (("fwd", "fwd"), ("right", "right"), ("up", "up"), ("yaw", "yaw_deg")):
                    self.kf[k].x[0] = b[key]
                c, s = math.cos(math.radians(b["yaw_deg"])), math.sin(math.radians(b["yaw_deg"]))
                self.kf["fwd"].x[2], self.kf["right"].x[2] = PUSH_PRIOR * c, PUSH_PRIOR * s   # body forward -> world
            else:
                return
        if p is None:
            return
        af, ar = self._a_world(t)
        for k, key, a in (("fwd", "fwd", af), ("right", "right", ar), ("up", "up", 0.0), ("yaw", "yaw_deg", 0.0)):
            self.kf[k].predict(t, a)
            if k == "yaw":                       # yaw = the pose's own value (front_pose already refuses jumps
                self.kf[k].x[:] = (p[key], 0.0, 0.0)  # > W_MAX); a metre-tuned filter in degrees lagged and overshot
            else:
                kf = self.kf[k]
                if kf.update_p(p[key], p["inl"], p.get("blur", 1.0)):     # blurred frames count less, never refused
                    self.n_rej[k] = 0
                else:
                    self.n_rej[k] += 1
                    if self.n_rej[k] >= 3:            # 3 gated in a row = the filter, not the camera, is wrong: restart
                        kf.x[:] = (p[key], kf.x[1] if k != "up" else 0.0, 0.0)   # at the measurement (replay: the
                        kf.P = np.diag([1e-4, 0.25, 0.25]); self.n_rej[k] = 0    # height estimate coasted to 6 m vs 2.2)
                if k == "up":
                    kf.x[2] = 0.0                     # height: constant-velocity model (no push state: no stick model)
        self.t_meas, self.n_pose = t, self.n_pose + 1
        if t - self.t_air >= G_LEARN_S:
            self._learn_G(t)

    def _learn_G(self, t):
        """RLS on vh = G x with x = (thr(t - tau) - 500)/500 (only when the offset is clear of zero, |x| > 0.05)."""
        thr = [h[4] for h in self.uhist if h[0] <= t - KF_TAU and h[4] is not None]
        if not thr:
            return
        x = (thr[-1] - 500.0) / 500.0
        if abs(x) < 0.05:
            return
        y = float(self.kf["up"].x[1]); lam, r = 0.98, 0.05 ** 2
        k = self.rls_P * x / (lam * r + x * self.rls_P * x)
        self.G = min(G_MAX, max(G_MIN, self.G + k * (y - self.G * x)))
        self.rls_P = (self.rls_P - k * x * self.rls_P) / lam

    def tick(self, now):
        with self._lock:
            res, self._res = self._res, []
        self.fresh = bool(res)
        for t, p, m in res:
            self._update(t, p, m)
        self.ok = self.fp.ok
        if self.kf is None:
            self.u = self.u_lat = self.u_yaw = 0.0; self.thr = None
            self.msg = f"front 6-axis: on the ground ({self.fp.msg})"
            return self.u
        af, ar = self._a_world(now)
        pf, vf, ff = _carry(self.kf["fwd"], now, af)
        pr, vr, fr = _carry(self.kf["right"], now, ar)
        h, vh, _ = _carry(self.kf["up"], now, 0.0)
        yaw, wy, _ = _carry(self.kf["yaw"], now, 0.0)
        self.fp.set_prior(dict(t=now, fwd=pf, right=pr, up=h, yaw_deg=yaw, pitch_deg=0.0, roll_deg=0.0, inl=0))
        pb, yb = _rot(yaw, pf, pr); vb, vyb = _rot(yaw, vf, vr); fb, fyb = _rot(yaw, ff, fr)
        self.u = max(-CAP, min(CAP, FH_KP * pb + FH_KV * vb + 500.0 * fb / K_NOM))
        self.u_lat = max(-CAP, min(CAP, -(FH_KP * yb + FH_KV * vyb + 500.0 * fyb / K_NOM)))
        e = yaw
        self.u_yaw = 0.0 if abs(e) <= YAW_DB else \
            -self.sy * math.copysign(min(YAW_LIM, YAW_MIN + KYAW * (abs(e) - YAW_DB)), e)
        # height: h_ref once the firmware climb is over
        if self.h_ref is None:                        # hold H_TAKEOFF from lift-off (caps the firmware climb if
            self.h_ref = H_TAKEOFF                    # the throttle has authority during it, U)
        v_ref = 0.0
        if self.landing:
            v_ref = -LAND_V
            self.h_ref = max(-0.2, self.h_ref - LAND_V * max(now - getattr(self, "_t_tick", now), 0.0))
            lost = self.t_meas is None or now - self.t_meas > LAND_LOST_S
            if h < LAND_H or (lost and h < 0.4):
                self.land_done = True
        self._t_tick = now
        if self.h_ref is not None:
            self.thr = 500.0 + max(-THR_CAP, min(THR_CAP, 500.0 * (KH_W * (self.h_ref - h) + v_ref) / self.G))
            if not self.reached:                      # during the firmware climb hold the throttle LOW (a gentle
                self.reached = (h >= self.h_ref or (now - self.t_air > 1.5 and abs(vh) < 0.1)   # take-off: less blur,
                                or now - self.t_air > CLIMB_MAX_S)                              # less drift)
                self.thr = THR_CLIMB
        self.msg = (f"front6 fwd {pf:+.2f} right {pr:+.2f} up {h:+.2f} (ref {self.h_ref if self.h_ref is not None else float('nan'):+.2f}) "
                    f"m yaw {yaw:+.1f} deg | v {vf:+.2f},{vr:+.2f},{vh:+.2f} | pitch {-self.u:+.0f} roll {self.u_lat:+.0f} "
                    f"yaw {self.u_yaw:+.0f} thr {'-' if self.thr is None else f'{self.thr:.0f}'} G {self.G:.2f}"
                    + (" LANDING" if self.landing else "") + f" | {self.fp.msg}")
        return self.u


# ------------------------------------------------------------------ checks
class _FakePose:
    """Stands in for FrontPose: returns the simulated drone's true pose + noise (the selftest checks the laws and signs,
    front_pose.py --selftest checks the vision)."""
    def __init__(self, sim, rng):
        self.sim, self.rng, self.ok, self.msg, self.pose = sim, rng, True, "fake", None
    def set_prior(self, p):
        pass
    def step(self, t, gray, bgr):
        s = self.sim
        if isinstance(gray, str) and gray == "blur":
            self.ok = False; return None
        n = self.rng.normal
        self.pose = dict(t=t, fwd=s["f"] + n(0, 0.01), right=s["r"] + n(0, 0.01), up=s["h"] + n(0, 0.01),
                         yaw_deg=s["yaw"] + n(0, 0.3), pitch_deg=0.0, roll_deg=0.0, inl=200)
        self.ok = True
        return self.pose


def selftest():
    """Closed loop on a toy drone (D, seconds): body accel = K_NOM stick/500 (+ a 0.4 m/s^2 forward push, the flight
    estimate 0.39, M), 0.17 s delay; yaw rate 0.33 deg/s/unit beyond a 55-unit dead zone (M range); climb = G_true
    (thr-500)/500 with G_true 1.6 (not the filter's G0 1: the estimate must find it). The firmware climbs to 0.6 m in
    the first 2 s (no throttle authority then). Checks: every axis back within 5 cm / 4 deg after 10 s, a 10 deg yaw
    kick corrected with the right sign, G learnt within 30 %, and the landing reaches 0x02."""
    rng = np.random.default_rng(1)
    sim = dict(f=0.0, r=0.0, h=0.0, yaw=0.0, vf=0.0, vr=0.0)
    fh = FrontHold6(pose=_FakePose(sim, rng), threaded=False, flip_yaw=True)
    G_true, dt, q = 1.6, 0.04, []
    land_t = None
    for i in range(int(22 / dt)):
        t = i * dt
        q.append((t, 500 - fh.u, 500 + fh.u_lat, 500 + fh.u_yaw, fh.thr))
        fh.note_sent(t, fh.u, fh.u_lat, fh.u_yaw, fh.thr)
        old = [x for x in q if x[0] <= t - 0.17]
        pitch, roll, yaw_s, thr = old[-1][1:] if old else (500, 500, 500, None)
        if t > 0.3:                                    # airborne after 0.3 s
            yawr = 0.0 if abs(yaw_s - 500) < 55 else 0.33 * (yaw_s - 500 - math.copysign(55, yaw_s - 500))
            sim["yaw"] += yawr * dt                    # flip_yaw: stick > 500 = clockwise = nose right (+)
            ab_f, ab_r = K_NOM * (pitch - 500) / 500 + 0.4, K_NOM * (roll - 500) / 500
            c, s = math.cos(math.radians(sim["yaw"])), math.sin(math.radians(sim["yaw"]))
            sim["vf"] += (c * ab_f - s * ab_r - 0.5 * sim["vf"]) * dt
            sim["vr"] += (s * ab_f + c * ab_r - 0.5 * sim["vr"]) * dt
            sim["f"] += sim["vf"] * dt; sim["r"] += sim["vr"] * dt
            if t < 2.0:
                sim["h"] = 0.6 * (t - 0.3) / 1.7
            elif thr is not None:
                sim["h"] += G_true * (thr - 500) / 500 * dt
        if abs(t - 12.0) < dt / 2:
            sim["yaw"] += 10.0                         # kick: nose 10 deg right
        if abs(t - 16.0) < dt / 2:
            fh.start_land(t); land_t = t
        fh.step(t, "blur" if 0.32 < t < 0.6 else "ok", None)
        if abs(t - 11.9) < dt / 2:
            at10 = dict(sim); href10 = fh.h_ref
        if abs(t - 15.9) < dt / 2:
            after_kick = dict(sim)
        if fh.land_done:
            break
    assert abs(at10["f"]) < 0.05 and abs(at10["r"]) < 0.05 and abs(at10["yaw"]) < 4.0, at10
    assert href10 is not None and abs(at10["h"] - href10) < 0.05, (at10["h"], href10)
    assert abs(after_kick["yaw"]) < 4.0, after_kick
    assert abs(fh.G - G_true) / G_true < 0.3, fh.G
    assert fh.land_done and t - land_t < 5.0, (fh.land_done, t - land_t, sim["h"])
    print(f"front_hold6 selftest OK: T+11.9 s fwd {at10['f']:+.3f} right {at10['r']:+.3f} h {at10['h']:.2f} (ref "
          f"{href10:.2f}) m yaw {at10['yaw']:+.1f} deg; 10 deg kick -> {after_kick['yaw']:+.1f} deg in 4 s; G learnt "
          f"{fh.G:.2f} (true {G_true}); landing 0x02 after {t - land_t:.1f} s at h {sim['h']:.2f} m")


def replay(d, T, secs=4.0):
    """Recorded front frames through the real pose + filters (threaded off); sticks are what it WOULD send."""
    import glob, os, cv2
    fr = sorted((float(os.path.basename(p).split('_')[0]), p) for p in glob.glob(os.path.join(d, '*front.jpg')))
    fh = FrontHold6(threaded=False)
    for t, p in fr:
        if T - 0.3 <= t <= T + secs:
            bgr = cv2.imread(p)
            fh.step(t, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), bgr)
            print(f"T{t - T:+.2f} {fh.msg}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        selftest()
    elif sys.argv[1:2] == ["--replay"]:
        replay(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 4.0)
    else:
        print(__doc__)
