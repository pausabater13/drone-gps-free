"""Front-camera position hold from T (flight FT-4; default OFF: cautious.FH_ON, drone_keys --front-hold).

Purpose : hold the take-off spot with the FRONT camera from the moment T is sent, the same way the belly hold does
          on the floor: a position from comparing the picture with a stored reference ("snapshot" hover, Li, Garratt &
          Lambert, J. Field Robot. 2015, doi:10.1002/rob.21574; they used a downward camera), plus a speed, through a
          PD law whose gains come from the drone model. Climbing moves the front view too far for one reference
          (FT-2b: the ground frame stops matching at T+1.35 s, M), so the reference is renewed whenever its match
          weakens and the transforms are chained (keyframe visual odometry; the panel's floor map does the same).
Axes    : forward only acts. Image scale vs the take-off picture: lnS = ln(scale); distance ahead Z = Z0 e^-lnS, so
          the forward position is p = Z0 (1 - e^-lnS) (approach +) and the speed v = Z d(lnS)/dt (D). The sideways
          image shift X (px) is measured and logged, but not used: its stick sign is not verified yet (U).
Law     : pitch offset u = KP p + KV v (stick units, + = brake backwards), |u| <= FT_CAP. KP = w^2 500/K_NOM,
          KV = 2 zeta w 500/K_NOM (critically damped-ish second order on the drone model dv/dt = K_NOM u/500, D);
          w = 2 rad/s, zeta 0.8 (chosen: phase lost to the 0.17 s stick delay at w is ~20 deg, D).
Inputs  : front grey frames (t, raw 480x640 as the panel saves them; the matcher needs no upright turn); Z0 (m) from
          the depth model on the ground (front_takeoff.z0_from_depth).
Outputs : FrontHold.u (signed, + = brake), .p, .v (m, m/s), .X (px), .ok, .msg, .n_rekey, .vlog, .ulog (as FrontTakeoff,
          so cautious._ft and push_estimate work unchanged).
FT-5    : FrontHoldKF (cautious.FH_KF, drone_keys --front-kf) puts the same measurement into a 1-axis Kalman filter
          x = [p, v, f] (position, speed, push), as the belly's pose_kf.py: v' = a_in + f, a_in = -K_NOM u(t - tau)/500
          from the stick sent (the model predicts through the blur: no IMU here, so the stick stands in for the
          accelerometer of visual-inertial odometry), position noise R = SD_P^2 * INL_REF / inliers (weak matches count
          little: uncertainty-aware fusion, e.g. CUAHN-VIO, Robot. Auton. Syst. 2024, doi:10.1016/j.robot.2024.104866),
          chi^2 gate 1 dof 99.9 % (10.8), and the push f cancelled by u_f = 500 f / K_NOM (disturbance observer form:
          Michalski ICUAS 2023, doi:10.1109/ICUAS57906.2023.10156505). FT-4 showed both defects this fixes.
Run     : python3 front_hold.py --selftest  |  python3 front_hold.py --replay <frames dir> <T epoch> <Z0>
"""
import math
import sys
import numpy as np

from front_takeoff import FrontTakeoff, FT_CAP, FT_WIN, FT_INL_MIN, FT_LOST_N, K_NOM

FH_W, FH_ZETA = 2.0, 0.8
FH_KP = FH_W ** 2 * 500.0 / K_NOM                 # 312 units per m (D)
FH_KV = 2 * FH_ZETA * FH_W * 500.0 / K_NOM        # 250 units per m/s (D)
FH_REKEY = 60                                     # inliers: below this, the current frame becomes the new reference


class FrontHold(FrontTakeoff):
    def __init__(self, z0, pair_fn=None):
        super().__init__(z0, pair_fn)
        self.kf, self.base = None, (0.0, 0.0, 0.0)      # reference frame; (lnS, X, Y) at the reference
        self.tot = (0.0, 0.0, 0.0)
        self.p, self.X, self.n_rekey = 0.0, 0.0, 0

    def step(self, t, gray):
        self.fresh = False
        if self.kf is None:
            self.kf = gray
            self.hist = [(t, 0.0)]
            return 0.0
        r = self.pair(self.kf, gray)
        if r is None or r[3] < FT_INL_MIN:
            if self.prev is not None:                    # the reference is too far off: try the last frame instead
                r2 = self.pair(self.prev, gray)
                if r2 is not None and r2[3] >= FT_INL_MIN and self.prev_tot is not None:
                    self.base, self.kf = self.prev_tot, self.prev
                    self.n_rekey += 1
                    r = r2
            if r is None or r[3] < FT_INL_MIN:
                self.lost += 1
                if self.lost >= FT_LOST_N and self.ok:
                    self.ok, self.msg = False, "front hold: no match (blur), last stick kept"
                self.prev, self.prev_tot = gray, self.tot   # motion across an unmatched frame is lost (as FT-2b)
                return self.u
        if not self.ok:
            self.n_reacq += 1
            self.msg = f"front tracking re-acquired ({self.n_reacq})"
        self.ok, self.lost = True, 0
        b = self.base
        self.inl, self.fresh = r[3], True
        self.tot = (b[0] + math.log(r[0]), b[1] + r[1], b[2] + r[2])
        if r[3] < FH_REKEY:                              # weak match: this frame becomes the reference
            self.base, self.kf = self.tot, gray
            self.n_rekey += 1
        self.prev, self.prev_tot = gray, self.tot
        self.lns, self.X = self.tot[0], self.tot[1]
        z = self.z0 * math.exp(-self.lns)
        self.p = self.z0 - z
        self.hist.append((t, self.lns))
        self.hist = [h for h in self.hist if h[0] >= t - FT_WIN - 1e-9]
        if len(self.hist) >= 4:
            T = np.array([h[0] for h in self.hist]); L = np.array([h[1] for h in self.hist])
            self.v = z * float(np.polyfit(T - T[0], L, 1)[0])
            self.vlog.append((t - FT_WIN / 2, self.v))
        v = self.v or 0.0
        self.u = max(-FT_CAP, min(FT_CAP, FH_KP * self.p + FH_KV * v))
        self.msg = (f"front hold p {self.p:+.2f} m v {v:+.2f} m/s Z {z:.2f} X {self.X:+.0f}px "
                    f"u {self.u:+.0f} rekey {self.n_rekey}")
        return self.u

    prev_tot = None
    inl = 0
    fresh = False


# ---------------------------------------------------------------- FT-5: front hold through a Kalman filter
KF_QA, KF_QF = 1.0, 3.0          # white accel PSD m^2/s^3 (model error ~1 m/s^2, U); push random walk m^2/s^5 (0 -> 0.45
                                 # m/s^2 within ~0.3 s at lift-off, D from B_PUSH 0.45 U)
KF_F_SD0 = 0.5                   # m/s^2 starting push sd (U)
KF_SD_P, KF_INL_REF = 0.01, 100  # m position sd at 100 inliers (D: FT-2b/FT-4 replay climb noise 0.005-0.01 m)
Z0_REF = 0.67                    # m: median starting distance of 29 front take-offs (0.56-1.12, M), where
                                 # KF_SD_P holds. p = Z0 (1 - e^-lnS) and y = X (Z0 - p)/F, so the measurement sd grows
                                 # with Z0 (D). In one flight: Z0 6.01 m, sd 0.01 m kept -> the filter chased noise to
                                 # +-1.5 m / 4.9 m/s and pitch banged +-220 (M)
KF_GATE = 10.8                   # chi^2 1 dof 99.9 %
KF_TAU = 0.17                    # s stick -> drone delay (front_takeoff.FT_DELAY, sim value; live U)
AIR_INL_FRAC, AIR_MAX_S = 0.3, 1.5   # lift-off = inliers < 30 % of the ground median (D from FT-4: 324-453 -> 21-24)


class FrontKF:
    def __init__(self, t, sd_p=None):
        self.sd_p = KF_SD_P if sd_p is None else float(sd_p)
        self.t, self.x = float(t), np.zeros(3)
        self.P = np.diag([1e-4, 1e-4, KF_F_SD0 ** 2])
        self.n_rej = self.n_use = 0

    def predict(self, t, a_in):
        dt = min(float(t) - self.t, 0.25)
        if dt <= 0:
            return
        A = np.array([[1, dt, 0.5 * dt * dt], [0, 1, dt], [0, 0, 1]]); B = np.array([0.5 * dt * dt, dt, 0.0])
        Q = KF_QF * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6], [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                              [dt ** 3 / 6, dt ** 2 / 2, dt]]) \
            + KF_QA * np.array([[dt ** 3 / 3, dt ** 2 / 2, 0], [dt ** 2 / 2, dt, 0], [0, 0, 0]])
        self.x = A @ self.x + B * a_in; self.P = A @ self.P @ A.T + Q; self.t = float(t)

    def update_p(self, z, inl, blur=1.0):
        r = self.sd_p ** 2 * KF_INL_REF / max(inl, 1) * blur ** 2
        nu = z - self.x[0]; S = self.P[0, 0] + r
        if nu * nu / S > KF_GATE:
            self.n_rej += 1
            return False
        K = self.P[:, 0] / S
        self.x = self.x + K * nu; self.P = self.P - np.outer(K, self.P[0, :]); self.n_use += 1
        return True


def lap_var(g):
    """Sharpness (Laplacian variance) of a grey frame; 1.0 for the selftest's stand-in frames."""
    if not hasattr(g, "shape"):
        return float(g[2]) if isinstance(g, tuple) and len(g) > 2 else 1.0
    import cv2
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


FH_LAT = False          # FT-6 (whole flight on the front camera): also hold SIDEWAYS with roll
F_FRONT = 540.0         # px focal of the front picture at 640 wide (U: same module as the belly F_PX 540; depth fit ~600)
LAT_SIGN = +1.0         # D: the gate only passes a FLIPPED (rot180) front picture. Upright, moving right shifts the scene
                        # left; rot180 turns that into +X. So right = +X Z / F. Roll stick + = move right (hold_ctrl.py:
                        # "drifted right -> push left", used by every belly hold). A yaw to the right also reads +X (U, small:
                        # FT-5 heading drift 2.2 deg in 24 s = ~20 px).


class FrontHoldKF(FrontHold):
    """FrontHold's keyframe-chained position -> FrontKF -> u = KP p + KV v + 500 f / K_NOM.
    FH_LAT: a second FrontKF on the sideways position y = LAT_SIGN X Z / F_FRONT -> roll u_lat (+ = right)."""
    def __init__(self, z0, pair_fn=None):
        super().__init__(z0, pair_fn)
        self.kf_ = None; self.uhist = []            # (t, u sent, u_lat sent) for the delayed model input
        self.last_inl = 0; self.blur = 1.0
        self.kfy, self.u_lat, self.y, self.t_meas = None, 0.0, 0.0, None

    def _sd(self):
        """Position measurement sd for this flight's starting distance (D: proportional to Z0, never below the tested
        value)."""
        return KF_SD_P * max(1.0, float(self.z0) / Z0_REF)

    def _sent(self, t, i):
        old = [x[i] for x in self.uhist if x[0] <= t - KF_TAU]
        return old[-1] if old else 0.0

    def _a_in(self, t):
        return -K_NOM * self._sent(t, 1) / 500.0

    def note_sent(self, t, u, u_lat=0.0):            # cautious._ft tells what pitch (and roll) offset really went out
        self.uhist.append((t, u, u_lat)); self.uhist = self.uhist[-100:]

    def est(self):
        """(p_fwd, p_right, v_fwd, v_right) from the filters, or None before lift-off (for the watchdog)."""
        if self.t_air is None or self.kf_ is None:
            return None
        y = self.kfy.x if self.kfy is not None else np.zeros(3)
        return float(self.kf_.x[0]), float(y[0]), float(self.kf_.x[1]), float(y[1])

    def step(self, t, gray):
        if self.kf_ is None:
            self.kf_, self.t0_, self.t_air, self.inl_ground, self.lap_ground = FrontKF(t, self._sd()), t, None, [], []
        FrontHold.step(self, t, gray)               # updates self.p when a match was found (self.fresh)
        lap = lap_var(gray)
        if self.t_air is None:
            self.lap_ground.append(lap)
            # On the legs a stick does not move the drone, so the model input would teach the push state a false
            # push (and push it further: a feedback loop on the ground, seen in the selftest). Wait for lift-off, seen
            # in the picture: the first frame whose match falls below AIR_INL_FRAC of the ground median, or none
            # at all (the lift-off blur, M: T+1.03-1.09 s in FT-2b and FT-4); AIR_MAX_S is the fallback.
            if self.fresh:
                self.inl_ground.append(self.inl)
            med = float(np.median(self.inl_ground)) if self.inl_ground else 0.0
            if (self.inl_ground and (not self.fresh or self.inl < AIR_INL_FRAC * med)) or t - self.t0_ >= AIR_MAX_S:
                self.t_air = t
                self.kf_ = FrontKF(t, self._sd()); self.kf_.x[0] = self.p
                self.kfy = FrontKF(t, self._sd()); self.kfy.x[0] = self._y()
            else:
                self.u = 0.0; self.msg = f"front KF: on the ground (inliers {self.inl}, median {med:.0f})"
                return 0.0
        self.kf_.predict(t, self._a_in(t))
        if self.fresh:
            self.t_meas = t
            # blur weight: sharpness relative to the ground (the lift-off blur drops it to 12-34 %, M), so blurred
            # frames count ~(1/0.2)^2 = 25x less (FT-4 defect 1: they read a receding scene and the hold pushed)
            self.blur = max(1.0, float(np.median(self.lap_ground)) / max(lap, 1e-6)) if self.lap_ground else 1.0
            self.kf_.update_p(self.p, self.inl, self.blur)
        p, v, f = self.kf_.x
        self.u = max(-FT_CAP, min(FT_CAP, FH_KP * p + FH_KV * v + 500.0 * f / K_NOM))
        self.v = v
        self.kfy.predict(t, K_NOM * self._sent(t, 2) / 500.0)
        if self.fresh:
            self.kfy.update_p(self._y(), self.inl, self.blur)
        y, vy, fy = self.kfy.x
        self.y = y
        self.u_lat = max(-FT_CAP, min(FT_CAP, -(FH_KP * y + FH_KV * vy + 500.0 * fy / K_NOM))) if FH_LAT else 0.0
        self.msg = (f"front KF p {p:+.2f} m v {v:+.2f} m/s push {f:+.2f} m/s2 meas {self.p:+.2f} inl {self.inl} blur x{self.blur:.1f} "
                    f"use {self.kf_.n_use} rej {self.kf_.n_rej} u {self.u:+.0f}"
                    + (f" | side y {y:+.2f} m vy {vy:+.2f} push {fy:+.2f} roll {self.u_lat:+.0f}" if FH_LAT else ""))
        return self.u

    def _y(self):
        return LAT_SIGN * self.X * (self.z0 - self.p) / F_FRONT


def selftest():
    # synthetic: a drone that approaches at 0.3 m/s from Z0 2 m for 1 s, with a 3-frame blur at frames 10-12
    fr = []
    z0, dt = 2.0, 0.045
    for i in range(30):
        fr.append((i * dt, z0 - 0.3 * i * dt))
    state = {}
    def pair(a, b):                                  # frames are (t, z) tuples; scale = z_a / z_b
        if b[0] in (10 * dt, 11 * dt, 12 * dt) or a[0] in (10 * dt, 11 * dt, 12 * dt):
            return None
        return (a[1] / b[1], 0.0, 0.0, 100 if abs(a[0] - b[0]) < 0.5 else 40)
    fh = FrontHold(z0, pair)
    for t, z in fr:
        fh.step(t, (t, z))
    p_true = 0.3 * fr[-1][0]
    assert abs(fh.p - p_true) < 0.01, (fh.p, p_true)
    assert abs(fh.v - 0.3) < 0.03, fh.v
    assert fh.n_rekey >= 1 and fh.u > 0, (fh.n_rekey, fh.u)
    u_exp = min(FT_CAP, FH_KP * p_true + FH_KV * 0.3)
    assert abs(fh.u - u_exp) < 10, (fh.u, u_exp)
    kf_closed_loop_test()
    whole_flight_test()
    print(f"front_hold selftest OK: p {fh.p:.3f} m (true {p_true:.3f}), v {fh.v:.2f} m/s, u {fh.u:.0f} "
          f"(KP {FH_KP:.0f} KV {FH_KV:.0f}), rekey {fh.n_rekey}, reacq {fh.n_reacq}")


def kf_closed_loop_test(push=0.45, z0=2.0, verbose=False):
    """Seconds-long closed loop: drone on the ground until 1.0 s, then a forward push; blur 1.1-1.7 s gives weak,
    receding-biased matches (as FT-4). PD (FrontHold) vs KF (FrontHoldKF): the KF must end closer and learn the push."""
    import random
    out = {}
    for cls in (FrontHold, FrontHoldKF):
        rnd = random.Random(1)
        st = {"p": 0.0, "v": 0.0, "pmax": 0.0}
        def pair(a, b):
            ta, za = a; tb, zb = b
            if 1.03 <= tb < 1.1:
                return (za / zb, 0.0, 0.0, 22)             # lift-off: the first weak match (FT-4: 21-24 inliers)
            if 1.1 <= tb < 1.7:
                if rnd.random() < 0.5:
                    return None
                return (za / zb * 0.995, 0.0, 0.0, 20)      # weak and reads a receding scene
            return (za / zb * (1 + rnd.gauss(0, 0.002)), 0.0, 0.0, 150 if tb - ta < 0.2 else 50)
        fh = cls(z0, pair); us = []; dt = 0.045; t = 0.0
        while t < 2.5:
            z = z0 - st["p"]
            u = fh.step(t, (t, z))
            if hasattr(fh, "note_sent"):
                fh.note_sent(t, u)
            us.append((t, u))
            ud = [x for tt, x in us if tt <= t - KF_TAU]
            a = (push - 0.5 * st["v"] - K_NOM * (ud[-1] if ud else 0.0) / 500.0) if t >= 1.0 else 0.0
            for _ in range(9):                                # 5 ms plant steps
                st["v"] += a * dt / 9; st["p"] += st["v"] * dt / 9
            st["pmax"] = max(st["pmax"], st["p"]); t += dt
        out[cls.__name__] = (st["p"], st["v"], getattr(fh, "kf_", None) and fh.kf_.x[2], st["pmax"])
        if verbose:
            print(cls.__name__, out[cls.__name__])
    (p_pd, v_pd, _, m_pd), (p_kf, v_kf, f_kf, m_kf) = out["FrontHold"], out["FrontHoldKF"]
    assert m_kf < m_pd, out
    assert 0.6 * push < f_kf < 1.4 * push, out
    print(f"  closed loop: max p PD {m_pd:.3f} m, KF {m_kf:.3f} m; at 2.5 s PD p {p_pd:+.3f} v {v_pd:+.3f} | KF p {p_kf:+.3f} v {v_kf:+.3f} push est {f_kf:.2f} "
          f"(true {push})")


def whole_flight_test(secs=8.0, push=(0.45, 0.2), z0=2.0):
    """FT-6 shape, seconds-long: front hold on both axes for the whole flight (no belly). Forward push 0.45 and
    sideways push 0.2 m/s^2 from lift-off at 1.0 s, blur 1.1-1.7 s. Bars: both axes back within 0.10 m over the last
    3 s and both pushes learned within 40 %."""
    import random
    global FH_LAT
    keep = FH_LAT; FH_LAT = True
    rnd = random.Random(2); st = {"p": 0.0, "v": 0.0, "y": 0.0, "vy": 0.0}
    def pair(a, b):
        ta, za, ya = a; tb, zb, yb = b
        if 1.1 <= tb < 1.7 and rnd.random() < 0.5:
            return None
        n = 22 if 1.03 <= tb < 1.7 else (150 if tb - ta < 0.2 else 50)
        X = (yb / zb - ya / za) * F_FRONT * LAT_SIGN               # sideways image shift for the move ya -> yb
        return (za / zb * (1 + rnd.gauss(0, 0.002)), X + rnd.gauss(0, 0.5), 0.0, n)
    fh = FrontHoldKF(z0, pair); us = []; dt = 0.045; t = 0.0; tail = []
    try:
        while t < secs:
            fh.step(t, (t, z0 - st["p"], st["y"]))
            fh.note_sent(t, fh.u, fh.u_lat); us.append((t, fh.u, fh.u_lat))
            ud = [(u, ul) for tt, u, ul in us if tt <= t - KF_TAU] or [(0.0, 0.0)]
            ax = (push[0] - 0.5 * st["v"] - K_NOM * ud[-1][0] / 500.0) if t >= 1.0 else 0.0
            ay = (push[1] - 0.5 * st["vy"] + K_NOM * ud[-1][1] / 500.0) if t >= 1.0 else 0.0
            for _ in range(9):
                st["v"] += ax * dt / 9; st["p"] += st["v"] * dt / 9; st["vy"] += ay * dt / 9; st["y"] += st["vy"] * dt / 9
            if t > secs - 3.0:
                tail.append((abs(st["p"]), abs(st["y"])))
            t += dt
    finally:
        FH_LAT = keep
    mp, my = max(x[0] for x in tail), max(x[1] for x in tail)
    fx, fy = fh.kf_.x[2], fh.kfy.x[2]
    assert mp < 0.10 and my < 0.10, (mp, my)
    assert 0.6 * push[0] < fx < 1.4 * push[0] and 0.6 * push[1] < fy < 1.4 * push[1], (fx, fy)
    print(f"  whole flight (front only): last 3 s max |p| {mp:.3f} m, |y| {my:.3f} m; push est {fx:.2f}, {fy:.2f} "
          f"(true {push[0]}, {push[1]})")


def replay(d, T, z0):
    import glob, os, cv2
    fr = sorted((float(os.path.basename(p).split('_')[0]), p) for p in glob.glob(os.path.join(d, '*front.jpg')))
    fh = (FrontHoldKF if os.environ.get('FH_KF') else FrontHold)(z0)
    for t, p in fr:
        if T - 0.1 <= t <= T + 4.0:
            fh.step(t, cv2.imread(p, cv2.IMREAD_GRAYSCALE))
            print(f"T{t - T:+.2f} ok {int(fh.ok)} {fh.msg}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        selftest()
    elif sys.argv[1:2] == ["--replay"]:
        replay(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    else:
        print(__doc__)
