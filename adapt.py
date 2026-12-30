#!/usr/bin/env python3
"""adapt.py - real-time self-tuning for the belly-camera hold (autotrim.py): classic online estimation, no training.

Purpose : every autotrim constant (KP/KV/KI, PUSH_ROT_DEG, YAW_MIN, KYAW) was hand-retuned from
          a model fitted to a single flight. Here the same model is estimated WHILE flying, every flow frame, and the
          gains are re-derived from it so the loop keeps the damping that flew well.
Model   : (v3: k/theta anchored to the flown nominal and drag to D0 by pseudo-measurements (regularised RLS),
          planar updates frozen while turning and b re-learned after a turn; v1/v2 failed in sim)
          horizontal, body axes (right, forward), camera px/s at the current height (fit_flight.py's model):
              dv/dt = k * Rot(theta) * u(t - tau) - d * v + b        u = sent roll/pitch stick offsets
          plus the apparent flow of the tilting belly camera (C * du/dt, C a 2x2 rotation-scale). Linear in
          phi = [k cos theta, k sin theta, d, b_r, b_f, C] for a given tau. Both sides go through the same second-
          order state-variable filter (TF_S), so no noisy differentiation of the flow. Recursive least squares with exponential forgetting (memory MEM_S), covariance capped (no blow-up),
          updates frozen while the sticks carry no excitation. A bank of RLS, one per delay class (TAUS), each
          scored by its exponentially weighted a-priori residual: the delay class = the best scorer.
          Yaw: rate = g * sign(u) * max(0, |u| - dz) (dead zone dz, gain g deg/s per unit), u = yaw stick offset
          (clockwise +), delay TAU_YAW. Grid over dz (DZ_GRID); per candidate a scalar forgetting LS for g; the dz with
          the smallest weighted residual wins (same filter on both sides).
Gains   : nominal = today's autotrim constants, designed for k0 = K0 at delay <= TAU0 (D, fitted to flight data).
          Loop p'' = k u(t-tau) - ...: keeping k*KP, k*KV, k*KI fixed keeps the same closed loop, so
              s   = min(1, TAU0 / tau)                  (longer delay -> slower loop, never faster than flown)
              KP  = KP0 * (K0/k) * s^2,  KV = KV0 * (K0/k) * s,  KI = KI0 * (K0/k) * s^3
              PUSH_ROT_DEG = -theta                     (cancels the push rotation)
              YAW_MIN = dz - YAW_MIN_MARGIN,  KYAW = KYAW0 * G0 / g       (dead-zone inverse: stick = dz + wanted rate / g)
          Safety: each gain clamped to [GAIN_LO, GAIN_HI] x nominal, PUSH_ROT within +-ROT_MAX deg, YAW_MIN within
          [YAW_MIN_LO, YAW_MIN_HI]; gains move at most SLEW_LOG per second (log scale), angles ROT_SLEW deg/s.
          Fallback (target = nominal, reason in .why): estimate not trusted = too few excited frames, relative
          sd(k) > SD_MAX, k or theta or g outside the plausible box, or the model explains < R2_MIN of the
          filtered acceleration. Yaw falls back separately.
Settle  : (v4: must converge to a steady state) (1) the tilt part C*du/dt is removed from the flow the
          hold uses (C estimated, prior -CT*A): it ate the loop's margin (x1.4 left at ~1 Hz, D); (2) oscillation guard:
          self-induced 0.4-1.6 Hz oscillation in the corrected flow only ever lowers KP/KV/KI (x0.85, floor 0.5),
          so the loop ends below its onset; (3) RLS memory grows 8 -> 60 s while k is stable, back to 8 s when the
          short-term residual jumps (change detection): the estimates, and so the gains, settle to constants.
Anchor  : (v5) frame-to-frame flow random-walks (sim, drone still: odometry sd 4-7 cm -> true drift 6-9 cm, never
          settles), so no flow-only hold can converge to a fixed point. set_anchor(pose, h0_cm) feeds the panel's
          keyframe pose (floor_map.FloorMap, reference set by GET /hold at B; tilt removed by its homography): the
          hold's room-frame odometry and heading are pulled towards it (complementary filter, ANCHOR_K), aligned
          once at the first sample (the spot stays the engagement spot). Flow still gives the velocity.
Inputs  : AdaptiveTrim(hold) replaces AutoTrim (same step(now, flow) API). note_sent(now, roll, pitch, yaw) with the
          sticks really sent (drone_keys.py calls it); without it the trim's own outputs are used.
Outputs : .gains (dict of the autotrim constants in use), .est (estimates, sd, delay, trusted flags, reasons).
Labels  : nominal values D (fits of logged flights, adapt_evidence.py); bounds and memories U (design choices).
Run     : python3 adapt.py --selftest     (open-loop convergence on a synthetic plant + timing)
"""
import bisect, math, sys, time
import numpy as np
import autotrim
from autotrim import AutoTrim

K0, TAU0 = 11.7, 0.20          # px/s^2 per stick unit and delay class the nominal gains were designed and flown at (D)
G0 = 0.375                     # deg/s per yaw unit beyond the dead zone, from flight: ~30 deg/s at ~150, dz ~70 (D)
TAUS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
D0 = 0.8                       # drag prior 1/s (U; open-loop fits 0.4-1.0). In closed loop u ~ -KV v, so k and drag
                               # cannot be told apart (v1 estimated both freely: k collapsed to 0.4-1.8 or doubled in
                               # sim); fixing drag biases k by ~20 % when the true drag differs (selftest, d 0.4).
TH0 = -12.0                    # push-rotation prior, deg (= -PUSH_ROT_DEG flown)
W_K = 8.0                      # weight of the k/theta pseudo-measurements towards the flown nominal (K0, TH0): in
                               # closed loop a drag error dd reads as a k error ~ dd / KV (~8 dd): v2 sim drag 1.0 vs
                               # prior 0.7 drove k 7 -> 1.6. The anchor keeps k at the nominal unless the data are rich
                               # (take-off run-out, gusts, a sag the hold struggles with). ~25 % of excited-frame info (U)
D0_W = 55.0                    # weight of the drag pseudo-measurement added every update (regularised RLS): prior worth
                               # ~50 frames of 100 px/s flow; open-loop-rich data can still move it
TURN_RATE, TURN_HOLD_S = 8.0, 2.0   # deg/s: while turning (and 1 s after) the planar RLS does not update
YAW_MIN_MARGIN = 10.0          # stick units: the dead-zone inverse uses dz - margin (an overestimate overshoots, sim dz 100)
CT = 0.051                     # s^2: camera tilt prior C = -CT * A (tilt = a/g, image shift = F*tilt -> h/g at 0.5 m;
                               # fits of 7 flights C -0.4..-0.9 px/unit = -0.051*k, D)
OSC_BAND = (0.4, 1.6)          # Hz: the self-induced oscillation (sim limit cycle 0.5-0.7 Hz, flight ~1 Hz)
OSC_RATIO, OSC_VMIN = 0.55, 60.0   # band share of the corrected velocity power, and its rms (px/s), over OSC_WIN_S
OSC_WIN_S, OSC_EVERY_S, OSC_CUT, OSC_FLOOR = 4.0, 1.0, 0.85, 0.5   # each detection cuts the loop gains x0.85 (>= 0.5)
MEM_LONG_S = 60.0              # memory once k is stable (estimate converges to a constant)
STABLE_REL = 0.02              # k counts as stable when it moves < 2 % over 3 s
CHANGE_RATIO = 3.0             # short-term residual > 3x the long-term one for 1 s = the drone changed: memory back to MEM_S
ANCHOR_K = 0.10                # per anchor sample: odometry pulled 10 % towards the keyframe pose (tau ~0.5 s at 20 Hz)
ANCHOR_YAW_K = 0.10            # same for the heading
ANCHOR_STALE_S = 0.3
ANCHOR_YAW_GATE = 20.0         # deg
ANCHOR_STEP_PX = 12.0          # largest position pull per anchor sample (~25 px/s ~ 3 cm/s at 0.5 m): a map snap or a
                               # re-found track never kicks the hold (U-turn sim: worst swing 64-98 cm without it)
ANCHOR_REALIGN_S = 3.0         # anchor and odometry disagree > ANCHOR_GATE_PX for this long: re-align once (map reset)
ANCHOR_GATE_PX = 600.0
TAU_YAW = 0.15                 # yaw delay (U: video 0.08 M + motor response)
TF_S = 0.20                    # state-variable filter time constant, both sides of the regression (s)
MEM_S = 8.0                    # RLS memory (s): a battery sag over minutes is tracked, a gust is averaged
MEM_YAW_S = 40.0               # yaw memory: turns are rare
P0, P_MAX = 1e3, 1e4           # initial / capped covariance (scaled units)
EXC_MIN = 15.0                 # stick units (EW sd over ~2 s) below which the planar RLS does not update (8 let the
                               # closed-loop bias pull k from 7.0 to ~4 in sim; 15 keeps take-off/gust data, D)
N_MIN = 60                     # excited frames before the planar estimate can be trusted
SD_MAX = 0.25                  # relative sd of k above which it is not trusted
R2_MIN = 0.2                   # filtered-acceleration variance the model must explain
K_BOX, THETA_BOX, G_BOX = (3.0, 40.0), 60.0, (0.08, 2.0)
DZ_GRID = np.arange(0.0, 151.0, 5.0)
YAW_N_MIN = 40                 # frames with a non-zero yaw stick before the yaw estimate is trusted
GAIN_LO, GAIN_HI = 0.5, 1.5       # gains may rise only 1.5x: replay of flight data asked for 2x on a k that the
                                 # drag/k degeneracy may have biased low (U); lowering gains is the safe side
ROT_MAX, ROT_SLEW = 45.0, 10.0
YAW_MIN_LO, YAW_MIN_HI = 20.0, 120.0
SLEW_LOG = math.log(1.25)      # per second: a gain changes by at most 25 %/s
NOMINAL = None                 # filled from autotrim at import (KP, KV, KI, PUSH_ROT_DEG, YAW_MIN, KYAW)
NAMES = ("KP", "KV", "KI", "PUSH_ROT_DEG", "YAW_MIN", "KYAW")


def nominal():
    return {n: float(getattr(autotrim, n)) for n in NAMES}


class CmdHistory:
    """Sticks sent (offsets from 500), piecewise constant; mean over an interval."""
    def __init__(self, keep_s=2.0):
        self.t, self.u, self.keep = [], [], keep_s

    def add(self, t, u):
        if self.t and t <= self.t[-1]:
            self.u[-1] = u; return
        self.t.append(t); self.u.append(u)
        if len(self.t) > 200 and self.t[-1] - self.t[0] > self.keep * 2:
            cut = bisect.bisect_left(self.t, self.t[-1] - self.keep)
            del self.t[:cut]; del self.u[:cut]

    def mean(self, a, b):
        """Mean of u over (a, b]; None if not covered."""
        if not self.t or b <= a or a < self.t[0] - 0.2:
            return None
        i = max(0, bisect.bisect_right(self.t, a) - 1)
        acc, n = np.zeros(len(self.u[0])), len(self.t)
        x = a
        while x < b:
            nxt = self.t[i + 1] if i + 1 < n else b
            seg = min(nxt, b) - x
            if seg > 0:
                acc += seg * np.asarray(self.u[i])
            x = min(nxt, b); i += 1
            if i >= n:
                if x < b:
                    acc += (b - x) * np.asarray(self.u[-1])
                break
        return acc / (b - a)


class RLS:
    """phi update from rows (H, y); exponential forgetting lam; covariance capped; residual tracking."""
    def __init__(self, n):
        self.phi, self.P = np.zeros(n), np.eye(n) * P0
        self.e2, self.y2, self.n, self.nm = 1e-9, 1e-9, 0, None
        self.es, self.el = 0.0, 0.0

    def update(self, H, y, lam):
        H = np.atleast_2d(H)
        e = y - H @ self.phi                                   # a-priori residual
        S = lam * np.eye(len(y)) + H @ self.P @ H.T
        K = self.P @ H.T @ np.linalg.inv(S)
        self.phi = self.phi + K @ e
        self.P = (self.P - K @ H @ self.P) / lam
        tr = np.trace(self.P)
        if tr > P_MAX * len(self.phi):
            self.P *= P_MAX * len(self.phi) / tr
        m = self.nm or len(y)                                  # residual stats over the data rows only
        self.e2 = lam * self.e2 + float(e[:m] @ e[:m]); self.y2 = lam * self.y2 + float(y[:m] @ y[:m]); self.n += 1
        self.es = 0.95 * self.es + 0.05 * float(e[:m] @ e[:m])     # ~1 s residual (20 frames)
        self.el = 0.995 * self.el + 0.005 * float(e[:m] @ e[:m])   # ~10 s residual
        return e


class SVF:
    """Second-order state-variable filter F2 = 1/(TF_S s + 1)^2 on a vector signal: gives F2 x, s F2 x, s^2 F2 x
    without differentiating noise. The SAME filter on both sides of a linear ODE keeps the ODE exact (state-variable
    filter method, classic continuous-time identification)."""
    def __init__(self, n):
        self.x1, self.x2, self.d1 = None, None, None

    def step(self, x, dt):
        """Returns (F2 x, s F2 x, s^2 F2 x); the derivatives are exact differences of the filtered output
        (a (1 - exp(-dt/TF)) / dt factor is NOT 1/TF: using x1 - x2 biased k low by 11 %, selftest)."""
        x = np.asarray(x, float)
        if self.x1 is None:
            self.x1, self.x2, self.d1 = x.copy(), x.copy(), np.zeros_like(x)
        a = 1 - math.exp(-dt / TF_S)
        x2_old, d1_old = self.x2, self.d1
        self.x1 = self.x1 + a * (x - self.x1); self.x2 = self.x2 + a * (self.x1 - self.x2)
        self.d1 = (self.x2 - x2_old) / dt
        return self.x2, self.d1, (self.d1 - d1_old) / dt


class PlanarEstimator:
    """Bank of RLS (one per delay class) for k, theta, drag, push b, and the camera-tilt flow term.
    Measured v = true v + C * u(t - tau) (the belly camera tilts with the stick: apparent shift), so
       s F2 v = A F2 u - d F2 v + b + C s^2 F2 u,  A = k Rot(theta) = [[al, -be], [be, al]],  C = [[ga, -de], [de, ga]]
    Drag is pulled towards D0 by a pseudo-measurement every update; phi = [al, be, d, b_r, b_f, ga, de]."""
    SC = np.array([10.0, 10.0, 1.0, 300.0, 300.0, 1.0, 1.0])  # parameter scales -> P0 meaningful for all
    NP = 7

    def __init__(self):
        self.bank = {tau: RLS(self.NP) for tau in TAUS}
        for r in self.bank.values():
            r.nm = 2
        self.fu = {tau: SVF(2) for tau in TAUS}
        self.fv = SVF(2)
        self.v_prev, self.t_prev, self.u_sd, self.u_mu, self.n_exc, self.warm = None, None, 0.0, np.zeros(2), 0, 0
        self.best = TAU0
        self.mem = MEM_S

    def _restart(self, v, t):
        self.v_prev, self.t_prev, self.warm = v, t, 0
        self.fu = {tau: SVF(2) for tau in TAUS}; self.fv = SVF(2)

    def relearn_push(self):
        """After a turn the room-frame wind is a different body-frame push: forget b (and its cross terms)."""
        for r in self.bank.values():
            r.P[3:5, :] = 0.0; r.P[:, 3:5] = 0.0; r.P[3, 3] = r.P[4, 4] = P0

    def update(self, t, v, cmds, freeze=False):
        v = np.asarray(v, float)
        if self.t_prev is None or not 0.01 < t - self.t_prev < 0.25:
            self._restart(v, t); return
        dt = t - self.t_prev
        lam = math.exp(-dt / self.mem)
        u_now = cmds.mean(self.t_prev, t)
        if u_now is not None:                                  # excitation: EW sd of the sticks over ~2 s
            u_now = u_now[:2]; w = 1 - math.exp(-dt / 2.0)
            self.u_mu = self.u_mu + w * (u_now - self.u_mu)
            self.u_sd = math.sqrt(max(0.0, (1 - w) * (self.u_sd ** 2 + w * float(((u_now - self.u_mu) ** 2).sum()) / 2)))
        excited = self.u_sd >= EXC_MIN and not freeze
        fv0, fv1, _ = self.fv.step(v, dt)
        y = np.r_[fv1, D0_W * D0, W_K * K0 * math.cos(math.radians(TH0)), W_K * K0 * math.sin(math.radians(TH0))]
        self.warm += 1
        for tau in TAUS:
            u = cmds.mean(self.t_prev - tau, t - tau)
            if u is None:
                continue
            u0, _, u2 = self.fu[tau].step(u[:2], dt)
            if excited and self.warm > 3 * TF_S / dt:          # filters settled after a restart
                H = np.array([[u0[0], -u0[1], -fv0[0], 1.0, 0.0, u2[0], -u2[1]],
                              [u0[1], u0[0], -fv0[1], 0.0, 1.0, u2[1], u2[0]],
                              [0.0, 0.0, D0_W, 0.0, 0.0, 0.0, 0.0],
                              [W_K, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                              [0.0, W_K, 0.0, 0.0, 0.0, 0.0, 0.0]]) * self.SC
                self.bank[tau].update(H, y, lam)
        if excited:
            self.n_exc += 1
        self.v_prev, self.t_prev = v, t
        self.best = min(TAUS, key=lambda tt: self.bank[tt].e2 if self.bank[tt].n else 1e30)

    def tilt_matrix(self, trusted):
        """C (2x2, px per stick unit) for the flow correction: estimated when the planar model is trusted, else the
        derived prior -CT * A at the nominal."""
        if trusted:
            ph = self.bank[self.best].phi * self.SC
            ga, de = ph[5], ph[6]
        else:
            th = math.radians(TH0); ga, de = -CT * K0 * math.cos(th), -CT * K0 * math.sin(th)
        return np.array([[ga, -de], [de, ga]])

    def estimate(self):
        r = self.bank[self.best]
        ph = r.phi * self.SC
        al, be = ph[0], ph[1]
        k = math.hypot(al, be); th = math.degrees(math.atan2(be, al))
        s2 = r.e2 / max(1.0, 2 * min(r.n, MEM_S * 20))        # residual variance per row
        Pk = r.P[:2, :2] * s2 * np.outer(self.SC[:2], self.SC[:2])
        gk = np.array([al, be]) / max(k, 1e-9)
        sdk = math.sqrt(max(0.0, float(gk @ Pk @ gk)))
        r2 = 1 - r.e2 / max(r.y2, 1e-9)
        return {"k": k, "theta": th, "drag": ph[2], "b": (ph[3], ph[4]), "tilt": math.hypot(ph[5], ph[6]),
                "tau": self.best, "sd_k": sdk, "r2": r2, "n_exc": self.n_exc, "u_sd": self.u_sd}


class YawEstimator:
    """Dead zone dz and gain g of the yaw stick: grid over dz, scalar forgetting LS for g each, on
    s F2 psi = g F2 f_dz(u(t - TAU_YAW)),  f_dz(u) = sign(u) max(0, |u| - dz)."""
    def __init__(self):
        n = len(DZ_GRID)
        self.Sxx, self.Sxy, self.Syy = np.zeros(n), np.zeros(n), 1e-9
        self.fx, self.fp, self.psi_prev, self.t_prev, self.warm = SVF(n), SVF(1), None, None, 0
        self.n_out = 0

    def update(self, t, psi, cmds):
        if self.t_prev is None or not 0.01 < t - self.t_prev < 0.25:
            self.psi_prev, self.t_prev, self.warm = psi, t, 0
            self.fx, self.fp = SVF(len(DZ_GRID)), SVF(1)
            return
        dt = t - self.t_prev
        u = cmds.mean(self.t_prev - TAU_YAW, t - TAU_YAW)
        if u is None:
            self.psi_prev, self.t_prev = psi, t; return
        u = float(u[2])
        x = np.sign(u) * np.maximum(0.0, abs(u) - DZ_GRID)
        x0, _, _ = self.fx.step(x, dt)
        _, p1, _ = self.fp.step([psi], dt)
        self.warm += 1
        if self.warm > 3 * TF_S / dt:
            lam = math.exp(-dt / MEM_YAW_S); z = float(p1[0])
            self.Sxx = lam * self.Sxx + x0 ** 2; self.Sxy = lam * self.Sxy + x0 * z
            self.Syy = lam * self.Syy + z ** 2
            if abs(u) > 0:
                self.n_out += 1
        self.psi_prev, self.t_prev = psi, t

    def estimate(self):
        sse = self.Syy - self.Sxy ** 2 / np.maximum(self.Sxx, 1e-9)
        sse = np.where(self.Sxx > 1e-6, sse, np.inf)
        i = int(np.argmin(sse))
        if not np.isfinite(sse[i]):
            return {"dz": None, "g": None, "r2": 0.0, "n": self.n_out, "exc": 0.0}
        return {"dz": float(DZ_GRID[i]), "g": float(self.Sxy[i] / self.Sxx[i]), "r2": float(1 - sse[i] / self.Syy),
                "n": self.n_out, "exc": float(self.Sxx[i])}


class Adapter:
    """Estimators + gain law + bounds + slew + fallback."""
    def __init__(self):
        self.nom = nominal()
        self.cmds, self.pl, self.yw = CmdHistory(), PlanarEstimator(), YawEstimator()
        self.gains, self.t_gain = dict(self.nom), None
        self.est, self.why = {}, {"planar": "start", "yaw": "start"}
        self.psi_prev, self.rate_f, self.turn_until = None, 0.0, -1e9
        self.k_hist, self.chg_t, self.osc_scale, self.osc_t, self.vbuf, self.osc_n = [], None, 1.0, -1e9, [], 0
        self.osc_last = 0.0

    def note_cmd(self, t, roll, pitch, yaw):
        self.cmds.add(t, (roll - 500.0, pitch - 500.0, yaw - 500.0))

    def observe(self, t, v_body, psi):
        if psi is not None and self.psi_prev is not None and 0 < t - self.psi_prev[0] < 0.5:
            rate = (psi - self.psi_prev[1]) / (t - self.psi_prev[0])
            self.rate_f += 0.3 * (rate - self.rate_f)
            if abs(self.rate_f) > TURN_RATE:
                if t >= self.turn_until:
                    self.pl.relearn_push()
                self.turn_until = t + TURN_HOLD_S
        if psi is not None:
            self.psi_prev = (t, psi)
        self.pl.update(t, v_body, self.cmds, freeze=t < self.turn_until)
        if psi is not None:
            self.yw.update(t, psi, self.cmds)

    def targets(self):
        e, y = self.pl.estimate(), self.yw.estimate()
        self.est = {"planar": e, "yaw": y}
        tgt = dict(self.nom)
        why = None
        if e["n_exc"] < N_MIN: why = f"low excitation ({e['n_exc']}/{N_MIN} frames)"
        elif not K_BOX[0] <= e["k"] <= K_BOX[1]: why = f"k {e['k']:.1f} implausible"
        elif abs(e["theta"]) > THETA_BOX: why = f"theta {e['theta']:+.0f} implausible (axes?)"
        elif e["sd_k"] > SD_MAX * e["k"]: why = f"k uncertain (sd {e['sd_k']:.1f})"
        elif e["r2"] < R2_MIN: why = f"model fit poor (R2 {e['r2']:.2f})"
        if why is None:
            s = min(1.0, TAU0 / e["tau"]); r = K0 / e["k"]
            tgt.update(KP=self.nom["KP"] * r * s * s, KV=self.nom["KV"] * r * s, KI=self.nom["KI"] * r * s ** 3,
                       PUSH_ROT_DEG=-e["theta"])
        self.why["planar"] = why or "adaptive"
        ywhy = None
        if y["dz"] is None or y["g"] is None: ywhy = "no yaw data"
        elif y["n"] < YAW_N_MIN: ywhy = f"few yaw frames ({y['n']}/{YAW_N_MIN})"
        elif not G_BOX[0] <= y["g"] <= G_BOX[1]: ywhy = f"yaw gain {y['g']:.2f} implausible"
        elif y["r2"] < 2 * R2_MIN: ywhy = f"yaw fit poor (R2 {y['r2']:.2f})"
        if ywhy is None:
            tgt.update(YAW_MIN=y["dz"] - YAW_MIN_MARGIN, KYAW=self.nom["KYAW"] * G0 / y["g"])
        self.why["yaw"] = ywhy or "adaptive"
        return tgt

    def memory(self, now):
        """Memory grows to MEM_LONG_S while k is stable (the estimate converges); a jump of the short-term residual
        (the drone changed: battery, payload, height) sends it back to MEM_S and re-opens k/theta."""
        r = self.pl.bank[self.pl.best]
        if r.n > 40 and r.es > CHANGE_RATIO * max(r.el, 1e-9):
            self.chg_t = self.chg_t or now
            if now - self.chg_t > 1.0:
                self.pl.mem = MEM_S; self.chg_t = None
                for rr in self.pl.bank.values():
                    rr.P[:2, :2] = np.maximum(rr.P[:2, :2], np.eye(2) * P0 * 0.1); rr.el = rr.es
                self.k_hist = []
                return
        else:
            self.chg_t = None
        e = self.est.get("planar") or {}
        if self.why.get("planar") == "adaptive":
            self.k_hist.append((now, e["k"]))
            while self.k_hist and now - self.k_hist[0][0] > 3.0:
                self.k_hist.pop(0)
            ks = [k for _, k in self.k_hist]
            if len(ks) > 20 and (max(ks) - min(ks)) < STABLE_REL * e["k"]:
                self.pl.mem = min(MEM_LONG_S, self.pl.mem * 1.02)       # grows ~2 %/frame -> 60 s in ~5 s
            elif len(ks) > 20:
                self.pl.mem = max(MEM_S, self.pl.mem * 0.98)

    def osc_guard(self, t, v_corr):
        """Stability rule (cf. de Croon): a self-induced oscillation in the corrected flow only ever LOWERS the loop
        gains (x OSC_CUT per detection, floor OSC_FLOOR): the loop is pushed below its onset and stays there."""
        self.vbuf.append((t, v_corr[0], v_corr[1]))
        while self.vbuf and t - self.vbuf[0][0] > OSC_WIN_S:
            self.vbuf.pop(0)
        if t - self.osc_t < OSC_EVERY_S or len(self.vbuf) < 40 or t - self.vbuf[0][0] < 0.9 * OSC_WIN_S:
            return
        self.osc_t = t
        B = np.array(self.vbuf); tg = np.arange(B[0, 0], B[-1, 0], 0.05)
        vx = np.interp(tg, B[:, 0], B[:, 1]); vy = np.interp(tg, B[:, 0], B[:, 2])
        f = np.fft.rfftfreq(len(tg), 0.05)
        P = np.abs(np.fft.rfft(vx - vx.mean())) ** 2 + np.abs(np.fft.rfft(vy - vy.mean())) ** 2
        tot = P[f > 0.15].sum()
        self.osc_last = float(P[(f > OSC_BAND[0]) & (f < OSC_BAND[1])].sum() / max(tot, 1e-9))
        rms = float(np.hypot((vx - vx.mean()).std(), (vy - vy.mean()).std()))
        if self.osc_last > OSC_RATIO and rms > OSC_VMIN and self.osc_scale > OSC_FLOOR:
            self.osc_scale = max(OSC_FLOOR, self.osc_scale * OSC_CUT); self.osc_n += 1

    def update_gains(self, now):
        self.memory(now)
        tgt = self.targets()
        for n in ("KP", "KV", "KI"):
            tgt[n] *= self.osc_scale
        dt = 0.0 if self.t_gain is None else min(0.5, max(0.0, now - self.t_gain))
        self.t_gain = now
        g = self.gains
        for n in ("KP", "KV", "KI", "KYAW"):
            lo, hi = self.nom[n] * GAIN_LO * (self.osc_scale if n != "KYAW" else 1.0), self.nom[n] * GAIN_HI
            want = min(hi, max(lo, tgt[n]))
            step = SLEW_LOG * dt
            g[n] = math.exp(math.log(g[n]) + max(-step, min(step, math.log(want) - math.log(g[n]))))
        want = max(-ROT_MAX, min(ROT_MAX, tgt["PUSH_ROT_DEG"]))
        g["PUSH_ROT_DEG"] += max(-ROT_SLEW * dt, min(ROT_SLEW * dt, want - g["PUSH_ROT_DEG"]))
        want = max(YAW_MIN_LO, min(YAW_MIN_HI, tgt["YAW_MIN"]))
        g["YAW_MIN"] += max(-20 * dt, min(20 * dt, want - g["YAW_MIN"]))
        return g

    def status(self):
        e = self.est.get("planar") or {}; y = self.est.get("yaw") or {}
        s = (f"adapt k {e.get('k', 0):.1f}±{e.get('sd_k', 0):.1f} th {e.get('theta', 0):+.0f} tau {e.get('tau', 0):.2f} "
             f"R2 {e.get('r2', 0):.2f} [{self.why['planar']}] | yaw dz {y.get('dz')} g "
             f"{(y.get('g') or 0):.2f} [{self.why['yaw']}] | KP {self.gains['KP']:.3f} KV {self.gains['KV']:.3f} "
             f"KI {self.gains['KI']:.3f} rot {self.gains['PUSH_ROT_DEG']:+.0f} ymin {self.gains['YAW_MIN']:.0f} "
             f"kyaw {self.gains['KYAW']:.2f} | mem {self.pl.mem:.0f}s osc {self.osc_last:.2f} x{self.osc_scale:.2f}")
        return s


class AdaptiveTrim(AutoTrim):
    """AutoTrim whose constants come from Adapter (autotrim reads self.gain_override)."""
    def __init__(self, hold):
        self.ad = Adapter()
        super().__init__(hold)
        self.sent_seen, self.t_cpu = False, []

    def reset(self):
        super().reset()
        self.ad = Adapter()                         # every flight learns again from the flown nominal
        self.gain_override = dict(self.ad.gains)
        self._last_flow_t, self._tilt_prev, self._flow_cache = None, None, None
        self.anchor, self._a_t, self._a_off, self._a_psi_off, self._a_bad_t, self.a_n, self.a_err = None, None, None, None, None, 0, None

    def prior(self):
        """What the next flight starts from (takeoff_landing.py / drone_keys --smooth-tl): the learned trim (body
        frame, stick units), the gains in use and the estimator state (k, theta, drag, push b, tilt; yaw dead zone)."""
        import copy
        return {"trim": list(self.trim), "gains": dict(self.gain_override or self.ad.gains),
                "pl": copy.deepcopy((self.ad.pl.bank, self.ad.pl.n_exc, self.ad.pl.best)),
                "yw": copy.deepcopy(self.ad.yw)}

    def apply_prior(self, prior):
        """Call right after start(): begin from the previous flight's trim, gains and estimate, then keep adapting
        (memory back to MEM_S so a changed drone - battery, payload - is re-learned within ~MEM_S s)."""
        import copy
        if not prior:
            return
        self.trim = [max(-autotrim.TRIM_MAX, min(autotrim.TRIM_MAX, x)) for x in prior["trim"]]
        bank, n_exc, best = copy.deepcopy(prior["pl"])
        self.ad.pl.bank, self.ad.pl.n_exc, self.ad.pl.best, self.ad.pl.mem = bank, n_exc, best, MEM_S
        self.ad.yw = copy.deepcopy(prior["yw"])
        self.ad.gains = dict(prior["gains"]); self.gain_override = dict(self.ad.gains)
        self.msg = f"on  (prior: trim {self.trim[0]:+4.0f},{self.trim[1]:+4.0f})"

    def note_sent(self, now, roll, pitch, yaw):
        self.sent_seen = True
        self.ad.note_cmd(now, roll, pitch, 500 + self.yaw_sign_stick * (yaw - 500))   # yaw offset: clockwise +

    def set_anchor(self, pose, h0_cm):
        """pose: {x_cm, y_cm, yaw_deg, t} relative to the /hold reference (drone position in reference-image axes,
        as hold_ctrl uses it; yaw_deg < 0 = clockwise); h0_cm: the height the panel assumed for it (cancels out)."""
        if pose and pose.get("t") != self._a_t and h0_cm:
            self._a_t = pose["t"]; self.anchor = (pose, float(h0_cm))

    def _fuse_anchor(self, now):
        if self.anchor is None or self.last_flow_t is None:         # odometry not started yet
            return
        pose, h0 = self.anchor; self.anchor = None
        if now - pose["t"] > ANCHOR_STALE_S:
            return
        import floor_track
        r, f = self.hold.body(pose["x_cm"], pose["y_cm"])
        pa = np.array([r, f]) * floor_track.F_PX / h0                # px at the reference height = odometry units
        psa = -float(pose.get("yaw_deg", 0.0))
        if self._a_off is None:                                     # first sample: the spot stays where odometry says
            self._a_off = np.array(self.pw) - pa; self._a_psi_off = self.psi - psa
        e = pa + self._a_off - np.array(self.pw)
        self.a_err = float(np.hypot(*e))
        if self.a_err > ANCHOR_GATE_PX:
            self._a_bad_t = self._a_bad_t or now
            if now - self._a_bad_t > ANCHOR_REALIGN_S:                # map restarted elsewhere: align again
                self._a_off = None; self._a_bad_t = None
            return
        self._a_bad_t = None
        if now < self.ad.turn_until:                               # turning: the map pose is least reliable, wait
            return
        d = ANCHOR_K * e; n = float(np.hypot(*d))
        if n > ANCHOR_STEP_PX:
            d *= ANCHOR_STEP_PX / n
        self.pw = [self.pw[0] + d[0], self.pw[1] + d[1]]
        de = autotrim.wrap180(psa + self._a_psi_off - self.psi)
        if abs(de) < ANCHOR_YAW_GATE:                                # a lost / snapped map heading is ignored
            self.psi_base += ANCHOR_YAW_K * de; self.psi += ANCHOR_YAW_K * de
        self.pos = list(self.body_from_room(self.pw[0] / self.h_rel, self.pw[1] / self.h_rel))
        self.a_n += 1

    def corrected_flow(self, flow):
        """Flow with the camera-tilt part removed: frame-to-frame shift = motion + C * (u(t-tau) - u(t_prev-tau)).
        Returns a copy for the hold (the estimator keeps the raw flow: it models the tilt itself)."""
        tau = self.ad.pl.best
        u = self.ad.cmds.mean(flow["t"] - tau - 0.02, flow["t"] - tau + 0.02)
        if u is None:
            return flow, None
        u = np.asarray(u[:2])
        prev, self._tilt_prev = self._tilt_prev, (flow["t"], u)
        if prev is None or not 0.01 < flow["t"] - prev[0] < 0.25:
            return flow, None
        C = self.ad.pl.tilt_matrix(self.ad.why["planar"] == "adaptive")
        dv = C @ (u - prev[1]) / (flow["t"] - prev[0])            # apparent body velocity from the tilt, px/s
        r, f = self.hold.body(flow["vx"], flow["vy"])
        rc, fc = r - dv[0], f - dv[1]
        x, y = self.img_from_body(rc, fc)
        return dict(flow, vx=x, vy=y), (rc, fc)

    def step(self, now, flow):
        if not self.on:
            return super().step(now, flow)
        c0 = time.perf_counter()
        new = bool(flow and flow.get("ok") and flow.get("vx") is not None and flow["t"] != self._last_flow_t
                   and now - flow["t"] < autotrim.STALE_S)
        fl, vc = (self.corrected_flow(flow) if new else (flow, None))
        if new and fl is not flow:
            self._flow_cache = (flow["t"], fl)
        elif flow and getattr(self, "_flow_cache", None) and self._flow_cache[0] == flow.get("t"):
            fl = self._flow_cache[1]                                 # same frame again: same correction
        self._fuse_anchor(now)
        t_pre = time.perf_counter() - c0
        out = super().step(now, fl)
        if out is None:
            return None
        c0 = time.perf_counter()
        if not self.sent_seen:
            self.ad.note_cmd(now, out[0], out[1], 500 + self.yaw_sign_stick * (out[2] - 500))
        if new:
            self._last_flow_t = flow["t"]
            v = self.hold.body(flow["vx"], flow["vy"])
            self.ad.observe(flow["t"], v, self.psi if "rot_deg" in flow else None)
            if vc is not None:
                self.ad.osc_guard(flow["t"], vc)
            self.gain_override = dict(self.ad.update_gains(now))
        self.t_cpu.append(t_pre + time.perf_counter() - c0)
        if len(self.t_cpu) > 2000:
            del self.t_cpu[:1000]
        self.msg += "  | " + self.ad.status() + (f" | anchor n {self.a_n} err {self.a_err:.0f}px" if self.a_n else " | no anchor")
        return out


# ------------------------------------------------------------------ selftest
def plant_run(k=11.7, theta=-12.0, drag=0.4, tau=0.15, b=(0.0, 300.0), dz=70.0, g=0.375, secs=40.0, seed=0,
              k_change=None, noise=40.0, fps=20.0, yaw_from=None):
    """Open-loop synthetic plant with random stick steps (yaw steps only after yaw_from s, default 60 % of the run,
    since the planar estimator pauses while turning): returns the Adapter and the per-frame CPU time."""
    yaw_from = 0.6 * secs if yaw_from is None else yaw_from
    rng = np.random.default_rng(seed)
    ad = Adapter()
    dt = 0.005; v = np.zeros(2); psi = 0.0; t = 0.0; u = np.zeros(3); hist = []; nxt_u = 0.0; nxt_f = 0.0
    cpu = []
    th = math.radians(theta)
    while t < secs:
        if t >= nxt_u:
            u = np.array([rng.uniform(-60, 60), rng.uniform(-60, 60), rng.choice([0, 0, 60, 90, 150, -150, -80]) if t >= yaw_from else 0.0])
            nxt_u = t + rng.uniform(0.3, 1.0)
            ad.note_cmd(t, *(500 + u))
        hist.append((t, u.copy()))
        kk = k if not k_change or t < k_change[0] else k * k_change[1]
        ud = hist[max(0, len(hist) - 1 - int(round(tau / dt)))][1]
        A = kk * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        v = v + dt * (A @ ud[:2] - drag * v + np.asarray(b))
        uy = ud[2]; psi += dt * g * math.copysign(max(0.0, abs(uy) - dz), uy)
        t += dt
        if t >= nxt_f:
            nxt_f = t + 1 / fps * rng.uniform(0.8, 1.2)
            c0 = time.perf_counter()
            ad.observe(t, v + rng.normal(0, noise, 2), psi + rng.normal(0, 0.5))
            ad.update_gains(t)
            cpu.append(time.perf_counter() - c0)
    return ad, cpu


def selftest():
    ad, cpu = plant_run(secs=60.0)
    e, y = ad.est["planar"], ad.est["yaw"]
    print(ad.status()); print(f"CPU per flow frame: median {1e3 * np.median(cpu):.2f} ms, max {1e3 * max(cpu):.2f} ms")
    assert abs(e["k"] - 11.7) / 11.7 < 0.2 and abs(e["theta"] + 12) < 10, e
    assert abs(y["dz"] - 70) <= 15 and abs(y["g"] - 0.375) < 0.12, y
    assert ad.why["planar"] == "adaptive" and ad.why["yaw"] == "adaptive", ad.why
    ad2, _ = plant_run(k_change=(25.0, 0.6), secs=50.0, yaw_from=1e9)
    e2 = ad2.est["planar"]; print("k x0.6 at 25 s ->", ad2.status())
    assert abs(e2["k"] - 7.0) / 7.0 < 0.3, e2             # the anchor to K0 pulls it up a little (by design)
    ad3, _ = plant_run(secs=2.0)
    assert ad3.why["planar"] != "adaptive" and all(abs(ad3.gains[n] - ad3.nom[n]) < 1e-9 for n in NAMES), (ad3.why, ad3.gains)   # fallback at start
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
