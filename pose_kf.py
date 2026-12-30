#!/usr/bin/env python3
"""pose_kf.py - one Kalman filter for the hold: position, speed and the steady push, per room axis.

Purpose : the hold used two home-made pieces: a fixed-gain pull of the flow odometry toward the panel's floor-map
          pose (adapt.ANCHOR_K 0.10, step cap 12 px) and a separate extended state observer for the push
          (cautious ESO). The literature form is one filter that fuses a speed sensor and a position sensor with a
          disturbance state (Santamaria-Navarro et al. IROS 2015, doi:10.1109/IROS.2015.7353621: a plain filter is
          enough; estimator + disturbance observer as one design: Shi 2026, doi:10.47297/wspciwsp2516-252749.20261004).
Model   : per axis x = [p, v, f]; v' = a_in + f, a_in = h * b0 * u(t - tau) (known command, delayed); f random walk.
          p' = v. Drag is left in f (D; at the hold v ~ 0).
Sensors : floor flow -> speed (H = [0 1 0]); floor-map pose -> position (H = [1 0 0]), DELAYED: its innovation is taken
          against the filter's own position at the pose's time stamp (Larsen et al. CDC 1998,
          doi:10.1109/CDC.1998.760833), and the stored history is shifted by every correction so a later pose is not
          counted twice. A pose with a 2-axis Mahalanobis distance^2 > GATE (chi^2 2 dof 99.9 %) is refused.
Noise   : each sensor's variance is learned online from its own innovations, covariance matching
          R = mean(nu^2) - H P H' (Mehra, IEEE TAC 1970, doi:10.1109/TAC.1970.1099422), pooled over both axes,
          floored. Process noise follows the learned flow noise, so the bandwidths stay fixed while the noise changes:
          push  q_f = W_PUSH^4 * r_v * T,  speed q_a = W_VEL^2 * r_v * T  (T = flow frame interval, learned).
          W_PUSH 1.5 rad/s (D: an ESO at 2 rad/s overshot 2.6x in pitch in flight), W_VEL 6 rad/s (D). Nothing is carried
          between flights: a new filter starts at every lock.
Inputs  : predict(t, a_in[2]); update_v(t, v[2]); update_p(t_meas, z[2]) -- all in room-frame odometry units
          (px at the run's first height), seconds.
Outputs : .p, .v, .f (2-vectors), .r_v, .r_p, .n_rej, status().
Run     : python3 pose_kf.py --selftest   (seconds; synthetic plant, constant push, delayed noisy map pose)
"""
import math, sys
import numpy as np

W_PUSH, W_VEL = 1.5, 6.0          # rad/s (D, see header)
GATE = 13.8                       # chi^2, 2 dof, 99.9 %
R_EMA = 1 / 60.0                  # innovation averaging (~60 samples)
R_V0, R_P0 = 40.0 ** 2, 20.0 ** 2 # starting variances (px/s)^2, px^2: flight flow sd ~40 px/s, anchor err median ~20 px (M)
R_V_MIN, R_P_MIN = 4.0, 1.0       # floors
F_SD0 = 1500.0                    # px/s^2 starting push sd (TRIM_MAX 160 x b0 ~13 ~ 2100 at the limit, D)
HIST_S = 1.5                      # s of position history kept for delayed poses


class PoseKF:
    def __init__(self, t, p, v):
        self.t = float(t)
        self.x = [np.array([p[i], v[i], 0.0], float) for i in range(2)]
        self.P = [np.diag([R_P0, R_V0, F_SD0 ** 2]) for _ in range(2)]
        self.r_v, self.r_p, self.T = R_V0, R_P0, 0.05
        self.hist = [(self.t, np.array(p, float))]
        self.n_rej = self.n_p = 0
        self.last_nu_p = 0.0

    p = property(lambda s: np.array([s.x[0][0], s.x[1][0]]))
    v = property(lambda s: np.array([s.x[0][1], s.x[1][1]]))
    f = property(lambda s: np.array([s.x[0][2], s.x[1][2]]))

    def predict(self, t, a_in):
        dt = float(t) - self.t
        if dt <= 0:
            return
        dt = min(dt, 0.25)
        self.T += 0.05 * (dt - self.T)
        A = np.array([[1, dt, 0.5 * dt * dt], [0, 1, dt], [0, 0, 1]])
        B = np.array([0.5 * dt * dt, dt, 0.0])
        qf = W_PUSH ** 4 * self.r_v * self.T
        qa = W_VEL ** 2 * self.r_v * self.T
        Q = qf * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6], [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                           [dt ** 3 / 6, dt ** 2 / 2, dt]]) \
            + qa * np.array([[dt ** 3 / 3, dt ** 2 / 2, 0], [dt ** 2 / 2, dt, 0], [0, 0, 0]])
        for i in range(2):
            self.x[i] = A @ self.x[i] + B * float(a_in[i])
            self.P[i] = A @ self.P[i] @ A.T + Q
        self.t = float(t)
        self.hist.append((self.t, self.p))
        while self.hist and self.hist[0][0] < self.t - HIST_S:
            self.hist.pop(0)

    def _update(self, i, h, nu, r):
        S = float(h @ self.P[i] @ h) + r
        K = self.P[i] @ h / S
        self.x[i] = self.x[i] + K * nu
        self.P[i] = (np.eye(3) - np.outer(K, h)) @ self.P[i]
        return K

    def update_v(self, z):
        h = np.array([0.0, 1.0, 0.0])
        m = 0.0
        for i in range(2):
            nu = float(z[i]) - self.x[i][1]
            m += nu * nu - float(h @ self.P[i] @ h)
            self._update(i, h, nu, self.r_v)
        self.r_v = max(R_V_MIN, self.r_v + R_EMA * (m / 2 - self.r_v))

    def _p_at(self, t):
        hs = self.hist
        if not hs or t >= hs[-1][0]:
            return self.p
        if t <= hs[0][0]:
            return hs[0][1]
        for (t0, p0), (t1, p1) in zip(hs, hs[1:]):
            if t0 <= t <= t1:
                return p0 + (p1 - p0) * (t - t0) / max(t1 - t0, 1e-9)
        return self.p

    def update_p(self, t_meas, z, r=None):
        """Delayed floor-map position. Returns True if used, False if gated out. r (px^2) = a second position sensor
        with its own fixed variance (front anchor): used, but the floor-map noise r_p is not learned from it."""
        h = np.array([1.0, 0.0, 0.0])
        nu = np.asarray(z, float) - self._p_at(float(t_meas))
        if r is not None:
            S = [float(h @ self.P[i] @ h) + r for i in range(2)]
            if sum(n * n / s for n, s in zip(nu, S)) > GATE:
                return False
            p0 = self.p
            for i in range(2):
                self._update(i, h, float(nu[i]), r)
            dp = self.p - p0
            self.hist = [(t, q + dp) for t, q in self.hist]
            self.n_anchor = getattr(self, "n_anchor", 0) + 1
            return True
        S = [float(h @ self.P[i] @ h) + self.r_p for i in range(2)]
        self.last_nu_p = float(np.hypot(*nu))
        if sum(n * n / s for n, s in zip(nu, S)) > GATE:
            self.n_rej += 1
            return False
        m = sum(n * n - (s - self.r_p) for n, s in zip(nu, S))
        p0 = self.p
        for i in range(2):
            self._update(i, h, float(nu[i]), self.r_p)
        dp = self.p - p0
        self.hist = [(t, q + dp) for t, q in self.hist]           # history follows the correction (no double count)
        self.r_p = max(R_P_MIN, self.r_p + R_EMA * 4 * (m / 2 - self.r_p))   # poses are rarer: faster average
        self.n_p += 1
        return True

    def status(self):
        return (f"PKF f {self.f[0]:+.0f},{self.f[1]:+.0f} sdv {math.sqrt(self.r_v):.0f} sdp {math.sqrt(self.r_p):.0f}"
                f" map {self.n_p} rej {self.n_rej} nu {self.last_nu_p:.0f}")


def _plant(secs=20.0, push=(300.0, -800.0), b0=12.0, tau=0.17, drag=0.48, sd_v=40.0, sd_p=15.0, map_dt=0.1,
           map_delay=0.3, seed=0, use_map=True, outlier_every=0):
    """Closed loop on a synthetic plant: PD on the filter's position/speed + trim = -f/b0. Returns dict."""
    rng = np.random.default_rng(seed)
    dt, fdt = 0.005, 0.05
    p = np.array([60.0, -40.0]); v = np.array([200.0, -300.0]); t = 0.0
    hist_u, hist_p = [(0.0, np.zeros(2))], []
    kf = None; u = np.zeros(2); nf = 0.0; nm = 0.0; errs = []; fests = []; trims = []
    KP, KV = 0.11, 0.12; k_out = 0
    while t < secs:
        ud = next((uu for tt, uu in reversed(hist_u) if tt <= t - tau), np.zeros(2))
        v = v + dt * (b0 * ud + np.asarray(push) - drag * v); p = p + dt * v; t += dt
        hist_p.append((t, p.copy()))
        if t >= nf:
            nf = t + fdt
            zv = v + rng.normal(0, sd_v, 2)
            if kf is None:
                kf = PoseKF(t, np.zeros(2) + p, zv)
            ua = next((uu for tt, uu in reversed(hist_u) if tt <= t - tau), np.zeros(2))
            kf.predict(t, b0 * ua)
            kf.update_v(zv)
            if use_map and t >= nm and t > map_delay:
                nm = t + map_dt; tm = t - map_delay
                pm = next(pp for tt, pp in reversed(hist_p) if tt <= tm)
                z = pm + rng.normal(0, sd_p, 2)
                k_out += 1
                if outlier_every and k_out % outlier_every == 0:
                    z = z + 400.0
                kf.update_p(tm, z)
            trim = np.clip(-kf.f / b0, -160, 160)
            u = np.clip(trim - KP * kf.p - KV * kf.v, -220, 220)
            hist_u.append((t, u.copy())); hist_u = hist_u[-200:]
            if t > 5.0:
                errs.append(np.hypot(*(kf.p - p))); fests.append(kf.f.copy())
            trims.append(trim.copy())
    trims = np.array(trims)
    fin = trims[-20:].mean(0)
    over = max(np.max(np.abs(trims[:, i])) / max(abs(fin[i]), 1e-6) for i in range(2))
    return dict(est_rms=float(np.sqrt(np.mean(np.square(errs)))), f_est=np.mean(fests[-40:], 0),
                true_off=float(np.hypot(*p)), over=over, kf=kf)


def selftest():
    r = _plant()
    fe = r["f_est"]; push = np.array([300.0, -800.0]); drag_v = 0.0
    print(f"push est {fe.round(0)} vs {push}; estimate rms {r['est_rms']:.1f} px (map sd 15); true offset at end "
          f"{r['true_off']:.1f} px; trim overshoot x{r['over']:.2f}; {r['kf'].status()}")
    assert np.all(np.abs(fe - push) <= 0.2 * np.abs(push) + 30), fe
    assert r["est_rms"] < 2 * 15, r["est_rms"]
    r2 = _plant(outlier_every=7, seed=1)
    print(f"with an outlier every 7th pose: rms {r2['est_rms']:.1f} px, rejected {r2['kf'].n_rej}")
    assert r2["est_rms"] < 2 * 15 and r2["kf"].n_rej >= 0.8 * (r2["kf"].n_rej + r2["kf"].n_p) / 7, r2["kf"].status()
    r3 = _plant(use_map=False, seed=2)
    print(f"no map (flow only): estimate rms {r3['est_rms']:.1f} px (drifts: expected larger)")
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
