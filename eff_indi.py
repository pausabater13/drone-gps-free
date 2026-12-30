#!/usr/bin/env python3
"""eff_indi.py - learns the stick -> motion matrix G online (gain, rotation AND sign), so the hold does not assume them
(flight K-2; the model should be agnostic to them).

Purpose : the hold assumed body acceleration = b0 * R(-PUSH_ROT) * stick, with b0 a prior and the sign from the camera
          config. Adaptive INDI estimates the control effectiveness online and needs only a coarse prior (Smeur, Chu,
          de Croon, JGCD 2016, doi:10.2514/1.G001490). With 20 Hz flow (not a 512 Hz IMU) the second differences INDI
          uses are too noisy, so the same quantity is fitted in the integrated form: per flow frame
              dv = (G s(t - tau) + f) dt + noise,
          with dv the body flow-velocity change, s the SENT stick offsets (stick space, 2) and f the push (2).
Method  : Kalman filter on the parameters (= RLS with a random-walk drift instead of a forgetting factor): Theta (3 x 2)
          = [G^T ; f^T], regressor phi = [s_roll dt, s_pitch dt, dt], both rows share phi and P. Measurement noise
          2 * r_v (two noisy velocities; r_v learned by pose_kf). Prior G0 = the old assumed map, sd = 1.0 x |G0| per
          entry (a reversed sign is 2 sd away: learnable from a few strong frames), f sd 1500 px/s^2.
          Drift: G entries 5 %/s of |G0| (D), f 300 px/s^2/sqrt(s) (D).
Use     : command(a_des) = G^-1 a_des clipped to the physical stick range S_MAX (G^-1 limited when G is near singular);
          a_body(s) = G s for the position filter.
Inputs  : step(dt, dv[2], s_delayed[2], r_v); outputs .G (2x2), .f, .trace_rel(G0), .gain().
Run     : python3 eff_indi.py --selftest   (seconds: true G rotated 0 / 40 / 180 deg; catch from 800 px/s)
"""
import math, sys
import numpy as np

S_MAX = 490.0                     # physical stick range is +-500 around 500 (drone_keys.byte); 10 units margin
G_SD_REL, F_SD0 = 1.0, 1500.0
Q_G_REL, Q_F = 0.05, 300.0        # per sqrt(s) (D)


def rot(deg):
    a = math.radians(deg); return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


class EffRLS:
    def __init__(self, G0):
        self.G0 = np.array(G0, float)
        g = np.linalg.norm(self.G0, 2)
        self.Th = np.vstack([self.G0.T, np.zeros((1, 2))])          # rows: G[:,0]^T? no: Th[:, i] = [G[i,0], G[i,1], f_i]
        self.Th[:2, :] = self.G0.T
        self.P = np.diag([(G_SD_REL * g) ** 2] * 2 + [F_SD0 ** 2])
        self.qg = (Q_G_REL * g) ** 2; self.n = 0

    @property
    def G(self):
        return self.Th[:2, :].T

    @property
    def f(self):
        return self.Th[2, :]

    def step(self, dt, dv, s, r_v):
        if dt <= 0:
            return
        self.P = self.P + np.diag([self.qg * dt, self.qg * dt, Q_F ** 2 * dt])
        phi = np.array([s[0] * dt, s[1] * dt, dt])
        R = 2.0 * r_v
        S = float(phi @ self.P @ phi) + R
        K = self.P @ phi / S
        e = np.asarray(dv, float) - phi @ self.Th                   # (2,)
        self.Th = self.Th + np.outer(K, e)
        self.P = self.P - np.outer(K, phi @ self.P)
        self.n += 1

    def gain(self):
        return float(np.sqrt(abs(np.linalg.det(self.G))))

    def trace_rel(self):
        """> 0: same direction as the prior map, < 0: reversed (rotation > 90 deg)."""
        return float(np.trace(np.linalg.solve(self.G0, self.G)))

    def angle_rel(self):
        M = np.linalg.solve(self.G0, self.G)
        return math.degrees(math.atan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]))

    def command(self, a_des):
        G = self.G
        smin = np.linalg.svd(G, compute_uv=False)[-1]
        if smin < 0.1 * np.linalg.norm(self.G0, 2):               # near singular: invert the prior-sized part only
            U, sv, Vt = np.linalg.svd(G); sv = np.maximum(sv, 0.1 * np.linalg.norm(self.G0, 2)); G = U @ np.diag(sv) @ Vt
        s = np.linalg.solve(G, np.asarray(a_des, float))
        n = float(np.max(np.abs(s)))
        return s * (S_MAX / n) if n > S_MAX else s

    def status(self):
        return f"G gain {self.gain():.1f} rot {self.angle_rel():+.0f} tr {self.trace_rel():+.2f} n {self.n}"


def _plant(true_rot=0.0, secs=10.0, seed=0, use=True, k_true=1.0):
    import pose_kf
    rng = np.random.default_rng(seed)
    b0 = 13.8; G0 = b0 * np.eye(2); Gt = k_true * b0 * rot(true_rot)
    push = np.array([0.0, 900.0]); drag, tau, dt, fdt = 0.48, 0.17, 0.005, 0.05
    p = np.zeros(2); v = np.array([0.0, 800.0]); t = 0.0; hs = [(0.0, np.zeros(2))]
    E = EffRLS(G0); kf = None; nf = 0.0; vprev = None; tprev = None; out = np.zeros(2)
    KP, KV, LIM, SLEW = 0.11, 0.12, 490.0, 300.0
    g15 = None; pmax = 0.0; plast = []
    while t < secs:
        s_d = next((s for tt, s in reversed(hs) if tt <= t - tau), np.zeros(2))
        v = v + dt * (Gt @ s_d + push - drag * v); p = p + dt * v; t += dt
        pmax = max(pmax, np.hypot(*p))
        if t >= nf:
            nf = t + fdt
            zv = v + rng.normal(0, 60.0, 2)
            if kf is None:
                kf = pose_kf.PoseKF(t, p.copy(), zv)
            sd2 = next((s for tt, s in reversed(hs) if tt <= t - tau), np.zeros(2))
            Gm = E.G if use else G0
            kf.predict(t, Gm @ sd2); kf.update_v(zv)
            if vprev is not None and use:
                E.step(t - tprev, zv - vprev, next((s for tt, s in reversed(hs) if tt <= tprev - tau + 0.5 * (t - tprev)), np.zeros(2)), kf.r_v)
            vprev, tprev = zv, t
            a_des = b0 * (np.clip((-kf.f / b0) - KP * kf.p - KV * kf.v, -LIM, LIM))
            s_cmd = E.command(a_des) if use else np.clip(a_des / b0, -220, 220)
            out = out + np.clip(s_cmd - out, -SLEW * fdt, SLEW * fdt)
            hs.append((t, out.copy())); hs = hs[-100:]
            if g15 is None and t >= 2.0 + 1.5:
                g15 = np.linalg.norm(E.G - Gt) / np.linalg.norm(Gt)
            if t > secs - 3:
                plast.append(np.hypot(*p))
    return dict(g_err=g15, pmax=pmax, p_end=float(np.mean(plast)), E=E)


def selftest():
    ok = True
    for r in (0.0, 40.0, 180.0):
        a = _plant(true_rot=r)
        b = _plant(true_rot=r, use=False)
        print(f"true rot {r:+4.0f}: learned {a['E'].status()}; G error at 1.5 s {a['g_err']:.2f}; max off {a['pmax']:.0f} px, "
              f"last 3 s {a['p_end']:.0f} px  | fixed map: max {b['pmax']:.0f}, last 3 s {b['p_end']:.0f} px")
        ok &= a["g_err"] <= 0.2 and a["p_end"] < 100
    a = _plant(k_true=0.5); print(f"stick half as strong: {a['E'].status()}; last 3 s {a['p_end']:.0f} px")
    print("selftest", "OK" if ok else "FAILED (check: G within 20 % at 1.5 s and no runaway, all three)")
    return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    else:
        print(__doc__)
