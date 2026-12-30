"""Model-based front-camera take-off (default OFF: cautious.FT_ON).

Purpose : while the belly camera is blind (first ~1.5 s after T), estimate the forward speed from the FRONT camera and
          brake it with pitch. No push constant: per flight the depth model gives Z0 (distance ahead, on the ground);
          during the climb the image scale s of the wall ahead gives Z = Z0 / s and v_fwd = Z * d(ln s)/dt.
          The brake gain comes from the drone model: G = 500 / (K_NOM * FT_TAU) stick units per m/s.
Inputs  : front grey frames (t_capture, 480x640); Z0 from z0_from_depth(bgr, depth_fn) or the sim's truth.
Outputs : FrontTakeoff.v (m/s, forward +), .u (pitch brake units >= 0), .ok (tracking alive), .msg.
Run     : python3 front_takeoff.py --selftest
Numbers : K_NOM 6.4 m/s^2 per full stick (U, shared with the hold/sim model), FT_TAU 0.5 s (chosen, D stability
          argument), FT_CAP 220 units (half the hold limit, chosen), Z0 range 0.5-8 m (U), rate window 0.3 s (U).
"""
import math
import numpy as np

K_NOM = 6.4
FT_TAU, FT_CAP, FT_WIN = 0.5, 220.0, 0.3
FT_ZMIN, FT_ZMAX, FT_INL_MIN, FT_LOST_N = 0.5, 8.0, 15, 3
FT_PUSH_WIN, FT_DELAY = 0.6, 0.17      # s: push-estimate window before the switch; stick -> drone delay (sim value; live U)
G_FT = 500.0 / (K_NOM * FT_TAU)          # 156 units per m/s


def z0_from_depth(bgr, depth_fn, flipped=True):
    """Median metric depth at ORB keypoints in the centre half of the front picture; None if unusable. flipped: the
    picture is upside down (the normal state after a camera switch) -> turned upright before the depth model."""
    import cv2
    if flipped:
        bgr = np.ascontiguousarray(bgr[::-1, ::-1])
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    kp = cv2.ORB_create(800).detect(g, None)
    pts = [(int(k.pt[0]), int(k.pt[1])) for k in kp if w / 4 <= k.pt[0] < 3 * w / 4 and h / 4 <= k.pt[1] < 3 * h / 4]
    if len(pts) < FT_INL_MIN:
        return None
    D = depth_fn(bgr)
    z = float(np.median([D[y, x] for x, y in pts]))
    return z if FT_ZMIN <= z <= FT_ZMAX else None


class FrontTakeoff:
    def __init__(self, z0, pair_fn=None):
        if pair_fn is None:
            from front_looming import pair as pair_fn
        self.z0, self.pair = float(z0), pair_fn
        self.prev, self.lns, self.hist, self.lost = None, 0.0, [], 0
        self.v, self.u, self.ok, self.msg = None, 0.0, True, ""
        self.n_reacq = 0                  # re-acquisitions after a loss (lift-off blur)
        self.vlog, self.ulog = [], []     # (t at the fit centre, v) per frame; (t, brake sent) per tick (cautious._ft)

    def step(self, t, gray):
        """One front frame. Returns the brake u (units, >= 0)."""
        if not self.ok:                            # lost (lift-off blur) -> try again on every new frame
            r = self.pair(self.prev, gray) if self.prev is not None else None
            self.prev = gray
            if r is None or r[3] < FT_INL_MIN:
                return 0.0
            # two consecutive frames match again: restart the rate fit from here. The scale across the blur is
            # unknown, so Z keeps its last value z0/exp(lns) (error ~ distance moved in the blur / Z, D).
            self.ok, self.lost, self.n_reacq = True, 0, self.n_reacq + 1
            self.lns += math.log(r[0]); self.hist = []
            self.msg = f"front tracking re-acquired ({self.n_reacq})"
        elif self.prev is not None:
            r = self.pair(self.prev, gray)
            if r is None or r[3] < FT_INL_MIN:
                self.lost += 1
                if self.lost >= FT_LOST_N:
                    self.ok, self.u, self.msg = False, 0.0, "front tracking lost"
                    self.prev, self.hist = gray, []
                return self.u                      # keep the last brake until lost (caller decays it after)
            self.lost = 0
            self.lns += math.log(r[0])
        self.prev = gray
        self.hist.append((t, self.lns))
        self.hist = [h for h in self.hist if h[0] >= t - FT_WIN - 1e-9]
        if len(self.hist) >= 4:
            T = np.array([h[0] for h in self.hist]); L = np.array([h[1] for h in self.hist])
            rate = float(np.polyfit(T - T[0], L, 1)[0])
            z = self.z0 / math.exp(float(L.mean()))     # Z at the fit's centre (rate there; v is ~FT_WIN/2 old)
            self.v = z * rate
            self.vlog.append((t - FT_WIN / 2, self.v))
            self.u = min(FT_CAP, G_FT * max(self.v, 0.0))
            self.msg = f"front Z {z:.2f} m v {self.v:+.2f} m/s brake {self.u:.0f}"
        return self.u


    def push_estimate(self, t_end, drag, k_nom):
        """Per-flight forward push (m/s^2) over the last FT_PUSH_WIN s before t_end, from the drone model
        dv/dt = a - drag v - k_nom u / 500 (u = brake sent FT_DELAY earlier). Returns (a, se_of_slope) or None."""
        V = [(t, v) for t, v in self.vlog if t_end - FT_PUSH_WIN <= t <= t_end]
        if len(V) < 5 or not self.ulog:
            return None
        T = np.array([x[0] for x in V]); Vv = np.array([x[1] for x in V])
        A = np.vstack([T - T.mean(), np.ones_like(T)]).T
        coef, res, *_ = np.linalg.lstsq(A, Vv, rcond=None)
        r = Vv - A @ coef
        se = float(np.sqrt((r @ r) / max(1, len(V) - 2) / max(1e-12, ((T - T.mean()) ** 2).sum())))
        ut = np.array([x[0] for x in self.ulog]); uu = np.array([x[1] for x in self.ulog])
        ua = [float(uu[ut <= t - FT_DELAY][-1]) if (ut <= t - FT_DELAY).any() else 0.0 for t in T]
        a = float(coef[0] + drag * Vv.mean() + k_nom * np.mean(ua) / 500.0)
        return a, se


def selftest():
    # synthetic: a wall at Z0 = 3 m approached at 1 m/s -> scale ratio per frame known; fake pair_fn returns it
    seq = {}
    def fake_pair(a, b):
        return seq[b] / seq[a], 0.0, 0.0, 100
    ft = FrontTakeoff(3.0, fake_pair)
    for i in range(20):
        t = i * 0.04; z = 3.0 - 1.0 * t
        seq[i] = 3.0 / z
        ft.step(t, i)
    assert abs(ft.v - 1.0) < 0.05, ft.v
    assert abs(ft.u - min(FT_CAP, G_FT * ft.v)) < 1e-6
    ft2 = FrontTakeoff(3.0, lambda a, b: None)
    for i in range(5):
        ft2.step(i * 0.04, i)
    assert not ft2.ok and ft2.u == 0.0
    # re-acquire: good frames, a blur (no match) for 5 frames, then good frames again -> ok and v recovered
    seq3 = {}; bad = set(range(10, 15))
    def pair3(a, b):
        return None if (a in bad or b in bad) else (seq3[b] / seq3[a], 0.0, 0.0, 100)
    ft3 = FrontTakeoff(3.0, pair3)
    for i in range(35):
        t = i * 0.04; seq3[i] = 3.0 / (3.0 - 0.8 * t); ft3.step(t, i)
    assert ft3.ok and ft3.n_reacq == 1 and abs(ft3.v - 0.8) < 0.15, (ft3.ok, ft3.n_reacq, ft3.v)
    assert abs(G_FT - 156.25) < 1e-9
    # push estimate: model drone dv/dt = a - d v - k u/500 with a known brake, frames every 0.04 s -> recovers a
    ft3, v, a, d, k = FrontTakeoff(3.0, None or (lambda x, y: None)), 0.0, 1.0, 0.6, 6.4
    for i in range(400):
        t = i * 0.005; u = 60.0 if t > 0.3 else 0.0
        ft3.ulog.append((t, u)); ud = 60.0 if t - FT_DELAY > 0.3 else 0.0
        v += (a - d * v - k * ud / 500) * 0.005
        if i % 8 == 0:
            ft3.vlog.append((t, v))
    est, se = ft3.push_estimate(2.0, d, k)
    assert abs(est - a) < 0.02 and se < 0.01, (est, se)
    print("front_takeoff selftest OK: v", round(ft.v, 3), "u", round(ft.u, 1))


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
