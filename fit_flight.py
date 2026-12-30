#!/usr/bin/env python3
"""fit_flight.py - fit a small physical model of the drone's horizontal response to a recorded flight.

Purpose : the hold (autotrim.py) circled in free flight. The sticks it sent and the floor motion
          it measured are both in the black box, so the drone's real response can be fitted from them without a
          new flight. Model, per flight, in BODY axes (right, forward), velocities in camera px/s:
              dv/dt = k * Rot(theta) * u(t - tau) - d * v + b
          u = (roll - 500, pitch - 500) stick offsets; k = px/s^2 per stick unit; theta = how far the real push
          direction is rotated from the one hold_config assumes (0 = axes right; + = counter-clockwise seen from
          above); d = drag 1/s; tau = delay s; b = constant wind/trim push (px/s^2, per flight).
          v is simulated from the first measured velocity using the RECORDED sticks (open loop) and compared with
          the measured flow velocity, so the fit is not fooled by the loop (u computed from v) as a direct
          regression is.
Inputs  : logs/<session>/flow.csv + commands_keys.csv, time window; hold_config.json (axes).
Outputs : best (k, theta, d, tau, b) and the velocity fit error; --test applies a fitted model to another flight.
Run     : python3 fit_flight.py logs/<session>_flight HH:MM:SS.s HH:MM:SS.s
          python3 fit_flight.py --test "k,theta,d,tau" logs/<session> HH:MM:SS.s HH:MM:SS.s [--u-scale 0.5]
"""
import csv, datetime as dt, math, sys
import numpy as np
from scipy.optimize import least_squares
from hold_ctrl import Hold

DT = 0.02


def load(sess, a, b):
    day = dt.date.fromtimestamp(float(next(csv.DictReader(open(sess + "/flow.csv")))["t"]))
    def ts(s):
        hh, mm, ss = s.split(":"); sec = float(ss)
        return dt.datetime.combine(day, dt.time(int(hh), int(mm), int(sec), int((sec % 1) * 1e6))).timestamp()
    t0, t1 = ts(a), ts(b)
    h = Hold()
    F = [r for r in csv.DictReader(open(sess + "/flow.csv"))
         if r["ok"] == "True" and r["vx"] not in ("", "None") and t0 <= float(r["t"]) <= t1]
    ft = np.array([float(r["t"]) for r in F]) - t0
    V = np.array([h.body(float(r["vx"]), float(r["vy"])) for r in F])
    C = list(csv.DictReader(open(sess + "/commands_keys.csv")))
    ct = np.array([float(r["t"]) for r in C]) - t0
    U = np.array([[float(r["roll"]) - 500, float(r["pitch"]) - 500] for r in C])
    return ft, V, ct, U, t1 - t0


def simulate(p, ft, V, ct, U, T, u_scale=1.0):
    k, th, d, tau, bx, by = p
    c, s = math.cos(th), math.sin(th)
    tg = np.arange(0, T, DT)
    ux = np.interp(tg - tau, ct, U[:, 0]) * u_scale; uy = np.interp(tg - tau, ct, U[:, 1]) * u_scale
    v = np.zeros((len(tg), 2)); v[0] = V[0] if len(V) else 0
    i0 = np.searchsorted(tg, ft[0]) if len(ft) else 0
    v[:i0 + 1] = V[0]
    for i in range(i0, len(tg) - 1):
        ax = k * (c * ux[i] - s * uy[i]) - d * v[i, 0] + bx
        ay = k * (s * ux[i] + c * uy[i]) - d * v[i, 1] + by
        v[i + 1] = v[i] + DT * np.array([ax, ay])
    return np.c_[np.interp(ft, tg, v[:, 0]), np.interp(ft, tg, v[:, 1])]


def fit(sess, a, b):
    ft, V, ct, U, T = load(sess, a, b)
    best = None
    for th0 in np.radians([-120, -60, 0, 60, 120, 180]):
        for tau0 in (0.1, 0.3):
            r = least_squares(lambda p: (simulate(p, ft, V, ct, U, T) - V).ravel(),
                              [5.0, th0, 1.0, tau0, 0, 0],
                              bounds=([0.1, -4, 0.0, 0.0, -2000, -2000], [100, 4, 10, 0.8, 2000, 2000]))
            if best is None or r.cost < best.cost:
                best = r
    p = best.x; err = simulate(p, ft, V, ct, U, T) - V
    rms, sd = float(np.sqrt((err ** 2).mean())), float(V.std())
    print(f"{sess} {a}-{b}: {len(ft)} flow frames, {T:.1f} s")
    print(f"  k {p[0]:.2f} px/s^2 per stick unit | theta {math.degrees(p[1]):+.0f} deg | drag {p[2]:.2f} 1/s | "
          f"delay {p[3]:.2f} s | wind {p[4]:+.0f},{p[5]:+.0f} px/s^2")
    print(f"  velocity rms error {rms:.0f} px/s vs signal sd {sd:.0f} px/s  (R2 {1 - rms ** 2 / sd ** 2:.2f})")
    return p


def test(pstr, sess, a, b, u_scale=1.0):
    k, th, d, tau = [float(x) for x in pstr.split(",")]
    ft, V, ct, U, T = load(sess, a, b)
    r = least_squares(lambda w: (simulate([k, math.radians(th), d, tau, *w], ft, V, ct, U, T, u_scale) - V).ravel(), [0, 0])
    err = simulate([k, math.radians(th), d, tau, *r.x], ft, V, ct, U, T, u_scale) - V   # only the wind is refitted
    rms, sd = float(np.sqrt((err ** 2).mean())), float(V.std())
    print(f"TEST {sess} {a}-{b} (u x{u_scale}): {len(ft)} frames; wind {r.x[0]:+.0f},{r.x[1]:+.0f}; "
          f"rms {rms:.0f} vs sd {sd:.0f} px/s (R2 {1 - rms ** 2 / sd ** 2:.2f})")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--test":
        us = float(a[a.index("--u-scale") + 1]) if "--u-scale" in a else 1.0
        test(a[1], a[2], a[3], a[4], us)
    elif len(a) >= 3:
        fit(a[0], a[1], a[2])
    else:
        print(__doc__)
