#!/usr/bin/env python3
"""adapt_evidence.py - step 1 of adaptive control: do the drone's response parameters change between flights?

Purpose : every autotrim gain was hand-retuned from a model fitted to a single flight. Before
          building an online estimator (adapt.py), measure how much the model really varies. Offline, no motors.
Method  : airborne segments = T ... next L / Q / end of floor flow, read from logs/*_wifi_keys.log and matched to
          the black-box session (logs/<time>_flight/flow.csv + commands_keys.csv) that covers them.
          Horizontal model per segment and per 8 s window (fit_flight.py model, open-loop replay of the RECORDED
          sticks, so the loop cannot fool the fit):  dv/dt = k*Rot(theta)*u(t - tau) - d*v + b   (body px/s).
          Yaw: heading lines of the wifi_keys log (~2 Hz, autotrim's flow heading psi, clockwise +) and the yaw
          stick (25 Hz). Rate between heading samples vs the mean yaw-stick offset over the same interval shifted
          by the delay, fitted to  rate = g * sign(u) * max(0, |u| - dz)  (grid over dz, least squares g).
Inputs  : logs/ (read only).
Outputs : prints the tables; writes logs/<today>_adapt_evidence_v1.csv (one row per fitted window).
Labels  : every fitted number is D (fit) from M logs; px scale with height (U).
Run     : python3 adapt_evidence.py                 (free fit, ~8 min on 4 cores)
          python3 adapt_evidence.py --fixed 1.0,0.25  (drag and delay fixed: k, theta, b only -> *_fixed_v1.csv)
"""
import csv, datetime as dt, glob, math, os, re, sys
import numpy as np
from scipy.optimize import least_squares
from fit_flight import simulate
from hold_ctrl import Hold

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
WIN, STEP = 8.0, 4.0
SKIP_AFTER_T = 1.0


def epoch(day, hms):
    hh, mm, ss = hms.split(":"); s = float(ss)
    return dt.datetime.combine(day, dt.time(int(hh), int(mm), int(s), int(round((s % 1) * 1e6)) % 1000000)).timestamp()


def key_segments():
    """[(log, T epoch, end epoch, [U epochs], [(t, psi)])] from every wifi_keys log."""
    out = []
    for p in sorted(glob.glob(os.path.join(LOGS, "*_wifi_keys.log"))):
        day = dt.datetime.strptime(os.path.basename(p)[:8], "%Y%m%d").date()
        T, us, heads = None, [], []
        lines = open(p, errors="replace").read().splitlines()
        for ln in lines:
            m = re.match(r"(\d\d:\d\d:\d\d\.\d+) (.*)", ln)
            if not m:
                continue
            t, txt = epoch(day, m.group(1)), m.group(2)
            h = re.search(r"heading\s+([+-][\d.]+)", txt)
            if h:
                heads.append((t, float(h.group(1))))
            if txt.startswith("T: takeoff") and T is None:
                T, us, heads = t, [], []
            elif txt.startswith("U:") and T is not None:
                us.append(t)
            elif (txt.startswith("L:") or txt.startswith("Q:")) and T is not None:
                out.append((os.path.basename(p), T, t, us, heads)); T = None
        if T is not None:
            out.append((os.path.basename(p), T, T + 600, us, heads))
    return out


def sessions():
    S = []
    for d in sorted(glob.glob(os.path.join(LOGS, "*_flight"))):
        fp, cp = os.path.join(d, "flow.csv"), os.path.join(d, "commands_keys.csv")
        if os.path.exists(fp) and os.path.exists(cp):
            F = [r for r in csv.DictReader(open(fp))]
            C = [r for r in csv.DictReader(open(cp))]
            if F and C:
                S.append((d, F, C))
    return S


def window_data(F, C, t0, t1, hold):
    Fw = [r for r in F if r["ok"] == "True" and r["vx"] not in ("", "None") and t0 <= float(r["t"]) <= t1]
    Cw = [r for r in C if t0 - 1.0 <= float(r["t"]) <= t1]
    if len(Fw) < 40 or len(Cw) < 40:
        return None
    ft = np.array([float(r["t"]) for r in Fw]) - t0
    V = np.array([hold.body(float(r["vx"]), float(r["vy"])) for r in Fw])
    ct = np.array([float(r["t"]) for r in Cw]) - t0
    U = np.array([[float(r["roll"]) - 500, float(r["pitch"]) - 500] for r in Cw])
    return ft, V, ct, U, t1 - t0


def fit_window(ft, V, ct, U, T):
    best = None
    for th0 in np.radians([-90, -30, 30, 90, 180]):
        for tau0 in (0.1, 0.3):
            r = least_squares(lambda p: (simulate(p, ft, V, ct, U, T) - V).ravel(), [8.0, th0, 1.0, tau0, 0, 0],
                              bounds=([0.1, -4, 0.0, 0.0, -2000, -2000], [100, 4, 10, 0.8, 2000, 2000]))
            if best is None or r.cost < best.cost:
                best = r
    p = best.x
    err = simulate(p, ft, V, ct, U, T) - V
    rms, sd = float(np.sqrt((err ** 2).mean())), float(V.std())
    return p, 1 - rms ** 2 / max(sd ** 2, 1e-9)


def fit_window_fixed(ft, V, ct, U, T, d, tau):
    """k, theta, b with drag and delay FIXED (the free fit trades k against drag/delay: k 0.7-32 with drag up to 5
    on 8 s windows). Returns (k, theta, b_r, b_f), R2, sd(k) from the Jacobian."""
    best = None
    f = lambda q: (simulate([q[0], q[1], d, tau, q[2], q[3]], ft, V, ct, U, T) - V).ravel()
    for th0 in np.radians([-90, -30, 30, 90, 180]):
        r = least_squares(f, [8.0, th0, 0, 0], bounds=([0.1, -4, -2000, -2000], [100, 4, 2000, 2000]))
        if best is None or r.cost < best.cost:
            best = r
    q = best.x; err = f(q); rms2 = float((err ** 2).mean()); sd = float(V.std())
    J = best.jac
    try:
        cov = np.linalg.inv(J.T @ J) * rms2 * len(err) / max(1, len(err) - 4)
        # flow frames are correlated (closed loop, filter): inflate by the ~5-frame correlation length (U)
        sdk = float(math.sqrt(max(0.0, cov[0, 0]) * 5))
    except np.linalg.LinAlgError:
        sdk = float("nan")
    return q, 1 - rms2 / max(sd ** 2, 1e-9), sdk


def yaw_fit(heads, C, t0, t1, tau=0.15):
    """heads [(t, psi)], commands -> (dz, g deg/s per unit, R2, n, list of (u, rate))."""
    ct = np.array([float(r["t"]) for r in C]); uy = np.array([float(r["yaw"]) - 500 for r in C])
    pts = []
    H = [h for h in heads if t0 <= h[0] <= t1]
    for (ta, pa), (tb, pb) in zip(H, H[1:]):
        if not 0.2 < tb - ta < 1.2:
            continue
        m = (ct >= ta - tau) & (ct < tb - tau)
        if m.sum() < 3:
            continue
        u = uy[m]
        if np.ptp(u) > 40:                    # stick changed a lot inside the interval: skip (rate ill-defined)
            continue
        pts.append((float(u.mean()), (pb - pa) / (tb - ta)))
    if len(pts) < 8:
        return None
    P = np.array(pts)
    best = None
    for dz in np.arange(0, 151, 2.0):
        x = np.sign(P[:, 0]) * np.maximum(0, np.abs(P[:, 0]) - dz)
        if (x != 0).sum() < 3:
            continue
        g = float((x * P[:, 1]).sum() / max((x * x).sum(), 1e-9))
        sse = float(((P[:, 1] - g * x) ** 2).sum())
        if best is None or sse < best[2]:
            best = (dz, g, sse)
    if best is None:
        return None
    r2 = 1 - best[2] / max(((P[:, 1] - P[:, 1].mean()) ** 2).sum(), 1e-9)
    return best[0], best[1], r2, len(P), P


_CACHE = {}
FIXED = None          # (drag, delay) with --fixed d,tau


def fit_one(job):
    tag, w0, w1, T, log, name, d, fixed = job
    hold = Hold()
    if d not in _CACHE:
        _CACHE.clear()
        _CACHE[d] = (list(csv.DictReader(open(os.path.join(d, "flow.csv")))),
                     list(csv.DictReader(open(os.path.join(d, "commands_keys.csv")))))
    F, C = _CACHE[d]
    wd = window_data(F, C, w0, w1, hold)
    if wd is None:
        return None
    ft, V, ct, U, Tw = wd
    if float(np.linalg.norm(V.std(0))) < 30:          # floor not moving: on the ground (self-landing) or no response
        return None
    usd = float(np.interp(ft, ct, U[:, 0]).std() + np.interp(ft, ct, U[:, 1]).std()) / 2
    if fixed:
        q, r2, sdk = fit_window_fixed(*wd, *fixed)
        return dict(log=log, session=name, win=tag, t_from_T=round(w0 - T, 1), dur=round(w1 - w0, 1), n=len(ft),
                    stick_sd=round(usd, 1), k=round(q[0], 2), sd_k=round(sdk, 2), theta_deg=round(math.degrees(q[1]), 1),
                    drag=fixed[0], delay=fixed[1], b_r=round(q[2]), b_f=round(q[3]), r2=round(r2, 2))
    p, r2 = fit_window(*wd)
    return dict(log=log, session=name, win=tag, t_from_T=round(w0 - T, 1), dur=round(w1 - w0, 1),
                n=len(ft), stick_sd=round(usd, 1), k=round(p[0], 2), theta_deg=round(math.degrees(p[1]), 1),
                drag=round(p[2], 2), delay=round(p[3], 3), b_r=round(p[4]), b_f=round(p[5]), r2=round(r2, 2))


def main():
    from multiprocessing import Pool
    S = sessions()
    rows, yrows, jobs = [], [], []
    for log, T, end, us, heads in key_segments():
        sess = [s for s in S if float(s[1][0]["t"]) <= T + 2 and float(s[1][-1]["t"]) >= T + 4
                and float(s[2][0]["t"]) <= T + 2 and float(s[2][-1]["t"]) >= T + 4]
        if not sess:
            continue
        d, F, C = sess[0]
        okt = [float(r["t"]) for r in F if r["ok"] == "True" and T <= float(r["t"]) <= end]
        if len(okt) < 60:
            continue
        a, b = T + SKIP_AFTER_T, min(end, okt[-1])
        if b - a < 4.0:
            continue
        name = os.path.basename(d)[:15]
        wins = ([("all", a, b)] if b - a <= 30 else []) + \
            [(f"w{int(s - T)}", s, s + WIN) for s in np.arange(a, b - WIN + 1e-6, STEP)]
        jobs += [(tag, w0, w1, T, log, name, d, FIXED) for tag, w0, w1 in wins]
        if heads:
            yf = yaw_fit(heads, C, T + SKIP_AFTER_T, end)
            if yf:
                dz, g, r2, n, P = yf
                yrows.append(dict(log=log, T=dt.datetime.fromtimestamp(T).strftime("%H:%M:%S"), dz=dz, g=round(g, 3),
                                  r2=round(r2, 2), n=n, u_max=round(float(np.abs(P[:, 0]).max())),
                                  rate_max=round(float(np.abs(P[:, 1]).max()), 1)))
                print("YAW", yrows[-1], flush=True)
    print(len(jobs), "windows", flush=True)
    with Pool(4) as pool:
        for r in pool.imap(fit_one, jobs):
            if r:
                rows.append(r); print(r, flush=True)
    out = os.path.join(LOGS, dt.date.today().strftime("%Y%m%d") + ("_adapt_evidence_fixed_v1.csv" if FIXED else "_adapt_evidence_v1.csv"))
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print("wrote", out)
    if yrows and not FIXED:
        yo = out.replace("_v1.csv", "_yaw_v1.csv")
        with open(yo, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(yrows[0])); w.writeheader(); w.writerows(yrows)
        print("wrote", yo)


if __name__ == "__main__":
    if "--fixed" in sys.argv:              # passed to the workers in each job (spawned processes re-import)
        FIXED = tuple(float(x) for x in sys.argv[sys.argv.index("--fixed") + 1].split(","))
    main()
