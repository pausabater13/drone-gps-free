#!/usr/bin/env python3
"""sysid_fit.py - identify the drone's stick response from a test flight (commands + pose logs).

Model   : u = (stick - 500) / 500, d = delay.
          roll -> right, pitch -> forward (body axes): dv/dt = k*u(t-d) - drag*v
          yaw      : yaw_rate first order towards k_yaw*u(t-d), time constant tau_yaw
          throttle : climb rate first order towards k_z*u(t-d), time constant tau_z
          (yaw / z are the same equation with drag = 1/tau and k = k_yaw/tau, so one fitter.)
Inputs  : --cmd CSV t, roll, pitch, throttle, yaw      (t in epoch s; values as sent)
          --pose CSV t, x_cm, y_cm, h_cm, yaw_deg      (pose_record.py; extra columns ignored)
          x, y are read as the floor tracker writes them (x right, y down in the image) and mapped
          to body right / forward with hold_config.json, exactly as hold_ctrl.py does. Use
          --xy-is-body if the file already holds x = right, y = forward.
          Yaw sign follows hold_ctrl.py (positive yaw_deg = turned right unless flip_yaw).
          --latency s (default 0.08): camera-to-Mac video latency subtracted from pose times
          (measured: median ~80 ms, n = 27, 67-172 ms). The fitted delay is
          therefore command -> motion, WITHOUT the video latency.
Method  : delay grid 0-0.3 s; for each delay, search drag and solve k (and one initial speed per
          doublet) by least squares on Savitzky-Golay velocity. The model position goes through
          the same resampling (pose times -> 50 Hz) and filter as the data, so smoothing does not
          bias the fit. Split is per axis, by doublet: first 60 % fit, the rest validation
          (simulated from commands; only the initial speed comes from the first 0.4 s).
          trusted = validation R^2 >= 0.6, enough excitation, k > 0, drag not at a search limit.
Outputs : sim_params_candidate.json  {name: {value, unit, label "M", source, trusted, ...}} and a
          .png of fit vs data per axis. sim_params.json is never written; the command that merges
          the trusted entries into it is printed.
Caveat  : cm come from the floor tracker's ASSUMED focal length and Hold reference height, so
          k, k_yaw, k_z are in tracker units (wrong scale there = same wrong scale here).
Run     : python3 sysid_fit.py --cmd logs/cmd.csv --pose logs/pose.csv
          python3 sysid_fit.py --session logs/<time>_flight    (drone_video.py --record + drone_keys.py --record, key P)
          python3 sysid_fit.py --selftest
Accuracy: on synthetic data (0.3 cm pose noise, small disturbances) one flight gives drag within
          about +/-17 % (1 sd) although the median is right; R^2 >= 0.6 does not guarantee drag.
          Raise sysid_taps.py -n / --amp if the space allows. Throttle (z) is the weakest axis.
"""
import argparse, csv, datetime, json, math, os, sys, tempfile

import numpy as np
from scipy.signal import lfilter, savgol_filter
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
FS, DT_SIM = 50.0, 0.005
DRIFT_TERM = True          # per-segment constant acceleration (toy drones drift); --no-drift to disable
SG_WIN, SG_ORD = 15, 2                    # 0.3 s window at 50 Hz
DELAYS = np.arange(0.0, 0.3001, 0.01)
DRAG_LO, DRAG_HI = 0.05, 30.0
R2_MIN, LATENCY_S = 0.6, 0.08
#       axis     stick       position signal unit of velocity
AXES = {"pitch": ("pitch", "fwd"), "roll": ("roll", "right"),
        "yaw": ("yaw", "head"), "z": ("throttle", "up")}


def session_to_csv(session):
    """Black-box session -> the two flat CSVs this fitter reads (written next to the session)."""
    cmd_src = os.path.join(session, "commands_keys.csv"); out_c = os.path.join(session, "sysid_cmd.csv")
    with open(cmd_src) as f, open(out_c, "w", newline="") as g:
        w = csv.writer(g); w.writerow(["t", "roll", "pitch", "throttle", "yaw"])
        for r in csv.DictReader(f):
            w.writerow([r["t"], r["roll"], r["pitch"], r["throttle"], r["yaw"]])
    out_p = os.path.join(session, "sysid_pose.csv")
    with open(os.path.join(session, "pose.csv")) as f, open(out_p, "w", newline="") as g:
        w = csv.writer(g); w.writerow(["t", "x_cm", "y_cm", "h_cm", "yaw_deg"])
        for r in csv.DictReader(f):
            d = json.loads(r["json"])
            w.writerow([d.get("t", r["t"]), d["x_cm"], d["y_cm"], d["h_cm"], d["yaw_deg"]])
    return out_c, out_p


def read_csv(path, need):
    with open(path) as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    if not rows or any(c not in rows[0] for c in need):
        sys.exit(f"{path}: need columns {', '.join(need)}")
    out = []
    for r in rows:
        try:
            v = [float(r[c]) for c in need]
        except (TypeError, ValueError):
            continue
        if all(map(math.isfinite, v)):
            out.append(v)
    a = np.array(out).reshape(-1, len(need))
    a = a[np.argsort(a[:, 0], kind="stable")]
    a = a[np.r_[True, np.diff(a[:, 0]) > 0]] if len(a) else a
    return {c: a[:, i] for i, c in enumerate(need)}


def signals(pose, cfg, xy_is_body):
    """Pose -> body-frame integrated positions (m), heading (deg), height (m)."""
    x, y = pose["x_cm"] / 100, pose["y_cm"] / 100
    yaw = np.degrees(np.unwrap(np.radians(pose["yaw_deg"])))
    dx, dy = np.diff(x), np.diff(y)
    a = np.radians((yaw[1:] + yaw[:-1]) / 2)
    c, s = np.cos(a), np.sin(a)
    if xy_is_body:
        right, fwd = c * dx - s * dy, s * dx + c * dy
    else:                                   # rotate in image axes, then map like hold_ctrl.Hold.body
        bx, by = c * dx - s * dy, s * dx + c * dy
        if cfg.get("flip_x"): bx = -bx
        if cfg.get("flip_y"): by = -by
        m = math.radians(cfg.get("cam_to_body_deg", 0.0))
        right = bx * math.cos(m) - by * math.sin(m)
        fwd = -(bx * math.sin(m) + by * math.cos(m))
    cum = lambda d: np.r_[0.0, np.cumsum(d)]
    return {"right": cum(right), "fwd": cum(fwd), "up": pose["h_cm"] / 100,
            "head": yaw * (-1 if cfg.get("flip_yaw") else 1)}


def segments(t, u, t_end):
    """Time windows [t0, t1): one per excitation burst (0.5 s of lead), 3 s chunks if too few."""
    on = t[np.abs(u) > 0.02]
    if not len(on):
        return []
    first = np.r_[True, np.diff(on) > 1.0]
    starts, lasts = on[first], on[np.r_[first[1:], True]]
    if len(starts) >= 3:
        return [(s - 0.5, min(starts[i + 1] - 0.5 if i + 1 < len(starts) else lasts[i] + 2.0, t_end))
                for i, s in enumerate(starts)]
    a, b = on[0] - 0.5, min(on[-1] + 2.0, t_end)
    edges = np.linspace(a, b, max(2, int(round((b - a) / 3.0))) + 1)
    return list(zip(edges[:-1], edges[1:]))


class Segment:
    """One window: measured velocity and the matching filtered model basis."""
    def __init__(self, tp, p, tc, u, t0, t1):
        m = (tp >= t0) & (tp < t1)
        self.tp, self.t0, self.ok = tp[m], t0, False
        if m.sum() < 15 or self.tp[-1] - self.tp[0] < 1.0:
            return
        self.g = np.arange(self.tp[0], self.tp[-1], 1 / FS)
        if len(self.g) <= SG_WIN:
            return
        self.v = self.deriv(p[m])
        j = np.searchsorted(self.tp, self.g)                 # drop pose gaps > 0.5 s
        self.w = (self.tp[np.minimum(j, len(self.tp) - 1)] - self.tp[np.maximum(j - 1, 0)]) <= 0.5
        self.ts = np.arange(t0 - DT_SIM, t1 + DT_SIM, DT_SIM)
        i = [np.searchsorted(tc, self.ts + DT_SIM / 2 - d, side="right") - 1 for d in DELAYS]
        self.u = [np.where(k >= 0, u[np.maximum(k, 0)], 0.0) for k in i]     # zero-order hold
        self.ok = self.w.sum() > SG_WIN

    def deriv(self, p_at_pose):
        return savgol_filter(np.interp(self.g, self.tp, p_at_pose), SG_WIN, SG_ORD, deriv=1, delta=1 / FS)

    def basis(self, idelay, c):
        """(velocity response per unit k from rest, velocity response per unit initial speed)."""
        a = math.exp(-c * DT_SIM)
        u = np.where(self.ts >= self.t0, self.u[idelay], 0.0)
        v = lfilter([0.0, (1 - a) / c], [1.0, -a], u)        # exact for piecewise-constant u
        pos = np.r_[0.0, np.cumsum((v[1:] + v[:-1]) * DT_SIM / 2)]
        tau = np.maximum(self.tp - self.t0, 0)
        free = (1 - np.exp(-c * tau)) / c
        if not DRIFT_TERM:
            return self.deriv(np.interp(self.tp, self.ts, pos)), self.deriv(free)
        drift = (tau - free) / c                             # position under a constant unit acceleration
        return self.deriv(np.interp(self.tp, self.ts, pos)), np.c_[self.deriv(free), self.deriv(drift)]


def _project(f, v, g):
    """Remove the nuisance columns g (initial speed, and drift when DRIFT_TERM) from f and v."""
    G = g.reshape(len(g), -1)
    Q, _ = np.linalg.qr(G)
    return f - Q @ (Q.T @ f), v - Q @ (Q.T @ v)


def solve(segs, idelay, c):
    """Least squares for k (shared) and per-segment nuisances (initial speed, slow drift) projected out."""
    pairs, num, den = [], 0.0, 0.0
    for s in segs:
        f, g = s.basis(idelay, c)
        f, g, v = f[s.w], g[s.w], s.v[s.w]
        fp, vp = _project(f, v, g)
        num += fp @ vp; den += fp @ fp; pairs.append((fp, vp))
    if den < 1e-12:
        return None, np.inf
    k = num / den
    return k, sum(float(np.sum((vp - k * fp) ** 2)) for fp, vp in pairs)


def predict(seg, idelay, c, k):
    f, g = seg.basis(idelay, c)
    if DRIFT_TERM:            # nuisances (initial speed, drift) fitted on the whole segment; k, drag, delay fixed
        G = g[seg.w]; coef = np.linalg.lstsq(G, seg.v[seg.w] - k * f[seg.w], rcond=None)[0]
        return k * f + g @ coef
    head = seg.w & (seg.g < seg.g[0] + 0.4)
    v0 = float(g[head] @ (seg.v[head] - k * f[head]) / (g[head] @ g[head])) if head.any() else 0.0
    return k * f + v0 * g


def fit_axis(tc, u, tp, p, train_frac=0.6):
    """-> dict(k, drag, delay, r2, rmse, trusted, why, plot)."""
    bad = dict(k=None, drag=None, delay=None, r2=None, rmse=None, trusted=False, plot=[])
    if np.sum(np.abs(u) > 0.02) < 5:
        return dict(bad, why="no excitation on this stick")
    segs = [s for s in (Segment(tp, p, tc, u, a, b) for a, b in segments(tc, u, tp[-1])) if s.ok]
    if len(segs) < 2:
        return dict(bad, why="not enough pose data around the excitation")
    n = min(len(segs) - 1, max(1, int(round(train_frac * len(segs)))))
    train, val = segs[:n], segs[n:]
    best = (np.inf,)
    for i in range(len(DELAYS)):
        r = minimize_scalar(lambda z: solve(train, i, math.exp(z))[1], method="bounded",
                            bounds=(math.log(DRAG_LO), math.log(DRAG_HI)), options={"xatol": 0.01})
        if r.fun < best[0]:
            best = (r.fun, i, math.exp(r.x))
    if not math.isfinite(best[0]):
        return dict(bad, why="fit failed (no response basis)")
    _, i, c = best
    k = solve(train, i, c)[0]
    meas = np.concatenate([s.v[s.w] for s in val])
    sim = np.concatenate([predict(s, i, c, k)[s.w] for s in val])
    tot = float(np.sum((meas - meas.mean()) ** 2))
    r2 = 1 - float(np.sum((meas - sim) ** 2)) / tot if tot > 1e-12 else 0.0
    why = []
    if r2 < R2_MIN: why.append(f"validation R2 {r2:.2f} < {R2_MIN}")
    if k <= 0: why.append("k <= 0 (axis sign / mapping wrong?)")
    if not DRAG_LO * 1.1 < c < DRAG_HI * 0.9: why.append("drag at a search limit")
    plot = [(s.g, np.where(s.w, s.v, np.nan), predict(s, i, c, k), j >= n) for j, s in enumerate(segs)]
    return dict(k=float(k), drag=float(c), delay=float(DELAYS[i]), r2=r2,
                rmse=float(np.sqrt(np.mean((meas - sim) ** 2))), trusted=not why,
                why="; ".join(why), n_fit=n, n_val=len(val), plot=plot)


def run(cmd_path, pose_path, out, cfg, xy_is_body=False, latency=LATENCY_S, train_frac=0.6, quiet=False):
    if os.path.basename(out) == "sim_params.json":
        sys.exit("refusing to write sim_params.json; choose another --out")
    cmd = read_csv(cmd_path, ("t", "roll", "pitch", "throttle", "yaw"))
    pose = read_csv(pose_path, ("t", "x_cm", "y_cm", "h_cm", "yaw_deg"))
    if len(cmd["t"]) < 2 or len(pose["t"]) < 30:
        sys.exit("too few rows in the command or pose file")
    tp = pose["t"] - latency
    if tp[-1] < cmd["t"][0] or tp[0] > cmd["t"][-1]:
        sys.exit("command and pose times do not overlap (both must be epoch seconds)")
    t0 = cmd["t"][0]
    tc, tp = cmd["t"] - t0, tp - t0
    sig = signals(pose, cfg, xy_is_body)
    res = {ax: fit_axis(tc, (cmd[stick] - 500) / 500, tp, sig[name], train_frac)
           for ax, (stick, name) in AXES.items()}

    today = datetime.date.today().isoformat()
    params = {}
    for ax, r in res.items():
        if r["k"] is None:
            continue
        src = (f"{os.path.basename(cmd_path)} + {os.path.basename(pose_path)} fit {today}, "
               f"val R2 {r['r2']:.2f}, latency {latency:.3f} s removed")
        def add(name, value, unit):
            params[name] = {"value": round(float(value), 4), "unit": unit, "label": "M", "source": src,
                            "val_r2": round(r["r2"], 3), "val_rmse": round(r["rmse"], 4), "trusted": r["trusted"]}
        if ax in ("pitch", "roll"):
            add(f"k_{ax}", r["k"], "m/s^2 at full stick"); add(f"drag_{ax}", r["drag"], "1/s")
        else:
            add(f"k_{ax}", r["k"] / r["drag"], "deg/s at full stick" if ax == "yaw" else "m/s at full stick")
            add(f"tau_{ax}", 1 / r["drag"], "s")
        add(f"delay_{ax}", r["delay"], "s")
    with open(out, "w") as f:
        json.dump(params, f, indent=1)
    png = os.path.splitext(out)[0] + ".png"
    plot(res, png)
    if not quiet:
        for ax, r in res.items():
            if r["k"] is None:
                print(f"{ax:5s} trusted=False  ({r['why']})")
            else:
                gain = (f"k {r['k']:.2f} drag {r['drag']:.2f}" if ax in ("pitch", "roll")
                        else f"k_{ax} {r['k'] / r['drag']:.3g} tau {1 / r['drag']:.2f}")
                print(f"{ax:5s} {gain} delay {r['delay']:.2f} s | val R2 {r['r2']:.2f} RMSE {r['rmse']:.3g}"
                      f" ({r['n_fit']} fit / {r['n_val']} val) trusted={r['trusted']} {r['why']}")
        dst, src = os.path.join(HERE, "sim_params.json"), os.path.abspath(out)
        print(f"wrote {out} and {png}\nto adopt the trusted values (backs up sim_params.json):\n"
              f"python3 -c \"import json,os,shutil; d='{dst}'; o=json.load(open(d)) if os.path.exists(d) else {{}}; "
              f"os.path.exists(d) and shutil.copy(d,d+'.bak_{datetime.datetime.now():%Y%m%d_%H%M%S}'); "
              f"o.update({{k:v for k,v in json.load(open('{src}')).items() if v['trusted']}}); "
              f"json.dump(o,open(d,'w'),indent=1)\"")
    return res


def plot(res, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    units = {"pitch": "forward m/s", "roll": "right m/s", "yaw": "yaw rate deg/s", "z": "climb m/s"}
    fig, axs = plt.subplots(4, 1, figsize=(11, 10))
    for a, (ax, r) in zip(axs, res.items()):
        for j, (g, meas, sim, is_val) in enumerate(r["plot"]):
            a.plot(g, meas, color="0.45", lw=1, label="data" if j == 0 else None)
            a.plot(g, sim, color="C1" if is_val else "C0", lw=1.5, ls="--" if is_val else "-")
            if is_val:
                a.axvspan(g[0], g[-1], color="C1", alpha=0.08)
        a.set_title(f"{ax}: " + (f"val R2 {r['r2']:.2f}, trusted={r['trusted']}" if r["k"] is not None else r["why"]))
        a.set_ylabel(units[ax])
    axs[0].plot([], [], color="C0", label="fit"); axs[0].plot([], [], color="C1", ls="--", label="validation")
    if res["pitch"]["plot"]:
        axs[0].legend(loc="upper right")
    axs[-1].set_xlabel("time from first command (s)")
    fig.tight_layout(); fig.savefig(png, dpi=100); plt.close(fig)


def synth(d, seed, commands=True):
    """Synthetic flight from known values -> (cmd.csv, pose.csv) in folder d."""
    from sysid_taps import sequence, COLS
    rng = np.random.default_rng(seed)
    rows, dur = sequence()
    T0, latency, delay = 1.8e9, 0.08, 0.06
    cmd = np.array(rows, float)
    if not commands:
        cmd[:, 1:] = 500
    ts = np.arange(0, dur + 1, 0.001)
    held = lambda col: (cmd[np.maximum(np.searchsorted(cmd[:, 0], ts - delay + 5e-4) - 1, 0), 1 + COLS.index(col)] - 500) / 500
    def first_order(target_u, k, c, noise):            # dv/dt = k u - c v + disturbance (20 ms steps)
        w = np.repeat(rng.normal(0, noise, len(ts) // 20 + 1), 20)[:len(ts)]
        a = math.exp(-c * 0.001)
        return lfilter([0, (1 - a) / c], [1, -a], k * target_u + w)
    vf = first_order(held("pitch"), 3.0, 1.0, 0.08)
    vr = first_order(held("roll"), 3.0, 1.0, 0.08)
    wy = first_order(held("yaw"), 90 / 0.2, 1 / 0.2, 10.0)          # k_yaw 90 deg/s, tau 0.2 s
    vz = first_order(held("throttle"), 0.6 / 0.3, 1 / 0.3, 0.05)    # k_z 0.6 m/s, tau 0.3 s
    head = np.cumsum(wy) * 0.001
    c, s = np.cos(np.radians(head)), np.sin(np.radians(head))
    # world (reference right / forward), then tracker axes: x = right, y = -forward, yaw_deg = heading
    x = np.cumsum(c * vr + s * vf) * 0.001
    y = -np.cumsum(-s * vr + c * vf) * 0.001
    h = 0.4 + np.cumsum(vz) * 0.001
    tf = np.arange(0.0, dur + 0.5, 0.05)
    tf = tf[rng.random(len(tf)) > 0.2]                               # 20 % frame loss
    n = len(tf)
    pose = np.c_[T0 + tf + latency,
                 np.interp(tf, ts, x) * 100 + rng.normal(0, 0.3, n),
                 np.interp(tf, ts, y) * 100 + rng.normal(0, 0.3, n),
                 np.interp(tf, ts, h) * 100 + rng.normal(0, 0.4, n),
                 np.interp(tf, ts, head) + rng.normal(0, 0.4, n)]
    cmd[:, 0] += T0
    paths = os.path.join(d, "cmd.csv"), os.path.join(d, "pose.csv")
    np.savetxt(paths[0], cmd, delimiter=",", header="t,roll,pitch,throttle,yaw", comments="", fmt="%.3f")
    np.savetxt(paths[1], pose, delimiter=",", header="t,x_cm,y_cm,h_cm,yaw_deg", comments="", fmt="%.3f")
    return paths


def selftest(seeds=10):
    """Median over `seeds` noise realisations must be in tolerance (one flight scatters more)."""
    cfg = {"cam_to_body_deg": 0.0, "flip_x": False, "flip_y": False, "flip_yaw": False}
    runs, inside = [], []
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "sim_params_candidate.json")
        os.makedirs(os.path.join(d, "taps"))
        for seed in range(seeds):
            res = run(*synth(d, seed), out, cfg, quiet=True)
            runs.append(res)
            for ax in ("pitch", "roll"):
                r = res[ax]
                assert r["trusted"], (seed, ax, r["why"])
                inside.append(abs(r["k"] - 3) <= 0.45 and abs(r["drag"] - 1) <= 0.15 and abs(r["delay"] - 0.06) <= 0.0301)
            still = synth(d, seed, commands=False)                  # noise only, sticks centred
            taps = synth(os.path.join(d, "taps"), seed)[0]          # taps sent, drone never responded
            for c in (still[0], taps):
                res = run(c, still[1], out, cfg, quiet=True)
                assert not any(r["trusted"] for r in res.values()), (seed, c, res)
    med = lambda ax, f: float(np.median([f(r[ax]) for r in runs]))
    for ax in ("pitch", "roll"):
        k, c, dl = (med(ax, lambda r: r[n]) for n in ("k", "drag", "delay"))
        print(f"{ax:5s} median k {k:.2f} (true 3.0) drag {c:.2f} (1.0) delay {dl:.3f} s (0.06) R2 {med(ax, lambda r: r['r2']):.2f}")
        assert abs(k - 3) <= 0.45 and abs(c - 1) <= 0.15 and abs(dl - 0.06) <= 0.03, (ax, k, c, dl)
    for ax, kt, tau in (("yaw", 90, 0.2), ("z", 0.6, 0.3)):
        k, t = med(ax, lambda r: r["k"] / r["drag"]), med(ax, lambda r: 1 / r["drag"])
        n = sum(r[ax]["trusted"] for r in runs)
        print(f"{ax:5s} median k {k:.3g} (true {kt}) tau {t:.2f} s ({tau}) trusted {n}/{seeds}")
        assert abs(k / kt - 1) < 0.2, (ax, k)
    print(f"single flights with pitch/roll k, drag, delay all in tolerance: {sum(inside)}/{len(inside)}")
    print("selftest OK (noise only and no-response data: trusted=False)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cmd"); ap.add_argument("--pose")
    ap.add_argument("--session", help="black-box folder (flight_recorder.py): uses commands_keys.csv + pose.csv")
    ap.add_argument("--out", default=os.path.join(HERE, "sim_params_candidate.json"))
    ap.add_argument("--latency", type=float, default=LATENCY_S)
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--xy-is-body", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.session:
        a.cmd, a.pose = session_to_csv(a.session)
    if not (a.cmd and a.pose):
        ap.error("--cmd and --pose (or --session) are required")
    from hold_ctrl import load_cfg
    cfg = load_cfg()
    if not cfg.get("axes_checked"):
        print("WARNING: hold_config.json axes_checked is false: camera-to-body axes and yaw sign are unverified")
    run(a.cmd, a.pose, a.out, cfg, a.xy_is_body, a.latency, a.train_frac)


if __name__ == "__main__":
    main()
