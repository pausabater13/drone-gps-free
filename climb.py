#!/usr/bin/env python3
"""climb.py - take-off climb log: height vs time after T from the belly camera, one summary row per flight.

Purpose : test later, with no extra flights, whether the one-key climb slows as the battery drains (a weaker battery
          = less thrust margin = slower climb and later floor lock; hypothesis, U).
Signals : floor_flow.FloorFlow h_climb (h_rel on older panels) = height relative to the FIRST textured floor frame of
          the run, from the zoom of the tracked corners on every frame (M per frame, relative). The absolute height at that first frame is
          unknown (U), so the climb rate is given as fractional height growth per s around the first floor lock and,
          labelled U, in cm/s for an assumed lock height H_TEX_M. Also: time from T to the first textured frame and to the first floor lock (resp >= 0.3).
Rate    : least-squares line of h(t) / h(t_lock) over t_lock - LOCK_PRE_S .. t_lock + LOCK_TAIL_S (h = h_climb, same
          floor run as the lock) = fractional height growth per s around the lock; no lock -> no rate. Noise = sd of the slope (fit
          covariance) and the residual sd. n = frames in the fit.
Inputs  : live: ClimbLog(T, rec_dir, battery_s).step(now, flow) with the panel's flow dict (drone_keys after T);
          offline: recorded belly frames (logs/*_flight/frames) re-run through FloorFlow.
Outputs : <recording>/climb.csv (t_s, ok, resp, h_rel, run, vx, vy) and one row appended to logs/takeoff_climb_v1.csv
          (date, T, battery_s, t_tex_s, t_lock_s, rate_hrel_s, rate_sd, resid_sd, rate_cm_s_U, n, source).
Run     : python3 climb.py --selftest | --recordings (recorded flights -> logs/<date>_takeoff_climb_recorded_v1.csv)
          | --sim (sim_drone take-offs -> logs/<date>_takeoff_climb_sim_v1.csv)
"""
import csv, datetime as dt, glob, math, os, re, statistics, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
SUMMARY = os.path.join(LOGS, "takeoff_climb_v1.csv")
SUMMARY_SIM = os.path.join(LOGS, "takeoff_climb_sim_live_v1.csv")      # drone_keys --sim flights
CLIMB_S = 6.0            # s after T that are logged
LOCK_RESP = 0.3
LOCK_PRE_S, LOCK_TAIL_S = 0.5, 1.0   # fit window around the first floor lock (s); earlier frames are too low:
                                     # > 15 % zoom per frame fails the corner gate (sim: rate 2-10x low)
H_TEX_M = 0.30           # m height at the first floor lock (U: only for the cm/s column)
FIELDS = ["date", "T", "battery_s", "t_tex_s", "t_lock_s", "rate_hrel_s", "rate_sd", "resid_sd", "rate_cm_s_U", "n",
          "h_rel_end", "source"]


def summarize(rows):
    """rows: [(t_s since T, ok, resp, h_rel, run)] -> dict (None where not seen)."""
    tex = next((r for r in rows if r[3] is not None), None)
    lock = next((r for r in rows if r[1] and (r[2] or 0) >= LOCK_RESP), None)
    out = dict(t_tex_s=None if tex is None else round(tex[0], 2), t_lock_s=None if lock is None else round(lock[0], 2),
               rate_hrel_s=None, rate_sd=None, resid_sd=None, rate_cm_s_U=None, n=0, h_rel_end=None)
    if tex is None or lock is None:
        return out
    run = lock[4] if lock[4] is not None else tex[4]
    W = [(r[0], r[3]) for r in rows if r[3] is not None and r[4] == run and
         lock[0] - LOCK_PRE_S <= r[0] <= lock[0] + LOCK_TAIL_S]
    out["n"] = len(W)
    h_lock = min(W, key=lambda w: abs(w[0] - lock[0]))[1] if W else None
    if len(W) >= 4 and W[-1][0] - W[0][0] > 0.3 and h_lock:
        T_ = np.array([w[0] for w in W]); H = np.array([w[1] for w in W]) / h_lock
        (a, b), cov = np.polyfit(T_, H, 1, cov=True)
        res = H - (a * T_ + b)
        out.update(rate_hrel_s=round(float(a), 3), rate_sd=round(float(math.sqrt(max(cov[0, 0], 0.0))), 3),
                   resid_sd=round(float(res.std()), 3), rate_cm_s_U=round(float(a) * H_TEX_M * 100, 1),
                   h_rel_end=round(float(H[-1]), 3))
    return out


def append_summary(row, path=SUMMARY):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


class ClimbLog:
    """Live: drone_keys starts one at T (0x01 sent) and calls step(now, flow) every tick until done."""
    def __init__(self, T, rec_dir=None, battery_s=None, summary_path=SUMMARY, source="live"):
        self.T, self.dir, self.bat, self.path, self.src = T, rec_dir, battery_s, summary_path, source
        self.rows, self.last_t, self.done, self.result = [], None, False, None

    def step(self, now, flow):
        if self.done:
            return None
        f = flow or {}
        if f.get("t") is not None and f["t"] != self.last_t and f["t"] >= self.T:
            self.last_t = f["t"]
            self.rows.append((round(f["t"] - self.T, 3), bool(f.get("ok")), f.get("resp"),
                              f.get("h_climb", f.get("h_rel")) if f.get("run") is not None else None, f.get("run"), f.get("vx"), f.get("vy")))
        if now - self.T >= CLIMB_S:
            return self.finish()
        return None

    def finish(self):
        if self.done:
            return self.result
        self.done = True
        s = summarize([r[:5] for r in self.rows])
        if self.dir:
            with open(os.path.join(self.dir, "climb.csv"), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["t_s", "ok", "resp", "h_rel", "run", "vx", "vy"]); w.writerows(self.rows)
        self.result = dict(s, date=dt.datetime.fromtimestamp(self.T).strftime("%Y-%m-%d"),
                           T=dt.datetime.fromtimestamp(self.T).strftime("%H:%M:%S"),
                           battery_s=None if self.bat is None else round(self.bat, 1), source=self.src)
        if self.path:
            append_summary(self.result, self.path)
        return self.result


# ------------------------------------------------------------------ offline: recordings and sim
def _report_battery():
    """T (HH:MM:SS) -> (era, motor seconds before this flight) from the battery report table (D, eras U)."""
    p = os.path.join(LOGS, "20261230_battery_signals_v1.md"); out = {}
    for ln in open(p):
        m = re.match(r"\|(\d\d:\d\d:\d\d)\|(E\d)\|([\d.]+)\|", ln)
        if m:
            out[m.group(1)] = (m.group(2), float(m.group(3)))
    return out


def recordings(out_name="20261230_takeoff_climb_recorded_v1.csv"):
    """Every T in the wifi_keys logs with recorded frames over T..T+6 s: frames re-run through FloorFlow (the same
    code the panel runs live). Frames from the front camera (textured on the ground) are skipped by requiring the
    first 0.5 s after T to be flat grey (the belly on the floor), as in every belly take-off recording."""
    import cv2
    from adapt_evidence import key_segments
    from floor_flow import FloorFlow
    bat = _report_battery(); rows = []
    dirs = sorted(glob.glob(os.path.join(LOGS, "*_flight")))
    for log, T, end, _, _ in key_segments():
        hh = dt.datetime.fromtimestamp(T).strftime("%H:%M:%S")
        fr = []
        for d in dirs:
            fs = glob.glob(os.path.join(d, "frames", "*.jpg"))
            if not fs:
                continue
            ts = sorted((float(os.path.basename(x).split("_")[0]), x) for x in fs)
            if ts[0][0] <= T + 0.5 and ts[-1][0] >= T + CLIMB_S - 0.5:
                fr = [(t, x) for t, x in ts if T - 0.2 <= t <= T + CLIMB_S]
                break
        if len(fr) < 40:
            continue
        early = [cv2.imread(x, 0) for t, x in fr if t <= T + 0.5][:5]
        if not early or max(float(g.std()) for g in early if g is not None) >= 8:
            continue                                               # not a belly take-off (front view / no ground grey)
        ff, R = FloorFlow(), []
        for t, x in fr:
            g = cv2.imread(x, 0)
            if g is None:
                continue
            o = ff.step(g, t)
            if o:
                R.append((round(t - T, 3), bool(o.get("ok")), o.get("resp"), o.get("h_climb", o.get("h_rel")) if o.get("run") is not None else None,
                          o.get("run")))
        s = summarize(R)
        era, cum = bat.get(hh, (None, None))
        rows.append(dict(s, date=dt.datetime.fromtimestamp(T).strftime("%Y-%m-%d"), T=hh, battery_s=cum, era=era,
                         source=f"recorded {os.path.basename(os.path.dirname(os.path.dirname(fr[0][1])))}"))
        print(rows[-1])
    out = os.path.join(LOGS, out_name)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + ["era"], extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print("wrote", out)
    return rows


def sim_takeoff(seed=0, climb_scale=1.0, secs=CLIMB_S):
    """sim_drone one-key take-off, belly frames through FloorFlow -> summary. climb_scale scales the sim's climb
    rate parameter if it has one (weaker battery stand-in)."""
    from sim_drone import SimDrone, load_params
    from floor_flow import FloorFlow
    p = {k: (v["value"] if isinstance(v, dict) else v) for k, v in load_params({}).items()}
    p.update(gust_sd=0.02, bias_rw_sd=0.0, bias_tau_s=1e9, takeoff_h_m=0.5)
    for k in ("takeoff_vz",):                                          # sim_drone: max take-off climb rate (U)
        if k in p:
            p[k] = p[k] * climb_scale
    d = SimDrone(p, seed=seed); ff = FloorFlow(); T, t, dt_, last, R, Z = 0.2, 0.0, 1 / 25, None, [], []
    while t < T + secs:
        fl = 0x01 if T <= t < T + 0.84 else 0
        d.send(500, 500, 500, 500, fl); d.step(dt_); t += dt_
        Z.append((t - T, d.z))
        fr = d.frame("belly")
        if fr is not None and fr[1] != last:
            last = fr[1]
            if d.z < 0.04:                                    # real belly view is flat grey on the ground (M)
                ff.reset(); continue
            o = ff.step(fr[0], fr[1])
            if o:
                R.append((round(fr[1] - T, 3), bool(o.get("ok")), o.get("resp"),
                          o.get("h_climb", o.get("h_rel")) if o.get("run") is not None else None, o.get("run")))
    s = summarize(R)
    tl = s["t_lock_s"]
    if tl is not None and s["rate_hrel_s"] is not None:                    # truth for the same window
        z0 = next(z for tt, z in Z if tt >= tl)
        W = [(tt, z / z0) for tt, z in Z if tl - LOCK_PRE_S <= tt <= tl + LOCK_TAIL_S]
        s["true_rate_hrel_s"] = round(float(np.polyfit([w[0] for w in W], [w[1] for w in W], 1)[0]), 3)
        s["true_z_lock_m"] = round(z0, 3)
        s["true_rate_cm_s"] = round(float(np.polyfit([w[0] for w in W], [w[1] * z0 * 100 for w in W], 1)[0]), 1)
    return s


def sim(seeds=4, out_name="20261230_takeoff_climb_sim_v1.csv"):
    rows = []
    for sc in (1.0, 0.7):
        for s in range(seeds):
            r = sim_takeoff(s, sc); r.update(seed=s, climb_scale=sc); rows.append(r); print(r)
    out = os.path.join(LOGS, out_name)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", out)
    return rows


def selftest():
    import tempfile
    # synthetic climb: textured from 0.8 s, h_rel 1 -> 2 at 0.8 /s, lock at 1.6 s
    R = [(0.04 * i, False, 0.1, None, None) for i in range(20)]
    for i in range(20, 150):
        t = 0.04 * i
        R.append((t, t >= 1.6, 0.5 if t >= 1.6 else 0.1, 1.0 + 0.8 * min(t - 0.8, 2.0), 1))     # climbs past the fit window (lock + 1 s)
    s = summarize(R)
    assert s["t_tex_s"] == 0.8 and s["t_lock_s"] == 1.6 and abs(s["rate_hrel_s"] - 0.8 / 1.64) < 0.03, s
    assert summarize([(0.1, False, 0.0, None, None)])["rate_hrel_s"] is None
    d = tempfile.mkdtemp(); sp = os.path.join(d, "sum.csv")
    c = ClimbLog(100.0, d, 42.0, sp)
    for t, ok, resp, h, run in R:
        c.step(100.0 + t, {"t": 100.0 + t, "ok": ok, "resp": resp, "h_rel": h if h else 1.0, "run": run})
    res = c.step(100.0 + CLIMB_S + 0.1, None)
    assert res and res["battery_s"] == 42.0 and abs(res["rate_hrel_s"] - 0.8 / 1.64) < 0.03, res
    assert os.path.exists(os.path.join(d, "climb.csv")) and len(open(sp).read().splitlines()) == 2
    print("selftest OK")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    elif "--recordings" in a:
        recordings()
    elif "--sim" in a:
        sim()
    else:
        print(__doc__)
