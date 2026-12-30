#!/usr/bin/env python3
"""adapt_validate.py - step 3 of adaptive control: does adapt.py converge on real logs and hold better in simulation?

Purpose : before adapt.py may fly, check it offline (no motors):
          (a) REPLAY: every logged airborne segment's recorded flow + sticks are fed to adapt.Adapter in time order
              (the same calls it gets live), frame by frame. Reported: time from T until the planar estimate is
              trusted, k / theta / delay at the end vs the offline open-loop fit (adapt_evidence.py), the spread of k
              over the trusted part, and CPU ms per frame. Yaw from the 2 Hz heading log lines (interpolated).
          (b) CLOSED LOOP in sim_drone (rendered belly frames -> FloorFlow -> AutoTrim or AdaptiveTrim -> sticks
              -> sim drone), fixed vs adaptive on the same seeds, over the parameter ranges found in step 1,
              a mid-flight k change of x0.6 / x1.4 (battery sag / fresh), a push rotation error, a longer delay,
              and yaw dead zones 40-100 units with a U-turn.
Inputs  : logs/ (read only); logs/<date>_adapt_evidence_v1.csv for the comparison.
Outputs : prints tables; writes logs/<today>_adapt_validate_v1.csv (sim) and _replay_v1.csv.
Run     : python3 adapt_validate.py --replay | --sim [--seeds 6] | (both)   (sim ~2 min on 4 cores)
          python3 adapt_validate.py --settle   (90 s convergence test, fixed / adaptive / adaptive + anchor, ~5 min)
"""
import csv, datetime as dt, math, os, statistics, sys, time
import numpy as np
import adapt
from adapt_evidence import key_segments, sessions, LOGS
from hold_ctrl import Hold

K_PX_PER_MS2 = 457 / 0.5 / 500   # px/s^2 per stick unit for 1 m/s^2 at full stick, at 0.5 m height (F 457 px U)


# ------------------------------------------------------------------ (a) replay
def replay():
    hold = Hold(); S = sessions(); rows = []
    for log, T, end, us, heads in key_segments():
        sess = [s for s in S if float(s[1][0]["t"]) <= T + 2 and float(s[1][-1]["t"]) >= T + 4
                and float(s[2][0]["t"]) <= T + 2 and float(s[2][-1]["t"]) >= T + 4]
        if not sess:
            continue
        d, F, C = sess[0]
        F = [r for r in F if r["ok"] == "True" and r["vx"] not in ("", "None") and T <= float(r["t"]) <= end]
        if len(F) < 60:
            continue
        C = [r for r in C if T - 1 <= float(r["t"]) <= end]
        ad = adapt.Adapter()
        ht = np.array([h[0] for h in heads]); hp = np.array([h[1] for h in heads])
        ev = [(float(r["t"]), 0, r) for r in C] + [(float(r["t"]), 1, r) for r in F]
        ev.sort(key=lambda e: (e[0], e[1]))
        cpu, t_trust, ks, yaw_trust = [], None, [], None
        for t, kind, r in ev:
            if kind == 0:
                ad.note_cmd(t, float(r["roll"]), float(r["pitch"]), float(r["yaw"]))   # flip_yaw true: > 500 = cw
                continue
            psi = float(np.interp(t, ht, hp)) if len(ht) > 2 and ht[0] <= t <= ht[-1] else None
            c0 = time.perf_counter()
            ad.observe(t, hold.body(float(r["vx"]), float(r["vy"])), psi)
            ad.update_gains(t)
            cpu.append(time.perf_counter() - c0)
            if ad.why["planar"] == "adaptive":
                t_trust = t_trust or t - T; ks.append(ad.est["planar"]["k"])
            if ad.why["yaw"] == "adaptive" and yaw_trust is None:
                yaw_trust = t - T
        e, y = ad.est["planar"], ad.est["yaw"]
        rows.append(dict(log=log, T=dt.datetime.fromtimestamp(T).strftime("%H:%M:%S"), dur=round(float(F[-1]["t"]) - T, 1),
                         frames=len(F), trusted_after_s=None if t_trust is None else round(t_trust, 1),
                         trusted_share=round(len(ks) / len(F), 2), k_end=round(e["k"], 1), sd_k=round(e["sd_k"], 1),
                         k_spread_trusted=None if len(ks) < 5 else f"{np.percentile(ks, 10):.1f}-{np.percentile(ks, 90):.1f}",
                         theta_end=round(e["theta"]), tau_end=e["tau"], r2=round(e["r2"], 2), why=ad.why["planar"],
                         yaw_dz=y["dz"], yaw_g=None if y["g"] is None else round(y["g"], 2), yaw_why=ad.why["yaw"],
                         yaw_trusted_after_s=None if yaw_trust is None else round(yaw_trust, 1),
                         cpu_ms_med=round(1e3 * float(np.median(cpu)), 3), cpu_ms_max=round(1e3 * max(cpu), 3),
                         gains=" ".join(f"{n}={ad.gains[n]:.3g}" for n in adapt.NAMES)))
        print(rows[-1], flush=True)
    out = os.path.join(LOGS, dt.date.today().strftime("%Y%m%d") + "_adapt_replay_v1.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


# ------------------------------------------------------------------ (b) closed loop in sim_drone
def sim_run(adaptive, k_ms2=6.4, theta=-12.0, delay=0.05, yaw_dz=70.0, k_change=None, turns=(), secs=25.0, seed=0,
            wind=(-0.3, 0.4), gust=0.05, k_yaw=None, trace=False, anchor=False):
    """theta: TRUE push rotation of the drone (deg, fit_flight convention); autotrim compensates +12 deg nominal.
    k_change (t_after_engage, factor). Returns metrics + the adapter's final estimates."""
    from sim_drone import SimDrone, load_params
    from floor_flow import FloorFlow
    from hold_ctrl import DEFAULT
    from autotrim import AutoTrim, wrap180
    p = {kk: (v["value"] if isinstance(v, dict) else v) for kk, v in load_params({}).items()}
    p.update(gust_sd=gust, bias_rw_sd=0.0, bias_tau_s=1e9, takeoff_h_m=0.5, k_roll=k_ms2, k_pitch=k_ms2,
             cmd_delay_s=delay)
    if k_yaw:
        p.update(k_yaw=k_yaw)
    d = SimDrone(p, seed=seed)
    hold = Hold(dict(DEFAULT, cam_to_body_deg=0.0, flip_yaw=True))
    at = (adapt.AdaptiveTrim if adaptive else AutoTrim)(hold)
    ff = FloorFlow()
    dt_, t, last_cap, flow, hp, hist, on_at = 1 / 25, 0.0, None, None, None, [], 1.5
    turns = list(turns); th = math.radians(theta); cpu = []
    fmap, a_cpu = None, []
    while t < on_at + secs:
        if t > 0.5:
            d._bias = np.array(wind, float)
        if t >= on_at and at.t_on is None:
            at.start(t); hp = (d.x, d.y); yaw0 = d.yaw
        if hp and turns and t - on_at >= turns[0][0]:
            at.turn(turns.pop(0)[1])
        if hp and k_change and t - on_at >= k_change[0]:
            d.p["k_roll"] = d.p["k_pitch"] = k_ms2 * k_change[1]; k_change = None
        c0 = time.perf_counter()
        cmd = at.step(t, flow)
        cpu.append(time.perf_counter() - c0)
        if cmd is None:
            r, pch, yw = 500, 500, 500
        else:
            ur, uf = cmd[0] - 500, cmd[1] - 500                 # the drone pushes rotated by theta
            r, pch = 500 + math.cos(th) * ur - math.sin(th) * uf, 500 + math.sin(th) * ur + math.cos(th) * uf
            yw = cmd[2]
            if adaptive:
                at.note_sent(t, *cmd)
        yo = yw - 500
        yw = 500 if abs(yo) < yaw_dz else 500 + math.copysign(abs(yo) - yaw_dz, yo)
        d.send(r, pch, 500, yw, 0x01 if t < 0.5 else 0)
        d.step(dt_); t += dt_
        fr = d.frame("belly")
        if fr is not None and fr[1] != last_cap:
            last_cap = fr[1]; flow = ff.step(fr[0], fr[1]) or flow
            if anchor and adaptive and at.on and at.run is not None:     # the panel's keyframe map, reference at B
                from floor_map import FloorMap
                c1 = time.perf_counter()
                if fmap is None and fr[0].std() > 8:
                    fmap = FloorMap(50.0); fmap.step(fr[0], fr[1])
                elif fmap is not None:
                    pose, _ = fmap.step(fr[0], fr[1])
                    if pose:
                        at.set_anchor(dict(pose, t=fr[1]), 50.0)
                a_cpu.append(time.perf_counter() - c1)
        if hp:
            hist.append((t - on_at, 100 * math.hypot(d.x - hp[0], d.y - hp[1]), d.yaw - yaw0, at.psi_sp,
                         100 * (d.x - hp[0]), 100 * (d.y - hp[1]),
                         (getattr(at, "gain_override", None) or {}).get("KP", None),
                         (at.ad.est.get("planar") or {}).get("k") if adaptive else None,
                         tuple(at.pw), d.yaw - yaw0, at.psi))
    tail = [h for h in hist if h[0] > secs - 5]
    after = [h for h in hist if h[0] > 5]
    res = dict(state=at.state, last5_cm=round(statistics.mean(h[1] for h in tail), 1),
               max_after5_cm=round(max(h[1] for h in after), 1), max_cm=round(max(h[1] for h in hist), 1),
               yaw_err_end=round(wrap180(hist[-1][2] - hist[-1][3]), 1),
               cpu_ms_med=round(1e3 * statistics.median(cpu), 3), cpu_ms_max=round(1e3 * max(cpu), 2))
    if trace:
        res["trace"] = hist
    if a_cpu:
        res["map_ms_med"] = round(1e3 * statistics.median(a_cpu), 2); res["anchor_n"] = at.a_n
    if adaptive:
        e, y = at.ad.est.get("planar", {}), at.ad.est.get("yaw", {})
        res.update(k_hat=round(e.get("k", 0), 1), th_hat=round(e.get("theta", 0)), tau_hat=e.get("tau"),
                   dz_hat=y.get("dz"), why=at.ad.why["planar"], ywhy=at.ad.why["yaw"],
                   KP=round(at.ad.gains["KP"], 3), ymin=round(at.ad.gains["YAW_MIN"]))
    return res


def scenarios():
    """k range: online replay p10-p90 across flights 4.4-13.4 px/s^2/unit (the free open-loop fit is ill-conditioned,
    0.7-32), so x0.4 and x2 of the nominal 11.7 bracket it; plus a +-40 % mid-flight change."""
    k0 = 11.7 / K_PX_PER_MS2
    U = [(3.0, 180.0), (13.0, 0.0)]
    return [
        ("nominal", dict(k_ms2=k0)),
        ("k x0.4", dict(k_ms2=0.4 * k0)),
        ("k x2", dict(k_ms2=2 * k0)),
        ("k x0.6 at 10 s", dict(k_ms2=k0, k_change=(10.0, 0.6))),
        ("k x1.4 at 10 s", dict(k_ms2=k0, k_change=(10.0, 1.4))),
        ("theta -40", dict(k_ms2=k0, theta=-40.0)),
        ("delay +0.12 s", dict(k_ms2=k0, delay=0.17)),
        ("yaw dz 40 + U", dict(k_ms2=k0, yaw_dz=40.0, turns=U)),
        ("yaw dz 70 + U", dict(k_ms2=k0, yaw_dz=70.0, turns=U)),
        ("yaw dz 100 + U", dict(k_ms2=k0, yaw_dz=100.0, turns=U)),
    ]


def _job(a):
    adaptive, seed, kw = a
    return sim_run(adaptive, seed=seed, **kw)


def sim(seeds=6):
    from multiprocessing import Pool
    rows = []
    jobs = [(adaptive, s, kw) for name, kw in scenarios() for adaptive in (False, True) for s in range(seeds)]
    with Pool(4) as pool:                                      # 4 workers (RAM: ~150 MB each)
        res = pool.map(_job, jobs)
    it = iter(res)
    for name, kw in scenarios():
        for adaptive in (False, True):
            rs = [next(it) for _ in range(seeds)]
            row = dict(scenario=name, ctrl="adaptive" if adaptive else "fixed",
                       ok=sum(r["state"] == "on" for r in rs),
                       last5_cm_med=round(statistics.median(r["last5_cm"] for r in rs), 1),
                       last5_cm_mean=round(statistics.mean(r["last5_cm"] for r in rs), 1),
                       last5_cm_max=max(r["last5_cm"] for r in rs),
                       max_after5_cm=max(r["max_after5_cm"] for r in rs),
                       yaw_err_end_max=max(abs(r["yaw_err_end"]) for r in rs),
                       cpu_ms_med=round(statistics.median(r["cpu_ms_med"] for r in rs), 3),
                       cpu_ms_max=max(r["cpu_ms_max"] for r in rs))
            if adaptive:
                row.update({k: rs[0].get(k) for k in ("k_hat", "th_hat", "tau_hat", "dz_hat", "why", "ywhy", "KP", "ymin")})
            rows.append(row); print(row, flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    out = os.path.join(LOGS, dt.date.today().strftime("%Y%m%d") + "_adapt_validate_v1.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", out)


def _settle_job(a):
    ctrl, name, kw, seed = a
    import autotrim
    kw = dict(kw); gains = kw.pop("gains", {})
    saved = {n: getattr(autotrim, n) for n in gains}          # pool workers are reused: restore after the run
    try:
        for n, val in gains.items():
            setattr(autotrim, n, val)
        r = sim_run(ctrl != "fixed", seed=seed, trace=True, anchor=ctrl == "adaptive+anchor", **kw)
    finally:
        for n, val in saved.items():
            setattr(autotrim, n, val)
    H = r["trace"]; t = np.array([h[0] for h in H]); X = np.array([[h[4], h[5]] for h in H])
    kp = np.array([h[6] if h[6] is not None else np.nan for h in H])
    out = dict(scenario=name, ctrl=ctrl, seed=seed, state=r["state"])
    for a0 in (20, 40, 60, 80):
        m = (t >= a0) & (t < a0 + 10)
        vx = np.gradient(X[m, 0], 0.04); vy = np.gradient(X[m, 1], 0.04)
        f = np.fft.rfftfreq(len(vx), 0.04)
        P = np.abs(np.fft.rfft(vx - vx.mean())) ** 2 + np.abs(np.fft.rfft(vy - vy.mean())) ** 2
        out[f"d{a0}"] = round(float(np.hypot(X[m, 0].mean(), X[m, 1].mean())), 1)     # distance of the mean, cm
        out[f"sd{a0}"] = round(float(np.hypot(*X[m].std(0))), 1)                        # wander, cm
        out[f"osc{a0}"] = round(float(P[(f > 0.4) & (f < 1.6)].sum() / max(P[f > 0.15].sum(), 1e-9)), 2)
    m = t >= 60
    out["kp_change_pct_s"] = None if np.isnan(kp[m]).all() else round(float(100 * np.nanmax(np.abs(np.diff(kp[m]))) / 0.04 / np.nanmean(kp[m])), 2)
    out["map_ms_med"] = r.get("map_ms_med")
    return out


def settle(seeds=3):
    """Convergence to steady state: 90 s holds; distance of the mean position from the spot,
    wander sd and the 0.4-1.6 Hz share in 10 s windows, for fixed / adaptive (flow only) / adaptive + keyframe anchor."""
    from multiprocessing import Pool
    k0 = 11.7 / K_PX_PER_MS2
    SC = [("delay 0.25 s, no gust", dict(k_ms2=k0, delay=0.17, gust=0.0)),
          ("delay 0.30 s, no gust", dict(k_ms2=k0, delay=0.22, gust=0.0)),
          ("KP 0.09 gains, delay 0.25 s", dict(k_ms2=k0, delay=0.17, gust=0.0, gains=dict(KP=0.09, KV=0.15, KI=0.02))),
          ("delay 0.25 s, gusts 0.05", dict(k_ms2=k0, delay=0.17, gust=0.05)),
          ("k x0.6 at 30 s, delay 0.25 s", dict(k_ms2=k0, delay=0.17, gust=0.0, k_change=(30.0, 0.6)))]
    jobs = [(c, n, dict(kw, secs=90.0), s) for n, kw in SC for c in ("fixed", "adaptive", "adaptive+anchor") for s in range(seeds)]
    with Pool(4) as pool:
        rows = pool.map(_settle_job, jobs)
    out = os.path.join(LOGS, dt.date.today().strftime("%Y%m%d") + "_adapt_settle_v1.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("scenario | ctrl | median over seeds: dist of mean @20/40/60/80 s (cm) | sd @20/80 | osc @20/80 | worst d80 | KP change %/s")
    for n, _ in SC:
        for c in ("fixed", "adaptive", "adaptive+anchor"):
            R = [r for r in rows if r["scenario"] == n and r["ctrl"] == c]
            md = lambda k: round(statistics.median(r[k] for r in R), 1)
            print(f"{n:30s} {c:16s} d {md('d20'):4.1f} {md('d40'):4.1f} {md('d60'):4.1f} {md('d80'):4.1f} | sd {md('sd20'):3.1f} {md('sd80'):3.1f} "
                  f"| osc {md('osc20'):.2f} {md('osc80'):.2f} | worst d80 {max(r['d80'] for r in R):4.1f} | "
                  f"{[r['kp_change_pct_s'] for r in R]} | {[r['state'] for r in R].count('on')}/{len(R)} on")
    print("wrote", out)


if __name__ == "__main__":
    if "--settle" in sys.argv:
        settle(); sys.exit()
    a = sys.argv[1:]
    n = int(a[a.index("--seeds") + 1]) if "--seeds" in a else 6
    if "--replay" in a or "--sim" not in a:
        replay()
    if "--sim" in a or "--replay" not in a:
        sim(n)
