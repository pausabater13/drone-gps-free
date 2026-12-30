#!/usr/bin/env python3
"""takeoff_landing.py - how far the drone shifts at take-off and landing, measured from the flight logs, and the
smooth take-off / landing logic (behind drone_keys.py --smooth-tl, default OFF) checked in sim_drone.

Purpose : take off and land smoothly and precisely (the uncorrected drone shifts a lot). T = firmware one-key
          take-off (flag 0x01 x21 packets); the belly flow is blind ~1.3-2.5 s after T while the forward push acts;
          L = flag 0x02 and the hold switches OFF, so the descent is never corrected.
Measure : per airborne segment (T..L/Q from logs/*_wifi_keys.log, flow from logs/*_flight/flow.csv):
          blind_s = first usable flow frame - T; run-out = largest |integrated body flow| in the first 8 s after
          the first frame (px at the current height: the blind part is NOT seen, so a lower bound) and where it ends;
          landing shift = integrated flow from L to the last usable frame before touchdown (flow lost or stopped).
          cm = px * 50 / 457 (height 0.5 m and F 457 px both U; the height falls during descent, so landing cm
          is an upper bound).  -> logs/<date>_takeoff_landing_v1.csv
Sim     : python3 takeoff_landing.py --sim  current (trim from 0, hold off at L, firmware land) vs smooth
          (trim/push prior from the previous flight, keyframe anchor from the first floor frame, hold on during a
          throttle descent, ground detected from the flow zoom h_rel or lost floor, then 0x02; timeout -> plain 0x02).
Labels  : measured numbers M (logs) with the cm scale U; sim numbers D.
Run     : python3 takeoff_landing.py --measure | --sim [--seeds 6] | --selftest
"""
import csv, datetime as dt, math, os, statistics, sys
import numpy as np
from adapt_evidence import key_segments, sessions, LOGS
from hold_ctrl import Hold

CM_PER_PX = 50.0 / 457.0           # at 0.5 m with F 457 px (U)
RUNOUT_S = 8.0


def measure():
    hold = Hold(); S = sessions(); rows = []
    for log, T, end, us, heads in key_segments():
        sess = [s for s in S if float(s[1][0]["t"]) <= T + 2 and float(s[1][-1]["t"]) >= T + 4]
        if not sess:
            continue
        d, F, C = sess[0]
        ok = [(float(r["t"]), *hold.body(float(r["vx"]), float(r["vy"]))) for r in F
              if r["ok"] == "True" and r["vx"] not in ("", "None")]
        A = np.array([o for o in ok if T <= o[0] <= end + 6.0])
        if len(A) < 20:
            continue
        has_L = end < T + 599
        row = dict(log=log, T=dt.datetime.fromtimestamp(T).strftime("%H:%M:%S"), blind_s=round(A[0, 0] - T, 2))
        m = A[:, 0] <= A[0, 0] + RUNOUT_S
        P = run_integral(A[m])
        dist = np.hypot(P[:, 0], P[:, 1]); i = int(np.argmax(dist))
        row.update(runout_max_px=round(float(dist[i])), runout_max_cm=round(float(dist[i]) * CM_PER_PX, 1),
                   runout_t_s=round(float(A[m][i, 0] - T), 1), runout_dir_deg=round(math.degrees(math.atan2(P[i, 0], P[i, 1]))),
                   end8_px=round(float(dist[-1])), end8_cm=round(float(dist[-1]) * CM_PER_PX, 1))
        if has_L:
            L = [o for o in A if o[0] >= end]
            stop = []
            for o in L:                                    # touchdown: flow lost (gap) or ~still for 0.3 s
                if stop and o[0] - stop[-1][0] > 0.3:
                    break
                stop.append(o)
                if len(stop) > 6 and all(math.hypot(q[1], q[2]) < 40 for q in stop[-6:]):
                    break
            if len(stop) >= 3:
                PL = run_integral(np.array(stop))
                row.update(land_s=round(stop[-1][0] - end, 2), land_px=round(float(np.hypot(*PL[-1]))),
                           land_cm=round(float(np.hypot(*PL[-1])) * CM_PER_PX, 1), land_frames=len(stop))
            else:
                row.update(land_s=None, land_px=None, land_cm=None, land_frames=len(stop))
        else:
            row.update(land_s=None, land_px=None, land_cm=None, land_frames="no L (self-landing or Q)")
        row["labels"] = "M px (flow); cm U (0.5 m, F 457); run-out excludes the blind part"
        rows.append(row); print(row)
    out = os.path.join(LOGS, "20261230_takeoff_landing_v1.csv")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", out)


def run_integral(A):
    """Integrated body flow (px), trapezoid; gaps > 0.25 s add nothing."""
    P = np.zeros((len(A), 2))
    for j in range(1, len(A)):
        dtj = A[j, 0] - A[j - 1, 0]
        P[j] = P[j - 1] + (0.5 * (A[j, 1:3] + A[j - 1, 1:3]) * dtj if dtj < 0.25 else 0.0)
    return P


# ------------------------------------------------------------------ sim
def flight(smooth, seed=0, prior=None, blind_s=2.0, push=(0.0, 0.45), gust=0.05, k_ms2=6.4, delay=0.17,
           hover_s=12.0, land_timeout_s=8.0, verbose=False, trace=None):
    """One take-off -> hover -> landing in sim_drone. push = steady body push m/s^2 (forward ~0.27-0.6 from fits,
    D). blind_s = belly flow unusable after T (logs 1.3-2.5 s). Returns metrics and the trim/estimate to carry."""
    from sim_drone import SimDrone, load_params
    from floor_flow import FloorFlow
    from floor_map import FloorMap
    from hold_ctrl import DEFAULT
    import adapt, autotrim
    p = {kk: (v["value"] if isinstance(v, dict) else v) for kk, v in load_params({}).items()}
    p.update(gust_sd=gust, bias_rw_sd=0.0, bias_tau_s=1e9, takeoff_h_m=0.5, k_roll=k_ms2, k_pitch=k_ms2,
             cmd_delay_s=delay)
    d = SimDrone(p, seed=seed); d._bias = np.array(push, float)
    hold = Hold(dict(DEFAULT, cam_to_body_deg=0.0, flip_yaw=True))
    at = adapt.AdaptiveTrim(hold) if smooth else autotrim.AutoTrim(hold)
    tl = SmoothTL() if smooth else None
    ff, fmap = FloorFlow(), None
    dt_, t, last_cap, flow = 1 / 25, 0.0, None, None
    T = 0.5; at.start(T)
    if smooth and prior:
        at.apply_prior(prior)
    state, t_L, touch, thr, flags, lifted = "takeoff", None, None, 500, 0, None
    hist = []
    while t < T + hover_s + land_timeout_s + 3:
        flags = 0x01 if T <= t < T + 0.84 else 0
        if state == "takeoff" and t >= T + 0.84:
            state = "hover"
        if state == "hover" and t >= T + hover_s:
            state, t_L = "land", t
            if not smooth:
                at.stop("off (L)")
            else:
                tl.start(t)
        thr = 500
        if state == "land":
            if smooth:
                thr, fl2 = tl.step(t, flow, at)
                flags |= fl2
            elif t - t_L < 0.84:
                flags |= 0x02
        cmd = at.step(t, flow) if at.on else None
        r, pch, yw = (500, 500, 500) if cmd is None else cmd
        if smooth and cmd is not None:
            at.note_sent(t, r, pch, yw)
        d.send(r, pch, thr, yw, flags)
        d.step(dt_); t += dt_
        if lifted is None and d.z > 0.02:
            lifted = (d.x, d.y)
        fr = d.frame("belly")
        if fr is not None and fr[1] != last_cap:
            last_cap = fr[1]
            if fr[1] < T + blind_s or d.z < 0.04:            # blind: on/near the ground or blurred (logs)
                ff.reset(); flow = None
            else:
                flow = ff.step(fr[0], fr[1]) or flow
                if smooth and at.on and at.last_flow_t is not None:
                    if fmap is None and fr[0].std() > 8:
                        fmap = FloorMap(50.0); fmap.step(fr[0], fr[1])
                    elif fmap is not None:
                        pose, _ = fmap.step(fr[0], fr[1])
                        if pose:
                            at.set_anchor(dict(pose, t=fr[1]), 50.0)
        if lifted:
            hist.append((t - T, 100 * math.hypot(d.x - lifted[0], d.y - lifted[1]), d.z, state))
            if trace is not None:                            # (t s, x cm, y cm, z m, state) from the lift-off spot
                trace.append((t - T, 100 * (d.x - lifted[0]), 100 * (d.y - lifted[1]), d.z, state))
        if d.landed and t_L is not None and touch is None:
            touch = (t, d.x, d.y)
            break
    to = [h for h in hist if h[0] <= 8.0]
    hov = [h for h in hist if hover_s - 3 <= h[0] <= hover_s]
    res = dict(runout_max_cm=round(max(h[1] for h in to), 1), at_8s_cm=round(to[-1][1], 1),
               hover_end_cm=round(statistics.mean(h[1] for h in hov), 1))
    if touch:
        res.update(land_err_cm=round(100 * math.hypot(touch[1] - lifted[0], touch[2] - lifted[1]), 1),
                   land_s=round(touch[0] - t_L, 1), how=(tl.how if smooth else "0x02"))
    else:
        res.update(land_err_cm=None, land_s=None, how="not landed")
    carry = at.prior() if smooth else None
    return res, carry


class SmoothTL:
    """Landing with the hold ON: wait until over the spot (or LAND_WAIT_S), descend with throttle LAND_THR (< 500 =
    descend in the altitude-hold mode, U), send 0x02 when the floor zooms in (h_rel < GROUND_HREL), the floor image
    is lost for GROUND_LOST_S, or LAND_TIMEOUT_S passed (fallback = plain firmware landing)."""
    LAND_THR = 330            # stick units (0x80 = 500 centre): ~0.27 m/s down at k_z 0.8 (sim, U on the drone)
    SPOT_CM, LAND_WAIT_S = 10.0, 3.0
    GROUND_HREL, GROUND_LOST_S, LAND_TIMEOUT_S = 0.45, 0.4, 6.0

    def __init__(self):
        self.t0, self.phase, self.how, self.t_lost, self.t_desc = None, "off", None, None, None

    def start(self, now):
        self.t0, self.phase, self.how, self.t_lost, self.t_desc = now, "settle", None, None, None

    def step(self, now, flow, at, h_ratio="flow", flat=False):
        """Returns (throttle, flags) for this tick; switches the hold off once 0x02 is sent. h_ratio: height now /
        height at the descent start from another source (--cautious: the map pose; None = unknown, then only the
        lost / flat / timeout rules); default "flow" = h_rel. flat: belly view flat (touchdown)."""
        if self.phase == "done":
            return 500, (0x02 if now - self.t_done < 0.84 else 0)
        off_cm = math.hypot(*at.pos) * 50 / 457 if at.on else 0.0
        if self.phase == "settle":
            if off_cm < self.SPOT_CM or now - self.t0 > self.LAND_WAIT_S:
                self.phase, self.t_desc = "descend", now
            return 500, 0
        fresh = bool(flow and flow.get("ok") and now - flow["t"] < 0.3)
        h = ((flow or {}).get("h_rel", 1.0) if fresh else None) if h_ratio == "flow" else h_ratio
        self.t_lost = None if fresh else (self.t_lost or now)
        why = None
        if h is not None and h < self.GROUND_HREL:
            why = f"floor zoom h {h:.2f} of the start"
        elif flat:
            why = "belly flat"
        elif self.t_lost and now - self.t_lost > self.GROUND_LOST_S:
            why = "floor image lost"
        elif now - self.t0 > self.LAND_TIMEOUT_S:
            why = "timeout"
        if why:
            self.phase, self.how, self.t_done = "done", why, now
            if at.on:
                at.stop("off (landing: " + why + ")")
            return 500, 0x02
        return self.LAND_THR, 0


def sim(seeds=6):
    """Current vs smooth over seeds; smooth gets the previous flight's carry (the first seed's flight 1 starts cold)."""
    from multiprocessing import Pool
    jobs = [(sm, s) for sm in (False, True) for s in range(seeds)]
    with Pool(4) as pool:
        R = pool.map(_pair, jobs)
    for sm in (False, True):
        rr = [r for (a, s), r in zip(jobs, R) if a == sm]
        for key in ("runout_max_cm", "at_8s_cm", "hover_end_cm", "land_err_cm", "land_s"):
            vals = [x[1][key] for x in rr if x[1].get(key) is not None]
            print(f"{'smooth ' if sm else 'current'} {key:14s} median {statistics.median(vals):5.1f}  max {max(vals):5.1f}  "
                  f"(flight-1 median {statistics.median([x[0][key] for x in rr if x[0].get(key) is not None]):5.1f})")
        print("   landing how:", [x[1].get("how") for x in rr])
    out = os.path.join(LOGS, dt.date.today().strftime("%Y%m%d") + "_takeoff_landing_sim_v1.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["smooth", "seed", "flight", "runout_max_cm", "at_8s_cm", "hover_end_cm", "land_err_cm", "land_s", "how"])
        for (sm, s), r in zip(jobs, R):
            for i, x in enumerate(r):
                w.writerow([sm, s, i + 1] + [x.get(k) for k in ("runout_max_cm", "at_8s_cm", "hover_end_cm", "land_err_cm", "land_s", "how")])
    print("wrote", out)


def _pair(a):
    """Two flights in a row (flight 2 starts from flight 1's carry when smooth)."""
    sm, s = a
    r1, c = flight(sm, seed=s)
    r2, _ = flight(sm, seed=100 + s, prior=c)
    return (r1, r2)


def selftest():
    tl = SmoothTL()
    class At:
        on, pos = True, [0.0, 0.0]
        def stop(self, why): self.on = False
    a = At(); tl.start(0.0)
    assert tl.step(0.1, {"ok": True, "t": 0.1, "h_rel": 1.0}, a) == (500, 0)          # over the spot: settle -> descend
    assert tl.step(0.2, {"ok": True, "t": 0.2, "h_rel": 0.9}, a) == (SmoothTL.LAND_THR, 0)
    assert tl.step(0.3, {"ok": True, "t": 0.3, "h_rel": 0.4}, a)[1] == 0x02 and not a.on and tl.how.startswith("floor zoom")
    tl2, a2 = SmoothTL(), At(); tl2.start(0.0); tl2.step(0.1, None, a2)
    for i in range(20):
        th, fl = tl2.step(0.2 + i * 0.04, None, a2)
    assert fl == 0x02 and tl2.how == "floor image lost", tl2.how
    tl3, a3 = SmoothTL(), At(); a3.pos = [5000.0, 0.0]; tl3.start(0.0)
    for i in range(300):
        th, fl = tl3.step(i * 0.04, {"ok": True, "t": i * 0.04, "h_rel": 1.0}, a3)
        if fl:
            break
    assert tl3.how == "timeout" and i * 0.04 >= SmoothTL.LAND_TIMEOUT_S - 0.05, (tl3.how, i)
    print("selftest OK")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--measure" in a:
        measure()
    elif "--sim" in a:
        sim(int(a[a.index("--seeds") + 1]) if "--seeds" in a else 6)
    elif "--selftest" in a:
        selftest()
    else:
        print(__doc__)
