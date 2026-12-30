#!/usr/bin/env python3
"""run_evidence.py - collect the evidence of one run automatically, to understand the errors of each run and find
solutions by reasoning (not by training). It only gathers numbers; the diagnosis, cause and fix are reasoned by hand
in logs/<date>_run_review_vN.md.

Inputs  : a keys log (logs/*_wifi_keys.log; default the newest) and the panel recording (logs/*_flight/) that overlaps
          each take-off: link.csv (fps), frames/*_belly.jpg (brightness, sharpness), flow.csv (ok, resp, velocity),
          events.csv; the keys log's own lines (WATCHDOG, gate, SIGN?, Q/L).
Outputs : logs/<log date>_run_evidence_vN.md (next free N; never overwrites): per take-off the numbers next to the
          good-flight ranges (M, flights with good light), automatic flags, and empty review
          headings to fill by hand.
Run     : python3 run_evidence.py [--log logs/<date>_<time>_wifi_keys.log]
          (drone_keys.py starts it by itself when it quits after a real flight, not in --dry-run / --sim)
Labels  : M = from logs; cm = px x 50 / 457 (height 0.5 m and F 457 px both U).
"""
import csv, datetime as dt, glob, math, os, re, statistics, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
CM_PER_PX = 50.0 / 457.0
LOCK_RESP = 0.3
# good-flight ranges (M, flight logs in good light; cautious.py header / seg_stats): [lo, hi]
GOOD = {"fps_before_T": (16.2, 23.0), "lock_s": (1.51, 2.26), "gap_after_lock_s": (0.05, 0.57),
        "belly_brightness_air": (136, 175), "belly_sharpness_air": (57, 540), "ok_frac": (0.62, 1.0)}


def segments(log):
    day = dt.datetime.strptime(os.path.basename(log)[:8], "%Y%m%d").date()
    T, out, lines = None, [], []
    for ln in open(log, errors="replace").read().splitlines():
        m = re.match(r"(\d\d):(\d\d):(\d\d\.\d+) (.*)", ln)
        if not m:
            continue
        hh, mm, ss, txt = int(m.group(1)), int(m.group(2)), float(m.group(3)), m.group(4)
        t = dt.datetime.combine(day, dt.time(hh, mm, int(ss), int(round((ss % 1) * 1e6)) % 1000000)).timestamp()
        if txt.startswith("T: takeoff") and T is None:
            T, lines = t, []
        if T is not None and not txt.startswith("tx ") and not txt.startswith("auto-trim on"):
            lines.append((round(t - T, 2), txt[:160]))
        if T is not None and (txt.startswith("L:") or txt.startswith("Q:") or txt.startswith("ESC")
                              or "WATCHDOG E-STOP" in txt):
            out.append((T, t, lines)); T = None
    if T is not None:
        out.append((T, T + 60, lines))
    return out


def recording(T):
    for d in sorted(glob.glob(os.path.join(LOGS, "*_flight"))):
        fp = os.path.join(d, "flow.csv")
        if not os.path.exists(fp):
            continue
        F = list(csv.DictReader(open(fp)))
        if F and float(F[0]["t"]) <= T + 2 and float(F[-1]["t"]) >= T + 2:
            return d, F
    return None, None


def frame_stats(d, t0, t1, step=3):
    import cv2
    fr = sorted(glob.glob(os.path.join(d, "frames", "*_belly.jpg")))
    sel = [f for f in fr if t0 <= float(os.path.basename(f).split("_")[0]) < t1][::step]
    vals = []
    for f in sel:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is not None:
            vals.append((float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var())))
    n_all = sum(1 for f in fr if t0 <= float(os.path.basename(f).split("_")[0]) < t1)
    if not vals:
        return None
    return {"brightness": round(statistics.median(v[0] for v in vals)), "sharpness": round(statistics.median(v[1] for v in vals), 1),
            "saved_fps": round(n_all / max(1e-6, t1 - t0), 1)}


def one(T, end, lines):
    from hold_ctrl import Hold
    hold = Hold()
    ev = {"T": dt.datetime.fromtimestamp(T).strftime("%H:%M:%S.%f")[:-4], "duration_s": round(end - T, 2)}
    d, F = recording(T)
    if d is None:
        ev["recording"] = None
        return ev, lines
    ev["recording"] = os.path.relpath(d, HERE)
    lp = os.path.join(d, "link.csv")
    if os.path.exists(lp):
        L = [(float(r["t"]), float(r["fps"])) for r in csv.DictReader(open(lp))]
        pre = [f for t, f in L if t <= T]
        air = [f for t, f in L if T < t <= end + 1]
        ev["fps_before_T"] = pre[-1] if pre else None
        ev["fps_in_flight"] = [round(x, 1) for x in air] or None
    R = [(float(r["t"]) - T, r["ok"] == "True" and r["vx"] not in ("", "None"), float(r["resp"] or 0), r)
         for r in F if T <= float(r["t"]) <= end]
    ok = [x for x in R if x[1]]
    ev["flow_samples"] = len(R)
    ev["first_ok_s"] = round(ok[0][0], 2) if ok else None
    good = [x for x in R if x[1] and x[2] >= LOCK_RESP]
    ev["lock_s"] = round(good[0][0], 2) if good else None
    if good:
        after = [x for x in R if x[0] >= good[0][0]]
        ev["ok_frac"] = round(sum(1 for x in after if x[1] and x[2] >= LOCK_RESP) / len(after), 2)
        ev["resp_median_ok"] = round(statistics.median(x[2] for x in ok), 2)
        gap, last = 0.0, good[0][0]
        for x in good:
            gap, last = max(gap, x[0] - last), x[0]
        gap = max(gap, (end - T) - last) if (end - T) - last < 2 else gap
        ev["gap_after_lock_s"] = round(gap, 2)
        sp = [math.hypot(*hold.body(float(x[3]["vx"]), float(x[3]["vy"]))) for x in good]
        ev["speed_px_s_max"], ev["speed_px_s_median"] = round(max(sp)), round(statistics.median(sp))
        P, prev = np.zeros(2), None
        dmax = 0.0
        for x in good:
            v = np.array(hold.body(float(x[3]["vx"]), float(x[3]["vy"])))
            if prev is not None and x[0] - prev[0] < 0.25:
                P += 0.5 * (v + prev[1]) * (x[0] - prev[0])
            prev = (x[0], v); dmax = max(dmax, float(np.hypot(*P)))
        ev["runout_after_lock_cm"] = round(dmax * CM_PER_PX, 1)
    fs = frame_stats(d, T + 2, min(end, T + 4))
    if fs:
        ev["belly_brightness_air"], ev["belly_sharpness_air"], ev["saved_fps_air"] = fs["brightness"], fs["sharpness"], fs["saved_fps"]
    return ev, lines


def flags(ev):
    out = []
    for k, (lo, hi) in GOOD.items():
        v = ev.get(k)
        if v is None:
            if k in ("lock_s",):
                out.append(f"{k}: never (no floor lock)")
            continue
        if k == "gap_after_lock_s" and v > 0.7:
            out.append(f"{k} {v} > 0.7 s (good flights <= {hi})")
        elif k != "gap_after_lock_s" and not lo <= v <= hi and not (k == "belly_sharpness_air" and v > hi):
            out.append(f"{k} {v} outside the good-flight range {lo}-{hi}")
    f = ev.get("fps_in_flight") or []
    if f and min(f) < 15:
        out.append(f"link fps fell to {min(f)} in flight (< 15)")
    return out


def main():
    a = sys.argv[1:]
    log = a[a.index("--log") + 1] if "--log" in a else max(glob.glob(os.path.join(LOGS, "*_wifi_keys.log")), key=os.path.getmtime)
    segs = segments(log)
    date = os.path.basename(log)[:8]
    n = 1
    while os.path.exists(os.path.join(LOGS, f"{date}_run_evidence_v{n}.md")):
        n += 1
    out = os.path.join(LOGS, f"{date}_run_evidence_v{n}.md")
    md = [f"# Run evidence v{n}: {os.path.basename(log)} (automatic, {dt.datetime.now():%d %b %Y %H:%M})",
          "Numbers M from the logs; cm U (0.5 m, F 457 px). Good-flight ranges: flights in good light (M).", ""]
    if not segs:
        md.append("No take-off (T) in this log.")
    for i, (T, end, lines) in enumerate(segs, 1):
        ev, lines = one(T, end, lines)
        md += [f"## Take-off {i} at {ev['T']} ({ev['duration_s']} s)", "", "| quantity | value | good flights |", "|---|---|---|"]
        for k, v in ev.items():
            if k in ("T", "duration_s"):
                continue
            g = GOOD.get(k)
            md.append(f"| {k} | {v} | {'' if g is None else f'{g[0]}-{g[1]}'} |")
        fl = flags(ev)
        md += ["", "Automatic flags: " + ("; ".join(fl) if fl else "none"), "", "Log lines (s after T):"]
        md += [f"    {t:+7.2f}  {txt}" for t, txt in lines[:40]]
        md.append("")
    md += ["## Review (by hand, reasoned: logs/<date>_run_review_vN.md)",
           "- What went wrong (evidence):", "- Physical cause:", "- Fix and how it was checked (replay / sim):",
           "- Still assumed:"]
    open(out, "w").write("\n".join(md) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
