#!/usr/bin/env python3
"""probes.py - three safe measurements of the video / link budget of the WiFi toy drone.

Run with drone on, NO motors.

Purpose : measure what cam_scheduler.py needs (camera-switch blank gap and settle time), how fast
          the phone's RSSI can be read, and what the video stream delivers.
Safety  : the only thing sent towards the drone is the camera toggle, through the panel (GET /cam).
          Everything else only reads (GET /panel, GET /stream, read-only adb shell). No flight
          commands, ever. (The panel itself keeps asking the drone for video, as it always does.)
Inputs  : drone_video.py running in its default phone mode (http://127.0.0.1:8770; /cam does
          nothing with --direct); link_rate needs only adb. Keep drone and scene STILL for
          switch_time, with visibly different, textured views for the front and belly cameras.
Outputs : one printed result line per measurement, appended to logs/<date>_probes.csv
          (time,probe,item,metric,value). switch_time also saves one JPEG per camera in logs/.
Probes  : switch_time  N toggles (default 10, half per direction, ends on the starting camera).
                       blank = last old frame -> first new frame, minus the normal frame interval.
                       settle = first new frame -> first of 3 frames with mean luma within 3 %.
                       cmd_delay = /cam call -> last old frame.
          link_rate    3 adb ways to read RSSI, 20 s each: reads/s, value changes, recommendation.
          video_budget 60 s: fps, complete %, bitrate, frame sizes, frame-gap histogram. No
                       command stream is added or compared here.
Run     : python3 probes.py switch_time --start-camera belly   (or front; omit -> named A / B)
          python3 probes.py link_rate | video_budget | all
          python3 probes.py --selftest                        (offline: no network, no adb)
Needs   : numpy, opencv (already installed).
"""
import argparse, csv, datetime, io, json, os, re, statistics, subprocess, sys, threading, time, urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(HERE, "logs")
URL = "http://127.0.0.1:8770"


def record(probe, item, metrics):
    """Print one result line and append one CSV row per metric."""
    print(f"{probe} {item}: " + "  ".join(f"{k}={v}" for k, v in metrics.items()), flush=True)
    os.makedirs(LOGDIR, exist_ok=True)
    path = os.path.join(LOGDIR, datetime.date.today().strftime("%Y%m%d") + "_probes.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "probe", "item", "metric", "value"])
        now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        w.writerows([now, probe, item, k, v] for k, v in metrics.items())


# ---------------------------------------------------------------- frames

def get(path, timeout=3):
    return urllib.request.urlopen(URL + path, timeout=timeout).read()


def parts(fp):
    """Yield the JPEG of every part of a multipart/x-mixed-replace stream."""
    while True:
        line = fp.readline()
        if not line:
            return
        if not line.lower().startswith(b"content-length:"):
            continue
        n = int(line.split(b":")[1])
        while fp.readline().strip():                 # rest of the part header
            pass
        jpg = fp.read(n)
        if len(jpg) < n:
            return
        yield jpg


class Stream:
    """Background reader of /stream: .frames = [(arrival time, jpeg)]. The panel repeats the last
    frame after 2 s without a new one; byte-identical repeats are dropped."""
    def __init__(self):
        self.frames, self.err, self.done = [], None, False
        self.resp = urllib.request.urlopen(URL + "/stream", timeout=10)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            last = None
            for jpg in parts(self.resp):
                t = time.time()
                if jpg != last:
                    self.frames.append((t, jpg)); last = jpg
                if self.done:
                    break
        except Exception as e:
            self.err = type(e).__name__
        finally:
            self.resp.close()


def image_stats(jpg):
    """(mean luma, 16x12 thumbnail) of a JPEG, or None if it cannot be decoded."""
    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if im is None:
        return None
    return float(im.mean()), cv2.resize(im, (16, 12), interpolation=cv2.INTER_AREA).astype(float)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-6 else 0.0     # flat (blank) picture = no match


def analyse_switch(frames, t_call, tol=0.03, run=3):
    """frames: [(t, mean_luma, thumb)]. Returns None when no switch is seen, else dict with
    gap_s (blank), settle_s (None if never stable), cmd_delay_s, dt_s, i_new."""
    pre = [f for f in frames if f[0] <= t_call]
    if len(pre) < 6:
        return None
    ref = np.mean([f[2] for f in pre[-10:]], axis=0)
    pre_min = min(corr(f[2], ref) for f in pre[-10:])
    thr = min(0.75, max(0.3, pre_min - 0.15))
    dt = statistics.median(b[0] - a[0] for a, b in zip(pre, pre[1:]))
    for i in range(len(pre), len(frames) - 1):
        if corr(frames[i][2], ref) < thr and corr(frames[i + 1][2], ref) < thr:    # not a one-off glitch
            break
    else:
        return None
    settle = None
    for j in range(i, len(frames) - run + 1):
        y = [f[1] for f in frames[j:j + run]]
        if max(y) - min(y) <= tol * max(statistics.mean(y), 1.0):
            settle = frames[j][0] - frames[i][0]
            break
    return {"gap_s": max(0.0, frames[i][0] - frames[i - 1][0] - dt), "settle_s": settle,
            "cmd_delay_s": max(0.0, frames[i - 1][0] - t_call), "dt_s": dt, "i_new": i,
            "still": pre_min > 0.6}


def med_max(vals):
    v = [x for x in vals if x is not None]
    return (round(1000 * statistics.median(v)), round(1000 * max(v))) if v else (None, None)


# ---------------------------------------------------------------- probes

def check_panel():
    try:
        p = json.loads(get("/panel"))
    except Exception as e:
        sys.exit(f"panel not reachable at {URL} ({type(e).__name__}): start drone_video.py first")
    if not p.get("fps") or p.get("age_ms") is None or p["age_ms"] > 1000:
        sys.exit(f"panel has no live video (fps={p.get('fps')}, age_ms={p.get('age_ms')})")
    return p


def switch_time(n=10, start_camera=None, pre_s=2.0, post_s=3.0):
    check_panel()
    n += n % 2                                       # even: end on the camera we started with
    other = {"belly": "front", "front": "belly"}.get(start_camera, "B")
    names = [start_camera or "A", other]
    results, sent = {0: [], 1: []}, 0
    try:
        for k in range(n):
            d = k % 2                                # 0: start -> other, 1: back
            item = f"{names[d]}->{names[1 - d]}"
            s = Stream(); time.sleep(pre_s)
            t_call = time.time(); get("/cam"); sent += 1
            time.sleep(post_s); s.done = True
            fr, jpgs = [], []
            for t, j in list(s.frames):
                st = image_stats(j)
                if st:
                    fr.append((t, *st)); jpgs.append(j)
            r = analyse_switch(fr, t_call)
            if r is None:
                record("switch_time", f"{item}#{k + 1}", {"detected": 0, "frames": len(fr), "stream_error": s.err})
                continue
            if k < 2:                                # one picture per camera, to check which is which
                os.makedirs(LOGDIR, exist_ok=True)
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                open(os.path.join(LOGDIR, f"{stamp}_probe_camera_{names[1 - d]}.jpg"), "wb").write(jpgs[-1])
            results[d].append(r)
            record("switch_time", f"{item}#{k + 1}", {
                "detected": 1, "blank_ms": round(1000 * r["gap_s"]),
                "settle_ms": None if r["settle_s"] is None else round(1000 * r["settle_s"]),
                "cmd_delay_ms": round(1000 * r["cmd_delay_s"]), "frame_ms": round(1000 * r["dt_s"]),
                "scene_still": int(r["still"])})
    finally:
        if sent % 2:                                 # interrupted: toggle back
            get("/cam")
    for d in (0, 1):
        rs = results[d]
        g, s_, c = (med_max([r[key] for r in rs]) for key in ("gap_s", "settle_s", "cmd_delay_s"))
        record("switch_time", f"{names[d]}->{names[1 - d]}_summary", {
            "n": len(rs), "blank_ms_median": g[0], "blank_ms_max": g[1], "settle_ms_median": s_[0],
            "settle_ms_max": s_[1], "never_settled": sum(r["settle_s"] is None for r in rs),
            "cmd_delay_ms_median": c[0]})
    both = results[0] + results[1]
    if any(r["settle_s"] is not None for r in both):
        from cam_scheduler import plan
        gap, settle = (med_max([r[key] for r in both])[0] / 1000 for key in ("gap_s", "settle_s"))
        fps = round(1 / statistics.median(r["dt_s"] for r in both), 1)
        p = plan(gap, settle, cam_fps=fps)
        record("switch_time", "scheduler_plan", {"gap_s": gap, "settle_s": settle, "cam_fps": fps,
               "front_fps": round(p["front_fps"], 2) if p else "infeasible"})


LINK_CMDS = {
    "cmd_wifi_status": "cmd wifi status",
    "dumpsys_grep": "dumpsys wifi | grep RSSI",
    "proc_net_wireless": "cat /proc/net/wireless",
}


def parse_rssi(name, out):
    if name == "proc_net_wireless":
        m = re.search(r"wlan0:\s+\S+\s+\S+\s+(-?\d+)", out)
        return int(m.group(1)) if m else None
    lines = [l for l in out.splitlines() if "mWifiInfo" in l] or out.splitlines()
    m = [v for l in lines for v in re.findall(r"RSSI: (-\d+)", l)]
    return int(m[-1]) if m else None


def link_rate(secs=20.0):
    best = None
    for name, cmd in LINK_CMDS.items():
        vals, calls, t0 = [], 0, time.time()
        while time.time() - t0 < secs:
            calls += 1
            try:
                out = subprocess.run(["adb", "shell", cmd], capture_output=True, text=True, timeout=8).stdout
            except FileNotFoundError:
                sys.exit("adb not found on PATH")
            except subprocess.TimeoutExpired:
                out = ""
            v = parse_rssi(name, out)
            if v is not None:
                vals.append(v)
            elif calls >= 5 and not vals:
                break                                # this way does not work here
        el = time.time() - t0
        rate = len(vals) / el
        changes = sum(a != b for a, b in zip(vals, vals[1:]))
        ok = len(vals) >= 0.9 * calls
        record("link_rate", name, {"works": int(ok), "calls": calls, "reads_per_s": round(rate, 2),
               "changes_per_s": round(changes / el, 2), "distinct": len(set(vals)),
               "rssi_min": min(vals, default=None), "rssi_max": max(vals, default=None)})
        if ok and (best is None or rate > best[1]):
            best = (name, rate, changes)
    if best is None:
        record("link_rate", "recommend", {"command": "none works (phone connected and on the drone WiFi?)"})
    else:
        record("link_rate", "recommend", {"command": LINK_CMDS[best[0]], "reads_per_s": round(best[1], 2),
               "warning": "value never changed, check by moving the phone" if not best[2] else ""})


def video_budget(secs=60.0, every=0.5):
    check_panel()
    s, samples, t0 = Stream(), [], time.time()
    while time.time() - t0 < secs:
        try:
            samples.append(json.loads(get("/panel")))
        except Exception:
            pass
        time.sleep(every)
    s.done = True
    fr = list(s.frames)
    if len(samples) < 2 or len(fr) < 2:
        record("video_budget", "result", {"error": "too little data", "samples": len(samples),
               "frames": len(fr), "stream_error": s.err})
        return
    col = lambda f: [v for v in map(f, samples) if v is not None]
    stat = lambda v, fn: round(fn(v), 2) if v else None
    fps, mbit = col(lambda p: p.get("fps")), col(lambda p: p.get("mbit_s"))
    rssi = col(lambda p: (p.get("link") or {}).get("rssi_dbm"))
    ping = col(lambda p: (p.get("link") or {}).get("ping_ms"))
    ok = samples[-1]["frames"] - samples[0]["frames"]          # panel complete_pct is since its start,
    lost = samples[-1]["dropped"] - samples[0]["dropped"]      # so use the counters of this window
    record("video_budget", "stream", {
        "fps_frames": round((len(fr) - 1) / (fr[-1][0] - fr[0][0]), 1), "fps_panel_median": stat(fps, statistics.median),
        "complete_pct": round(100 * ok / (ok + lost), 1) if ok + lost else None,
        "mbit_s_median": stat(mbit, statistics.median), "rssi_dbm_median": stat(rssi, statistics.median),
        "ping_ms_median": stat(ping, statistics.median)})
    kb = np.array([len(j) for _, j in fr]) / 1000
    record("video_budget", "frame_size_kB", {k: round(float(np.percentile(kb, q)), 1)
           for k, q in (("min", 0), ("p10", 10), ("median", 50), ("p90", 90), ("max", 100))})
    gaps = 1000 * np.diff([t for t, _ in fr])
    edges = [0, 40, 60, 90, 120, 180, 300, 600, float("inf")]
    hist = np.histogram(gaps, edges)[0]
    record("video_budget", "gap_hist_ms", {f"{a}-{b}": int(c) for a, b, c in zip(edges, edges[1:], hist)})
    record("video_budget", "gap_ms", {"median": round(float(np.median(gaps))), "p95": round(float(np.percentile(gaps, 95))),
           "max": round(float(gaps.max()))})


# ---------------------------------------------------------------- selftest

def selftest(verbose=True):
    """Synthetic 20 fps stream with a known switch: through the multipart parser, JPEG decode and
    detector. Gap and settle must come back within one frame."""
    rng = np.random.default_rng(3)
    scene = [cv2.resize(rng.integers(60, 200, (6, 8)).astype(np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
             for _ in range(2)]
    dt, t_call, delay = 0.05, 2.0, 0.1
    for gap, settle in ((0.1, 0.0), (0.2, 0.2), (0.3, 0.1)):
        t_last = t_call + delay
        t_new = t_last + dt + gap
        old = [(k * dt, 0, 1.0) for k in range(int(round(t_last / dt)) + 1)]
        new = [(t_new + k * dt, 1, 1.0 if k * dt >= settle - 1e-9 else 0.5 + 0.4 * k * dt / settle) for k in range(20)]
        times, raw = [], b""
        for t, cam, gain in old + new:
            im = np.clip(scene[cam] * gain + rng.normal(0, 2, scene[cam].shape), 0, 255).astype(np.uint8)
            j = cv2.imencode(".jpg", im)[1].tobytes()
            times.append(t + rng.uniform(-0.004, 0.004))
            raw += b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n"
        frames = [(t, *image_stats(j)) for t, j in zip(times, parts(io.BytesIO(raw)))]
        assert len(frames) == len(times)
        r = analyse_switch(frames, t_call)
        assert r and abs(r["gap_s"] - gap) <= dt and r["settle_s"] is not None and abs(r["settle_s"] - settle) <= dt \
            and abs(r["cmd_delay_s"] - delay) <= dt, (gap, settle, r)
        if verbose:
            print(f"probes selftest: gap {gap:.2f} -> {r['gap_s']:.3f} s, settle {settle:.2f} -> {r['settle_s']:.3f} s")
        assert analyse_switch(frames[:len(old)], t_call) is None          # no switch -> nothing detected
    assert parse_rssi("cmd_wifi_status", "WifiInfo: SSID: x, RSSI: -41, Link speed") == -41
    assert parse_rssi("proc_net_wireless", " wlan0: 0000   70.  -40.  -256 0") == -40
    print("probes selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", nargs="?", choices=["switch_time", "link_rate", "video_budget", "all"])
    ap.add_argument("--n", type=int, default=10, help="number of camera toggles (made even)")
    ap.add_argument("--start-camera", choices=["front", "belly"], help="camera on screen when you start")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.dont_write_bytecode = True
        selftest()
    elif a.probe is None:
        ap.print_help()
    else:
        if a.probe in ("video_budget", "all"):
            video_budget()
        if a.probe in ("link_rate", "all"):
            link_rate()
        if a.probe in ("switch_time", "all"):
            switch_time(a.n, a.start_camera)
