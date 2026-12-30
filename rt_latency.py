#!/usr/bin/env python3
"""rt_latency.py - command round-trip latency per command: send a command to the drone, time until its effect
comes back in the video. No motors: uses the two video commands whose effect is visible in the picture.

Purpose : the drone never answers control packets, so latency is measured by effect:
            flip   (42 78): picture rotates 180 deg -> first frame that matches the rotated last frame
            camera (42 79): picture changes to the other camera -> first changed frame; then 'settled'
                            = first of 3 consecutive frames that agree with each other
          Each latency = Mac sends (HTTP to the panel, which writes to the phone relay at once) -> phone ->
          drone -> drone camera/encoder -> WiFi -> phone -> Mac frame complete. So it includes the uplink
          AND the full video downlink: the loop a vision controller lives in (minus the motor response).
Inputs  : the running panel (drone_video.py, http://127.0.0.1:8770). Keep the drone still, scene textured.
Outputs : logs/<date>_rt_latency.csv (cmd, trial, ms_first_effect, ms_settled) and a summary per command.
          Even number of trials per command, so camera and flip end as they started.
Run     : python3 rt_latency.py [n_flip=10] [n_cam=6]
"""
import csv, statistics, sys, time, urllib.request
from datetime import datetime
import cv2, numpy as np

URL = "http://127.0.0.1:8770"


def frame(after=0.0):
    r = urllib.request.urlopen(f"{URL}/frame?after={after:.3f}", timeout=3)
    t = float(r.headers.get("X-Frame-T")); g = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    return t, cv2.resize(g, (80, 60)).astype(np.float32)


def d(a, b):
    return float(np.mean(np.abs(a - b)))


def trial(cmd, timeout=1.5):
    t, f0 = frame(); noise = []
    for _ in range(4):                                   # frame-to-frame noise of the still scene
        t, f = frame(t); noise.append(d(f, f0)); f0 = f
    nz = max(statistics.median(noise), 0.5)
    t_send = time.time(); urllib.request.urlopen(f"{URL}/{cmd}", timeout=2).read()
    first = settled = None; prev = []; tl = t
    while time.time() - t_send < timeout:
        try:
            tl, f = frame(tl)
        except Exception:
            continue
        if first is None:
            hit = d(f, np.rot90(f0, 2)) < 0.6 * d(f, f0) if cmd == "flip" else d(f, f0) > 4 * nz + 3
            if hit:
                first = 1000 * (tl - t_send)
        if first is not None:
            prev = (prev + [f])[-3:]
            if len(prev) == 3 and d(prev[0], prev[1]) < 2 * nz + 2 and d(prev[1], prev[2]) < 2 * nz + 2:
                settled = 1000 * (tl - t_send); break
    return first, settled, nz


def main(n_flip=10, n_cam=6):
    out = f"logs/{datetime.now():%Y%m%d_%H%M%S}_rt_latency.csv"
    rows = []
    for cmd, n in (("flip", n_flip + n_flip % 2), ("cam", n_cam + n_cam % 2)):
        for i in range(n):
            a, b, nz = trial(cmd); rows.append((cmd, i, a, b, nz))
            print(f"{cmd} {i}: first effect {a and round(a)} ms, settled {b and round(b)} ms (noise {nz:.1f})")
            time.sleep(1.2)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["cmd", "trial", "ms_first_effect", "ms_settled", "noise"]); w.writerows(rows)
    for cmd in ("flip", "cam"):
        A = [r[2] for r in rows if r[0] == cmd and r[2] is not None]; B = [r[3] for r in rows if r[0] == cmd and r[3] is not None]
        if A:
            print(f"{cmd}: first effect median {statistics.median(A):.0f} ms, min {min(A):.0f}, max {max(A):.0f} (n={len(A)}/"
                  f"{sum(r[0] == cmd for r in rows)}); settled median {statistics.median(B):.0f} ms" if B else "")
        else:
            print(f"{cmd}: no effect detected")
    print(out)


if __name__ == "__main__":
    main(*[int(x) for x in sys.argv[1:3]])
