#!/usr/bin/env python3
"""motor_probe.py - shortest possible motor start, stopped as soon as the video shows any change.

Purpose : measure the control-command delay (command sent -> first visible change in the drone's own video) and
          watch how the motors stop, with the least spinning possible. Meant for a TIED-DOWN drone with
          props ON. No stick movement is ever sent: only centred, takeoff, land.
Sequence: 1.5 s centred (video noise baseline) -> takeoff flag for N_TAKEOFF packets (default 3 = ~0.1 s) ->
          centred, watching the video -> STOP at the first video change (2 frames over threshold) or at the
          hard cap CAP_S after the first takeoff packet, whichever comes first -> EMERGENCY STOP flag 0x04 for
          1.0 s -> land flag 0.5 s -> silence
          (link-loss failsafe takes over) -> watch the video 3 s more.
Stops   : land flag and link silence are both UNPROVEN on this drone (that is part of what this measures).
          Emergency stop = flags 0x04, packet 66 80 80 80 80 04 04 99 (Doc: E88/RC-UFO family,
          cie.uoc.ac.in/projects/hack_a_drone; hackaday.io/project/19356 log 51749), unproven on this drone.
          Physical stop = drone power switch.
Inputs  : running panel (video), phone relay (adb). Outputs: logs/<date>_motor_probe.csv (packets + frame diffs)
          and a printed summary.
Run     : python3 motor_probe.py            (DRY: sends nothing, same timing, checks for false triggers)
          python3 motor_probe.py --app --cap 10.0   (exact WIFI_CAM app sequence; dry unless --go)
          python3 motor_probe.py --go       (sends to the drone; only when you intend to fly)
"""
import csv, statistics, sys, threading, time, urllib.request
from datetime import datetime
import cv2, numpy as np
from drone_wifi import pkt_c, pkt20

URL, HZ = "http://127.0.0.1:8770", 28
N_TAKEOFF, CAP_S, ESTOP_S, LAND_S, AFTER_S, BASE_S = 3, 0.8, 1.0, 0.5, 3.0, 1.5
FAILSAFE, FS_WAIT_S = "--failsafe" in sys.argv, 1.5
NO_EARLY_STOP = any(a in sys.argv for a in ("--app", "--fmt20", "--unlock", "--unlock-takeoff", "--thr", "--takeover", "--pulses", "--cycles", "--gaps", "--rearm"))
PULSES = "--pulses" in sys.argv or "--cycles" in sys.argv or "--gaps" in sys.argv
LAND_RESET = "--cycles" in sys.argv
GAPS, GAP_S = "--gaps" in sys.argv, 2.0
# --rearm (after --gaps gave 3 spin-ups of 4): the missed takeoff (10.6 s) came after video motion in
# the "silent" gap (8.5-10 s), so a fixed 2 s gap is not enough. --rearm waits for QUIET_S of quiet video (silence,
# no packets) before each takeoff (max QUIET_MAX_S), checks each spin-up in the video (window median over
# SPIN_WIN_S >= baseline + SPIN_DELTA, U: tuned on that one run: spins 3.5-5.5, miss 2.3, baseline 2.9) and
# logs a video spin guess per takeoff (NOT reliable, see the loop). Sends N_SPINS takeoffs or stops at the cap.
REARM, QUIET_S, QUIET_MAX_S, SPIN_WIN_S, SPIN_DELTA, N_SPINS = "--rearm" in sys.argv, 2.5, 5.0, 1.2, 0.4, 4
if "--spins" in sys.argv:
    N_SPINS = int(sys.argv[sys.argv.index("--spins") + 1])
# --wait S (override test): centred packets for S s before the single takeoff, so the Mac session is live
# while the operator switches the remote on; the baseline/guards use the last part of that wait
if "--wait" in sys.argv:
    BASE_S = max(BASE_S, float(sys.argv[sys.argv.index("--wait") + 1]))
# --thr V (for continuous spinning, ~10 s): after the takeoff packets send throttle stick V (hex, centre
# 0x80) instead of centred until the cap. Holding takeoff / pulses / cycles / gaps did NOT keep the motors on (the
# drone stops them ~0.5-1 s after a ground takeoff); a throttle above centre was never tried (U). Max 0xA0 here.
# --unlock: flag 0x40 "Unlock motors" for 0.5 s INSTEAD of the takeoff flag, then centred until the cap, then
# e-stop. Doc: github.com/popolony2k/maritaca-e88-controller (same 8-byte UDP 8090 drone class; README flag table
# 0x40 Unlock, sequence Unlock 0.5 s then TakeOff 0.5 s). Unproven on this drone. Idea: unlocked = motors idling.
# --fmt20: the WIFI_CAM app's 20-byte format at 50 Hz with stay-high (flags2 0x02); the only format
# whose takeoff is confirmed on a real drone (Doc: github.com/kerolinux/vita-drone-slam docs/protocol.md). Takeoff =
# fly bit 0x01 for 1.0 s (their captured pulse ~1.04 s). STOP: sends the PROVEN 8-byte e-stop (66 80 80 80 80 04 04 99)
# interleaved with the 20-byte emergency (flags 0x02, unproven); the 20-byte land is the SAME bit as fly, so no land
# packet is sent in this mode (silence after the e-stop -> link-loss cut as second backstop).
FMT20 = "--fmt20" in sys.argv
# --app: copies the app's small differences, exact WIFI_CAM app sequence for a type-0 drone (Doc: the
# app's own code): keepalive AA 80 80 00 80 00 80 55 every 0.75 s before unlock (KEEP_S, also the video
# baseline), then the 25 Hz 8-byte stream starting with throttle 0x00 and moving to 0x80 (RAMP_S; the app animates the
# stick, its speed is U), centred PRE_S, one-key fly 0x01 for 21 packets (0.84 s), centred until the cap, e-stop.
APP = "--app" in sys.argv
KEEP_S, KEEP_DT, RAMP_S, PRE_S = 3.0, 0.75, 0.5, 1.0
KEEPALIVE = bytes([0xAA, 0x80, 0x80, 0x00, 0x80, 0x00, 0x80, 0x55])
if APP:
    HZ, N_TAKEOFF, BASE_S = 25, 21, KEEP_S
if FMT20:
    HZ, N_TAKEOFF = 50, 50
UNLOCK = "--unlock" in sys.argv
UNLOCK_TAKEOFF = "--unlock-takeoff" in sys.argv     # 0x40 alone gave nothing; try the full documented order
TAKE_FLAG = 0x40 if (UNLOCK and not UNLOCK_TAKEOFF) else 0x01
if UNLOCK or UNLOCK_TAKEOFF:
    N_TAKEOFF = 14
THR = int(sys.argv[sys.argv.index("--thr") + 1], 16) if "--thr" in sys.argv else 0x80
assert 0x80 <= THR <= 0xA0, "--thr limited to 0x80..0xA0 on a tied drone"
if "--cap" in sys.argv:
    CAP_S = float(sys.argv[sys.argv.index("--cap") + 1])


class Video(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.diffs = []; self.stop = False; self.prev = None

    def run(self):
        t = 0.0
        while not self.stop:
            try:
                r = urllib.request.urlopen(f"{URL}/frame?after={t:.3f}", timeout=2)
                t = float(r.headers.get("X-Frame-T"))
                g = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
                f = cv2.resize(g, (80, 60)).astype(np.float32)
                if self.prev is not None:
                    self.diffs.append((t, float(np.mean(np.abs(f - self.prev)))))
                self.prev = f
            except Exception:
                time.sleep(0.05)


def main(go):
    import subprocess
    from drone_phone import nc
    if go:
        p = nc(8090); send = lambda b: (p.stdin.write(b), p.stdin.flush())
    else:
        p = None; send = lambda b: None
    v = Video(); v.start(); pk = []
    sd = None
    if "--mic" in sys.argv:
        from spin_detect import SpinDetector
        sd = SpinDetector().start()

    def stream(flags, until, watch=None, thr=0x80):
        while time.time() < until:
            t = time.time()
            if not FMT20:
                send(pkt_c(thr=thr, flags=flags))
            elif flags == 0x04:                          # e-stop: proven 8-byte packet + 20-byte emergency
                send(pkt_c(flags=0x04)); send(pkt20(flags=0x02))
            else:                                        # 8-byte land (0x02) has no 20-byte twin: send neutral
                send(pkt20(thr=thr, flags=0x01 if flags == 0x01 else 0x00))
            pk.append((t, flags if thr == 0x80 else 1000 + thr))
            if watch and watch():
                return True
            time.sleep(max(0.0, 1 / HZ - (time.time() - t)))
        return False

    print("DRY RUN: nothing is sent" if not go else "SENDING to the drone")
    if APP:                                              # app before unlock: keepalive only (also the video baseline)
        k_end = time.time() + KEEP_S
        while time.time() < k_end:
            send(KEEPALIVE); pk.append((time.time(), 900)); time.sleep(min(KEEP_DT, max(0.0, k_end - time.time())))
    else:
        stream(0x00, time.time() + BASE_S)
    base = [d for _, d in v.diffs[-30:]]
    med = statistics.median(base); mad = statistics.median([abs(x - med) for x in base]) or 0.3
    thr = max(2 * med + 2, med + 8 * mad)
    print(f"baseline frame change median {med:.2f}, MAD {mad:.2f} -> threshold {thr:.2f}")
    # refuse before any takeoff packet: motion in front of the camera can raise the
    # threshold (seen: 26.6), so the early stop could never trigger; a person may also be close to the drone
    import json
    try:
        ob = json.load(urllib.request.urlopen(f"{URL}/objects", timeout=2))
    except Exception:
        ob = {}
    near = [b for b in ob.get("boxes", []) if b["kind"] in ("person", "coco:person") and b["w"] * b["h"] > 0.05]
    n_base = sum(1 for t, _ in v.diffs if t > time.time() - BASE_S)
    try:
        age = json.load(urllib.request.urlopen(f"{URL}/panel", timeout=2)).get("age_ms") or 9e9
    except Exception:
        age = 9e9
    # seen once: the video had frozen before the baseline (median change 0.00, no new frames for seconds), so the
    # guard saw a "still" scene and let the test run blind. Need >= 20 fresh frames in the 1.5 s baseline.
    why = (f"video not live (only {n_base} new frames in the baseline, newest {age:.0f} ms old)" if n_base < 20 or age > 300
           else "scene moving during the baseline (median > 5 or MAD > 1.5): early stop would be blind" if med > 5 or mad > 1.5
           else f"person in view covering {max(b['w'] * b['h'] for b in near):.0%} of the frame: someone is close" if near
           else None)
    if why:
        stream(0x00, time.time() + 0.3)
        if p:
            p.kill()
        v.stop = True
        if sd:
            sd.stop()
        print("ABORTED before takeoff:", why); return
    if APP:                                              # unlock: 25 Hz stream, throttle 0x00 -> 0x80, then centred
        r0 = time.time()
        while time.time() < r0 + RAMP_S:
            th = min(0x80, int(0x80 * (time.time() - r0) / RAMP_S))
            send(pkt_c(thr=th)); pk.append((time.time(), 1000 + th)); time.sleep(1 / HZ)
        stream(0x00, time.time() + PRE_S)
    t_on = time.time()

    def moved():
        recent = [d for t, d in v.diffs if t > t_on][-2:]
        return len(recent) == 2 and min(recent) > thr

    # watch during the takeoff packets too (measured: the drone moved at ~220 ms, but the old code only
    # looked after all 14 takeoff packets, so the e-stop went out at 668 ms instead of ~270 ms)
    w = None if NO_EARLY_STOP else moved                # --takeover: keep the motors on until the cap (the operator switches the remote on)
    spins = []
    if REARM:
        end = t_on + CAP_S; first = True
        # frame-by-frame review of a --gaps run (frame shift, sharpness, diff vs the takeoff times)
        # shows only the FIRST spin-up in the front video; spin-ups 2-3 that were heard by ear are invisible above wind
        # noise. So the video verdict is logged only, never used to retry: exactly N_SPINS takeoffs are sent.
        # --mic (spin_detect.py, Mac microphone): do not use (not supported)
        while time.time() < end and (sum(ok for _, ok, _ in spins) if sd else len(spins)) < N_SPINS:
            if not first:                               # quiet wait: silence until the video has been still QUIET_S
                pk.append((time.time(), -1)); q0 = time.time()
                while time.time() < min(end, q0 + QUIET_MAX_S):
                    time.sleep(0.1)
                    w_ = [d for t, d in v.diffs if t > time.time() - QUIET_S]
                    if time.time() - q0 >= QUIET_S and w_ and statistics.median(w_) < med + SPIN_DELTA and max(w_) < thr:
                        break
                if time.time() + 1.0 > end:
                    break
            first = False
            k0 = time.time()
            stream(0x01, k0 + 0.5); stream(0x00, k0 + 1.0)
            time.sleep(max(0.0, k0 + SPIN_WIN_S - time.time()))
            w_ = [d for t, d in v.diffs if k0 < t <= k0 + SPIN_WIN_S]
            m_ = statistics.median(w_) if w_ else 0.0
            heard = None
            if sd:
                while sd.verdict(k0) is None and time.time() < k0 + 3:
                    time.sleep(0.05)
                heard = sd.verdict(k0)
            spins.append((round(1000 * (k0 - t_on)), bool(heard) if sd else m_ >= med + SPIN_DELTA, round(m_, 2)))
            print(f"takeoff at {spins[-1][0]} ms: " + (f"mic {'SPIN heard' if heard else 'NO spin heard'}; " if sd else "")
                  + f"video median change {m_:.2f} (unreliable)")
        hit = False
    elif PULSES:
        # --pulses: takeoff 0.5 s every 1.5 s until the cap (the drone stops its motors by itself ~1 s after a
        # takeoff on the ground, so this keeps them spinning up again and again); the operator switches the remote on
        # somewhere in the window: if the remote takes over, the spin-ups stop
        hit = False
        while time.time() < t_on + CAP_S:
            k0 = time.time(); end = t_on + CAP_S
            stream(0x01, min(k0 + 0.5, end)); stream(0x00, min(k0 + 1.0, end))
            if LAND_RESET:                              # --cycles: land between takeoffs to re-arm (idea, U)
                stream(0x02, min(k0 + 1.3, end))
            stream(0x00, min(k0 + 1.5, end))
            if GAPS and time.time() < end:              # --gaps: 2 s of silence so the drone drops the session (U)
                pk.append((time.time(), -1)); time.sleep(min(GAP_S, max(0.0, end - time.time())))
    else:
        if UNLOCK_TAKEOFF:                               # maritaca order: Unlock 0.5 s, then TakeOff 0.5 s
            stream(0x40, t_on + 0.5)
        hit = stream(TAKE_FLAG, (time.time() if UNLOCK_TAKEOFF else t_on) + N_TAKEOFF / HZ, watch=w) or stream(0x00, t_on + CAP_S, watch=w, thr=THR)
    t_stop = time.time()
    if FAILSAFE:
        # link-loss test: total silence as if the Mac crashed; backstop e-stop after FS_WAIT_S on a NEW connection
        if p:
            p.kill()
        t_silent = time.time(); print(f"SILENCE at {round(1000 * (t_silent - t_on))} ms (failsafe test)")
        time.sleep(FS_WAIT_S)
        if go:
            p = nc(8090); send = lambda b: (p.stdin.write(b), p.stdin.flush())
        stream(0x04, time.time() + ESTOP_S); stream(0x02, time.time() + LAND_S)
        print(f"backstop e-stop sent at {round(1000 * (time.time() - ESTOP_S - LAND_S - t_on))} ms")
        if p:
            p.kill()
    else:
        stream(0x04, t_stop + ESTOP_S)                  # emergency stop (motors off), then land, then silence
        stream(0x02, time.time() + LAND_S)
        if p:
            p.kill()
        t_silent = time.time()
    time.sleep(AFTER_S); v.stop = True
    if sd:
        sd.stop(); print("mic spin events (s after first takeoff, dB over base):",
                         [(round(a - t_on, 2), round(b - t_on, 2), db) for a, b, db in sd.events()])
    first = next((t for t, d in v.diffs if t > t_on and d > thr), None)
    last = max((t for t, d in v.diffs if t > t_on and d > thr), default=None)
    print(f"stop trigger: {'VIDEO CHANGE' if hit else 'hard cap ' + str(CAP_S) + ' s (no change seen)'}")
    print(f"first frame over threshold: {first and round(1000 * (first - t_on))} ms after the first takeoff packet")
    print(f"last frame over threshold: {last and round(1000 * (last - t_on))} ms; e-stop sent at "
          f"{round(1000 * (t_stop - t_on))} ms, silence from {round(1000 * (t_silent - t_on))} ms")
    out = f"logs/{datetime.now():%Y%m%d_%H%M%S}_motor_probe{'' if go else '_dry'}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["kind", "t_rel_ms", "value"])
        w.writerows([("packet", round(1000 * (t - t_on), 1), f) for t, f in pk] +
                    [("frame_change", round(1000 * (t - t_on), 1), round(d, 2)) for t, d in v.diffs])
        w.writerow(("threshold", 0, round(thr, 2)))
    if REARM:
        n_ok = sum(ok for _, ok, _ in spins)
        print(f"REARM: {n_ok} of {len(spins)} takeoffs spun ({'mic' if sd else 'video guess, unreliable after the first'})")
        with open(out, "a", newline="") as fh:
            csv.writer(fh).writerows([("spin_check", t, f"{int(ok)}:{m}") for t, ok, m in spins])
    print(out)


if __name__ == "__main__":
    if "--n" in sys.argv:
        N_TAKEOFF = int(sys.argv[sys.argv.index("--n") + 1])
    print(f"takeoff packets: {N_TAKEOFF}")
    main("--go" in sys.argv)
