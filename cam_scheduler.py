#!/usr/bin/env python3
"""cam_scheduler.py - share the drone's single video stream between the belly and front cameras.

Run with drone on, NO motors.

Purpose : belly camera by default (position hold); a short front-camera glance only while the hold
          is good. 42 79 is a blind toggle, so the scheduler only says WHEN to toggle and follows
          which camera the frames actually come from.
Cycle   : belly B | blank g, settle s | front G | blank g, settle s. Only settled frames count.
          belly blind time = G + 2(g+s) <= max_blind_s (0.6 s);  belly fps = F*B/T >= belly_min_fps;
          front fps = F*G/T is largest with G as long as the blind limit allows and B as short as
          the belly limit allows (F = complete frames/s of the stream, T = the whole cycle).
Note    : a glance blinds the hold for up to 0.6 s, longer than hold_ctrl.py's stale_s = 0.3 s,
          so the hold sends centred sticks for part of every glance.
Inputs  : switch_gap_s, settle_s, cmd_delay_s from `probes.py switch_time`; cam_fps from
          `probes.py video_budget`. Defaults 20 fps and 0 s are assumptions until measured.
Outputs : Scheduler.update(t, frame_camera, hold_ok) -> "switch" | None; plan_table() text.
          This module sends nothing: the caller performs the toggle.
Use     : call update() for every frame and also on a timer: frame_camera = "belly" / "front" as
          seen in the picture (None if no new frame), hold_ok = hold_ok(inliers, speed_cm_s) of the
          latest belly pose. On "switch" call the panel's /cam once.
Run     : python3 cam_scheduler.py              (prints the plan table)
          python3 cam_scheduler.py --selftest   (offline simulation + probes detection test)
"""
import math, sys

EPS = 1e-9
GAPS, SETTLES = (0.1, 0.2, 0.3), (0.0, 0.1, 0.2, 0.3)


def hold_ok(inliers, speed_cm_s, min_inliers=40, max_speed_cm_s=5.0):
    """Hold quality gate. Thresholds are first guesses (the panel re-anchors below 35 inliers)."""
    return inliers is not None and speed_cm_s is not None and inliers >= min_inliers and speed_cm_s <= max_speed_cm_s


def plan(switch_gap_s, settle_s, belly_min_fps=10, cam_fps=20.0, max_blind_s=0.6):
    """Best cycle in whole frames, or None when no front frame fits the limits."""
    lost = 2 * (switch_gap_s + settle_s)
    n_front = math.floor((max_blind_s - lost) * cam_fps + 1e-6)
    if n_front < 1 or cam_fps <= belly_min_fps:
        return None
    g = n_front / cam_fps
    n_belly = math.ceil(belly_min_fps * (g + lost) / (cam_fps - belly_min_fps) * cam_fps - 1e-6)
    b = n_belly / cam_fps
    t = b + g + lost
    return {"belly_s": b, "front_s": g, "cycle_s": t, "blind_s": g + lost, "belly_duty": b / t,
            "belly_fps": cam_fps * b / t, "front_fps": cam_fps * g / t}


def plan_table(belly_min_fps=10, cam_fps=20.0, max_blind_s=0.6):
    rows = [f"F={cam_fps:g} fps, belly>={belly_min_fps:g} fps, blind<={max_blind_s:g} s | belly s / front s -> front fps",
            "gap\\settle " + "".join(f"{s:>16.1f}" for s in SETTLES)]
    for gap in GAPS:
        cells = []
        for s in SETTLES:
            p = plan(gap, s, belly_min_fps, cam_fps, max_blind_s)
            cells.append(f"{p['belly_s']:.2f}/{p['front_s']:.2f}->{p['front_fps']:.1f}" if p else "none")
        rows.append(f"{gap:<11.1f}" + "".join(f"{c:>16}" for c in cells))
    return "\n".join(rows)


class Scheduler:
    def __init__(self, switch_gap_s, settle_s, belly_min_fps=10, cam_fps=20.0, max_blind_s=0.6,
                 cmd_delay_s=0.0, retry_s=None):
        self.plan = plan(switch_gap_s, settle_s, belly_min_fps, cam_fps, max_blind_s)   # None: never glance
        self.settle, self.delay, self.dt = settle_s, cmd_delay_s, 1 / cam_fps
        self.retry = retry_s if retry_s is not None else max(1.0, 3 * (cmd_delay_s + switch_gap_s))
        self.cam, self.since = None, None            # camera of the current dwell and its first frame
        self.pending, self.t_cmd = None, None        # camera we toggled towards, and when

    def _switch(self, t, target):
        self.pending, self.t_cmd = target, t
        return "switch"

    def update(self, t, frame_camera, hold_ok):
        if frame_camera is None:                     # blank: never toggle blindly
            return None
        if self.pending:
            if frame_camera != self.pending:         # old camera still arriving
                if t - self.t_cmd > self.retry:      # toggle was lost: send it again
                    return self._switch(t, self.pending)
                return None
            self.pending, self.cam, self.since = None, frame_camera, t
        elif frame_camera != self.cam:               # first frame, or someone else toggled
            self.cam, self.since = frame_camera, t
        if self.cam == "front":
            want = self.plan["front_s"] if self.plan else 0.0        # not planned: go back at once
            done = t - self.since >= self.settle + want - self.dt - self.delay - EPS
            return self._switch(t, "belly") if done or not hold_ok else None
        if self.plan and hold_ok and t - self.since >= self.settle + self.plan["belly_s"] - self.dt - self.delay - EPS:
            return self._switch(t, "front")
        return None


def simulate(gap, settle, cam_fps=20.0, delay=0.0, secs=60.0, hold=lambda t: True, drop_cmds=()):
    """Toggle takes effect delay after the next frame slot, then `gap` of no frames, then the other
    camera, unsettled for `settle`. Returns measured belly/front fps, blind time and toggle count."""
    dt = 1 / cam_fps
    s = Scheduler(gap, settle, cam_fps=cam_fps, cmd_delay_s=delay)
    cam, toggle_at, live_at, new_at = "belly", None, 0.0, 0.0
    good, n_cmd = {"belly": [], "front": []}, 0
    for k in range(int(secs * cam_fps)):
        t = k * dt
        if toggle_at is not None and t >= toggle_at - 1e-6:
            cam = "front" if cam == "belly" else "belly"
            live_at, toggle_at = toggle_at + gap, None
            new_at = live_at
        seen = cam if t >= live_at - 1e-6 else None
        if seen and t >= new_at + settle - 1e-6:
            good[seen].append(t)
        if s.update(t, seen, hold(t)) == "switch":
            n_cmd += 1
            if n_cmd not in drop_cmds:
                toggle_at = t + dt + delay
    # measure over whole cycles only (skip the first one)
    b = good["belly"]
    starts = [b[i] for i in range(1, len(b)) if b[i] - b[i - 1] > 1.5 * dt]
    if len(starts) < 3:
        return {"front_fps": len(good["front"]) / secs, "belly_fps": len(b) / secs, "n_cmd": n_cmd, "blind_s": 0.0}
    t0, t1 = starts[0], starts[-1]
    fps = {c: sum(t0 - 1e-6 <= x < t1 - 1e-6 for x in v) / (t1 - t0) for c, v in good.items()}
    blind = max(y - x for x, y in zip(b, b[1:])) - dt
    return {"front_fps": fps["front"], "belly_fps": fps["belly"], "blind_s": blind, "n_cmd": n_cmd}


def selftest():
    sys.dont_write_bytecode = True
    for gap, settle, delay in ((0.1, 0.0, 0.0), (0.1, 0.1, 0.0), (0.2, 0.0, 0.0), (0.1, 0.0, 0.1), (0.15, 0.0, 0.1)):
        p, m = plan(gap, settle), simulate(gap, settle, delay=delay)
        for k in ("belly_fps", "front_fps"):
            assert abs(m[k] - p[k]) <= 0.1 * p[k], (gap, settle, delay, k, m[k], p[k])
        assert m["belly_fps"] >= 10 - EPS and m["blind_s"] <= 0.6 + 0.05 + EPS, m
        print(f"gap {gap} settle {settle} delay {delay}: plan belly {p['belly_fps']:.2f} front {p['front_fps']:.2f} | "
              f"sim belly {m['belly_fps']:.2f} front {m['front_fps']:.2f} blind {m['blind_s']:.2f} s")
    assert plan(0.3, 0.0) is None and simulate(0.3, 0.0)["n_cmd"] == 0        # infeasible: never toggles
    assert simulate(0.1, 0.0, hold=lambda t: False)["n_cmd"] == 0             # bad hold: stays on belly
    assert simulate(0.1, 0.0, drop_cmds=(1,))["front_fps"] > 5                # lost toggle is re-sent
    assert hold_ok(90, 1.0) and not hold_ok(20, 1.0) and not hold_ok(90, 20.0) and not hold_ok(None, 0)
    print("scheduler selftest OK")
    import probes
    probes.selftest()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(plan_table())
