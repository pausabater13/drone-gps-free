#!/usr/bin/env python3
"""missions.py - autonomous behaviours (hold, go-to, square, return home, pad landing), tested in sim_drone.

Purpose : each mission is tick(now, pose, extra) -> (roll, pitch, throttle, yaw, flags), sticks 0..1000
          (500 centre), flags 0x01 takeoff / 0x02 land, with .done and .status; every command passes
          through safety.Safety. SIMULATION ONLY: nothing here talks to the drone, phone or panel.
Poses   : common dict {"x","y" (m, x right, y forward), "h" (m), "psi" (deg, clockwise), "t" (frame
          arrival, s), "raw"}. FloorPose mirrors drone_video.worker (markerless, relative to the
          reference frame); MarkerPose uses markers.camera_pose; PadPose uses markers.relative_to_pad.
Inputs  : belly frames from the pose source; extra = {"video_t", "complete_pct", "tracking_ok", "manual"}.
Outputs : logs/sim_missions/ (sweep CSV, one trajectory CSV per mission, recommended_gains.json, label D).
          hold_config.json is never written.
Run     : python3 missions.py --selftest    (quick: re-anchor check + nominal and extreme drone responses)
          python3 missions.py --sweep       (k x {0.33,0.5,1,2,3}, delay {0.03,0.1} s, 3 seeds)
          python3 missions.py --tune        (small gain grid on the extreme responses)
Assumed : the whole drone model (sim_drone guesses), 457 px focal length (same in sim and vision, so no
          calibration error), height typed at Hold correct within +-20 %, throttle = climb rate.
"""
import argparse, csv, json, math, os, sys, time
from types import SimpleNamespace
from multiprocessing import Pool
import cv2, numpy as np
import hold_ctrl, markers, safety
from floor_track import FloorTracker
from sim_drone import SimDrone

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "logs", "sim_missions")
CMD_HZ = 28
TAKEOFF_S = 3.0
# Starting gains, hold_config.json units (stick units per cm, per cm/s, per deg). D (simulation only).
GAINS = {"kp": 3.0, "kd": 2.0, "ki": 0.0, "i_max": 80, "kyaw": 3.0, "limit": 150, "stale_s": 0.3, "flip_yaw": True,
         "vel_smooth": 0.6, "v_cruise_m_s": 0.2, "descend_stick": 150}
V_CAP = 0.3


def wrap(a):
    return (a + 180) % 360 - 180


# ---------------------------------------------------------------- pose sources
class FloorPose:
    """Same composition as drone_video.worker: both use floor_track.PoseKeeper (gate + re-anchoring).
    sign=-1 = current drone_video.py (yaw0 = -off[2]); sign=+1 = the old, wrong version
    (see reanchor_check). Rejected frames return None (the hold controller then sees no new pose)."""
    def __init__(self, h0_cm=80.0, sign=-1):
        from floor_track import PoseKeeper
        self.tr, self.h0_cm, self.sign = FloorTracker(), h0_cm, sign
        self.keeper = PoseKeeper(self.tr, h0_cm, sign)
        self.want_ref = False

    @property
    def reanchors(self):
        return self.keeper.reanchors

    def start(self, h0_cm):
        self.h0_cm, self.want_ref = h0_cm, True

    def __call__(self, g, t):
        if self.want_ref:
            self.want_ref = self.tr.set_reference(g) < 150
            self.keeper.reset(self.h0_cm)
            return None
        if self.tr.ref is None:
            return None
        pose, _ = self.keeper.step(g)
        if not pose:
            return None
        raw = dict(pose, t=round(t, 3))
        # image frame (x right, y back, yaw ccw) -> common frame (x right, y forward, psi cw)
        return {"x": raw["x_cm"] / 100, "y": -raw["y_cm"] / 100, "h": raw["h_cm"] / 100,
                "psi": -raw["yaw_deg"], "t": t, "raw": raw}


class MarkerPose:
    """Absolute pose from the floor markers. layout = markers/layout.json format (yaw ccw)."""
    def __init__(self, layout):
        self.layout = layout

    def start(self, h0_cm):
        pass

    def __call__(self, g, t):
        p = markers.camera_pose(g, self.layout)
        if p is None or p["reproj_px"] > 3 or p["tilt_deg"] > 35:
            return None
        return {"x": p["x"], "y": p["y"], "h": p["z"], "psi": -p["yaw_deg"], "t": t, "raw": p}


class PadPose:
    """Pose relative to the pad marker (origin = pad centre)."""
    def start(self, h0_cm):
        pass

    def __call__(self, g, t):
        rel = markers.relative_to_pad(g)
        if rel is None:
            return None
        dx, dy, h, yaw = rel
        psi = -yaw
        c, s = math.cos(math.radians(psi)), math.sin(math.radians(psi))
        return {"x": dx * c + dy * s, "y": -dx * s + dy * c, "h": h, "psi": psi, "t": t, "raw": rel}


# ---------------------------------------------------------------- missions
class Mission:
    name = "mission"
    control_in_takeoff = True

    def __init__(self, gains=None):
        self.g = dict(GAINS, **(gains or {}))
        self.safety = safety.Safety()
        self.done, self.status = False, "waiting"
        self.t0 = None
        self.trail = []
        self.vel = (0.0, 0.0)
        self._prev = None
        self._integ, self._it = (0.0, 0.0), None              # integral trim (world, stick units)

    def trim(self, pose, sp):
        """Integral of the position error (cancels steady drift), as body (roll, pitch) stick offsets."""
        g = self.g
        ex, ey = 100 * (pose["x"] - sp[0]), 100 * (pose["y"] - sp[1])
        if self._it is not None and 0 < pose["t"] - self._it < g["stale_s"] and math.hypot(ex, ey) < 35 \
                and pose["t"] - self.t0 >= TAKEOFF_S:
            dt = pose["t"] - self._it
            ix, iy = self._integ[0] - g["ki"] * ex * dt, self._integ[1] - g["ki"] * ey * dt
            k = min(1.0, g["i_max"] / max(math.hypot(ix, iy), 1e-9))
            self._integ = (ix * k, iy * k)
        self._it = pose["t"]
        c, s = math.cos(math.radians(pose["psi"])), math.sin(math.radians(pose["psi"]))
        return self._integ[0] * c - self._integ[1] * s, self._integ[0] * s + self._integ[1] * c

    def _velocity(self, pose):
        """World-frame velocity (m/s), same smoothing as hold_ctrl."""
        if self._prev and pose["t"] > self._prev[0]:
            dt = pose["t"] - self._prev[0]
            if dt < self.g["stale_s"]:
                v = ((pose["x"] - self._prev[1]) / dt, (pose["y"] - self._prev[2]) / dt)
                a = self.g["vel_smooth"]
                self.vel = tuple(a * o + (1 - a) * n for o, n in zip(self.vel, v))
            else:
                self.vel = (0.0, 0.0)
        self._prev = (pose["t"], pose["x"], pose["y"])
        return self.vel

    def pd(self, pose, sp, vsp=(0.0, 0.0), psi_sp=0.0):
        """hold_ctrl law towards a world setpoint: error rotated into the body axes by the current yaw."""
        g = self.g
        c, s = math.cos(math.radians(pose["psi"])), math.sin(math.radians(pose["psi"]))
        ex, ey = 100 * (pose["x"] - sp[0]), 100 * (pose["y"] - sp[1])
        vx, vy = 100 * (self.vel[0] - vsp[0]), 100 * (self.vel[1] - vsp[1])
        lim = g["limit"]
        clamp = lambda u: int(500 + max(-lim, min(lim, u)))
        ir, ip = self.trim(pose, sp)
        roll = clamp(-g["kp"] * (ex * c - ey * s) - g["kd"] * (vx * c - vy * s) + ir)
        pitch = clamp(-g["kp"] * (ex * s + ey * c) - g["kd"] * (vx * s + vy * c) + ip)
        yaw = clamp(g["kyaw"] * wrap(psi_sp - pose["psi"]))
        return roll, pitch, yaw

    def control(self, now, pose, extra):
        return (500, 500, 500, 500, 0)

    def tick(self, now, pose, extra=None):
        extra = extra or {}
        if self.t0 is None:
            self.t0 = now
            self.safety.takeoff(now)
        fresh = pose is not None and now - pose["t"] <= self.g["stale_s"]
        if fresh and (self._prev is None or pose["t"] > self._prev[0]):
            self._velocity(pose)
            if not self.trail or math.hypot(pose["x"] - self.trail[-1][0], pose["y"] - self.trail[-1][1]) > 0.10:
                self.trail.append((pose["x"], pose["y"]))
        if now - self.t0 < TAKEOFF_S:                       # automatic take-off: nothing to lose tracking of yet
            self.status = "take-off"
            cmd = (500, 500, 500, 500, 0)
            if fresh and self.control_in_takeoff and pose["h"] > 0.35:
                r, p, _, y, _ = self.control(now, pose, extra)
                cmd = (r, p, 500, y, 0)
            return cmd[:4] + (0x01 if now - self.t0 < 0.5 else 0,)
        v = self.safety.update(now, pose_t=None if pose is None else pose["t"],
                               tracking_ok=extra.get("tracking_ok"), video_t=extra.get("video_t"),
                               complete_pct=extra.get("complete_pct"),
                               speed_m_s=math.hypot(*self.vel) if fresh else None,
                               manual=extra.get("manual", False))
        cmd = self.control(now, pose, extra) if fresh else (500, 500, 500, 500, 0)
        if v.action != "ok":
            self.status = f"safety {v.action}: {v.reason}"
        return safety.apply(v, cmd)


class Hold(Mission):
    """Floor-tracking position hold using hold_ctrl.Hold itself (image-frame pose, no yaw rotation)."""
    name = "hold"
    control_in_takeoff = False

    def __init__(self, gains=None):
        super().__init__(gains)
        cfg = dict(hold_ctrl.DEFAULT, **{k: self.g[k] for k in ("kp", "kd", "kyaw", "limit", "stale_s", "flip_yaw")})
        self.ctl = hold_ctrl.Hold(cfg)

    def control(self, now, pose, extra):
        out = self.ctl.compute(pose["raw"], now)
        if out is None:
            return (500, 500, 500, 500, 0)
        self.status = "holding"
        ir, ip = self.trim(pose, (0.0, 0.0))
        lim = self.g["limit"]
        roll, pitch = (int(max(500 - lim, min(500 + lim, u + i))) for u, i in ((out[0], ir), (out[1], ip)))
        return roll, pitch, 500, out[2], 0


class Waypoints(Mission):
    """Fly through [(x, y)] with a setpoint that moves at most v_cruise (capped at 0.3 m/s)."""
    name = "waypoints"
    pass_tol = None                     # if set, intermediate points are only passed within this distance

    def __init__(self, points, yaw=0.0, gains=None, tol=0.10, dwell=0.4):
        super().__init__(gains)
        self.points, self.yaw, self.tol, self.dwell = [tuple(p) for p in points], yaw, tol, dwell
        self.i, self.sp, self.t_in, self.t_last = 0, None, None, None
        self.v = min(self.g["v_cruise_m_s"], V_CAP)
        self.t_done = None

    def control(self, now, pose, extra):
        if self.sp is None:
            self.sp, self.t_last = (pose["x"], pose["y"]), now
        dt, self.t_last = min(now - self.t_last, 0.1), now
        tx, ty = self.points[self.i]
        dx, dy = tx - self.sp[0], ty - self.sp[1]
        d = math.hypot(dx, dy)
        vsp = (0.0, 0.0)
        behind = math.hypot(self.sp[0] - pose["x"], self.sp[1] - pose["y"])
        if d > 1e-3 and behind < 0.25 and now - self.t0 >= TAKEOFF_S:     # the setpoint waits for the drone
            step = min(self.v * dt, d)
            self.sp = (self.sp[0] + dx / d * step, self.sp[1] + dy / d * step)
            vsp = (dx / d * self.v, dy / d * self.v)
        err = math.hypot(tx - pose["x"], ty - pose["y"])
        passing = self.pass_tol and self.i + 1 < len(self.points)
        if passing and err < self.pass_tol and d < 0.02 and now - self.t0 >= TAKEOFF_S:
            self.i, self.t_in = self.i + 1, None
        elif err < self.tol and d < 0.02 and now - self.t0 >= TAKEOFF_S:
            self.t_in = now if self.t_in is None else self.t_in
            if now - self.t_in >= self.dwell:
                if self.i + 1 < len(self.points):
                    self.i, self.t_in = self.i + 1, None
                elif not self.done:
                    self.done, self.t_done = True, now
        else:
            self.t_in = None
        self.status = "arrived" if self.done else f"waypoint {self.i + 1}/{len(self.points)}, {100 * err:.0f} cm"
        r, p, y = self.pd(pose, self.sp, vsp, self.yaw)
        return r, p, 500, y, 0


class GoTo(Waypoints):
    name = "goto"

    def __init__(self, x, y, yaw=0.0, gains=None, **kw):
        super().__init__([(x, y)], yaw, gains, **kw)


class Square(Waypoints):
    name = "square"

    def __init__(self, side=1.0, origin=(0.0, 0.0), yaw=0.0, gains=None, **kw):
        x, y = origin
        super().__init__([(x, y), (x, y + side), (x + side, y + side), (x + side, y), (x, y)], yaw, gains, **kw)


class ReturnHome(Waypoints):
    """Retrace a recorded trail back to its first point. With outbound=[...] it flies that leg first and
    records its own trail; with trail=[...] it retraces the given one."""
    name = "return_home"

    def __init__(self, trail=None, outbound=None, gains=None, **kw):
        self.returning = trail is not None
        pts = self._back(trail) if self.returning else list(outbound)
        super().__init__(pts, 0.0, gains, **kw)
        self.t_turn = None
        self.pass_tol = 0.20 if self.returning else None

    @staticmethod
    def _back(trail, step=0.15):
        out = [trail[-1]]
        for p in reversed(trail[:-1]):
            if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= step:
                out.append(p)
        if out[-1] != trail[0]:
            out.append(trail[0])
        return out

    def control(self, now, pose, extra):
        cmd = super().control(now, pose, extra)
        if self.done and not self.returning:
            self.points, self.i, self.done, self.t_in = self._back(list(self.trail)), 0, False, None
            self.returning, self.t_turn, self.pass_tol = True, now, 0.20
        self.status = ("returning: " if self.returning else "outbound: ") + self.status
        return cmd


class PadLand(Mission):
    """Centre over pad id 0, descend while within 5 cm, land flag below 15 cm. The 18 cm pad no longer
    fits in the image below about 0.25 m, so losing it while low and centred also commits to landing."""
    name = "pad_land"
    COMMIT_H = 0.35

    def __init__(self, gains=None):
        super().__init__(gains)
        self.committed, self.low, self.last_h = False, None, 9.0

    def control(self, now, pose, extra):
        off = math.hypot(pose["x"], pose["y"])
        r, p, y = self.pd(pose, (0.0, 0.0))
        slow = math.hypot(*self.vel) < 0.10
        thr = 500
        if now - self.t0 >= TAKEOFF_S:
            if off < 0.05:
                thr = 500 - self.g["descend_stick"]
            elif pose["h"] < 0.30 and off > 0.10:
                thr = 500 + self.g["descend_stick"]
            if pose["h"] < self.COMMIT_H and off < 0.05 and slow:
                self.low = now
            if pose["h"] < 0.15 or (pose["h"] < 0.25 and off < 0.05 and slow):
                self.committed = True
        self.status = f"centring {100 * off:.0f} cm, h {100 * pose['h']:.0f} cm"
        return r, p, thr, y, 0

    def tick(self, now, pose, extra=None):
        lost = pose is None or (extra or {}).get("tracking_ok") is False or now - pose["t"] > self.g["stale_s"]
        if lost and self.low is not None and now - self.low < 0.5:
            self.committed = True
        if self.committed:
            self.done, self.status = True, "landing on pad"
            return (500, 500, 500, 500, 0x02)
        cmd = super().tick(now, pose, extra)
        if not lost:
            self.last_h = pose["h"]
        elif cmd[4] == 0 and self.last_h < 0.5 and now - self.t0 >= TAKEOFF_S:
            # pad out of view near the floor: climb to see it again (safety still lands after 1 s without it)
            cmd = (500, 500, 500 + self.g["descend_stick"], 500, 0)
        return cmd


# ---------------------------------------------------------------- runner
def fly(sim, mission, pose_source, seconds, h_err=0.0):
    """28 Hz commands, frames as the simulator delivers them. h_err = relative error of the typed height."""
    pose, last_cap, started, ok = None, None, False, None
    arrivals, log = [], []
    delay = sim.p["video_delay_s"]
    ref_truth, video_t = None, None
    end = sim.t + seconds
    t_start = sim.t
    while sim.t < end - 1e-9:
        sim.step(1.0 / CMD_HZ)
        now = sim.t
        if not started and now - t_start >= TAKEOFF_S:
            pose_source.start(100 * sim.z * (1 + h_err))
            started, ref_truth = True, sim.truth()
        f = sim.frame("belly")
        if f is not None and f[1] != last_cap:
            gray, last_cap = f
            video_t = last_cap + delay
            arrivals.append(video_t)
            p = pose_source(gray, video_t)
            ok = p is not None
            pose = p or pose
        arrivals = [a for a in arrivals if now - a <= 1.0]
        pct = min(100.0, 100.0 * len(arrivals) / sim.p["video_fps"]) if now - t_start > 1.2 else None
        cmd = mission.tick(now, pose, {"video_t": video_t, "complete_pct": pct, "tracking_ok": ok})
        sim.send(*cmd[:4], flags=cmd[4])
        tr = sim.truth()
        log.append({"t": round(now, 3), "x": tr["x"], "y": tr["y"], "z": tr["z"], "yaw": tr["yaw"],
                    "v": math.hypot(tr["vx"], tr["vy"]), "px": pose and pose["x"], "py": pose and pose["y"],
                    "roll": cmd[0], "pitch": cmd[1], "thr": cmd[2], "yawst": cmd[3], "flags": cmd[4],
                    "wp": getattr(mission, "i", 0), "status": mission.status})
        if sim.landed and now - t_start > 1.0:
            break
        if mission.done and getattr(mission, "t_done", None) and now - mission.t_done > 1.0:
            break
    air = [r for r in log if r["t"] - t_start >= TAKEOFF_S]
    metrics = {"safety_land": mission.safety.latched.reason if mission.safety.latched else "",
               "done": mission.done, "landed": sim.landed, "t_s": round(sim.t - t_start - TAKEOFF_S, 1),
               "v_max": round(max((r["v"] for r in air), default=0), 2),
               "max_yaw": round(max((abs(r["yaw"]) for r in log), default=0), 1)}
    return {"log": log, "metrics": metrics, "ref_truth": ref_truth}


def marker_grid():
    """6 markers of 15 cm covering the 1 m square from 0.8 m height: (sim list, markers layout)."""
    pts = [(x, y) for y in (0.0, 0.5, 1.0) for x in (0.1, 0.9)]
    sim = [{"id": i + 1, "x": x, "y": y, "yaw_deg": 0, "size_m": 0.15} for i, (x, y) in enumerate(pts)]
    return sim, {str(m["id"]): {"x": m["x"], "y": m["y"], "yaw_deg": 0, "size_m": 0.15} for m in sim}


def _seg_dist(p, a, b):
    ab = np.subtract(b, a); n = float(ab @ ab)
    u = 0.0 if n == 0 else max(0.0, min(1.0, float(np.subtract(p, a) @ ab) / n))
    return float(np.linalg.norm(np.subtract(p, a) - u * ab))


def episode(name, kf=1.0, delay=0.05, seed=0, gains=None, keep_log=False):
    """One flight of one mission with drone response k = kf x default and command delay; returns a row."""
    cv2.setNumThreads(1)
    params = {"k_roll": 3.0 * kf, "k_pitch": 3.0 * kf, "cmd_delay_s": delay}
    h_err = float(np.random.default_rng(seed + 99).uniform(-0.2, 0.2))
    floor, lay = [], None
    if name in ("goto", "square"):
        floor, lay = marker_grid()
    if name == "pad_land":
        floor = [{"id": 0, "x": 0.2, "y": 0.15, "yaw_deg": 0, "size_m": 0.18}]
    sim = SimDrone(params, seed=seed, floor_markers=floor)
    if name == "hold":
        m, src, secs = Hold(gains), FloorPose(), TAKEOFF_S + 20
    elif name == "goto":
        m, src, secs = GoTo(0.8, 0.7, 0.0, gains), MarkerPose(lay), TAKEOFF_S + 20
    elif name == "square":
        m, src, secs = Square(1.0, gains=gains), MarkerPose(lay), TAKEOFF_S + 45
    elif name == "return_home":
        m, src, secs = ReturnHome(outbound=[(0.0, 0.7), (0.6, 0.9)], gains=gains), FloorPose(), TAKEOFF_S + 50
    else:
        m, src, secs = PadLand(gains), PadPose(), TAKEOFF_S + 25
    res = fly(sim, m, src, secs, h_err=h_err)
    met, log, ref = res["metrics"], res["log"], res["ref_truth"]
    air = [r for r in log if r["t"] >= TAKEOFF_S]
    row = {"mission": name, "kf": kf, "delay": delay, "seed": seed, **met}
    end = (sim.x, sim.y)
    flew = met["safety_land"] == "" and ref is not None
    if name == "hold":
        d = [100 * math.hypot(r["x"] - ref["x"], r["y"] - ref["y"]) for r in air]
        row["err_cm"] = float(np.sqrt(np.mean(np.square(d)))) if d else 999.0
        row["max_cm"] = max(d, default=999.0)
        row["ok"] = flew and not met["landed"] and row["err_cm"] < 20 and row["max_cm"] < 50
    elif name == "goto":
        row["err_cm"] = 100 * math.hypot(end[0] - 0.8, end[1] - 0.7)
        row["ok"] = flew and met["done"] and row["err_cm"] < 15
    elif name == "square":
        c = m.points
        d = [100 * min(_seg_dist((r["x"], r["y"]), c[i], c[i + 1]) for i in range(4)) for r in air if r["wp"] >= 1]
        row["err_cm"] = float(np.sqrt(np.mean(np.square(d)))) if d else 999.0
        row["max_cm"] = max(d, default=999.0)
        row["ok"] = flew and met["done"] and row["err_cm"] < 12 and row["max_cm"] < 30
    elif name == "return_home":
        row["err_cm"] = 100 * math.hypot(end[0] - ref["x"], end[1] - ref["y"]) if ref else 999.0
        row["ok"] = flew and met["done"] and row["err_cm"] < 20
    else:
        row["err_cm"] = 100 * math.hypot(end[0] - 0.2, end[1] - 0.15)
        row["ok"] = flew and m.committed and met["landed"] and row["err_cm"] < 10
    row["ok"] = bool(row["ok"])
    if keep_log:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f"traj_{name}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    return row


def _job(kw):
    return episode(**kw)


MISSIONS = ("hold", "goto", "square", "return_home", "pad_land")


def run_jobs(jobs):
    with Pool(max(1, min(8, (os.cpu_count() or 2) - 2))) as pool:
        return pool.map(_job, jobs, chunksize=1)


def table(rows):
    print(f"{'mission':12s} {'success':>9s} {'err med cm':>10s} {'err max cm':>10s} {'time s':>6s} {'vmax':>5s}  "
          f"success by k factor | worst failures")
    for name in MISSIONS:
        r = [x for x in rows if x["mission"] == name]
        if not r:
            continue
        err = [x["err_cm"] for x in r]
        byk = " ".join(f"{k:g}:{sum(x['ok'] for x in r if x['kf'] == k)}/{sum(x['kf'] == k for x in r)}"
                       for k in sorted({x["kf"] for x in r}))
        bad = [f"k{x['kf']:g} d{x['delay']:g} s{x['seed']} {x['err_cm']:.0f}cm {x['safety_land'][:30]}"
               for x in r if not x["ok"]][:2]
        print(f"{name:12s} {sum(x['ok'] for x in r):4d}/{len(r):<4d} {np.median(err):10.1f} {max(err):10.1f} "
              f"{np.median([x['t_s'] for x in r]):6.1f} {max(x['v_max'] for x in r):5.2f}  {byk} | {'; '.join(bad)}")
    sq = [x for x in rows if x["mission"] == "square"]
    if sq:
        print(f"square: cross-track RMS median {np.median([x['err_cm'] for x in sq]):.1f} cm, "
              f"worst point {max(x['max_cm'] for x in sq):.0f} cm")


# ---------------------------------------------------------------- re-anchor check (runs the REAL worker)
def run_real_worker(frames, h0_cm):
    """Drive drone_video.worker synchronously over [(jpeg_bytes, t)]; returns the pose after each frame."""
    import drone_video
    st = SimpleNamespace(seq=-1, jpeg=None, t_frame=None, lum=[], last_edge=0.0, marks=[], lat=[], rec=None,
                         want_ref=True, ref_feats=0, ref_t=None, track=None, track_hist=[], track_ok=0,
                         track_fail=0, track_ms=0, off=[0.0, 0.0, 0.0], h_ref=h0_cm, h0_cm=h0_cm, reanchors=0, pose=None)
    poses, state = [], {"i": 0, "stop": False}

    class Lock:
        def __enter__(self): return self
        def __exit__(self, *a): return False

        def wait_for(self, pred, timeout=None):
            if state["i"] > 0:
                poses.append(st.pose)
            if state["i"] >= len(frames):
                state["stop"], st.jpeg = True, None
                return
            st.jpeg, st.t_frame = frames[state["i"]]; st.seq = state["i"]; state["i"] += 1

    st.lock = Lock()
    drone_video.worker(st, SimpleNamespace(is_set=lambda: state["stop"]))
    return poses, st.reanchors


def fast_move_check(verbose=True):
    """Replica of a real axis-test failure: hold at 0.5 m, then jerk the drone 40 cm sideways in 4 frames with
    motion blur (inliers collapse), stop, wait, then slide back slowly. Pose must stay sane (h within the clamp,
    end error small). The old code (re-anchor on the bad frame) let h collapse 50 -> 0.1 cm on the real drone."""
    quiet = {"gust_sd": 0.0, "bias_rw_sd": 0.0, "complete_share": 1.0, "takeoff_h_m": 0.5}
    d = SimDrone(quiet, seed=2)
    for _ in range(int(5 * CMD_HZ)):
        d.send(500, 500, 500, 500, 0x01 if d.t < 0.3 else 0); d.step(1 / CMD_HZ)
    x0, y0, h0 = d.x, d.y, d.z
    frames, truth = [], []

    def shoot(blur=0):
        d.send(500, 500, 500, 500, 0); d.step(0.04)
        f = d.frame("belly"); img = f[0]
        if blur:
            k = np.zeros((1, blur), np.float32); k[0] = 1.0 / blur      # horizontal motion blur, blur px long
            img = cv2.filter2D(img, -1, k)
        frames.append((cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), f[1]))
        truth.append((100 * (d.x - x0), -100 * (d.y - y0)))

    for _ in range(25): shoot()                              # 1 s still
    for _ in range(4):  d.x += 0.10; shoot(blur=31)          # 40 cm in 0.16 s, blurred
    for _ in range(25): shoot()                              # stop
    for _ in range(40): d.x -= 0.01; shoot()                 # slide back 40 cm in 1.6 s
    for _ in range(25): shoot()
    src = FloorPose(); src.start(100 * h0)
    est = [src(cv2.imdecode(np.frombuffer(j, np.uint8), 0), t) for j, t in frames]
    real, n_re = run_real_worker(frames, 100 * h0)
    good = [(p, tr) for p, tr in zip(est, truth) if p]
    hs = [p["raw"]["h_cm"] for p, _ in good]
    end = math.hypot(good[-1][0]["raw"]["x_cm"] - good[-1][1][0], good[-1][0]["raw"]["y_cm"] - good[-1][1][1])
    mx = max(math.hypot(p["raw"]["x_cm"] - tx, p["raw"]["y_cm"] - ty) for p, (tx, ty) in good)
    mirror = max((abs(p["raw"]["x_cm"] - q["x_cm"]) + abs(p["raw"]["y_cm"] - q["y_cm"])
                  for p, q in zip(est, real) if p and q), default=999)
    res = {"h0_cm": round(100 * h0, 1), "h_min": min(hs), "h_max": max(hs), "end_err_cm": round(end, 1),
           "max_err_cm": round(mx, 1), "tracked": len(good), "frames": len(frames), "mirror_diff": mirror,
           "rejects": dict(src.keeper.rejects), "relocs": src.keeper.relocs, "reanchors": src.keeper.reanchors}
    if verbose:
        print("fast-move check (40 cm jerk with blur, then back):", res)
    return res


def reanchor_check(turns=(0.0, 45.0, 90.0, -120.0), verbose=True):
    """Turn in place, then fly a 1 m x 0.8 m L in front of the reference; compare composed pose with truth."""
    out = []
    quiet = {"gust_sd": 0.0, "bias_rw_sd": 0.0, "complete_share": 1.0, "takeoff_h_m": 1.0}
    for turn in turns:
        d = SimDrone(quiet, seed=1)
        for _ in range(int(5 * CMD_HZ)):
            d.send(500, 500, 500, 500, 0x01 if d.t < 0.3 else 0); d.step(1 / CMD_HZ)
        x0, y0, h0 = d.x, d.y, d.z
        frames, truth = [], []

        def shoot():
            d.send(500, 500, 500, 500, 0); d.step(0.2)
            f = d.frame("belly")
            frames.append((cv2.imencode(".jpg", f[0], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), f[1]))
            truth.append((100 * (d.x - x0), -100 * (d.y - y0), d.yaw))

        shoot()
        for i in range(1, 25):
            d.yaw = turn * i / 24; shoot()
        for dx, dy, n in ((0.0, 0.05, 20), (0.05, 0.0, 16)):
            for _ in range(n):
                d.x += dx; d.y += dy; shoot()
        real, n_re = run_real_worker(frames, 100 * h0)
        errs = {}
        for sign in (1, -1):
            src = FloorPose(sign=sign); src.start(100 * h0)
            mine = [src(cv2.imdecode(np.frombuffer(j, np.uint8), 0), t) for j, t in frames]
            e = [math.hypot(p["raw"]["x_cm"] - tx, p["raw"]["y_cm"] - ty) for p, (tx, ty, _) in zip(mine, truth) if p]
            errs[sign] = (e[-1], max(e), len(e))
            if sign == -1:                       # drone_video.worker uses -off[2]
                mirror = max((abs(p["raw"]["x_cm"] - q["x_cm"]) + abs(p["raw"]["y_cm"] - q["y_cm"])
                              for p, q in zip(mine, real) if p and q), default=999)
        er = [math.hypot(q["x_cm"] - tx, q["y_cm"] - ty) for q, (tx, ty, _) in zip(real, truth) if q]
        out.append({"turn": turn, "reanchors": n_re, "real_end": er[-1], "real_max": max(er), "plus": errs[1],
                    "minus": errs[-1], "mirror_diff": mirror, "tracked": errs[1][2], "frames": len(frames)})
        if verbose:
            print(f"  turn {turn:+4.0f} deg, {n_re:2d} re-anchors, {errs[1][2]}/{len(frames)} tracked: "
                  f"drone_video.worker end/max error {er[-1]:5.1f}/{max(er):5.1f} cm | yaw0=+off[2] {errs[1][0]:5.1f}/"
                  f"{errs[1][1]:5.1f} | yaw0=-off[2] {errs[-1][0]:5.1f}/{errs[-1][1]:5.1f} | mirror-vs-real {mirror:.1f} cm")
    return out


def yaw_sign_check(flip):
    """Hold from a 10 deg yaw error: returns |yaw| after 3 s."""
    d = SimDrone({"gust_sd": 0.0, "bias_rw_sd": 0.0}, seed=0)
    m = Hold({"flip_yaw": flip}); src = FloorPose(); pose, started, kicked = None, False, False
    last = None
    while d.t < TAKEOFF_S + 3:
        d.step(1 / CMD_HZ)
        if not started and d.t >= TAKEOFF_S:
            src.start(100 * d.z); started = True
        f = d.frame("belly")
        if f and f[1] != last:
            last = f[1]; pose = src(f[0], f[1] + 0.08) or pose
            if started and not kicked and not src.want_ref:
                d.yaw += 10; kicked = True
        cmd = m.tick(d.t, pose, {"video_t": last and last + 0.08})
        d.send(*cmd[:4], flags=cmd[4])
    return abs(d.yaw)


# ---------------------------------------------------------------- entry points
def save_gains(extra):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "recommended_gains.json"), "w") as fh:
        json.dump({"label": "D (simulation, drone response unknown)", "date": "2026-12-29", "gains": GAINS,
                   "units": "kp stick/cm, kd stick/(cm/s), kyaw stick/deg, sticks 0..1000", **extra}, fh, indent=1)
    print("recommended starting gains (D, simulation):", GAINS)


def selftest():
    t0 = time.time()
    print("re-anchor check (real drone_video.worker on simulator frames):")
    chk = reanchor_check(turns=(0.0, 90.0))
    assert all(c["mirror_diff"] <= 0.3 for c in chk), "FloorPose no longer mirrors drone_video.worker"
    fm = fast_move_check()
    assert fm["mirror_diff"] <= 0.3, "FloorPose no longer mirrors drone_video.worker (fast move)"
    assert 0.5 * fm["h0_cm"] <= fm["h_min"] and fm["h_max"] <= 2 * fm["h0_cm"], "height left the clamp"
    assert fm["end_err_cm"] < 0.4 * fm["h0_cm"], "pose did not recover after the fast move"
    a, b = yaw_sign_check(False), yaw_sign_check(True)
    print(f"yaw kick 10 deg, after 3 s: flip_yaw=False {a:.0f} deg, flip_yaw=True {b:.1f} deg")
    assert a > 20 and b < 5
    jobs = [dict(name=n, kf=k, delay=d, seed=0, keep_log=(k == 1.0))
            for n in MISSIONS for k, d in ((1.0, 0.03), (0.33, 0.1), (3.0, 0.1))]
    rows = run_jobs(jobs)
    table(rows)
    assert all(r["ok"] for r in rows if r["kf"] == 1.0), "a nominal mission failed"
    print("starting gains (D, simulation):", GAINS)
    print(f"selftest OK ({time.time() - t0:.0f} s)")


def sweep():
    t0 = time.time()
    jobs = [dict(name=n, kf=k, delay=d, seed=s) for n in MISSIONS for k in (0.33, 0.5, 1.0, 2.0, 3.0)
            for d in (0.03, 0.1) for s in range(3)]
    rows = run_jobs(jobs)
    table(rows)
    os.makedirs(OUT, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(OUT, "sweep.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    save_gains({"sweep_success": {n: f"{sum(r['ok'] for r in rows if r['mission'] == n)}/30" for n in MISSIONS}})
    print(f"sweep done ({time.time() - t0:.0f} s) -> {OUT}/sweep.csv")


def tune():
    combos = [(kp, kd, ki) for kp in (2.0, 3.0, 4.0) for kd in (1.2, 2.0, 3.0) for ki in (0.0, 1.0)]
    jobs = [dict(name=n, kf=k, delay=0.1, seed=s, gains={"kp": kp, "kd": kd, "ki": ki}) for kp, kd, ki in combos
            for n in MISSIONS for k in (0.33, 1.0, 3.0) for s in (3, 4)]          # seeds not used by the sweep
    rows = run_jobs(jobs)
    per = len(jobs) // len(combos)
    for i, (kp, kd, ki) in enumerate(combos):
        r = rows[i * per:(i + 1) * per]
        med = " ".join(f"{n} {sum(x['ok'] for x in r if x['mission'] == n)}/6 "
                       f"{np.median([x['err_cm'] for x in r if x['mission'] == n]):.0f}cm" for n in MISSIONS)
        print(f"kp {kp} kd {kd} ki {ki}: {sum(x['ok'] for x in r)}/{per} | {med} | vmax med "
              f"{np.median([x['v_max'] for x in r]):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("selftest", "sweep", "tune", "reanchor"):
        ap.add_argument("--" + a, action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.sweep:
        sweep()
    elif a.tune:
        tune()
    elif a.reanchor:
        reanchor_check()
    else:
        ap.print_help()
