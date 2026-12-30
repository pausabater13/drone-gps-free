#!/usr/bin/env python3
"""autotrim.py - real-time position hold from the belly camera: no drift. Holds the spot where it was engaged
(lift-off when B is pressed before T), using only this flight's floor images: no map, no earlier flight.

Purpose : observed ~2 m of drift in 5 s at ~0.5 m (wind or trim); the goal is to ELIMINATE drift, not reduce it.
Law     : floor_flow.FloorFlow gives the camera velocity v (px/s, no height needed); pos = integral of v since
          engagement (px, the offset from the hold spot). Per body axis (right, forward):
              trim  += -KI * pos * dt      (integral: learns the exact trim a steady wind needs -> zero offset)
              stick  = 500 + trim - KP * pos - KV * v
          No flow (grey/blur) -> trim held, P/D dropped. Steady state: v = 0 and pos = 0 (zero drift), up to
          gust wobble and the odometry's own slow error (unknown on the real floor).
Axes    : camera px/s -> body (right, forward) with hold_ctrl.Hold.body (hold_config.json cam_to_body_deg
          -160, flip_x/y false: hand test, M, residual 13 deg). Stick > 500 = right / forward (U).
Guard   : more than POS_TRIP px off the spot (wrong sign, or the drone cannot hold) -> trim 0, OFF, "SIGN?".
Limits  : |trim| <= TRIM_MAX, |stick - 500| <= LIMIT, trim rate <= RATE_MAX units/s. Gains = simulation (D).
Inputs  : flow dict from /panel "flow" ({t, vx, vy, ok}); Hold (for the axes).
Outputs : step(now, flow) -> (roll, pitch) sticks or None (off); .trim, .pos, .msg, .state.
Run     : python3 autotrim.py --selftest [-v]   (closed loop on sim_drone with a constant wind, ~5 s)
"""
import math, sys

KP = 0.11           # stick units per px off the hold point  (D: tuned on the drone model FITTED to flight data,
KV = 0.12           # stick units per px/s                    fit_flight.py: k ~11.7 px/s^2/unit, delay 0.1-0.25 s, drag 0-0.7,
KI = 0.02           # stick units per px per s (integral)     forward push ~800 px/s^2; 69/72 fitted-model variations
                    # hold, and the camera-tilt sim (sim_drone) holds 8-10 cm; KV 0.15 + KP 0.13 jittered there.
                    # History: 0.30/0.05/0.05 aggressive; 0.10/0.02/0.02 circled (model reproduces it);
                    # 0.09/0.15/0.02 HELD but wobbled ~1 Hz by a few cm -> 0.11/0.12/0.02 + KI boost x3 early
                    # (model with blind take-off + camera-tilt flow c=+-0.6 px/unit: worst wobble 385 -> 32 px, D)
PUSH_ROT_DEG = 12.0 # the fitted push direction is rotated -12 deg from hold_config's axes (flight fit, halves -31/+8, D):
                    # commands are rotated +12 deg to compensate
KI_BOOST, KI_TB = 2.0, 3.0   # integral x (1 + KI_BOOST*exp(-t/KI_TB)) after the first floor frame: learn the trim fast
YAW_SIGN = -1.0      # drone yaw (clockwise +) = -image rotation: sim check (+67 deg yaw -> -65 deg image), same
                     # handedness as the real camera (hand test: clockwise turn = FloorTracker yaw -18) (D)
KYAW = 3.0           # yaw stick units per deg of heading error (D, sim k_yaw guess 120 deg/s at full stick; real U)
YAW_MIN = 65.0       # stick units added outside the deadband: the drone ignores yaw below ~70 units (14 %): in
                     # flight it turned ~30 deg/s at stick ~150 and stopped at ~67-74 -> heading stuck 25 deg short (D)
KYAW_I = 0.5         # yaw integral, stick units per deg*s (clamped +-YAW_I_MAX): removes what the drone's dead zone leaves
YAW_I_MAX = 60.0
YAW_DEADBAND = 3.0   # deg: heading error inside this sends no yaw (on the ground the stick stays centred)
YAW_LIMIT = 200      # yaw stick limit (40 %)
YAW_SP_RATE = 30.0   # deg/s: heading set point ramp for a commanded turn (key Y)
YAW_TRIP_DEG, YAW_TRIP_S = 100.0, 2.0  # heading error > 100 deg for 2 s -> yaw off (a reversed yaw stick parks the
                                       # drone 180 deg away; a normal 30 deg/s turn lags ~40 deg in the sim)
TRIM_MAX = 160      # 32 % of full stick (the forward push needs ~70 at k 11.7, ~130 at half that)
LIMIT = 220         # 44 %
SLEW = 300          # stick units/s (250 slightly slow for the damping on the fitted model; 600 jitters with camera tilt)
RATE_MAX = 80       # units/s
STALE_S = 0.3
POS_TRIP = 1200.0   # px off the hold point (~1.3 m at 0.5 m height): wrong sign or it cannot hold -> OFF


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


class AutoTrim:
    def __init__(self, hold):
        self.hold = hold
        self.yaw_sign_stick = 1 if hold.c.get("flip_yaw", True) else -1   # stick > 500 = clockwise when flip_yaw
        self.reset()

    def reset(self):
        self.on, self.trim, self.pos, self.t_on, self.v0, self.last_t = False, [0.0, 0.0], [0.0, 0.0], None, None, None
        self.v, self.msg, self.state, self.last_flow_t = None, "off", "off", None
        self.out = [0.0, 0.0]                                      # last stick offsets (for the slew limit)
        self.pw, self.h_rel, self.run = [0.0, 0.0], 1.0, None      # ROOM-frame distance, px at the run's first height
        self.psi, self.psi_base, self.psi_sp, self.psi_target = 0.0, 0.0, 0.0, 0.0
        self.yaw_on, self.yaw_cmd, self.yaw_bad_t, self.yaw_i = True, 0.0, None, 0.0
        self.t_first = None

    def start(self, now):
        self.reset()
        self.on, self.t_on, self.msg, self.state = True, now, "on", "on"   # hold spot + heading = where it is now

    def stop(self, why="off"):
        self.on, self.msg, self.state = False, why, "off"

    def turn(self, target_deg):
        """New heading set point (deg, clockwise +, relative to the heading at engagement), NOT wrapped: 180 then 0
        turns clockwise round and back the same way; ramps at YAW_SP_RATE."""
        self.psi_target = float(target_deg)

    def body_from_room(self, wx, wy):
        c, s = math.cos(math.radians(self.psi)), math.sin(math.radians(self.psi))
        return wx * c - wy * s, wx * s + wy * c                    # (right, forward) of the current body

    def room_from_body(self, r, f):
        c, s = math.cos(math.radians(self.psi)), math.sin(math.radians(self.psi))
        return r * c + f * s, -r * s + f * c

    def img_from_body(self, r, f):
        """Inverse of Hold.body: body (right, forward) -> camera image (x right, y down), same units."""
        c = self.hold.c; a = math.radians(c["cam_to_body_deg"])
        x = r * math.cos(a) - f * math.sin(a); y = -r * math.sin(a) - f * math.cos(a)
        return (-x if c["flip_x"] else x), (-y if c["flip_y"] else y)

    def state_dict(self):
        """For the panel overlay: everything in px at the current height; psi deg clockwise +.
        spot_img = where the hold spot is in the belly image, px from the image centre (640x480 frame);
        fwd_img / ref_fwd_img = unit vectors (image x right, y down) of the drone's forward now and at engagement."""
        sx, sy = self.img_from_body(*self.pos)
        fx, fy = self.img_from_body(0.0, 1.0)
        rx, ry = self.img_from_body(*self.body_from_room(0.0, 1.0))
        e = wrap180(self.psi_sp - self.psi)
        return {"t_on": self.t_on, "spot_img": [round(-sx, 1), round(-sy, 1)], "fwd_img": [round(fx, 3), round(fy, 3)],
                "ref_fwd_img": [round(rx, 3), round(ry, 3)], "yaw_err": round(e, 1),
                "off_cm_05m": round(math.hypot(*self.pos) / 457.0 * 50, 1),   # IF the drone is 0.5 m up (F 457 px, U)
                "on": self.on, "state": self.state, "msg": self.msg, "pos_body": [round(x, 1) for x in self.pos],
                "pos_room": [round(x / max(self.h_rel, 1e-6), 1) for x in self.pw], "psi": round(self.psi, 1),
                "psi_sp": round(self.psi_sp, 1), "psi_target": self.psi_target, "yaw_on": self.yaw_on,
                "trim": [round(x) for x in self.trim], "h_rel": round(self.h_rel, 3)}

    def step(self, now, flow):
        """flow: {t, vx, vy, ok, h_rel, run, rot_deg} or None. Returns (roll, pitch, yaw) sticks or None when off."""
        if not self.on:
            return None
        go = getattr(self, "gain_override", None) or {}          # adapt.py hook: live gains; empty = constants
        kp, kv, ki0 = go.get("KP", KP), go.get("KV", KV), go.get("KI", KI)
        rot, ymin, kyaw = go.get("PUSH_ROT_DEG", PUSH_ROT_DEG), go.get("YAW_MIN", YAW_MIN), go.get("KYAW", KYAW)
        dt = 0.0 if self.last_t is None else min(0.1, now - self.last_t)
        self.last_t = now
        fresh = bool(flow and flow.get("ok") and flow.get("vx") is not None and now - flow["t"] < STALE_S)
        pd, yaw_u = (0.0, 0.0), 0.0
        d_sp = YAW_SP_RATE * dt                                      # heading set point ramps toward the target
        self.psi_sp += max(-d_sp, min(d_sp, self.psi_target - self.psi_sp))
        if fresh:
            r, f = self.hold.body(flow["vx"], flow["vy"])          # body px/s (right, forward)
            self.v = (r, f)
            h = flow.get("h_rel", 1.0) or 1.0; run = flow.get("run")
            if run != self.run:                                    # new floor run: h_rel = 1 and rot = 0 restart there
                if self.run is not None:
                    self.pw = [p / self.h_rel for p in self.pw]
                # first frame after B/T: heading = 0 here (the flow's rotation sum may already hold earlier turns:
                # observed: a flight started at -10 deg and sent yaw 0x88 on the ground); later runs restart at 0
                self.psi_base = self.psi - (YAW_SIGN * flow.get("rot_deg", 0.0) if self.run is None else 0.0)
                self.run = run
            self.psi = self.psi_base + YAW_SIGN * flow.get("rot_deg", 0.0)
            if self.last_flow_t is not None and flow["t"] > self.last_flow_t:
                fdt = min(0.25, flow["t"] - self.last_flow_t)       # odometry: TRUE distance, in the ROOM frame
                wx, wy = self.room_from_body(r * h * fdt, f * h * fdt)
                self.pw = [self.pw[0] + wx, self.pw[1] + wy]
            self.h_rel = h
            self.pos = list(self.body_from_room(self.pw[0] / h, self.pw[1] / h))   # offset, current body, px now
            self.last_flow_t = flow["t"]
            if self.t_first is None:
                self.t_first = now
            ki = ki0 * (1 + KI_BOOST * math.exp(-(now - self.t_first) / KI_TB))
            for i, p in enumerate(self.pos):                       # trim stays in the BODY frame (the drone's own push
                d = max(-RATE_MAX * dt, min(RATE_MAX * dt, -ki * p * dt))   # turns with it)
                self.trim[i] = max(-TRIM_MAX, min(TRIM_MAX, self.trim[i] + d))
            pd = tuple(-kp * p - kv * v for p, v in zip(self.pos, (r, f)))
            if math.hypot(*self.pos) > POS_TRIP:
                self.trim = [0.0, 0.0]; self.stop(f"SIGN? {math.hypot(*self.pos):.0f} px off the spot (> {POS_TRIP:.0f}): OFF, land")
                self.state = "sign?"
                return None
            e = wrap180(self.psi_sp - self.psi)                    # heading error, deg (clockwise + needed)
            if self.yaw_on:
                eb = math.copysign(max(0.0, abs(e) - YAW_DEADBAND), e)   # no yaw nudges for flow noise
                if abs(self.psi_target - self.psi_sp) > 1e-6 or not eb:   # turning, or inside the deadband: no wind-up
                    self.yaw_i *= 0.9 if eb else 1.0
                else:
                    self.yaw_i = max(-YAW_I_MAX, min(YAW_I_MAX, self.yaw_i + KYAW_I * eb * dt))
                yaw_u = max(-YAW_LIMIT, min(YAW_LIMIT, (ymin if eb else 0.0) * math.copysign(1, e) + kyaw * eb
                                               + self.yaw_i)) * self.yaw_sign_stick
                # yaw guard: big error that keeps growing while the stick pushes hard -> yaw sign wrong: yaw off
                if abs(e) > YAW_TRIP_DEG:
                    self.yaw_bad_t = self.yaw_bad_t or now
                    if now - self.yaw_bad_t > YAW_TRIP_S:
                        self.yaw_on, yaw_u = False, 0.0
                else:
                    self.yaw_bad_t = None
            self._e_prev = e
            self.msg = (f"on  off-spot {self.pos[0]:+5.0f},{self.pos[1]:+5.0f} px  heading {self.psi:+6.1f} "
                        f"(set {self.psi_sp:+6.1f}){'' if self.yaw_on else ' YAW SIGN? yaw off'}  "
                        f"trim {self.trim[0]:+4.0f},{self.trim[1]:+4.0f}")
        else:
            self.msg = f"on  (no flow: trim held {self.trim[0]:+4.0f},{self.trim[1]:+4.0f})"
            self.yaw_cmd = 0.0
        ux, uy = self.trim[0] + pd[0], self.trim[1] + pd[1]
        c, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        for i, u in enumerate((c * ux - s_ * uy, s_ * ux + c * uy)):
            u = max(-LIMIT, min(LIMIT, u))
            sl = go.get("SLEW", SLEW)                              # cautious take-off catch may raise it
            self.out[i] += max(-sl * dt, min(sl * dt, u - self.out[i]))
        if fresh:
            self.yaw_cmd = yaw_u
        return int(round(500 + self.out[0])), int(round(500 + self.out[1])), int(round(500 + self.yaw_cmd))


def _sim(wind, signs=(1, 1), secs=12.0, on_at=1.0, seed=0, verbose=False, gust=0.05, k=None, drag=None, axis_err=0.0,
         turns=(), kick=None, yaw_sign=1, yaw_dz=70.0):
    """turns: [(t_after_engage, target_deg)] heading commands; kick: (t_after_engage, deg) instant yaw disturbance;
    yaw_sign -1 = yaw stick reversed (guard test). Extra results: psi_err (true heading - set point at the end, deg),
    psi_max (largest |true heading change| reached, deg)."""
    """Closed loop: SimDrone (constant bias = wind) -> belly frames -> FloorFlow -> AutoTrim -> sticks.
    Returns dict: end_cm (distance from the hold point at the end), max_cm (largest excursion after B),
    last2_cm (mean distance over the last 2 s), drift_cm_s (speed over the last 2 s), state, trim."""
    import numpy as np
    from sim_drone import SimDrone, load_params
    from floor_flow import FloorFlow
    from hold_ctrl import Hold, DEFAULT
    p = {kk: (v["value"] if isinstance(v, dict) else v) for kk, v in load_params({}).items()}
    p.update(gust_sd=gust, bias_rw_sd=0.0, bias_tau_s=1e9, takeoff_h_m=0.5)
    if k: p.update(k_roll=k, k_pitch=k)
    if drag: p.update(drag=drag)
    d = SimDrone(p, seed=seed)
    at, ff = AutoTrim(Hold(dict(DEFAULT, cam_to_body_deg=axis_err, flip_yaw=True))), FloorFlow()   # sim: yaw >500 = cw
    dt, t, last_cap, flow, hp, hist = 1 / 25, 0.0, None, None, None, []
    while t < 3.0 + on_at + secs:
        if t > 0.5:
            d._bias = np.array(wind, float)
        if t >= 3.0 + on_at and at.t_on is None:
            at.start(t); hp = (d.x, d.y); yaw0 = d.yaw; turns = list(turns)
        if hp and turns and t - (3.0 + on_at) >= turns[0][0]:
            at.turn(turns.pop(0)[1])
        cmd = at.step(t, flow)
        r, pch = (500, 500) if cmd is None else (500 + signs[0] * (cmd[0] - 500), 500 + signs[1] * (cmd[1] - 500))
        yw = 500 if cmd is None else 500 + yaw_sign * (cmd[2] - 500)
        if abs(yw - 500) < yaw_dz:                             # real drone ignores small yaw (seen in flight, D)
            yw = 500
        else:
            yw = 500 + math.copysign(abs(yw - 500) - yaw_dz, yw - 500)
        d.send(r, pch, 500, yw, 0x01 if t < 0.5 else 0)
        d.step(dt); t += dt
        fr = d.frame("belly")
        if fr is not None and fr[1] != last_cap:
            last_cap = fr[1]; flow = ff.step(fr[0], fr[1]) or flow
        if hp:
            hist.append((t, 100 * math.hypot(d.x - hp[0], d.y - hp[1]), d.x, d.y, d.yaw - yaw0))
            if kick and t - (3.0 + on_at) >= kick[0]:                # spun at 90 deg/s until kick[1] deg (a gust)
                step = math.copysign(min(abs(kick[1]), 90.0 * dt), kick[1]); d.yaw += step
                kick = (kick[0], kick[1] - step) if abs(kick[1] - step) > 1e-6 else None
        if verbose and abs(t * 2 - round(t * 2)) < 1e-6 and hp:
            print(f"t {t:4.1f} off {hist[-1][1]:5.1f} cm  yaw {hist[-1][4]:+6.1f}  {at.msg}")
    tail = [h for h in hist if h[0] > t - 2.0]
    return {"end_cm": round(hist[-1][1], 1), "max_cm": round(max(h[1] for h in hist), 1),
            "last2_cm": round(sum(h[1] for h in tail) / len(tail), 1),
            "drift_cm_s": round(100 * math.hypot(tail[-1][2] - tail[0][2], tail[-1][3] - tail[0][3]) / (tail[-1][0] - tail[0][0]), 1),
            "state": at.state, "trim": [round(x) for x in at.trim], "yaw_on": at.yaw_on,
            "psi_err": round(wrap180(hist[-1][4] - at.psi_sp), 1), "psi_est_err": round(wrap180(hist[-1][4] - at.psi), 1),
            "psi_max": round(max(abs(h[4]) for h in hist), 1)}


def selftest():
    wind = (-0.3, 0.4)                                         # 0.5 m/s^2 -> 0.5 m/s drift with drag 1 (sim, U)
    off = _sim(wind, signs=(0, 0))                             # sticks forced centre: the uncorrected drift case
    good = _sim(wind, on_at=-1.5, k=9.0, verbose="-v" in sys.argv)   # engaged 1.5 s after T; k 9 = a strong drone
    weak = _sim(wind, on_at=-1.5, k=3.0)                       # (flight felt aggressive -> real k likely high, U)
    print("hold k=3 :", weak)
    bad = _sim(wind, signs=(-1, -1), on_at=-1.5)
    print("no hold  :", off)
    print("hold     :", good)
    print("wrong sgn:", bad)
    assert off["drift_cm_s"] > 35, off
    goods = [good] + [_sim(wind, on_at=-1.5, k=9.0, seed=sd) for sd in range(1, 6)]   # single seeds scatter 7-33 cm
    med = __import__("statistics").median(g["last2_cm"] for g in goods)                                   # (8 seeds: median 18)
    print("hold seeds 0-5 last2_cm:", [g["last2_cm"] for g in goods], "median", med)
    assert all(g["state"] == "on" and g["max_cm"] < 60 for g in goods) and med < 25, goods
    assert weak["state"] == "on" and weak["last2_cm"] < 25, weak
    assert bad["state"] == "sign?", bad
    turn = _sim(wind, on_at=-1.5, k=9.0, secs=22.0, turns=[(3.0, 180.0), (11.0, 0.0)])   # turn round and come back
    kick = _sim(wind, on_at=-1.5, k=9.0, kick=(4.0, 60.0))                             # pushed 60 deg off heading
    yrev = _sim(wind, on_at=-1.5, k=9.0, turns=[(3.0, 90.0)], yaw_sign=-1)               # yaw stick reversed
    print("turn 180+back:", turn); print("yaw kick 60:", kick); print("yaw reversed:", yrev)
    assert turn["state"] == "on" and turn["psi_max"] > 160 and abs(turn["psi_err"]) < 10 and turn["last2_cm"] < 50, turn   # seeds 4-43 cm
    assert kick["state"] == "on" and abs(kick["psi_err"]) < 10 and kick["last2_cm"] < 40, kick   # hold seeds 7-33 cm
    assert not yrev["yaw_on"], yrev
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
