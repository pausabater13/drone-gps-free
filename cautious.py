#!/usr/bin/env python3
"""cautious.py - every flight safe on its own: cautious without learning from previous flights. Behind drone_keys.py
--cautious (default OFF). Nothing is carried between flights.

Parts
  PreTGate      T is refused unless: link fps >= FPS_MIN, the panel says belly camera with an AUTO label source, and a
                short front-camera glance (/cam, measure, /cam back, all on the ground) sees enough light and a sharp
                image (the belly view is flat grey on the ground, so it cannot judge the light).
  Watchdog      from T: LAND (0x02) if no floor lock by T + LOCK_BY_S, the flow is lost / low-confidence > LOST_S,
                speed > V_LAND and not slowing (after a grace), or drift since the lock > DRIFT_LAND (these two
                only with RUNAWAY_LAND, default OFF: in sim_drone the land drops the brake and the drone goes further).
                E-STOP (0x04, motors off, it falls) if the predicted stopping point with an e-stop NOW reaches
                ESTOP_FRAC x room, or 1 s after LAND it still moves fast or is not descending.
  CautiousTrim  adapt.AdaptiveTrim with no prior (fresh every T), tilt-corrected flow, and the velocity damping
                boosted from the first good floor frame: KV x (1 + KV_BOOST exp(-t/KV_TB)).
                (boost OFF.) Plus SignCheck: offset still speeding up away while the hold pushes back
                (positive feedback = flow sign inverted, e.g. a 180 deg picture) -> sticks centred, watchdog LAND.
  PreTGate also runs upright.py on its 3 front frames: anything but FRONT_EXPECTED ('flipped', the normal
  post-camera-switch state) refuses T.
                Plus RingGuard: every under-damped ring in the corrected velocity (decay ratio
                > 0.30 per half cycle) lowers the loop gains x0.8 for this flight only, so the hold settles whatever
                the drone's push k (sim sweep k x0.6-1.8, --settle). The panel's floor-map anchor (set_anchor, fed
                by drone_keys) removes the odometry drift; the sim feeds it the same way.

Derivation (labels: M measured, D derived, U assumed). All distances from the lift-off spot.
  Scale: v [m/s] = v_px * h / F, h = H0_M * h_rel, F = F_PX 540 px (was 457, U), H0_M = 0.5 m (U; at 0.8 m every cm below is x1.6).
  Delays: flow 0.25 s (M) + WiFi 0.1 s (U) + one 25 Hz tick 0.04 s -> T_DET = 0.39 s.
  Push b = 0.45 m/s^2 (D: measured 0 -> 622 px/s in ~1.6 s blind = 0.43; 2.11-2.50 s +313 px/s^2 = 0.34 at 0.5 m),
  drag d = 0.6 1/s (D, fits 0.4-0.8), firmware land L -> touchdown t_L = 1.5 s (M median, logs 1.0-2.6).
  Plain firmware land (sticks ignored, push still acting):
      x_L(v) = v T_DET + (v - b/d)(1 - e^{-d t_L})/d + (b/d) t_L
      x_L(0) = 0.38 m, x_L(0.4) = 0.93 m, x_L(0.8) = 1.49 m  -> a land command alone CANNOT keep a 1 m room when the
      push is not corrected; it is the first step only (the hold keeps damping during the descent, U whether the
      firmware obeys roll/pitch while landing; sim_drone ignores them = worst case).
  E-stop (motors off, falls from h; t_f = sqrt(2h/g) = 0.32 s at 0.5 m):
      x_E(v) = v (T_DET + t_f) + b (T_DET + t_f)^2 / 2
      x_E(0.4) = 0.40 m, x_E(0.8) = 0.68 m  (at 0.5 m height)
  Before any floor lock d_now, v_now come from the push alone: tau = t - T - T_LIFT_S, d = b tau^2/2, v = b tau
  (1 m room: e-stop at T + 1.8 s if no lock by then; good flights lock at T + 1.5-2.3 s).
  So the bound comes from the e-stop: it fires when  d_now + x_E(v_now) >= ESTOP_FRAC * room  (0.9 m in a 1 m room),
  which keeps the worst case inside the room up to one tick (v * 0.04 s = 3 cm at 0.8 m/s). d_now includes the
  unseen blind part, estimated as uniform acceleration from rest after lift-off: v_lock * (t_lock - T - T_LIFT_S) / 2.
  Example (M flow): lock 2.11 s at 622 px/s (0.68 m/s): blind est 0.55 m, x_E 0.62 -> e-stop rule fires at the lock.
Thresholds (basis)
  FPS_MIN 15 (good flights 16.2-23 before T, a bad one 10.9; M)   FRONT_MEAN_MIN 100, FRONT_LAP_MIN 80 (M front camera:
  good light 138-152 / 116-254, poor light 52-55 / 37-54)   LOCK_RESP 0.3, LOCK_BY_S 2.5 (good locks 1.51-2.26 s
  after T, dark 3.97; M)   LOST_S 0.7 (good max gap after lock 0.57 s, bad 1.22; M; a 0.4 s bar
  would have landed 6 good flights)   V_LAND 0.40 m/s, DRIFT_LAND 0.30 m (U)   ESTOP_FRAC 0.9 of --room (D above).

Run     : python3 cautious.py --selftest | --table (stopping distances) | --replay | --sim [--seeds 6]
          python3 cautious.py --sign [--seeds 4] [--out NAME.csv]   (normal vs rot180 belly picture; sign check)
          python3 cautious.py --land [--seeds 4] [--out NAME.csv]   (hold-on landing vs firmware land over k)
          python3 cautious.py --settle [--seeds 4] [--out NAME.csv] [--no-anchor] [--no-ring] [--ks 0.6,1.8]
            hold-settling sweep: k x0.6-1.8 x cmd delay 0.12/0.17/0.25 s x pixel noise 2/6, 20 s, 5 m room
Outputs : --replay -> logs/<date>_cautious_replay_v*.csv, --sim -> logs/<date>_cautious_sim_v*.csv,
          --settle -> logs/<NAME> (a baseline run uses --no-anchor --no-ring)
"""
import csv, math, os, statistics, sys, time
import numpy as np

F_PX, H0_M, G = 540.0, 0.5, 9.81   # F_PX: watchdog px -> m focal (was 457 assumed; depth-based f ~600 px,
                                    # p10-p90 540-780, D; 540 = conservative end; observed < 1 m vs 2.71 m predicted)
try:                                # the floor map's cm use floor_track.F_PX (457 assumed unless calibrated): same metric
    from floor_track import F_PX as MAP_F_PX     # as the flow (scale_cal.py) -> rescale its x/y to F_PX
except Exception:
    MAP_F_PX = 457.0
POSE_SCALE = MAP_F_PX / F_PX
T_DET = 0.25 + 0.10 + 0.04
B_PUSH, DRAG, T_LAND = 0.45, 0.6, 1.5
T_LIFT_S = 0.5                       # lift-off after T (U; sim climb starts ~0.3 s)
FPS_MIN, FRONT_MEAN_MIN, FRONT_LAP_MIN = 15.0, 100.0, 80.0
LOCK_RESP, LOCK_BY_S, LOST_S = 0.3, 2.5, 0.7
V_LAND, V_GRACE_S, DRIFT_LAND = 0.40, 0.5, 0.30
RUNAWAY_LAND = False                 # speed/drift -> LAND while the flow is good: OFF (sim: landing drops the brake, +25 cm)
ESTOP_FRAC, ESC_S = 0.9, 1.0
KF_S0, KF_SA = 40.0, 800.0           # flow noise px/s at resp 1 (U), velocity change px/s^2 (push ~800 + control, D)
USE_KF = True                        # cautious hold uses FlowKF (spike rule met in a flight replay; sim lag check below)
KV_BOOST, KV_TB = 0.0, 2.0           # boost OFF: sim gave no gain (run-out is blind) and k x1.4 ended 85 vs 52 cm (D)
AWAY_ON, AWAY_S, AWAY_KV, AWAY_SLEW = False, 1.5, 2.0, 900.0
# custom take-off (default OFF, drone_keys --ff-takeoff): pitch back while the camera is blind. Census of
# 27 take-offs (M flow, scale U): push forward in 27/27 (body, median +7 deg, sd 17), speed at the lock 0.26-2.28 m/s,
# blind-model a median 1.02 m/s^2 (D). U_FF = A_FF / K_NOM * 500 (K_NOM = sim nominal 6.4 m/s^2 full stick, U).
FF_ON, A_FF, K_NOM = False, 0.6, 6.4
FF_T0, FF_MAX, FF_HAND_S, FF_TAU = 0.5, 2.5, 0.6, 0.3   # s after T: lift-off (U), give-up; hand-over after the lock
# model-based front-camera take-off (default OFF, drone_keys --front-takeoff): front_takeoff.FrontTakeoff
# (depth-model Z0 x looming rate -> forward speed -> pitch brake G = 500/(K_NOM FT_TAU)); camera back to belly at
# T + FT_SWITCH, then the last brake decays (FF_TAU) and hands over as in the custom take-off (FF_HAND_S)
FT_ON, FT_SWITCH = False, 1.2       # s after T (U: before the census lock 1.26-1.6 s, M)
# extended state observer (ADRC; Michalski et al. ICUAS 2023 doi:10.1109/ICUAS57906.2023.10156505, Doc): per body axis
# v' = b0 u + f; f (push + model errors) estimated online and cancelled as the trim (replaces the slow integral).
# b0 = the hold's own online k when adaptive, else the model K_NOM F_PX / H0_M / 500 px/s^2 per unit (U). Default OFF.
INDI_ON = False                 # --indi (needs --pkf): eff_indi.EffRLS learns the stick->motion matrix (gain, rotation,
                                # sign); sticks = G^-1 * desired acceleration; sign alarm off (exploratory)
PKF_ON = False                  # --pkf: pose_kf.PoseKF (position, speed, push in one Kalman filter) replaces
                                # the fixed-gain anchor blend and the ESO; KI off (the filter's push sets the trim)
ESO_ON, ESO_W, ESO_DELAY = False, 2.0, 0.17   # rad/s observer bandwidth (delay 0.25 s -> ~2, D); command delay s (U)
FT_BRAKE_ONLY = True                # the front take-off hold (FH_ON) only brakes (u >= 0): the take-off
                                    # push was forward in 27/27 take-offs (M census), and a "receding" reading at lift-off is
                                    # the climb shrinking the scene (observed: u -220 = full FORWARD pitch for ~0.5 s on such
                                    # a reading gives a forward run)
ANCHOR_ON = False                   # --anchor (needs --pkf): front glances -> front_anchor -> a second position sensor
ANCHOR_SD_CM = 8.0                  # its fixed noise (D: anchor vs tracked pose on recorded frames agree in direction, scale
                                    # ~0.7x, U), cm at the map height
ANCHOR_AGREE_CM, ANCHOR_N_AGREE = 15.0, 3   # applied only after 3 glances in a row agree with the belly filter
ANCHOR_OFF_REJ = 3                  # applied anchors refused 3 in a row -> off again (re-align, re-agree)
GLANCE_EXTRA_S = 1.0                # the lost rule allows this much more inside a predicted glance window (glance blind
                                    # median 0.45 s, max 0.84 s, M; LOST_S 0.7 + 1.0 >= switch 0.8 + back 1.0 timeouts)
FRONT_ONLY = False                  # drone_keys --ft-switch 0: front camera all flight; the watchdog reads the front filter
FH6 = False                         # drone_keys --front6: front_hold6.FrontHold6, all four sticks from the front pose
FH_KF = False                       # drone_keys --front-kf: front_hold.FrontHoldKF (Kalman p, v, push; blur-weighted)
FH_ON = False                       # drone_keys --front-hold: front_hold.FrontHold, SIGNED pitch from T (brake or push)
FT_TRIM = True                      # at the switch, per-flight push estimate -> hold trim (pitch)
# asymmetric catch: for AWAY_S after the first floor frame, while the drone moves AWAY from the spot
# (p.v > 0): KV x AWAY_KV and slew AWAY_SLEW u/s; moving back: normal gains (no extra push toward the spot)
CATCH_ON, CATCH_S, CATCH_SLEW, CATCH_KV, CATCH_TB = False, 1.5, 900.0, 0.5, 1.0   # OFF: failed its sim acceptance
# (sim: push 0.5 m/s^2 diagonal, floor from +1.5 s, 4 seeds, post-catch run-out median off -> on: k x0.6 46.6 ->
# 59.9, x1.0 29.5 -> 38.4, x1.4 24.1 -> 40.8, x1.8 31.5 -> 51.9 cm; 2/16 false sign alarms; D). Delay ~0.3 s: faster
# slew and more KV overshoot instead of braking sooner.
# take-off catch (observed run-outs 58-59 cm, ~80 % after the first floor frame): for
# CATCH_S after the first floor frame the stick slew 300 -> CATCH_SLEW u/s and KV x (1 + CATCH_KV exp(-t/CATCH_TB))


def x_land(v, b=B_PUSH, d=DRAG, tl=T_LAND):
    return v * T_DET + (v - b / d) * (1 - math.exp(-d * tl)) / d + (b / d) * tl


LAND_VZ = 0.5                        # firmware land descent m/s (U; sim_drone land_vz guess)


def x_land_h(v, h=H0_M):
    """Stopping point under a firmware LAND from height h (the watchdog never cuts the motors): the land
    does not brake sideways (sim), the push and drag go on for the descent time h / LAND_VZ (>= 0.3 s)."""
    return x_land(v, tl=max(0.3, max(h, 0.0) / LAND_VZ))


def tl_flow(flow):
    """Flow as the hold-on landing should see it: weak matches (resp < LOCK_RESP) count as lost, the same bar as the
    watchdog's 'flow lost / weak', so the landing's 0x02 (0.4 s) comes before the watchdog's LAND (0.7 s)."""
    if flow and flow.get("ok") and flow.get("resp") is not None and flow["resp"] < LOCK_RESP:
        return dict(flow, ok=False)
    return flow


def x_estop(v, h=H0_M, b=B_PUSH):
    t = T_DET + math.sqrt(2 * max(h, 0.05) / G)
    return v * t + 0.5 * b * t * t


BRAKE_WIN_S = 0.0  # --brake-window: seconds after the camera switch in which the room rule predicts the stop
                   # UNDER THE BELLY HOLD (it brakes) instead of under a LAND (coasts the whole descent). 0 = off.
BRAKE_TILT_DEG = 10.0   # hold braking tilt for that prediction (D, conservative: toy full stick ~15-20 deg, U)


def x_hold(v):
    """Stop distance if the belly hold brakes: reaction T_DET at v, then a = g tan(BRAKE_TILT_DEG).
    Observed (M): the hold caught real 1-2 m/s after the camera switch."""
    return v * T_DET + v * v / (2 * G * math.tan(math.radians(BRAKE_TILT_DEG)))


H_LOCK_M = None    # this flight's height at the camera switch (drone_keys: 0.05 + front climb, clamped 0.25-2.0 m;
                   # U, the climb under-reads through blur). None = H0_M. Used for the belly gain prior and the watchdog
                   # px -> m scale (a true height ~2x H0_M makes the hold under-command 2x).


def h0m():
    return H_LOCK_M or H0_M


def m_per_px(h_rel):
    return h0m() * (h_rel or 1.0) / F_PX


# ------------------------------------------------------------------ pre-T gate
def lap_var(gray):
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def cam_is(p, name):
    return str((p or {}).get("camera") or "").split()[:1] == [name]


def ground_checks(panel):
    """Panel-only part of the gate: (ok, why)."""
    p = panel or {}
    if (p.get("fps") or 0) < FPS_MIN:
        return False, f"link {p.get('fps')} fps < {FPS_MIN:.0f} (video too slow for the floor flow)"
    if not cam_is(p, "belly"):
        return False, f"camera is {p.get('camera')!r}, not belly (Switch camera)"
    if "auto" not in str(p.get("camera_source", "")):
        return False, f"camera label not automatic ({p.get('camera_source')!r}): unconfirmed which camera is live"
    return True, "ground checks ok"


def light_ok(gray):
    m, lv = float(gray.mean()), lap_var(gray)
    ok = m >= FRONT_MEAN_MIN and lv >= FRONT_LAP_MIN
    return ok, f"front view brightness {m:.0f} (>= {FRONT_MEAN_MIN:.0f}) sharpness {lv:.0f} (>= {FRONT_LAP_MIN:.0f})"


UPRIGHT_FN = None                    # None = upright.check (depth model); tests put a stand-in here
# Measured: after power-on the front picture is upright; after the
# first camera switch (42 79) it comes back rotated 180 deg and stays so (6 + 4 toggles). Start-up packets do not flip it.
# The gate's front glance always follows at least one switch (the drone boots on front; T needs belly), so the normal
# post-switch front picture is FLIPPED; good flights ran in that state too (D).
# Anything else (upright = the state changed, or unsure) refuses T.
FRONT_EXPECTED = "flipped"
UPRIGHT_WAIT_S = 10.0                # the depth check runs in a thread; T is refused if it has no answer by then


class PreTGate:
    """step(now, panel, frame) -> (state, msg, cam_toggle). state: 'checking' | 'pass' | 'refuse'.
    frame = (gray, t) newest panel frame or None. cam_toggle True = send one /cam now (camera toggle, motors off).
    The 3 front frames also decide upright / flipped / unsure (upright.py: depth near at the bottom, paired with the
    rot180 copy); anything but FRONT_EXPECTED refuses T (a picture in the wrong state inverts the belly flow -> the hold pushes
    away from its spot)."""
    WAIT_S = 6.0                     # the switch back waits >= 2.3 s after the glance (panel guard)

    def __init__(self, upright_fn=None, stay_front=False):
        self.state, self.phase, self.t0, self.why, self.vals = "idle", None, None, "", []
        self.stay_front = stay_front     # front take-off: pass with the camera left on FRONT (refuse -> belly)
        self.fn, self.up = upright_fn or UPRIGHT_FN, None
        if self.fn is None:
            import threading, upright
            threading.Thread(target=upright.model, daemon=True).start()      # load the network before T (~0.5 s)
            self.fn = upright.check

    def start(self, now):
        self.state, self.phase, self.t0, self.why, self.vals = "checking", "ground", now, "", []
        self.up, self.t_up = None, None
        self.pre_done = False

    def step(self, now, panel, frame):
        if self.state != "checking":
            return self.state, self.why, False
        p = panel or {}
        if self.phase == "ground" and self.stay_front and not self.pre_done and cam_is(p, "front"):
            # after a power-on (battery swap) the drone boots on FRONT, upright; the front take-off needs the
            # post-switch (flipped) front. So for a front take-off the gate first switches to belly itself, once.
            self.pre_done, self.phase, self.t0 = True, "pre_belly", now
            return self.state, "camera is front (power-on): camera -> belly first", True
        if self.phase == "pre_belly":
            if cam_is(p, "belly") and "auto" in str(p.get("camera_source", "")):
                self.phase = "ground"
            elif now - self.t0 > self.WAIT_S:
                return self._end("refuse", "camera did not switch to belly (press Switch camera)"), self.why, False
            else:
                return self.state, "waiting for the belly camera (power-on switch)", False
        if self.phase == "ground":
            ok, why = ground_checks(p)
            if not ok:
                return self._end("refuse", why), self.why, False
            self.phase, self.t0 = "to_front", now
            return self.state, "front glance: camera -> front", True
        if self.phase == "to_front":
            if cam_is(p, "front") and frame is not None and frame[1] > self.t0 + 0.3:
                self.vals.append(frame[0])
                if len(self.vals) >= 3:
                    ok, self.light = light_ok(self.vals[-1])
                    self.light_pass = ok
                    self._start_upright(list(self.vals[-3:]), now)
                    if self.stay_front:
                        self.phase, self.t0 = "front_hold", now
                        return self.state, self.light + " -> camera stays front (front take-off)", False
                    self.phase, self.t0 = "to_belly", now
                    return self.state, self.light + " -> camera back to belly", True
            elif now - self.t0 > self.WAIT_S:
                self.phase, self.t0, self.light_pass, self.light = "to_belly", now, False, "front view never came"
                return self.state, self.light + " -> camera back to belly", True
            return self.state, "front glance: waiting", False
        if self.phase == "front_hold":                          # front take-off: decide on the front camera
            if self.up is None and now - self.t_up < UPRIGHT_WAIT_S:
                return self.state, "waiting for the upright check", False
            up = self.up or {"state": "unsure", "margin": 0.0, "why": "no answer"}
            ok = self.light_pass and up["state"] == FRONT_EXPECTED and cam_is(p, "front")
            self._end("pass" if ok else "refuse", self.light + f"; picture {up['state']} (margin {up['margin']:+.2f}); "
                      + ("camera stays FRONT for the front take-off" if ok else "camera -> belly"))
            return self.state, self.why, not ok
        if self.phase == "to_belly":
            if cam_is(p, "belly"):
                if self.t_up is not None and self.up is None and now - self.t_up < UPRIGHT_WAIT_S:
                    return self.state, "waiting for the upright check", False
                up = self.up or {"state": "unsure", "margin": 0.0, "why": "no answer"}
                import upright as _u
                ut = (f"picture {up['state']} (margin {up['margin']:+.2f}, need >= {_u.MARGIN_MIN:.2f})"
                      + (f" [{up['why']}]" if up.get("why") else ""))
                ok = self.light_pass and up["state"] == FRONT_EXPECTED
                ut += f"; expected after a camera switch: {FRONT_EXPECTED}"
                return self._end("pass" if ok else "refuse", self.light + "; " + ut), self.why, False
            if now - self.t0 > self.WAIT_S:
                return self._end("refuse", self.light + "; camera did NOT come back to belly: press Switch camera"), self.why, False
            return self.state, "waiting for the belly camera", False
        return self.state, self.why, False

    def _start_upright(self, frames, now):
        import threading
        self.t_up = now

        def run():
            try:
                self.up = self.fn(frames)
            except Exception as e:                                # a broken check refuses, never passes
                self.up = {"state": "unsure", "margin": 0.0, "why": f"{type(e).__name__}: {e}"[:80]}
        threading.Thread(target=run, daemon=True).start()

    def _end(self, st, why):
        self.state, self.why = st, ("T OK: " if st == "pass" else "T REFUSED: ") + why
        return st


# ------------------------------------------------------------------ watchdog
POSE_FRESH_S, POSE_VWIN_S = 0.3, 0.2   # map pose counts when < 0.3 s old; speed window >= 0.2 s (U)
DESC_CHECK_S = 2.0                            # held-throttle landing must have lost >= 10 % map height by then (U)
DOWN_S, DOWN_H_M, FLAT_STD = 2.0, 0.10, 5.0   # stand-down after a land: 2 s after 0x02, map h < 10 cm, or belly flat
                                              # (std < 5, the battery touchdown rule) -- all U; without it the watchdog fired
                                              # on the ground at L+2.6 s (LAND) and L+4.1 s (E-STOP)


class Watchdog:
    """step(now, flow, pos_px, v_px, pose=None) -> None | ('land'|'estop', why). pos_px = room-frame px since the
    lock at the lock height (autotrim .pw); v_px = body px/s now; pose = the panel's floor-map pose {x_cm, y_cm,
    h_cm, t} relative to the Hold reference (None when its track is lost). Starts at T.
    Map pose path (fixes a false e-stop from a wrong h_rel scale): when a pose newer than POSE_FRESH_S and
    newer than T exists, position = its distance from the reference + the push-model distance before the first
    pose after T (blind_pre: the map cannot see the floor at take-off either), height = its h_cm for the stopping
    distance and for the flow speed scale (v = |v_px| h / F_PX); without good flow, speed = pose displacement over
    >= POSE_VWIN_S. Without a pose: the old flow + push model, scaled with the last map height (else H0_M); h_rel
    is not used for scale any more (it integrates zoom only when the correlation fails, so it read ~2.1-2.4 in
    flight while the map said 0.37-0.48 m)."""

    def __init__(self, room_m=1.0, at=None):
        self.room, self.at = room_m, at                  # at: the CautiousTrim (its SignCheck alarm -> LAND)
        self.reset(None)

    def reset(self, T):
        self.T, self.t_lock, self.t_good, self.v_lock, self.blind_m = T, None, None, 0.0, 0.0
        self.act, self.t_act, self.h_act, self.hist, self.events = None, None, None, [], []
        self.d_m, self.v_m, self.h_m, self.src = 0.0, 0.0, h0m(), "push"
        self.blind_pre, self.phist, self.pose_used = None, [], 0
        self.t_land, self.land_src, self.down, self.t_pose = None, None, None, None
        self.quiet = []                                  # what would have fired after the stand-down (log only)
        self.t_desc, self.h_desc, self.t_resend = None, None, None
        self.pos_last, self.extra_m, self.t_prev = None, 0.0, None   # after a plain land the hold (and pos_px) is off
        self._front = None
        self.t_switch = None                             # drone_keys sets the camera-switch time
        self.pose_after = None                           # ignore map poses older than this (front take-off:
                                                         # inf until the switch; the panel builds poses from FRONT frames)

    def note_front(self, now, est, t_meas):
        """The front filter's (p_fwd, p_right, v_fwd, v_right) m, m/s and the time of its last real match."""
        self._front = (now, est, t_meas)

    def note_descent(self, now):
        """--cautious hold-on landing started descending (throttle < centre, hold on, no 0x02 yet): from
        DESC_CHECK_S on, a fresh map height >= 0.9 x the start -> watchdog LAND (then its usual escalation)."""
        if self.T is None or self.t_desc is not None:
            return
        fresh = self.t_pose is not None and now - self.t_pose < POSE_FRESH_S
        self.t_desc, self.h_desc = now, (self.h_m if fresh else None)
        self.events.append((round(now - self.T, 2), "descent", f"h {self.h_m:.2f} m" if fresh else "no map height"))

    def note_land(self, now, src="L", at_floor=False):
        """A land flag (0x02) went out (pilot L, safety, battery, mission or this watchdog). Starts the stand-down
        clock; a pilot land also arms the 'not descending' escalation (not the speed one: the hold is off)."""
        if self.T is None or self.t_land is not None:
            return
        self.t_land, self.land_src = now, src
        if at_floor:                                     # hold-on landing sent 0x02 AT the floor: down now (its map
            self.down = now                              # height reads ~16-18 cm until lost: no escalation on it)
            self.events.append((round(now - self.T, 2), "down", f"{src}: log only"))
            return
        if self.act is None:
            self.act, self.t_act = "land", now
            fresh = self.t_pose is not None and now - self.t_pose < POSE_FRESH_S
            self.h_act = (self.h_m, "map") if fresh else None
            self.events.append((round(now - self.T, 2), "land-noted", src))
    def _fire(self, now, a, why):
        if self.down:                                    # on the ground: log only, and only on good flow (else a
            if not getattr(self, "_good", True) and "flow" in why:   # stale speed gets logged)
                return None
            if a not in [q[1] for q in self.quiet]:
                self.quiet.append((round(now - self.T, 2), a, why))
            return None
        self.act, self.t_act = a, now
        if a == "land" and self.t_land is None:
            self.t_land, self.land_src = now, "watchdog"
        self.events.append((round(now - self.T, 2), a, why))
        return a, why

    def _resend(self, now, why):
        """The drone did not do the land (or still heads for the wall): re-send 0x02, loud; never 0x04."""
        if self.down:
            return self._fire(now, "land", why)
        if self.t_resend is not None and now - self.t_resend < ESC_S:
            return None
        self.t_resend = now
        why = why + ": re-sending LAND -- PRESS ESC to cut the motors"
        self.events.append((round(now - self.T, 2), "land", why))
        return "land", why

    def _push(self, t):
        tau = max(0.0, t - self.T - T_LIFT_S)
        return 0.5 * B_PUSH * tau * tau, B_PUSH * tau

    def step(self, now, flow, pos_px, v_px, pose=None, floor_std=None):
        if self.T is None or self.act == "estop":
            return None
        al = getattr(self.at, "alarm", None) or (getattr(self.at, "state", None) == "sign?" and
                                                    "hold tripped SIGN? (far off its spot): flow sign inverted?")
        if al and self.act is None:                                  # positive feedback seen by the hold
            return self._fire(now, "land", al)
        t_prev, self.t_prev = self.t_prev, now
        f = flow or {}
        good = bool(f.get("ok") and (f.get("resp") is None or f.get("resp", 0) >= LOCK_RESP)
                    and f.get("vx") is not None and now - f.get("t", -1e9) < 0.3)
        self._good = good
        P = None
        if pose and not FRONT_ONLY and pose.get("x_cm") is not None and pose.get("t") is not None:   # front only: the
            pt = float(pose["t"])                     # panel map pose is built from FRONT frames = nonsense (false "not descending")
            if pt > self.T and now - pt < POSE_FRESH_S and (self.pose_after is None or pt > self.pose_after):
                P = (pt, float(pose["x_cm"]) / 100 * POSE_SCALE, float(pose["y_cm"]) / 100 * POSE_SCALE, pose.get("h_cm"))
        if P:
            if self.blind_pre is None:                               # drift before the map saw the floor
                self.blind_pre = self._push(P[0])[0]
            if P[3]:
                self.h_m = min(3.0, max(0.1, float(P[3]) / 100))
            self.t_pose = now
            if not self.phist or P[0] > self.phist[-1][0]:
                self.phist.append(P[:3]); self.pose_used += 1
            self.phist = [x for x in self.phist if P[0] - x[0] < 1.0]
        h = self.h_m
        v_pose = None
        if P:
            old = [x for x in self.phist if P[0] - x[0] >= POSE_VWIN_S]
            if old:
                o = old[-1]; v_pose = math.hypot(P[1] - o[1], P[2] - o[2]) / (P[0] - o[0])
        if good:
            sp = math.hypot(*v_px) * h / F_PX
            if self.t_lock is None:
                self.t_lock, self.v_lock = now, sp
                self.blind_m = (self.blind_pre + math.hypot(P[1], P[2])) if P else \
                    0.5 * sp * max(0.0, now - self.T - T_LIFT_S)
            self.t_good = f["t"]                                  # gap timed from the last good FRAME
            self.v_m = sp
            self.hist.append((now, sp))
            self.hist = [x for x in self.hist if now - x[0] < 1.0]
        F = self._front if (FRONT_ONLY and self._front and self._front[1] is not None
                            and now - self._front[0] < POSE_FRESH_S) else None
        if F:                                                        # front filter = measured position + speed
            pf, pr, vf, vr = F[1]
            if self.t_lock is None:
                self.t_lock, self.blind_m = now, 0.0                 # the front chain runs from T (blur frames lost, U)
            self.t_good = F[2] if F[2] is not None else self.t_good or now
            self.d_m, self.v_m, self.src = math.hypot(pf, pr), math.hypot(vf, vr), "front"
        elif P:                                                      # map pose: measured position, no dead reckoning
            d_pose = self.blind_pre + math.hypot(P[1], P[2])
            if self.t_lock is None:                                  # before the flow lock: no less than the push model
                dp, vp = self._push(now)
                self.d_m, self.v_m = max(dp, d_pose), max(vp, v_pose or 0.0)
            else:
                self.d_m = d_pose
                if not good and v_pose is not None:
                    self.v_m = v_pose
            self.src = "pose"
        else:
            self.src = "flow" if self.t_lock else "push"
            pm = math.hypot(*pos_px)
            if self.t_land is not None and self.land_src == "watchdog" and pm == 0:   # its own plain land: hold off ->
                if good and t_prev is not None:                        # last hold offset + own travel at the flow
                    self.extra_m += self.v_m * (now - t_prev)          # speed (worst: away); pilot's L: not needed
                pm_m = (self.pos_last or 0.0) * h0m() / F_PX + self.extra_m
            else:
                if pm > 0:
                    self.pos_last = pm
                pm_m = pm * h0m() / F_PX
            self.d_m = self.blind_m + pm_m if self.t_lock else 0.0
            if self.t_lock is not None and not good:                 # dead reckoning while blind: worst = keep going
                dt = now - (self.t_good or now)
                self.d_m += self.v_m * dt + 0.5 * B_PUSH * dt * dt
            if self.t_lock is None:                                  # no lock yet: push-only model from lift-off
                self.d_m, self.v_m = self._push(now)
        hn = h if P else (f.get("h_rel") if good else None)          # height for the descent check
        if self.t_land is not None and not self.down:                # stand-down: the drone is down -> log only
            flat = (floor_std is not None and floor_std[1] is not None and now - floor_std[0] < 1.0
                    and floor_std[1] < FLAT_STD)
            hover = bool(self.h_act and hn and (P is not None) == (self.h_act[1] == "map") and hn >= 0.9 * self.h_act[0])
            why = ("map h %.2f m" % h if P and h < DOWN_H_M else "belly flat" if flat else
                   "%.1f s after land" % (now - self.t_land) if now - self.t_land >= DOWN_S and not hover else None)
            if why:
                self.down = now
                self.events.append((round(now - self.T, 2), "down", why + " (" + str(self.land_src) + "): log only"))
        # ---- room rule: predicted stopping point UNDER A LAND reaches the limit (blind: from the push model). LAND,
        # never 0x04 (a motor cut drops the drone); already landing and the wall itself in reach -> loud
        brake = bool(BRAKE_WIN_S > 0 and self.t_switch is not None and self.act is None
                     and 0.0 <= now - self.t_switch < BRAKE_WIN_S)
        xs = self.d_m + (x_hold(self.v_m) if brake else x_land_h(self.v_m, h))
        if xs >= ESTOP_FRAC * self.room and (self.t_lock or self.v_m > 0):
            msg = (f"predicted stop under {'hold (brake window)' if brake else 'land'} {xs:.2f} m >= {ESTOP_FRAC * self.room:.2f} m "
                   f"(at {self.d_m:.2f} m, {self.v_m:.2f} m/s, h {h:.2f} m, {self.src})")
            if self.act is None:
                self.h_act = (hn, "map" if P else "h_rel") if hn else None
                return self._fire(now, "land", msg)
            if xs >= self.room and now - self.t_act >= ESC_S:
                a = self._resend(now, msg.replace(f">= {ESTOP_FRAC * self.room:.2f} m", f">= the room {self.room:.2f} m"))
                if a:
                    return a
        if self.act == "land":                                       # escalation 1 s after LAND: re-send + PRESS ESC
            if now - self.t_act >= ESC_S:
                if good and self.v_m > V_LAND and self.land_src == "watchdog":
                    return self._resend(now, f"still {self.v_m:.2f} m/s {ESC_S:.0f} s after land")
                if self.h_act and hn and (P is not None) == (self.h_act[1] == "map") and hn >= 0.9 * self.h_act[0]:
                    return self._resend(now, f"not descending ({self.h_act[1]} h {hn:.2f} vs "
                                        f"{self.h_act[0]:.2f}) after land")
            return None
        why = None
        if self.t_desc is not None and self.h_desc is None and P:       # first map height after the descent began
            self.h_desc = h
        if (self.t_desc is not None and self.t_land is None and now - self.t_desc >= DESC_CHECK_S and P
                and self.h_desc and h >= 0.9 * self.h_desc):
            why = f"landing not descending (map h {h:.2f} vs {self.h_desc:.2f} m at the start)"
        elif self.t_lock is None and now - self.T > LOCK_BY_S:
            why = f"no floor lock {LOCK_BY_S} s after T"
        elif self.t_lock is not None and now - self.t_good > LOST_S + (GLANCE_EXTRA_S if any(
                a - 0.1 <= self.t_good <= b for a, b in getattr(self, "glance_win", ())) else 0.0):
            why = f"floor flow lost / weak {now - self.t_good:.2f} s"
        elif RUNAWAY_LAND and self.t_lock is not None and now - self.t_lock > V_GRACE_S and good:
            old = [s for t, s in self.hist if now - t >= 0.3]
            if self.v_m > V_LAND and old and self.v_m >= old[-1]:
                why = f"{self.v_m:.2f} m/s and not slowing"
            elif self.d_m - self.blind_m > DRIFT_LAND:
                why = f"drift {self.d_m - self.blind_m:.2f} m since the lock"
        if why:
            self.h_act = (hn, "map" if P else "h_rel") if hn else None
            return self._fire(now, "land", why)
        return None


# ------------------------------------------------------------------ damping
class FlowKF:
    """Velocity Kalman filter on the floor flow (random-walk velocity = constant-velocity model, per image axis;
    idea: Sensors 2025, doi 10.3390/s25206403). Measurement noise R = (KF_S0 / resp)^2, so weak matches count less;
    process noise from KF_SA px/s^2. Updates only on new ok frames; between frames the hold keeps the estimate
    (stale after autotrim.STALE_S = 0.3 s, as before). Replay of a recorded flight: coverage unchanged
    (0.83 -> 0.83, the gaps are > 0.3 s) but the single low-resp spike -648 px/s (neighbours ~-160) -> -308 (D)."""
    def __init__(self):
        self.x, self.P, self.t = None, None, None

    def step(self, flow):
        if not (flow and flow.get("ok") and flow.get("vx") is not None):
            return flow
        if self.t == flow["t"]:
            return dict(flow, vx=float(self.x[0]), vy=float(self.x[1]))
        z = np.array([float(flow["vx"]), float(flow["vy"])])
        R = (KF_S0 / max(float(flow.get("resp") or 1.0), 0.05)) ** 2
        if self.x is None or flow["t"] - self.t > 0.5:
            self.x, self.P = z, R
        else:
            self.P += (KF_SA * (flow["t"] - self.t)) ** 2
            K = self.P / (self.P + R); self.x = self.x + K * (z - self.x); self.P = (1 - K) * self.P
        self.t = flow["t"]
        return dict(flow, vx=float(self.x[0]), vy=float(self.x[1]))


RING_V, RING_HALF, RING_RATIO = 80.0, (0.3, 2.0), 0.30   # px/s, s, decay ratio (D below; thresholds U)
RING_CUT, RING_EVERY_S, RING_TF = 0.8, 1.5, 0.12          # gains x0.8 per ring, at most every 1.5 s; smoothing s
USE_RING = True


class RingGuard:
    """Per-flight damping check (settle whatever the drone's strength, nothing carried over).
    Why (D, loop p'' = k u(t - tau) - d p', u = -KP p - KV p' - KI int p, Pade delay): the damping of the hold's
    dominant mode falls with the drone's push k through the delay: 0.82 / 0.50 / 0.31 at k x1 / 1.4 / 1.8 (tau
    0.34 s; 0.17 at k x1.8 tau 0.42), a 0.4-0.6 Hz ring that gusts excite. In hover the estimator cannot see k (too
    little stick excitation) and adapt's oscillation guard needs a SUSTAINED 0.4-1.6 Hz oscillation, so the ring
    passes. Here every ring is measured: per body axis, on the tilt-corrected velocity (low-passed RING_TF), the
    peaks between zero crossings; two successive opposite peaks with |p1| >= RING_V, half-period in RING_HALF and
    |p2/p1| > RING_RATIO (a 2nd-order mode decays exp(-z pi / sqrt(1 - z^2)) per half cycle: 0.30 <-> z ~0.36)
    = under-damped -> the loop gains x RING_CUT (shared floor adapt.OSC_FLOOR). Only lowers: the closed loop
    depends on k*KP, k*KV, k*KI, so cutting the gains by s acts as a drone s times weaker (z 0.31 -> ~0.8 for
    s 0.6 at k x1.8). Gust-only motion of a well-damped loop stays under RING_V (sim: 6-7 cm/s ~ 60 px/s at 0.5 m)."""
    def __init__(self):
        self.v, self.t, self.cuts, self.t_cut = [0.0, 0.0], None, 0, -1e9
        self.peak = [None, None]                 # current half-cycle (sign, |v| max, t at start)
        self.last = [None, None]                 # previous completed half-cycle (sign, |v| max, t_start, t_end)

    def step(self, t, vc, ad):
        if self.t is None or not 0 < t - self.t < 0.5:
            self.v = list(vc); self.t = t; self.peak = [None, None]; self.last = [None, None]
            return False
        a = min(1.0, (t - self.t) / RING_TF); self.t = t
        fired = False
        for i in range(2):
            self.v[i] += a * (vc[i] - self.v[i]); v = self.v[i]; s = 1 if v >= 0 else -1
            pk = self.peak[i]
            if pk is None or pk[0] != s:                         # zero crossing: the half-cycle pk is complete
                if pk is not None:
                    done = (pk[0], pk[1], pk[2], t); prev = self.last[i]
                    if (prev and prev[0] != done[0] and prev[1] >= RING_V and done[1] > RING_RATIO * prev[1]
                            and RING_HALF[0] <= done[3] - done[2] <= RING_HALF[1]
                            and RING_HALF[0] <= prev[3] - prev[2] <= RING_HALF[1]):
                        fired = True
                    self.last[i] = done
                self.peak[i] = (s, abs(v), t)
            elif abs(v) > pk[1]:
                self.peak[i] = (s, abs(v), pk[2])
        import adapt
        if fired and t - self.t_cut >= RING_EVERY_S and ad.osc_scale > adapt.OSC_FLOOR:
            ad.osc_scale = max(adapt.OSC_FLOOR, ad.osc_scale * RING_CUT); self.cuts += 1; self.t_cut = t
            return True
        return False


SIGN_R_MIN = 40.0       # px off the spot (~4 cm at 0.5 m, U) before the check looks
SIGN_U_MIN = 20.0       # stick units: the hold's P/D correction pushing back toward the spot
SIGN_GROW = 50.0        # px the offset grew over the window (~5 cm)
SIGN_R_FIRE = 350.0     # px off the spot (~38 cm at 0.5 m) before it may fire, and
SIGN_V_MIN = 500.0      # px/s still moving away: sim (84 normal runs k x0.6-1.8): beyond 350 px a correct
                        # loop never exceeded 412 px/s (it brakes within ~1 s of the lock); inverted runs pass both
                        # 0.9-1.7 s after the lock. Earlier lower bars false-fired on ~60 % of normal lock transients
SIGN_A_MIN = 274.0      # px/s^2: growth speeding up by > 0.3 m/s^2 at 0.5 m (U) -- was 0: a bar of 0
                        # false-fired on 3 px/s^2 while braking correctly
SIGN_HOLD_S = 0.5       # window (good flow frames, gaps < 0.15 s): sustained >= 0.5 s (was 0.4; 0.6 gave 1/168 false alarms in the sign sim)
SIGN_NOFALL = True      # never fire while the flow speed is falling (window's last 3 frames vs first 3)
SIGN_JERK_MIN = None    # OFF (sim: missed 3/84 reversals, +170-280 cm). 0.0 = acceleration away must be RISING (cubic fit of |p|): a correct loop out-brakes a big
                        # take-off push within ~0.5 s (jerk < 0), a reversed sign speeds up more (None = off)
SIGN_SETTLE_S = 0.3     # s: windows must start >= this after the first good frame (FlowKF settling)
SIGN_DB_MIN = 30.0      # stick units: push-back ramping (rise over the window >= this) -> the jerk gate applies;
                        # steady/saturated push-back -> the old bars decide
SIGN_FRAC = 0.75        # share of the window's frames in which the hold pushed back
USE_SIGN = True


class SignCheck:
    """In-air sign check, independent of hold_config's axes (axes_checked = false): it uses only the hold's own
    offset p and its own correction u = -KP p - KV v, both in the hold's frame, through |p| and the dot product
    u.p (any rotation or mirror of the axes cancels). Physics (D): with the right sign the correction brakes the
    drone: while u pushes back (u_r = u.p/|p| < 0) the offset may still grow for a moment, but its growth slows
    (d2|p|/dt2 < 0). With the flow inverted (180 deg picture, wrong flip) the 'correction' pushes the drone further
    away: the offset grows and the growth SPEEDS UP (positive feedback). Fit |p|(t) = c0 + c1 t + c2 t^2 over the last
    SIGN_HOLD_S of good frames (|p| is an integral, so far smoother than the per-frame radial speed, which the sim
    showed too noisy): fire when u_r < -SIGN_U_MIN in >= SIGN_FRAC of them, |p| > SIGN_R_FIRE and grew > SIGN_GROW,
    the end speed > SIGN_V_MIN and 2 c2 > SIGN_A_MIN. Limit (sim D): right after the lock the take-off push (~450
    px/s^2 at 0.5 m) and the tilt flow make a CORRECT loop look like positive feedback for ~1 s (offset to ~25-35 cm,
    still speeding up); only after that the two separate, so detection is ~1.4 s after the lock, not faster."""
    def __init__(self):
        self.hist, self.t_last, self.fired, self.t0 = [], None, None, None

    def step(self, t, p, v, u):
        r = math.hypot(*p)
        if self.t0 is None:
            self.t0 = t
        if self.t_last is not None and t - self.t_last > 0.15:
            self.hist = []
        self.t_last = t
        if r < SIGN_R_MIN:
            self.hist = []
            return None
        ur = (u[0] * p[0] + u[1] * p[1]) / r
        self.hist.append((t, r, ur, math.hypot(*v)))
        while self.hist and t - self.hist[0][0] > SIGN_HOLD_S:
            self.hist.pop(0)
        if self.fired or len(self.hist) < 5 or t - self.hist[0][0] < 0.9 * SIGN_HOLD_S:
            return self.fired
        T_ = np.array([h[0] for h in self.hist]) - self.hist[0][0]; R = np.array([h[1] for h in self.hist])
        c2, c1, c0 = np.polyfit(T_, R, 2)
        acc, v_end = 2 * c2, c1 + 2 * c2 * T_[-1]
        push = sum(h[2] < -SIGN_U_MIN for h in self.hist) / len(self.hist)
        sp = [h[3] for h in self.hist]
        falling = SIGN_NOFALL and np.mean(sp[-3:]) < np.mean(sp[:3])
        jerk = 6 * np.polyfit(T_, R, 3)[0] if len(T_) >= 6 else 0.0
        B = np.array([-h[2] for h in self.hist]); db = np.polyfit(T_, B, 1)[0] * T_[-1]   # push-back rise, units
        ramping = SIGN_DB_MIN is None or db >= SIGN_DB_MIN
        rising = SIGN_JERK_MIN is None or not ramping or jerk > SIGN_JERK_MIN
        if SIGN_SETTLE_S is not None and self.hist[0][0] < self.t0 + SIGN_SETTLE_S:
            rising = False
        if (push >= SIGN_FRAC and R[-1] > SIGN_R_FIRE and R[-1] - R[0] > SIGN_GROW and v_end > SIGN_V_MIN
                and acc > SIGN_A_MIN and not falling and rising):
            self.fired = (f"flow sign inverted? off-spot {r:.0f} px growing at {v_end:.0f} px/s and speeding up "
                          f"({acc:.0f} px/s^2, rising {jerk:.0f} px/s^3) while the hold pushes back ({ur:.0f} units)")
        return self.fired


def CautiousTrim(hold):
    """adapt.AdaptiveTrim, fresh every T (no prior); flow through FlowKF when USE_KF; RingGuard when USE_RING."""
    import adapt

    class _C(adapt.AdaptiveTrim):
        def reset(self):
            super().reset(); self.kf = FlowKF(); self.ring = RingGuard(); self.sign = SignCheck()
            self.alarm, self._sign_t = None, None
            self._ft_usw, self._ft_tsw, self.ft = 0.0, None, None   # ft: front_takeoff.FrontTakeoff, set after start
            self._eso = None; self._eso_u = []                       # observer state; (t, u_body) history
            self.eff = None; self._sent_hist = []; self._indi_prev = None   # K-2 learner; (t, sent stick offsets)
            self.pkf = None; self._pkf_z = None; self._pkf_t = None; self._pkf_bad_t = None   # K-1 filter
            self._fa_z = None; self._fa_off = None; self._fa_agree = 0; self._fa_on = False; self._fa_rej = 0
            self._h0_last = None; self.fa_msg = ""                 # front anchor (note_front)
            self.ft_push = None                                    # push estimate: (a m/s^2, se, trim units) or None
            ad, og = self.ad, self.ad.osc_guard

            def osc_guard(t, vc):                                # called by AdaptiveTrim.step with the corrected velocity
                og(t, vc)
                if USE_RING:
                    self.ring.step(t, vc, ad)
            ad.osc_guard = osc_guard

        def step(self, now, flow):
            if USE_KF:
                flow = self.kf.step(flow)
            if self.on and self.t_first is not None:
                g = dict(self.gain_override or self.ad.gains)
                tc = now - self.t_first
                boost = KV_BOOST * math.exp(-tc / KV_TB) + (CATCH_KV * math.exp(-tc / CATCH_TB)
                                                            if CATCH_ON and tc < CATCH_S else 0.0)
                away = (AWAY_ON and tc < AWAY_S and self.pos is not None and self.v is not None
                        and self.pos[0] * self.v[0] + self.pos[1] * self.v[1] > 0)
                g["KV"] = self.ad.gains["KV"] * (1 + boost) * (AWAY_KV if away else 1.0)
                if CATCH_ON and tc < CATCH_S:
                    g["SLEW"] = CATCH_SLEW
                elif away:
                    g["SLEW"] = AWAY_SLEW
                else:
                    g.pop("SLEW", None)
                if ESO_ON or PKF_ON:
                    g["KI"] = 0.0                                   # the observer / filter sets the trim
                self.gain_override = g
            if self.alarm:                                       # sign alarm: no more pushing, sticks centred
                return (500, 500, 500) if self.on else None
            out = super().step(now, flow)
            if INDI_ON and out is not None:
                out = self._indi_out(now, out)
            if ESO_ON and out is not None:
                self._eso_step(now)
            if PKF_ON and out is not None:
                self._pkf_step(now)
            if FF_ON and out is not None and self.t_on is not None:
                out = self._ff(now, out)
            if FT_ON and getattr(self, 'ft', None) is not None and out is not None and self.t_on is not None:
                out = self._ft(now, out)
            if out is not None and self.ring.cuts:
                self.msg += f" | ring cuts {self.ring.cuts}"
            if USE_SIGN and not INDI_ON and out is not None and self.last_flow_t is not None and self.last_flow_t != self._sign_t:
                self._sign_t = self.last_flow_t
                g = self.gain_override or self.ad.gains
                u = [-g["KP"] * p - g["KV"] * v for p, v in zip(self.pos, self.v)]
                al = self.sign.step(self.last_flow_t, self.pos, self.v, u)
                if al:
                    self.alarm = al; self.msg = "SIGN ALARM: " + al
                    return (500, 500, 500)
            return out

        def _ff(self, now, out):
            """custom take-off: pitch 500 - U_FF from T + FF_T0 to the first good floor frame (max T + FF_MAX); for
            FF_HAND_S after it, never less braking than 500 - U_FF e^(-t/FF_TAU) while the hold sees forward speed."""
            u = A_FF / K_NOM * 500.0
            ts = now - self.t_on
            if self.t_first is None:
                if FF_T0 <= ts <= FF_MAX:
                    self.msg += f" | take-off FF pitch -{u:.0f}"
                    return out[0], int(round(out[1] - u)), out[2]
                return out
            tl = now - self.t_first
            if tl < FF_HAND_S and self.v is not None and self.v[1] > 0:
                return out[0], min(out[1], int(round(500 - u * math.exp(-tl / FF_TAU)))), out[2]
            return out

        def _fuse_anchor(self, now):
            """--pkf: the floor-map pose becomes a delayed position measurement for the filter (same conversion and
            first-sample alignment as adapt.AdaptiveTrim._fuse_anchor); heading keeps the adapt blend."""
            if not PKF_ON:
                return super()._fuse_anchor(now)
            import adapt, autotrim, floor_track
            if self.anchor is None or self.last_flow_t is None:
                return
            pose, h0 = self.anchor; self.anchor = None
            self._h0_last = float(h0)
            if now - pose["t"] > adapt.ANCHOR_STALE_S:
                return
            r, f = self.hold.body(pose["x_cm"], pose["y_cm"])
            pa = np.array([r, f]) * floor_track.F_PX / h0
            psa = -float(pose.get("yaw_deg", 0.0))
            if self._a_off is None:
                self._a_off = np.array(self.pw) - pa; self._a_psi_off = self.psi - psa
            z = pa + self._a_off
            self.a_err = float(np.hypot(*(z - np.array(self.pw))))
            if now >= self.ad.turn_until:                            # turning: the map pose is least reliable
                self._pkf_z = (float(pose["t"]), z)
                de = autotrim.wrap180(psa + self._a_psi_off - self.psi)
                if abs(de) < adapt.ANCHOR_YAW_GATE:
                    self.psi_base += adapt.ANCHOR_YAW_K * de; self.psi += adapt.ANCHOR_YAW_K * de

        def _pkf_step(self, now):
            import adapt, autotrim, pose_kf
            g = self.gain_override or self.ad.gains
            rot = math.radians(g.get("PUSH_ROT_DEG", autotrim.PUSH_ROT_DEG)); c, s_ = math.cos(rot), math.sin(rot)
            self._eso_u.append((now, (c * self.out[0] + s_ * self.out[1], -s_ * self.out[0] + c * self.out[1])))
            self._eso_u = [x for x in self._eso_u if x[0] > now - 1.0]
            t = self.last_flow_t
            if self.t_first is None or t is None or self.v is None or t == self._pkf_t:
                return
            self._pkf_t = t
            h = self.h_rel or 1.0
            vr = np.array(self.room_from_body(self.v[0] * h, self.v[1] * h))
            if self.pkf is None:
                self.pkf = pose_kf.PoseKF(t, list(self.pw), vr); return
            e = (self.ad.est.get("planar") or {}) if self.ad.why.get("planar") == "adaptive" else {}
            b0 = float(e.get("k") or K_NOM * F_PX / h0m() / 500.0)
            tau = self.ad.pl.best if isinstance(getattr(self.ad.pl, "best", None), (int, float)) else ESO_DELAY
            if INDI_ON and self.eff is not None:
                b0 = K_NOM * F_PX / h0m() / 500.0                     # the assumed map's gain (trim units), see _indi_out
                sd = [s for ts, s in self._sent_hist if ts <= t - tau]
                ab = self.eff.G @ (sd[-1] if sd else np.zeros(2))
                if self._indi_prev is not None:
                    tp, vp = self._indi_prev
                    sm = [s for ts, s in self._sent_hist if ts <= tp - tau + 0.5 * (t - tp)]
                    self.eff.step(t - tp, np.array(self.v) - vp, sm[-1] if sm else np.zeros(2), self.pkf.r_v)
                self._indi_prev = (t, np.array(self.v))
                a = np.array(self.room_from_body(*ab)) * h
            else:
                old = [u for tu, u in self._eso_u if tu <= t - tau]
                ub = old[-1] if old else (0.0, 0.0)
                a = np.array(self.room_from_body(*ub)) * h * b0
            K = self.pkf
            K.predict(t, a); K.update_v(vr)
            if self._pkf_z is not None:
                tm, z = self._pkf_z; self._pkf_z = None
                if K.update_p(min(tm, t), z):
                    self._pkf_bad_t = None; self.a_n += 1
                else:
                    self._pkf_bad_t = self._pkf_bad_t or now
                    if now - self._pkf_bad_t > adapt.ANCHOR_REALIGN_S:   # map restarted elsewhere: align again
                        self._a_off = None; self._pkf_bad_t = None
            if self._fa_z is not None:
                self._front_anchor_step(K)
            self.pw = [float(K.p[0]), float(K.p[1])]
            self.pos = list(self.body_from_room(self.pw[0] / h, self.pw[1] / h))
            tb = self.body_from_room(-K.f[0] / (h * b0), -K.f[1] / (h * b0))
            self.trim = [max(-autotrim.TRIM_MAX, min(autotrim.TRIM_MAX, x)) for x in tb]
            self.msg += f" | {K.status()} b0 {b0:.1f}" + (f" | {self.eff.status()}" if INDI_ON and self.eff is not None else "")
            if ANCHOR_ON and self.fa_msg:
                self.msg += f" | {self.fa_msg}"

        def note_front(self, t, m):
            """A front-anchor position (front_anchor.FrontAnchor.feed result, metres in the reference camera
            frame) taken at time t; fused at the next filter step."""
            if ANCHOR_ON and m is not None:
                self._fa_z = (float(t), m)

        def _front_anchor_step(self, K):
            """Second delayed position sensor: body (right, fwd) m -> cm -> px at the map height -> room frame, aligned
            to the filter at the first glance (as the floor-map pose); applied only after ANCHOR_N_AGREE glances agree
            with the belly filter within ANCHOR_AGREE_CM (also catches a wrong axis or sign once the drone moves)."""
            import floor_track
            tm, m = self._fa_z; self._fa_z = None
            h0 = self._h0_last or h0m() * 100.0
            k = floor_track.F_PX / h0
            pa = np.array(self.room_from_body(m["right"] * 100.0 * k, m["fwd"] * 100.0 * k))
            if self._fa_off is None:
                self._fa_off = np.array(K._p_at(tm)) - pa; self._fa_agree = 0; self._fa_on = False; self._fa_rej = 0
                self.fa_msg = "anchor aligned"; return
            z = pa + self._fa_off
            d_cm = float(np.hypot(*(z - np.array(K._p_at(tm))))) / k
            if not self._fa_on:
                self._fa_agree = self._fa_agree + 1 if d_cm < ANCHOR_AGREE_CM else 0
                self._fa_on = self._fa_agree >= ANCHOR_N_AGREE
                self.fa_msg = f"anchor {'ON' if self._fa_on else 'agree'} {self._fa_agree}/{ANCHOR_N_AGREE} d {d_cm:.0f} cm"
                return
            if K.update_p(min(tm, K.t), z, r=(ANCHOR_SD_CM * k) ** 2):
                self._fa_rej = 0; self.fa_msg = f"anchor used d {d_cm:.0f} cm"
            else:
                self._fa_rej += 1; self.fa_msg = f"anchor refused {self._fa_rej} d {d_cm:.0f} cm"
                if self._fa_rej >= ANCHOR_OFF_REJ:
                    self._fa_off = None; self.fa_msg += " -> OFF, re-align"

        def _indi_out(self, now, out):
            """K-2: the hold's output is a desired acceleration under the old assumed map G_a = b0 R(-rot); send
            G^-1 a_des with the learned G (eff_indi), clipped to the physical stick range."""
            import autotrim, eff_indi
            g = self.gain_override or self.ad.gains
            r = math.radians(g.get("PUSH_ROT_DEG", autotrim.PUSH_ROT_DEG)); c, s_ = math.cos(r), math.sin(r)
            Ga = (K_NOM * F_PX / h0m() / 500.0) * np.array([[c, s_], [-s_, c]])
            if self.eff is None:
                self.eff = eff_indi.EffRLS(Ga)
            a_des = Ga @ np.array([out[0] - 500.0, out[1] - 500.0])
            sv = self.eff.command(a_des)
            self._sent_hist.append((now, sv)); self._sent_hist = [x for x in self._sent_hist if x[0] > now - 1.0]
            return int(round(500 + sv[0])), int(round(500 + sv[1])), out[2]

        def _eso_step(self, now):
            import autotrim
            g = self.gain_override or self.ad.gains
            rot = math.radians(g.get("PUSH_ROT_DEG", autotrim.PUSH_ROT_DEG)); c, s_ = math.cos(rot), math.sin(rot)
            self._eso_u.append((now, (c * self.out[0] + s_ * self.out[1], -s_ * self.out[0] + c * self.out[1])))
            self._eso_u = [x for x in self._eso_u if x[0] > now - 1.0]
            if self.t_first is None or self.last_flow_t is None or self.v is None:
                return
            if self._eso is None:
                self._eso = dict(t=self.last_flow_t, vh=list(self.v), fh=[0.0, 0.0]); return
            E = self._eso
            dt = self.last_flow_t - E["t"]
            if dt <= 0:
                return
            dt = min(dt, 0.15); E["t"] = self.last_flow_t
            e = (self.ad.est.get("planar") or {}) if self.ad.why.get("planar") == "adaptive" else {}
            b0 = float(e.get("k") or K_NOM * F_PX / h0m() / 500.0)
            old = [u for t, u in self._eso_u if t <= self.last_flow_t - ESO_DELAY]
            u = old[-1] if old else (0.0, 0.0)
            w = ESO_W
            for i in range(2):
                err = self.v[i] - E["vh"][i]
                E["vh"][i] += dt * (b0 * u[i] + E["fh"][i] + 2 * w * err)
                E["fh"][i] += dt * (w * w * err)
                self.trim[i] = max(-autotrim.TRIM_MAX, min(autotrim.TRIM_MAX, -E["fh"][i] / b0))
            self.msg += f" | ESO f {E['fh'][0]:+.0f},{E['fh'][1]:+.0f} b0 {b0:.1f}"

        def _ft(self, now, out):
            """front take-off: before T + FT_SWITCH and while the front tracking is alive, pitch never
            above 500 - ft.u; after it (or tracking lost) the last brake decays e^(-t/FF_TAU); after the first good floor
            frame, for FF_HAND_S, never less braking than u_sw e^(-tl/FF_TAU) while the hold sees forward speed."""
            ft, ts = self.ft, now - self.t_on
            if self.t_first is None:
                if ts < FT_SWITCH and (ft.ok or FH_ON or FH6):              # through the blur the hold keeps its last u
                    u = ft.u; self._ft_usw, self._ft_tsw = u, now; ft.ulog.append((now, u))
                else:
                    if FT_TRIM and self.ft_push is None:              # once, at the switch (or tracking loss)
                        import autotrim
                        e = ft.push_estimate(ft.vlog[-1][0], DRAG, K_NOM) if ft.vlog else None   # last 0.6 s OF FRONT DATA
                        if e and e[0] > 0 and e[0] > 2 * e[1]:
                            tr = min(autotrim.TRIM_MAX, 500.0 * e[0] / K_NOM)
                            self.trim[1] = -tr; self.ft_push = (e[0], e[1], tr)
                        else:
                            self.ft_push = (e[0] if e else None, e[1] if e else None, 0.0)
                    u = self._ft_usw * math.exp(-(now - self._ft_tsw) / FF_TAU) if self._ft_tsw is not None else 0.0
                if FH6:                                              # the front pose owns roll, pitch and yaw
                    ft.note_sent(now, u, ft.u_lat, ft.u_yaw, ft.thr)  # (throttle: drone_keys, from ft.thr)
                    self.msg += f" | {ft.msg}"
                    return int(round(500 + ft.u_lat)), int(round(500 - u)), int(round(500 + ft.u_yaw))
                if FH_ON:                                            # the front hold owns pitch until the switch
                    if FT_BRAKE_ONLY:
                        u = max(0.0, u)                              # never pitch forward in the take-off phase
                    ul = float(getattr(ft, "u_lat", 0.0) or 0.0)     # and roll (front_hold.FH_LAT)
                    if hasattr(ft, "note_sent"):                     # the filter's model input = what went out
                        ft.note_sent(now, u, ul)
                    self.msg += f" | front hold {-u:+.0f} ({ft.msg})"
                    return (int(round(500 + ul)) if ul else out[0]), int(round(500 - u)), out[2]
                if u > 0.5:
                    self.msg += f" | front brake -{u:.0f} ({ft.msg})"
                    return out[0], min(out[1], int(round(500 - u))), out[2]
                return out
            tl = now - self.t_first
            if tl < FF_HAND_S and self._ft_usw > 0 and self.v is not None and self.v[1] > 0:
                return out[0], min(out[1], int(round(500 - self._ft_usw * math.exp(-tl / FF_TAU)))), out[2]
            return out

        def apply_prior(self, prior):                            # cautious: never start from another flight
            raise RuntimeError("cautious mode carries nothing between flights")
    return _C(hold)


# ------------------------------------------------------------------ replay (logs)
def load_poses(d):
    """<recording>/pose.csv -> sorted [(arrival t, pose dict)] (the panel pose as drone_keys sees it), [] if none."""
    import json
    fp = os.path.join(d, "pose.csv")
    if not os.path.exists(fp):
        return []
    return sorted((float(r["t"]), json.loads(r["json"])) for r in csv.DictReader(open(fp)) if r.get("json"))


def replay_flight(d, T, room=2.0, secs=3.0, wd_cls=None, use_pose=True, h_rel_from_climb=False, stop_at=None,
                  land_at=None):
    """Replay one recording through a watchdog on a 25 Hz tick (as drone_keys): latest flow row and latest pose row
    that had arrived by each tick, pos_px integrated from the flow as replay() does. wd_cls: another Watchdog class
    (e.g. the pre-fix one, which reads flow h_rel: h_rel_from_climb takes it from <d>/climb.csv). stop_at: s after T
    to stop (later data = the fall after the real e-stop). land_at: s after T when a land flag went out (pilot L):
    note_land, and pos_px stops growing (drone_keys switches the hold off). Returns (watchdog, per-tick trace rows)."""
    from hold_ctrl import Hold
    import bisect
    hold = Hold()
    Fr = [r for r in csv.DictReader(open(os.path.join(d, "flow.csv"))) if T - 1 <= float(r["t"]) <= T + secs + 1]
    Pz = load_poses(d) if use_pose else []
    Pt = [x[0] for x in Pz]
    HR = []
    if h_rel_from_climb and os.path.exists(os.path.join(d, "climb.csv")):
        HR = [(T + float(r["t_s"]), float(r["h_rel"])) for r in csv.DictReader(open(os.path.join(d, "climb.csv")))
              if r["h_rel"] not in ("", "None")]
    W = (wd_cls or Watchdog)(room); W.reset(T)
    pw, last_t, i, flow, trace = np.zeros(2), None, 0, None, []
    v = np.zeros(2)
    for k in range(int(secs * 25) + 1):
        now = T + k * 0.04
        if stop_at is not None and now - T > stop_at + 1e-9:
            break
        while i < len(Fr) and float(Fr[i]["t"]) <= now:
            r = Fr[i]; i += 1
            t = float(r["t"]); ok = r["ok"] == "True" and r["vx"] not in ("", "None")
            resp = float(r["resp"] or 0)
            if t < T:
                continue
            v = np.array(hold.body(float(r["vx"]), float(r["vy"]))) if ok else np.zeros(2)
            if ok and resp >= LOCK_RESP:
                if last_t is not None and t - last_t < 0.25 and (land_at is None or t - T < land_at):
                    pw += v * (t - last_t)
                last_t = t
            flow = {"t": t, "ok": ok, "resp": resp, "vx": r["vx"] if ok else None}
            if HR:
                j = min(range(len(HR)), key=lambda q: abs(HR[q][0] - t)); flow["h_rel"] = HR[j][1]
        j = bisect.bisect_right(Pt, now) - 1
        pose = Pz[j][1] if j >= 0 else None
        if land_at is not None and now - T >= land_at and hasattr(W, "note_land"):
            W.note_land(now, "L (replay)")
        hold_pw = pw if land_at is None or now - T < land_at else np.zeros(2)
        a = W.step(now, flow, hold_pw, v, pose) if use_pose else W.step(now, flow, hold_pw, v)
        trace.append(dict(t_s=round(now - T, 2), d_m=round(W.d_m, 3), v_ms=round(W.v_m, 3),
                          h_m=round(getattr(W, "h_m", H0_M * ((flow or {}).get("h_rel") or 1.0)), 3),
                          src=getattr(W, "src", "old"), act=a[0] if a else ""))
        if W.act == "estop":
            break
    return W, trace


def replay(room=1.0):
    from adapt_evidence import key_segments, sessions, LOGS
    from hold_ctrl import Hold
    import datetime as dt, bisect
    hold, S, rows = Hold(), sessions(), []
    for log, T, end, us, heads in key_segments():
        sess = [s for s in S if float(s[1][0]["t"]) <= T + 2 and float(s[1][-1]["t"]) >= T + 4]
        if not sess:
            continue
        d, Fr, C = sess[0]
        fps = None
        lp = os.path.join(d, "link.csv")
        if os.path.exists(lp):
            L = [r for r in csv.DictReader(open(lp)) if float(r["t"]) <= T]
            fps = float(L[-1]["fps"]) if L else None
        W = Watchdog(room); W.reset(T)
        Pz = load_poses(d); Pt = [x[0] for x in Pz]
        pw, last_t, first = np.zeros(2), None, None
        after = end <= T + 15                                       # L/Q inside the window: replay 6 s past it
        fl = [r for r in Fr if T <= float(r["t"]) <= (end + 6 if after else T + 15)]
        d_end = None
        for r in fl:
            t = float(r["t"]); ok = r["ok"] == "True" and r["vx"] not in ("", "None")
            if t >= end and d_end is None:
                d_end = W.d_m; W.note_land(end, "L/Q (replay)")            # the flag went out at L/Q
            if t >= end:                                            # hold off after L: pos_px frozen at 0
                pw = np.zeros(2)
            resp = float(r["resp"] or 0)
            v = np.array(hold.body(float(r["vx"]), float(r["vy"]))) if ok else np.zeros(2)
            if ok and resp >= LOCK_RESP:
                if last_t is not None and t - last_t < 0.25 and t < end:
                    pw += v * (t - last_t)
                last_t = t
            flow = {"t": t, "ok": ok, "resp": resp, "vx": r["vx"] if ok else None}
            for now in (t, t + 0.04, t + 0.08):                      # watchdog ticks between frames
                j = bisect.bisect_right(Pt, now + 0.02) - 1
                W.step(now + 0.02, flow, pw, v, Pz[j][1] if j >= 0 else None)
            if W.act == "estop":
                break
        ev = [e for e in W.events if e[0] < end - T]                # in the air (before L/Q)
        aft = [e for e in W.events if e[0] >= end - T and e[1] in ("land", "estop")]
        first_land = next((e for e in ev if e[1] == "land"), None)
        first_est = next((e for e in ev if e[1] == "estop"), None)
        gate = "refuse fps" if fps is not None and fps < FPS_MIN else "pass fps"
        rows.append(dict(log=log, T=dt.datetime.fromtimestamp(T).strftime("%H:%M:%S"), fps_before_T=fps, gate=gate,
                         lock_s=None if W.t_lock is None or W.t_lock >= end else round(W.t_lock - T, 2),
                         blind_est_m=round(W.blind_m, 2), v_lock_ms=round(W.v_lock, 2),
                         land_s=first_land[0] if first_land else None, land_why=first_land[2] if first_land else "",
                         estop_s=first_est[0] if first_est else None, estop_why=first_est[2] if first_est else "",
                         d_at_end_m=round(W.d_m if d_end is None else d_end, 2), room_m=room,
                         after_L_sent="; ".join(f"{a} {t_}s {w[:60]}" for t_, a, w in aft),
                         after_L_quiet="; ".join(f"{a} {t_}s" for t_, a, w in W.quiet), labels="M flow; m = px x 0.5 m / F_PX (U); blind est D"))
        print(rows[-1])
    out = os.path.join(LOGS, "20261230_cautious_replay_v7.csv" if room == 1.0 else f"20261230_cautious_replay_room{room:g}_v7.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)
    return rows


# ------------------------------------------------------------------ sim
def sim_flight(mode, seed=0, k_scale=1.0, blind_s=2.0, push=(0.0, 0.45), drop=0.0, room=1.0, secs=12.0, gust=0.05, trace=None, cmd_delay=0.17, pix_sd=None, anchor=None, flip180=False, use_pose=True,
               land_at=None, land_mode="hold", no_descent=False, land_sticks=False, wd_land_hold=False,
               push_end=None, push_rest=0.25, sim_f=None, front_takeoff=False, z_err=0.0):
    """mode 'current' (AutoTrim, no watchdog) | 'cautious' (CautiousTrim + Watchdog). drop = share of floor frames
    lost (dark case). E-stop is modelled here (sim_drone has none): final = position + v * (WiFi 0.1 s + fall time).
    anchor (default: on for 'cautious'): the panel's floor keyframe map (floor_map.FloorMap) feeds set_anchor, as
    drone_keys does in --cautious (T -> ref_hold -> panel pose); dropped frames reach neither flow nor map.
    land_at: s after T to press L: land_mode "hold" (--cautious SmoothTL, hold on, map height, 0x02 at the floor) or
    "firmware" (0x02 now, hold off). no_descent: the drone ignores the landing throttle (watchdog test). Adds
    res land_dx_cm (touchdown from the L point), land_s, land_how, wd_after_L (land/estop sent after L)."""
    from sim_drone import SimDrone, load_params
    from floor_flow import FloorFlow
    from hold_ctrl import Hold, DEFAULT
    import autotrim
    p = {kk: (v["value"] if isinstance(v, dict) else v) for kk, v in load_params({}).items()}
    p.update(f_px=sim_f or 457.0)    # sim camera 457 (the hold's tuning); the watchdog's F_PX 540 then UNDER-reads sim
                                     # distances x0.85 = a harsher room-rule test (rendering at 540 raised
                                     # the px hold's loop gain x1.18 and broke settle at high k)
    p.update(gust_sd=gust, bias_rw_sd=0.0, bias_tau_s=1e9, takeoff_h_m=0.5, k_roll=6.4 * k_scale,
             k_pitch=6.4 * k_scale, cmd_delay_s=cmd_delay, land_sticks=land_sticks)
    if pix_sd is not None:
        p.update(pixel_noise_sd=pix_sd)
    d = SimDrone(p, seed=seed); d._bias = np.array(push, float)
    rng = np.random.default_rng(1000 + seed)
    hold = Hold(dict(DEFAULT, cam_to_body_deg=0.0, flip_yaw=True))
    at = CautiousTrim(hold) if mode == "cautious" else autotrim.AutoTrim(hold)
    W = Watchdog(room, at) if mode == "cautious" else None
    ff, flow, last_cap, t, dt_ = FloorFlow(), None, None, 0.0, 1 / 25
    T = 0.5; at.start(T)
    last_front = None
    if front_takeoff:                                    # front take-off: Z0 = truth distance to the wall ahead x (1 + z_err)
        from front_takeoff import FrontTakeoff
        from sim_drone import ROOM_HALF
        at.ft = FrontTakeoff((ROOM_HALF - d.y) * (1 + z_err))
    if W:
        W.reset(T)
    lifted, flag_until, flag, dmax, res = None, 0.0, 0, 0.0, {}
    anchor = (mode == "cautious") if anchor is None else anchor
    fmap, simpose = None, None
    tl, t_L, p_L, h0_L, frame_std = None, None, None, None, None
    if land_at is not None:
        from takeoff_landing import SmoothTL
        secs = max(secs, land_at + 10.0)
    while t < T + secs:
        fl = 0x01 if T <= t < T + 0.84 else (flag if t < flag_until else 0)
        thr = 500
        if land_at is not None and t_L is None and t >= T + land_at and W and W.act != "estop":
            t_L, p_L = t, (d.x, d.y)
            if land_mode == "firmware":
                flag, flag_until = 0x02, t + 0.84; at.stop("off (L)")
            else:
                tl = SmoothTL(); tl.start(t)
        if tl is not None and tl.phase != "off":
            if tl.phase == "descend" and W:
                W.note_descent(t)
            hc = simpose.get("h_cm") if simpose and t - simpose["t"] < 0.3 else None
            if tl.phase == "descend" and h0_L is None and hc:
                h0_L = hc
            flat = bool(tl.phase == "descend" and frame_std is not None and frame_std < 5)
            thr, f2 = tl.step(t, tl_flow(flow), at, h_ratio=(hc / h0_L if hc and h0_L else None), flat=flat)
            fl |= f2
            if tl.phase == "done" and W and W.t_land is None and tl.how != "timeout":
                W.note_land(t, "hold-on landing at the floor (" + str(tl.how) + ")", at_floor=True)
            if tl.phase == "done" and t - tl.t_done >= 0.84:
                tl.phase = "off"
        if W and fl & 0x02:
            W.note_land(t, "L/land flag")
        if no_descent:
            thr = 500
        cmd = at.step(t, flow) if at.on else None
        r, pch, yw = (500, 500, 500) if cmd is None else cmd
        if mode == "cautious" and cmd is not None:
            at.note_sent(t, r, pch, yw)
        if W and W.act != "estop":
            a = W.step(t, flow, at.pw if at.on else [0, 0], at.v or (0, 0), simpose if use_pose else None,
                       (t, frame_std) if frame_std is not None else None)
            if a and a[0] == "land":
                flag, flag_until = 0x02, t + 0.84; res.update(action="land", t_act=round(t - T, 2), why=a[1])
                if tl is not None:                                   # plain firmware land: any hold-on
                    tl.phase = "off"                                 # landing stops, hold off; wd_land_hold = the
                if at.on and not wd_land_hold:                       # hold keeps braking (comparison only, not shipped)
                    at.stop("off (watchdog land)")
                res.setdefault("first_act", ("land", round(t - T, 2), a[1][:160]))
            elif a and a[0] == "estop":
                res.update(action="estop", t_act=round(t - T, 2), why=a[1])
                res.setdefault("first_act", ("estop", round(t - T, 2), a[1][:160]))
                for _ in range(3):                                   # WiFi + tick before the motors stop
                    d.send(r, pch, 500, yw, 0); d.step(dt_)
                tf = math.sqrt(2 * max(d.z, 0.0) / G)
                fx, fy = d.x + d.vx * tf, d.y + d.vy * tf
                dmax = max(dmax, 100 * math.hypot(fx - lifted[0], fy - lifted[1]) if lifted else 0)
                res.update(final_cm=round(100 * math.hypot(fx - lifted[0], fy - lifted[1]), 1) if lifted else 0.0)
                break
        if push_end is not None and t >= T + push_end:                # transient take-off push
            d._bias = np.array(push, float) * push_rest
        d.send(r, pch, thr, yw, fl)
        d.step(dt_); t += dt_
        if front_takeoff and T <= t < T + FT_SWITCH:
            ffr = d.frame("front")
            if ffr is not None and ffr[1] != last_front:
                last_front = ffr[1]; at.ft.step(ffr[1], ffr[0])
        if lifted is None and d.z > 0.02:
            lifted = (d.x, d.y)
        fr = d.frame("belly")
        if fr is not None:
            frame_std = float(fr[0].std())
        if fr is not None and flip180:                               # camera picture upside down (wrong flip)
            fr = (np.ascontiguousarray(fr[0][::-1, ::-1]),) + tuple(fr[1:])
        if fr is not None and fr[1] != last_cap:
            last_cap = fr[1]
            blind = fr[1] < T + blind_s or (front_takeoff and fr[1] < T + FT_SWITCH + 0.11)
            if blind or d.z < 0.04 or rng.random() < drop:
                if blind or d.z < 0.04:
                    ff.reset()
                flow = dict(flow, ok=False, t=fr[1]) if flow else None
            else:
                flow = ff.step(fr[0], fr[1]) or flow
                if anchor and hasattr(at, "set_anchor") and (fmap is not None or (
                        at.on and getattr(at, "last_flow_t", None) is not None) or (
                        not at.on and flow and flow.get("ok"))):
                    from floor_map import FloorMap                   # the panel's map keeps running after the hold
                    if fmap is None and fr[0].std() > 8:             # goes off (watchdog land), as on the real panel
                        fmap = FloorMap(50.0); fmap.step(fr[0], fr[1])
                    elif fmap is not None:
                        pose, _ = fmap.step(fr[0], fr[1])
                        simpose = dict(pose, t=fr[1]) if pose else None   # panel: None when lost
                        if pose and at.on:
                            at.set_anchor(simpose, 50.0)
        if lifted:
            dmax = max(dmax, 100 * math.hypot(d.x - lifted[0], d.y - lifted[1]))
        if "t_lock" not in res and flow and flow.get("ok"):
            res["t_lock"] = round(t - T, 2)
        if trace is not None and lifted:
            trace.append(dict(t=round(t - T, 3), x=d.x - lifted[0], y=d.y - lifted[1], vx=d.vx, vy=d.vy,
                              pw=tuple(at.pw) if at.on else (0, 0), ok=bool(flow and flow.get("ok")),
                              g=dict(getattr(at, "gain_override", None) or {}),
                              osc=getattr(getattr(at, "ad", None), "osc_scale", None), trim=tuple(at.trim),
                              ring=getattr(getattr(at, "ring", None), "cuts", None)))
        if t_L is not None and d.landed and "land_dx_cm" not in res:
            res.update(land_dx_cm=round(100 * math.hypot(d.x - p_L[0], d.y - p_L[1]), 1), land_s=round(t - t_L, 2),
                       land_how=(tl.how if tl else "firmware"))
        if d.landed and t > T + 1.5:
            break
    if "final_cm" not in res and lifted:
        res["final_cm"] = round(100 * math.hypot(d.x - lifted[0], d.y - lifted[1]), 1)
    res.update(max_cm=round(dmax, 1), action=res.get("action", "none"))
    if front_takeoff:
        res["ft_push"] = getattr(at, "ft_push", None)          # push-estimate diagnostic: (a est, se, trim units)
    if t_L is not None and W:
        res["wd_after_L"] = [e for e in W.events if e[0] >= t_L - T - 1e-6 and e[1] in ("land", "estop")]
    return res


def _sim_job(a):
    return a, sim_flight(*a[:1], seed=a[1], k_scale=a[2], blind_s=a[3], drop=a[4], room=a[6])


def sim(seeds=6):
    from multiprocessing import Pool
    from adapt_evidence import LOGS
    scen = [("1 m room, good light k x1", 1.0, 2.0, 0.0, 1.0), ("1 m room, k x0.6", 0.6, 2.0, 0.0, 1.0),
            ("1 m room, k x1.4", 1.4, 2.0, 0.0, 1.0), ("1 m room, dark: 40 % lost, blind 2.7 s", 1.0, 2.7, 0.4, 1.0),
            ("3 m room, good light k x1", 1.0, 2.0, 0.0, 3.0), ("3 m room, k x0.6", 0.6, 2.0, 0.0, 3.0),
            ("3 m room, k x1.4", 1.4, 2.0, 0.0, 3.0), ("3 m room, dark", 1.0, 2.7, 0.4, 3.0)]
    jobs = [(m, s, k, b, dr, name, rm) for name, k, b, dr, rm in scen for m in ("current", "cautious") for s in range(seeds)]
    with Pool(4) as pool:
        R = pool.map(_sim_job, jobs)
    rows = []
    for name, k, b, dr, rm in scen:
        for m in ("current", "cautious"):
            rr = [r for a, r in R if a[5] == name and a[0] == m]
            acts = [r["action"] for r in rr]
            print(f"{name:40s} {m:8s} max {statistics.median([r['max_cm'] for r in rr]):5.1f} cm (worst "
                  f"{max(r['max_cm'] for r in rr):5.1f})  final worst {max(r['final_cm'] for r in rr):5.1f}  "
                  f"actions {dict((x, acts.count(x)) for x in set(acts))}")
    for a, r in R:
        rows.append(dict(scenario=a[5], room_m=a[6], mode=a[0], seed=a[1], **r))
    out = os.path.join(LOGS, "20261230_cautious_sim_v16.csv")  # watchdog f 540, sim camera 457
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", out)


SETTLE_V, SETTLE_BAND = 0.10, 0.10   # m/s, m: "settled" = true speed < 10 cm/s and within 10 cm of the end spot (U)
PASS_FINAL_LOCK = 0.25               # m from the lock point at the end (U; odometry drift alone is 15-35 cm in sim)


def settle_metrics(tr, secs):
    """From a sim_flight trace: lock_cm (blind run-out before the first good frame), final_lock_cm (true distance
    from the lock point at the end), hold_cm (where the hold thinks it is, from its odometry), pkpk_cm
    (last 4 s), settle_s (from the lock until speed < SETTLE_V and position within SETTLE_BAND of the end, for good)."""
    lk = next((e for e in tr if e["ok"]), None)
    if lk is None or tr[-1]["t"] < secs - 0.5:
        return dict(lock_cm=None, final_lock_cm=None, hold_cm=None, pkpk_cm=None, settle_s=None)
    L = (lk["x"], lk["y"]); end = tr[-1]
    sc = H0_M / F_PX                                                   # px -> m at the take-off height (U)
    off = lambda e: (e["x"] - L[0], e["y"] - L[1])
    last = [e for e in tr if e["t"] > end["t"] - 4.0]
    xs = [off(e) for e in last]
    pk = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a in xs[::5] for b in xs[::5])
    fx, fy = off(end); settle = None
    for e in reversed(tr):
        if e["t"] < lk["t"]:
            break
        ox, oy = off(e)
        if math.hypot(e["vx"], e["vy"]) > SETTLE_V or math.hypot(ox - fx, oy - fy) > SETTLE_BAND:
            settle = e["t"] - lk["t"]; break
    else:
        settle = 0.0
    if settle is not None and settle > end["t"] - lk["t"] - 3.0:      # still moving in the last 3 s = not settled
        settle = None
    hb = math.hypot(*end["pw"]) * sc
    return dict(lock_cm=round(100 * math.hypot(*L), 1), final_lock_cm=round(100 * math.hypot(fx, fy), 1),
                hold_cm=round(100 * hb, 1),
                pkpk_cm=round(100 * pk, 1), settle_s=None if settle is None else round(settle, 2))


def _settle_job(a):
    global USE_RING
    mode, k, dly, pix, seed, secs, anc, USE_RING = a                  # set in the worker (spawned processes)
    tr = []
    r = sim_flight(mode, seed=seed, k_scale=k, room=5.0, secs=secs, trace=tr, cmd_delay=dly, pix_sd=pix, anchor=anc)
    m = settle_metrics(tr, secs)
    osc = next((e["osc"] for e in reversed(tr) if e.get("osc") is not None), None)
    kp = next((e["g"].get("KP") for e in reversed(tr) if e.get("g")), None)
    return a, dict(r, **m, osc_scale=osc, KP_end=kp, ring_cuts=tr[-1].get("ring") if tr else None)


def settle_sweep(seeds=4, secs=20.0, out_name=None, modes=("cautious",), anchor=None, ks=(0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8),
                 ring=True):
    """k x0.6-1.8 x command delay 0.12/0.17/0.25 s x pixel noise 2/6 grey levels x seeds; 5 m room (no watchdog
    action: this tests the hold). Writes logs/<out_name>; pass = settled (settle_s not None) and the end point within
    PASS_FINAL_LOCK of the lock point."""
    from multiprocessing import Pool
    from adapt_evidence import LOGS
    dls, pxs = (0.12, 0.17, 0.25), (2.0, 6.0)
    jobs = [(m, k, d, p, s, secs, anchor, ring) for m in modes for k in ks for d in dls for p in pxs for s in range(seeds)]
    with Pool(min(8, os.cpu_count() or 4)) as pool:
        R = pool.map(_settle_job, jobs)
    rows = []
    for a, r in R:
        r["sign_alarm"] = bool(r.get("first_act") and "sign" in str(r["first_act"][2]).lower())
        ok = r["settle_s"] is not None and r["final_lock_cm"] is not None and r["final_lock_cm"] <= 100 * PASS_FINAL_LOCK
        rows.append(dict(mode=a[0], k_scale=a[1], cmd_delay_s=a[2], pixel_sd=a[3], seed=a[4], final_cm=r.get("final_cm"),
                         max_cm=r.get("max_cm"), lock_cm=r["lock_cm"], final_lock_cm=r["final_lock_cm"],
                         hold_cm=r["hold_cm"], pkpk_cm=r["pkpk_cm"], settle_s=r["settle_s"],
                         osc_scale=r["osc_scale"], ring_cuts=r["ring_cuts"], sign_alarm=r["sign_alarm"], KP_end=r["KP_end"], action=r.get("action"),
                         result="pass" if ok else "fail"))
    for m in modes:
        for k in ks:
            rr = [x for x in rows if x["mode"] == m and x["k_scale"] == k]
            fl = [x["final_lock_cm"] for x in rr if x["final_lock_cm"] is not None]
            st = [x["settle_s"] for x in rr if x["settle_s"] is not None]
            print(f"{m:8s} k x{k:.1f}: pass {sum(x['result'] == 'pass' for x in rr):2d}/{len(rr)}  final-from-lock median "
                  f"{statistics.median(fl) if fl else float('nan'):5.1f} worst {max(fl) if fl else float('nan'):5.1f} cm  "
                  f"pk-pk median {statistics.median([x['pkpk_cm'] for x in rr if x['pkpk_cm'] is not None]):5.1f}  "
                  f"settled {len(st)}/{len(rr)} median {statistics.median(st) if st else float('nan'):4.1f} s  "
                  f"final-from-liftoff worst {max(x['final_cm'] or 0 for x in rr):5.1f}")
    if out_name:
        out = os.path.join(LOGS, out_name)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print("wrote", out)
    return rows


def _sign_job(a):
    k, dly, pix, seed, flip = a
    r = sim_flight("cautious", seed=seed, k_scale=k, room=5.0, secs=12.0, cmd_delay=dly, pix_sd=pix, flip180=flip)
    return a, r


def _land_job(a):
    mode, k, seed, nd = a
    r = sim_flight("cautious", seed=seed, k_scale=k, room=3.0, secs=14.0, land_at=12.0, land_mode=mode, no_descent=nd)
    return a, r


def landing_sweep(seeds=4, out_name=None, ks=(0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8)):
    """--land: hold-on landing vs firmware land (L at 12 s, 3 m room, push 0.45 m/s^2) over k; plus no-descent runs.
    Touchdown offset = horizontal distance from the drone at L to where it lands (sim truth, D)."""
    from multiprocessing import Pool
    from adapt_evidence import LOGS
    import statistics as st
    jobs = [(m, k, s, False) for m in ("firmware", "hold") for k in ks for s in range(seeds)]
    jobs += [("hold", k, s, True) for k in (0.6, 1.0, 1.8) for s in range(2)]
    with Pool(4) as pool:
        R = pool.map(_land_job, jobs)
    rows = []
    for (m, k, s, nd), r in R:
        rows.append(dict(mode=m, k_scale=k, seed=s, no_descent=nd, land_dx_cm=r.get("land_dx_cm"), land_s=r.get("land_s"),
                         land_how=r.get("land_how"), wd_after_L="; ".join(f"{e[1]} {e[0]} {e[2][:50]}" for e in r.get("wd_after_L", [])),
                         first_act=str(r.get("first_act") or "")[:120], final_cm=r.get("final_cm"), labels="sim D"))
    for k in ks:
        line = []
        for m in ("firmware", "hold"):
            v = [x["land_dx_cm"] for x in rows if x["mode"] == m and x["k_scale"] == k and not x["no_descent"] and x["land_dx_cm"] is not None]
            w = sum(1 for x in rows if x["mode"] == m and x["k_scale"] == k and not x["no_descent"] and x["wd_after_L"])
            line.append(f"{m} median {st.median(v):5.1f} worst {max(v):5.1f} cm (n {len(v)}, wd acts {w})" if v else f"{m} none")
        print(f"k x{k}: " + " | ".join(line))
    for x in rows:
        if x["no_descent"]:
            print("no-descent k", x["k_scale"], "seed", x["seed"], "->", x["wd_after_L"] or x["first_act"])
    out = os.path.join(LOGS, out_name or "20261230_cautious_land_v1.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)
    return rows


def sign_sweep(seeds=4, out_name=None):
    """Sign check: normal picture (no false LAND allowed) over k x0.6-1.8 x delay 0.12/0.17/0.25 x pixel noise 2/6,
    and rot180 belly picture (must LAND, target <= ~1 s after the floor lock). 5 m room so only the sign check acts."""
    from multiprocessing import Pool
    from adapt_evidence import LOGS
    ks, dls = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8), (0.12, 0.17, 0.25)
    jobs = [(k, d, p, s, False) for k in ks for d in dls for p in (2.0, 6.0) for s in range(seeds)]
    jobs += [(k, d, 2.0, s, True) for k in ks for d in dls for s in range(seeds)]
    with Pool(min(8, os.cpu_count() or 4)) as pool:
        R = pool.map(_sign_job, jobs)
    rows = []
    for (k, d, p, s, flip), r in R:
        fa = r.get("first_act")
        sign = bool(fa and "sign" in fa[2].lower())
        det = round(fa[1] - r["t_lock"], 2) if (fa and r.get("t_lock") is not None) else None
        ok = (sign and det is not None and det <= 1.5) if flip else not sign
        rows.append(dict(picture="rot180" if flip else "normal", k_scale=k, cmd_delay_s=d, pixel_sd=p, seed=s,
                         t_lock=r.get("t_lock"), first_action=fa[0] if fa else "none", first_t=fa[1] if fa else None,
                         sign_alarm=sign, detect_after_lock_s=det if sign else None, why=fa[2] if fa else "",
                         final_cm=r.get("final_cm"), max_cm=r.get("max_cm"), result="pass" if ok else "fail"))
    for pic in ("normal", "rot180"):
        for k in ks:
            rr = [x for x in rows if x["picture"] == pic and x["k_scale"] == k]
            dd = [x["detect_after_lock_s"] for x in rr if x["detect_after_lock_s"] is not None]
            print(f"{pic:6s} k x{k:.1f}: sign alarms {sum(x['sign_alarm'] for x in rr):2d}/{len(rr)}  pass "
                  f"{sum(x['result'] == 'pass' for x in rr):2d}/{len(rr)}"
                  + (f"  detect after lock median {statistics.median(dd):.2f} s worst {max(dd):.2f} s" if dd else ""))
    if out_name:
        out = os.path.join(LOGS, out_name)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print("wrote", out)
    return rows


# ------------------------------------------------------------------ selftest
def selftest():
    assert abs(x_land(0.0) - 0.38) < 0.02 and abs(x_land(0.4) - 0.93) < 0.02, (x_land(0), x_land(0.4))
    assert abs(x_estop(0.4) - 0.40) < 0.02 and abs(x_estop(0.8) - 0.68) < 0.02, (x_estop(0.4), x_estop(0.8))
    ok, why = ground_checks({"fps": 10.9, "camera": "belly", "camera_source": "auto"}); assert not ok and "fps" in why
    ok, why = ground_checks({"fps": 21, "camera": "front", "camera_source": "auto"}); assert not ok and "belly" in why
    ok, why = ground_checks({"fps": 21, "camera": "belly", "camera_source": "manual"}); assert not ok
    assert ground_checks({"fps": 21, "camera": "belly", "camera_source": "auto: flat"})[0]
    rng = np.random.default_rng(0)
    bright = (rng.random((120, 160)) * 255).astype(np.uint8); dark = (rng.random((120, 160)) * 4 + 50).astype(np.uint8)
    assert light_ok(bright)[0] and not light_ok(dark)[0]
    UP = lambda st, m: (lambda fr: {"state": st, "margin": m})
    for img, want, up in ((bright, "pass", UP("flipped", -2.6)), (dark, "refuse", UP("flipped", -2.6)),
                          (bright, "refuse", UP("upright", 2.6)), (bright, "refuse", UP("unsure", 0.1)),
                          (bright, "refuse", lambda fr: 1 / 0)):
        g = PreTGate(up); g.start(0.0); toggles = 0; cam = "belly"
        for i in range(200):
            now = i * 0.04
            st, msg, tog = g.step(now, {"fps": 21, "camera": cam, "camera_source": "auto"}, (img, now))
            if tog:
                toggles += 1; cam = "front" if cam == "belly" else "belly"
            if st != "checking":
                break
            time.sleep(0.002)                                     # the upright check runs in a thread
        assert st == want and toggles == 2, (st, msg, toggles)
        assert "picture" in msg and (want == "refuse" or "flipped" in msg), msg
    g = PreTGate(UP("upright", 2.6)); g.start(0.0)
    assert g.step(0.0, {"fps": 9, "camera": "belly", "camera_source": "auto"}, None)[0] == "refuse"
    # stay_front gate passes on FRONT (no toggle back); a refusal toggles back to belly
    gt = PreTGate(upright_fn=lambda fr: {"state": FRONT_EXPECTED, "margin": -2.0}, stay_front=True); gt.start(0.0)
    okp = {"fps": 21.0, "camera": "belly (auto)", "camera_source": "auto"}; g8 = (np.random.default_rng(3).random((120, 160)) * 255).astype(np.uint8)
    s_, m_, tg = gt.step(0.0, okp, None); assert tg
    fp = dict(okp, camera="front (auto)")
    for i in range(1, 40):
        s_, m_, tg = gt.step(i * 0.1, fp, (g8, i * 0.1)); time.sleep(0.003)
        assert not tg or s_ == "refuse"
        if s_ != "checking":
            break
    assert s_ == "pass" and "stays FRONT" in gt.why, gt.why
    # power-on state (camera FRONT) -> the stay_front gate toggles to belly once itself, then the normal glance
    gp = PreTGate(upright_fn=lambda fr: {"state": FRONT_EXPECTED, "margin": -2.0}, stay_front=True); gp.start(0.0)
    s_, m_, tg = gp.step(0.0, fp, (g8, 0.0)); assert tg and gp.phase == "pre_belly", m_
    s_, m_, tg = gp.step(0.5, fp, (g8, 0.5)); assert not tg and s_ == "checking", m_
    s_, m_, tg = gp.step(1.0, okp, (g8, 1.0)); assert tg and gp.phase == "to_front", (m_, gp.phase)
    gq = PreTGate(upright_fn=lambda fr: {"state": FRONT_EXPECTED, "margin": -2.0}); gq.start(0.0)
    assert gq.step(0.0, fp, None)[0] == "refuse", "belly take-off: front still refused"
    assert FT_ON is False, "front take-off default OFF"
    # watchdog, 1 m room, no lock: the push model alone predicts the wall under a land -> LAND at ~T + 1.5 s (D);
    # never 0x04
    W = Watchdog(); W.reset(0.0)
    a = [W.step(i * 0.04, None, (0, 0), (0, 0)) for i in range(100)]
    i = next(j for j, x in enumerate(a) if x); assert a[i][0] == "land" and 1.4 < i * 0.04 < 1.6, (a[i], i * 0.04)
    assert all(x is None or x[0] == "land" for x in a)
    assert abs(x_land_h(1.47, 0.60) - 2.09) < 0.02 and abs(x_land_h(0.0, 0.5) - 0.19) < 0.02, x_land_h(1.47, 0.6)
    # front only: the front filter is the lock. Holding still -> no land past LOCK_BY_S; matches stop -> land
    # after LOST_S; a run toward the wall -> land by the room rule
    global FRONT_ONLY
    FRONT_ONLY = True
    try:
        W = Watchdog(room_m=3.0); W.reset(0.0)
        a = []
        for i in range(150):
            t = i * 0.04
            if t > 1.2:
                W.note_front(t, (0.02, -0.01, 0.0, 0.0), t)
            a.append(W.step(t, None, (0, 0), (0, 0)))
        assert all(x is None for x in a) and W.src == "front", ([x for x in a if x], W.src)
        b = None
        for i in range(150, 200):                                    # still estimated, but no real match since 6.0 s
            t = i * 0.04; W.note_front(t, (0.02, -0.01, 0.0, 0.0), 6.0); b = b or W.step(t, None, (0, 0), (0, 0))
        assert b and b[0] == "land" and "lost" in b[1], b
        W = Watchdog(room_m=3.0); W.reset(0.0); c = None
        for i in range(200):
            t = i * 0.04
            if t > 1.2:
                W.note_front(t, (0.6 * (t - 1.2), 0.0, 0.6, 0.0), t)
            c = c or W.step(t, None, (0, 0), (0, 0))
        assert c and c[0] == "land" and "front" in c[1], c
    finally:
        FRONT_ONLY = False
    # 3 m room, no lock -> land at T + LOCK_BY_S
    W = Watchdog(room_m=3.0); W.reset(0.0)
    a = [W.step(i * 0.04, None, (0, 0), (0, 0)) for i in range(100)]
    i = next(j for j, x in enumerate(a) if x); assert a[i][0] == "land" and abs(i * 0.04 - LOCK_BY_S) < 0.05
    # good slow hover: nothing fires
    W = Watchdog(); W.reset(0.0)
    for i in range(300):
        now = 1.6 + i * 0.04
        assert W.step(now, {"t": now, "ok": True, "resp": 0.8, "vx": 0, "h_rel": 1.0}, (20.0, 0.0), (60.0, 0.0)) is None
    # flow lost after lock -> land after LOST_S
    for i in range(30):
        now = 13.6 + i * 0.04
        a = W.step(now, {"t": 13.5, "ok": True, "resp": 0.8, "vx": 0}, (20.0, 0.0), (60.0, 0.0))
        if a:
            break
    assert a and a[0] == "land" and "lost" in a[1] and abs(now - 13.5 - LOST_S) < 0.1, (a, now)
    # late fast lock: lock at 2.1 s at 620 px/s -> room rule at the lock (blind est + x_land > 0.9 m) -> LAND
    W = Watchdog(); W.reset(0.0)
    a = W.step(2.11, {"t": 2.11, "ok": True, "resp": 0.34, "vx": 1, "h_rel": 1.0}, (0, 0), (100.0, 612.0))
    assert a and a[0] == "land" and "under land" in a[1], a
    # speeding and not slowing -> land; then still fast 1 s later -> e-stop (in a big room)
    global RUNAWAY_LAND
    RUNAWAY_LAND = True
    W = Watchdog(room_m=5.0); W.reset(0.0); acts = []
    for i in range(80):
        now = 1.6 + i * 0.04
        a = W.step(now, {"t": now, "ok": True, "resp": 0.8, "vx": 1, "h_rel": 1.0}, (0, 0), (0.0, 420.0 + 2 * i))
        if a:
            acts.append((round(now - 1.6, 2), a[0], a[1]))
    assert acts and acts[0][1] == "land" and all(x[1] == "land" for x in acts) and "PRESS ESC" in acts[-1][2] \
        and acts[-1][0] - acts[0][0] >= ESC_S - 0.05, acts
    RUNAWAY_LAND = False
    # ring check: a 0.5 Hz ring decaying with damping 0.2 cuts the gains, damping 0.6 or gust-size motion does not
    import adapt
    for z, amp, want in ((0.2, 300.0, True), (0.6, 300.0, False), (0.2, 50.0, False)):
        R, ad = RingGuard(), adapt.Adapter(); wn = 2 * math.pi * 0.5 / math.sqrt(1 - z * z)
        for i in range(250):
            t = i * 0.05
            v = amp * math.exp(-z * wn * t) * math.cos(wn * math.sqrt(1 - z * z) * t)
            R.step(t, (v, 0.0), ad)
        assert (R.cuts > 0) == want and (ad.osc_scale < 1.0) == want, (z, amp, R.cuts, ad.osc_scale)
    # sign check: positive feedback (offset speeding up away while pushing back) fires; braking does not
    for acc, want in ((+800.0, True), (-600.0, False)):
        S = SignCheck(); out = None
        for i in range(40):
            t = i * 0.05; r = 60 + 450 * t + 0.5 * acc * t * t; v = 450 + acc * t
            if r < 0 or v < -2000:
                break
            out = S.step(t, (r, 0.0), (v, 0.0), (-0.11 * r - 0.12 * v, 0.0))
        assert bool(out) == want, (acc, out)
    W = Watchdog(room_m=5.0, at=type("A", (), {"alarm": "flow sign inverted? test"})()); W.reset(0.0)
    assert W.step(2.0, None, (0, 0), (0, 0)) == ("land", "flow sign inverted? test")
    # map pose (false e-stop case): h_rel 2.4 no longer scales the speed; the map says 0.43 m and 15 cm
    W = Watchdog(room_m=2.0); W.reset(0.0)
    fl = lambda t: {"t": t, "ok": True, "resp": 0.8, "vx": 1, "h_rel": 2.4}
    W.step(1.40, None, (0, 0), (0, 0), {"x_cm": 3.0, "y_cm": 3.7, "h_cm": 36.6, "t": 1.38})
    for t in (1.72, 1.76):
        a = W.step(t, fl(t), (20.0, 0.0), (0.0, 1140.0), {"x_cm": 8.6, "y_cm": 7.2, "h_cm": 43.0, "t": t - 0.02})
        assert a is None and W.src == "pose" and abs(W.v_m - 1140 * 0.43 / F_PX) < 0.01, (a, W.v_m, W.src)
    assert abs(W.blind_pre - 0.5 * B_PUSH * 0.88 ** 2) < 1e-6
    a = W.step(1.80, fl(1.80), (20.0, 0.0), (0.0, 1140.0), {"x_cm": 70.0, "y_cm": 60.0, "h_cm": 43.0, "t": 1.79})
    assert a and a[0] == "land" and "pose" in a[1], a           # same speed, 1.1 m out -> land
    W = Watchdog(room_m=2.0); W.reset(0.0)                      # stale pose -> flow path, last map height
    W.step(1.40, None, (0, 0), (0, 0), {"x_cm": 3.0, "y_cm": 3.7, "h_cm": 40.0, "t": 1.38})
    W.step(1.80, fl(1.80), (0.0, 0.0), (0.0, F_PX), {"x_cm": 3.0, "y_cm": 3.7, "h_cm": 40.0, "t": 1.38})
    assert W.src == "flow" and abs(W.v_m - 0.40) < 1e-6, (W.src, W.v_m)
    W = Watchdog(room_m=2.0); W.reset(5.0)                      # a pose from before T (old reference) is ignored
    W.step(6.0, None, (0, 0), (0, 0), {"x_cm": 150.0, "y_cm": 0.0, "h_cm": 40.0, "t": 4.9})
    assert W.src == "push" and W.blind_pre is None
    # stand-down after a land (case: LAND at L+2.6 s, E-STOP at L+4.1 s on the ground)
    fl = lambda t: {"t": t, "ok": True, "resp": 0.8, "vx": 1}
    pz = lambda t, h: {"x_cm": 5.0, "y_cm": 0.0, "h_cm": h, "t": t - 0.02}
    W = Watchdog(room_m=2.0); W.reset(0.0)
    for i in range(50):
        W.step(2.0 + i * 0.04, fl(2.0 + i * 0.04), (10.0, 0.0), (20.0, 0.0), pz(2.0 + i * 0.04, 40.0))
    W.note_land(4.0, "L")
    acts = [W.step(4.0 + i * 0.04, None, (0, 0), (0, 0)) for i in range(150)]   # floor lost on touchdown, 6 s
    assert not any(acts) and W.down and any(e[1] == "down" for e in W.events) and not W.quiet, (acts, W.events, W.quiet)   # no stale-flow log lines
    W = Watchdog(room_m=2.0); W.reset(0.0)                      # L ignored: still at 40 cm -> e-stop (not descending)
    for i in range(50):
        W.step(2.0 + i * 0.04, fl(2.0 + i * 0.04), (10.0, 0.0), (20.0, 0.0), pz(2.0 + i * 0.04, 40.0))
    W.note_land(4.0, "L")
    acts = [W.step(4.0 + i * 0.04, fl(4.0 + i * 0.04), (0, 0), (20.0, 0.0), pz(4.0 + i * 0.04, 40.0)) for i in range(100)]
    a = next(x for x in acts if x)
    assert a[0] == "land" and "not descending" in a[1] and "PRESS ESC" in a[1] and not W.down, (a, W.events)
    W = Watchdog(room_m=2.0); W.reset(0.0)                      # belly flat right after L -> down at once
    W.step(2.0, fl(2.0), (10.0, 0.0), (20.0, 0.0), pz(2.0, 40.0)); W.note_land(2.1, "L")
    W.step(2.5, None, (0, 0), (0, 0), None, (2.45, 1.0))
    assert W.down and "belly flat" in W.events[-1][2], W.events
    # custom take-off FF: default OFF; ON -> pitch 500 - 47 while blind, none before lift-off
    global FF_ON
    from hold_ctrl import Hold as _H
    _ff0 = FF_ON
    for on, t_, want in ((False, 1.0, 500), (True, 0.2, 500), (True, 1.0, 453), (True, 3.0, 500)):
        FF_ON = on; c_ = CautiousTrim(_H()); c_.start(0.0)
        o_ = c_.step(t_, None); assert o_[1] == want, (on, t_, o_)
    FF_ON = _ff0
    assert FF_ON is False, "--ff-takeoff must stay default OFF"
    print("selftest OK")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    elif "--table" in a:
        for v in (0.0, 0.2, 0.4, 0.6, 0.8):
            print(f"v {v:.1f} m/s: plain land {x_land(v):.2f} m   e-stop at 0.5 m {x_estop(v):.2f} m  at 0.8 m {x_estop(v, 0.8):.2f} m")
    elif "--replay" in a:
        replay(float(a[a.index("--room") + 1]) if "--room" in a else 1.0)
    elif "--land" in a:
        landing_sweep(seeds=int(a[a.index("--seeds") + 1]) if "--seeds" in a else 4,
                      out_name=a[a.index("--out") + 1] if "--out" in a else None)
    elif "--sign" in a:
        sign_sweep(int(a[a.index("--seeds") + 1]) if "--seeds" in a else 4,
                   out_name=a[a.index("--out") + 1] if "--out" in a else None)
    elif "--settle" in a:
        settle_sweep(ring="--no-ring" not in a, seeds=int(a[a.index("--seeds") + 1]) if "--seeds" in a else 4,
                     out_name=a[a.index("--out") + 1] if "--out" in a else None,
                     modes=tuple(a[a.index("--modes") + 1].split(",")) if "--modes" in a else ("cautious",),
                     anchor=False if "--no-anchor" in a else None,
                     ks=tuple(float(x) for x in a[a.index("--ks") + 1].split(",")) if "--ks" in a else
                     (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8))
    elif "--sim" in a:
        sim(int(a[a.index("--seeds") + 1]) if "--seeds" in a else 6)
    else:
        print(__doc__)
