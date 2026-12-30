#!/usr/bin/env python3
"""hold_ctrl.py - position-hold controller: belly-camera pose -> roll / pitch / yaw stick corrections.

Purpose : keep the drone over the Hold point. Reads the pose that drone_video.py computes
          (GET http://127.0.0.1:8770/panel -> pose x_cm, y_cm, yaw_deg, t) and returns stick
          values (0..1000, 500 = centre) for roll, pitch and yaw. Throttle is left to the drone's
          barometer (500 = hold height).
Law     : PD on position, P on yaw, per body axis:
            stick = 500 - KP * error_cm - KD * velocity_cm_s   (clamped to +/- LIMIT)
          A stale (> STALE_S) or missing pose gives centred sticks: the drone just hovers.
Axes    : camera image axes -> drone body axes come from hold_config.json:
            cam_to_body_deg  rotation of the camera x axis relative to the drone's right axis
            flip_x, flip_y   sign flips (the 'Flip image' button rotates the picture 180 deg)
          Filled from the hand test (move the drone forward / right by hand, read the panel).
Gains   : KP, KD, KYAW in hold_config.json are FIRST GUESSES (not tuned): 10 cm error -> 10 % stick.
Run     : python3 hold_ctrl.py --selftest      (used by drone_keys.py, key H)
"""
import json, math, os, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, "hold_config.json")
DEFAULT = {"cam_to_body_deg": 0.0, "flip_x": False, "flip_y": False, "flip_yaw": False, "axes_checked": False,
           "kp": 3.0, "kd": 2.0, "kyaw": 3.0, "limit": 150, "stale_s": 0.3}
# kp: stick units (of 500) per cm. 3.0 = the simulator sweep's choice (missions.py, logs/sim_missions/
#     recommended_gains.json; D, drone response unknown): 10 cm -> 30 units = 6 % of full stick


def load_cfg():
    c = dict(DEFAULT)
    if os.path.exists(CFG_PATH):
        c.update(json.load(open(CFG_PATH)))
    return c


class PoseFeed:
    """Polls the panel server in the background; .pose is the newest pose dict (or None)."""
    def __init__(self, url="http://127.0.0.1:8770/panel", hz=30):
        self.url, self.dt, self.pose, self.err = url, 1 / hz, None, None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                j = json.load(urllib.request.urlopen(self.url, timeout=0.5))
                p = j.get("pose"); lost = j.get("track", {}).get("lost")
                self.pose = None if (not p or lost) else p; self.err = None
            except Exception as e:
                self.pose, self.err = None, type(e).__name__
            time.sleep(self.dt)


class Hold:
    def __init__(self, cfg=None):
        self.c = cfg or load_cfg(); self.prev = None; self.vel = (0.0, 0.0)

    def body(self, x, y):
        """camera-frame drift (x right, y down in image) -> body (right, forward)."""
        if self.c["flip_x"]: x = -x
        if self.c["flip_y"]: y = -y
        a = math.radians(self.c["cam_to_body_deg"])
        right = x * math.cos(a) - y * math.sin(a)
        fwd = -(x * math.sin(a) + y * math.cos(a))     # image 'down' = drone 'back' when aligned
        return right, fwd

    def compute(self, pose, now):
        """Returns (roll, pitch, yaw) sticks 0..1000, or None when there is no fresh pose."""
        c = self.c
        if not pose or now - pose.get("t", 0) > c["stale_s"]:
            self.prev = None; return None
        r, f = self.body(pose["x_cm"], pose["y_cm"])
        if self.prev and pose["t"] > self.prev[0]:
            dt = pose["t"] - self.prev[0]
            v = ((r - self.prev[1]) / dt, (f - self.prev[2]) / dt)
            self.vel = tuple(0.6 * o + 0.4 * n for o, n in zip(self.vel, v))   # light smoothing
        self.prev = (pose["t"], r, f)
        lim = c["limit"]
        clamp = lambda u: int(500 + max(-lim, min(lim, u)))
        roll = clamp(-c["kp"] * r - c["kd"] * self.vel[0])
        pitch = clamp(-c["kp"] * f - c["kd"] * self.vel[1])
        yaw = clamp((1 if c["flip_yaw"] else -1) * c["kyaw"] * pose.get("yaw_deg", 0.0))
        return roll, pitch, yaw


def selftest():
    h = Hold(dict(DEFAULT))
    assert h.compute(None, 0) is None
    r = h.compute({"x_cm": 0, "y_cm": 0, "yaw_deg": 0, "t": 10.0}, 10.0); assert r == (500, 500, 500), r
    r = h.compute({"x_cm": 10, "y_cm": 0, "yaw_deg": 0, "t": 10.1}, 10.1)   # drifted right -> push left
    assert r[0] < 500 and r[1] == 500, r
    h2 = Hold(dict(DEFAULT)); r = h2.compute({"x_cm": 0, "y_cm": 10, "yaw_deg": 0, "t": 1.0}, 1.0)  # image-down = back -> push forward
    assert r[1] > 500, r
    assert h2.compute({"x_cm": 0, "y_cm": 0, "yaw_deg": 0, "t": 1.0}, 2.0) is None                   # stale
    r = Hold(dict(DEFAULT, limit=150)).compute({"x_cm": 500, "y_cm": 0, "yaw_deg": 0, "t": 0}, 0); assert r[0] == 350, r
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
