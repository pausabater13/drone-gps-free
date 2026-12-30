#!/usr/bin/env python3
"""sim_drone.py - light simulator of the E88-class WiFi toy drone, to run the real control/vision code unchanged.

Purpose : same stick commands (0..1000, 500 centre) and flags as the real protocol in, camera frames
          (20 fps, 80 ms late, some lost) and ground truth out. Only as accurate as its parameters:
          they are guesses until sysid_fit.py fits them from flight logs into sim_params.json.
Inputs  : sim_params.json (optional, next to this file): {"name": {"value": x, "label": "M|D|U",
          "source": "..."}} or {"name": x}. Priority: DEFAULT < sim_params.json < params argument.
          sysid_fit.py names are understood: drag_roll, drag_pitch (else drag), delay_roll, delay_pitch,
          delay_yaw, delay_z (else cmd_delay_s), tau_yaw, tau_z (= tau_yaw_s, tau_z_s).
Outputs : SimDrone object (send, step, t, truth, frame, frame_color, person_bbox); selftest table.
Run     : python3 sim_drone.py --selftest
          from sim_drone import SimDrone
          d = SimDrone(seed=0); d.send(500,500,500,500,flags=0x01); d.step(1/28); d.frame("belly")
Frames of reference
          World : x right, y forward at yaw 0, z up (m). yaw (deg) clockwise seen from above, not wrapped.
          Belly : camera at the drone centre looking down; image x = drone RIGHT, image y = drone BACK
                  (top of image = forward). Front: camera at the drone centre looking forward, image
                  x = right, y = down. No mirroring, no lens distortion (both unverified on the drone).
          So when the drone moves right the floor moves LEFT in the image: FloorTracker dx_px < 0,
          move_x_h > 0. When the drone yaws clockwise (+), FloorTracker yaw_deg is NEGATIVE.
Options : floor_markers = [dict(id, x, y, yaw_deg, size_m)] (size_m = black square side); room keys "ball"
          (x,y,z,r), "gate_marker" (id,x,y,z,yaw,size; yaw 0 faces a drone looking +y), "person" (t -> (x,y)),
          "boxes" [(xmin,xmax,ymin,ymax,zmin,zmax)]. The room is x,y in +-3 m, z 0..2.5 m around the origin.
          DEFAULT is {name: {value,label,source}}; SimDrone.p is the flat {name: number} in use.
Not modelled : wall/object collision, battery, ground effect, both cameras streaming limits (the real
          drone streams one camera at a time; here either can be asked), motion blur, rolling shutter.

Parameters (label M measured, D derived, U unknown/assumed; source)
  cmd_rate_hz     28     M  command stream rate used to the drone (drone_keys.py)
  video_fps       20     M  complete frames via phone
  video_delay_s   0.08   M  median latency 80 ms (n=27)
  complete_share  0.8    M  57-95 % complete frames measured (typical value)
  width, height   640x480 M JPEG size from the drone
  f_px            457    U  assumed 70 deg horizontal view (floor_track.F_PX)
  cx, cy          320,240 U image centre assumed
  k_roll, k_pitch 3.0    U  horizontal acceleration at full stick (m/s^2), guess
  drag            1.0    U  linear drag (1/s), guess
  cmd_delay_s     0.05   U  command-to-motion delay, guess
  k_yaw           120    U  yaw rate at full stick (deg/s), guess
  tau_yaw_s       0.15   U  yaw-rate time constant, guess
  k_z             0.8    U  climb rate at full throttle stick (m/s), barometric height hold assumed
  tau_z_s         0.3    U  climb-rate time constant, guess
  takeoff_h_m     0.8    U  takeoff height, guess
  takeoff_vz      0.6    U  max climb rate during automatic takeoff (m/s), guess
  land_vz         0.5    U  descent rate when landing (m/s), guess
  link_timeout_s  0.5    M  drone lands by itself without packets (Tartu thesis / spec; time value U)
  gust_sd         0.15   U  gust acceleration sd (m/s^2), guess
  gust_tau_s      0.5    U  gust correlation time, guess
  bias_rw_sd      0.02   U  random-walk drift bias (m/s^2 per sqrt(s)), guess
  bias_tau_s      20     U  bias leak time (keeps it bounded, sd ~0.06 m/s^2), guess
  g               9.81   D  gravity (only for camera tilt = atan(a/g))
  tilt_in_camera  1      U  1: cameras roll/pitch with the commanded acceleration
  pixel_noise_sd  2.0    U  sensor noise (grey levels), guess
"""
import heapq, json, math, os, sys, time
from collections import deque
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS_PATH = os.path.join(HERE, "sim_params.json")


def _p(value, label, source):
    return {"value": value, "label": label, "source": source}


_G = "guess, no data yet"
DEFAULT = {
    "cmd_rate_hz": _p(28, "M", "drone_keys.py"), "video_fps": _p(20, "M", "measured via phone"),
    "video_delay_s": _p(0.08, "M", "median latency n=27"),
    "complete_share": _p(0.8, "M", "57-95 % complete frames"),
    "width": _p(640, "M", "drone JPEG size"), "height": _p(480, "M", "drone JPEG size"),
    "f_px": _p(457.0, "U", "assumed 70 deg view (floor_track.py)"), "cx": _p(320.0, "U", "centre assumed"),
    "cy": _p(240.0, "U", "centre assumed"),
    "k_roll": _p(3.0, "U", _G), "k_pitch": _p(3.0, "U", _G), "drag": _p(1.0, "U", _G), "cmd_delay_s": _p(0.05, "U", _G),
    "k_yaw": _p(120.0, "U", _G), "tau_yaw_s": _p(0.15, "U", _G), "k_z": _p(0.8, "U", _G), "tau_z_s": _p(0.3, "U", _G),
    "takeoff_h_m": _p(0.8, "U", _G), "takeoff_vz": _p(0.6, "U", _G), "land_vz": _p(0.5, "U", _G),
    "link_timeout_s": _p(0.5, "M", "drone lands without packets (behaviour M, time U)"),
    "gust_sd": _p(0.15, "U", _G), "gust_tau_s": _p(0.5, "U", _G), "bias_rw_sd": _p(0.02, "U", _G),
    "bias_tau_s": _p(20.0, "U", _G), "g": _p(9.81, "D", "gravity"), "tilt_in_camera": _p(1, "U", "attitude = atan(a/g)"),
    "pixel_noise_sd": _p(2.0, "U", _G),
}


def load_params(params=None, path=PARAMS_PATH):
    """Flat {name: number}: DEFAULT < sim_params.json < params."""
    out = {k: v["value"] for k, v in DEFAULT.items()}
    layers = []
    if path and os.path.exists(path):
        with open(path) as fh:
            layers.append(json.load(fh))
    if params:
        layers.append(params)
    for layer in layers:
        if "drag" in layer:                       # a generic value replaces earlier per-axis ones
            out.pop("drag_roll", None); out.pop("drag_pitch", None)
        if "cmd_delay_s" in layer:
            for ax in ("roll", "pitch", "yaw", "z"):
                out.pop("delay_" + ax, None)
        for k, v in layer.items():
            k = {"tau_yaw": "tau_yaw_s", "tau_z": "tau_z_s"}.get(k, k)
            if isinstance(v, dict):
                if "value" not in v:
                    continue
                v = v["value"]
            out[k] = v
    return out


# ---------------------------------------------------------------- textures
FLOOR_RES = 0.004           # m per texel
FLOOR_N = 2048              # periodic tile, 8.19 m (repeats to cover any area)
WALL_RES = 0.005


def _noise_tex(rng, h, w, nrect, rect_px=(6, 70)):
    """Multi-scale noise + rotated rectangles, periodic in both directions."""
    img = np.zeros((h, w), np.float32)
    for cell, amp in ((256, 40), (64, 35), (16, 30), (4, 25)):
        small = rng.random((max(1, h // cell), max(1, w // cell))).astype(np.float32) - 0.5
        big = cv2.resize(np.pad(small, 2, mode="wrap"), None, fx=cell, fy=cell, interpolation=cv2.INTER_CUBIC)
        img += amp * np.resize(big[2 * cell:, 2 * cell:][:h, :w], (h, w))
    img = np.clip(img + 125, 0, 255).astype(np.uint8)
    for _ in range(nrect):
        c = rng.random(2) * (w, h); s = rng.uniform(*rect_px, 2)
        box = cv2.boxPoints(((float(c[0]), float(c[1])), (float(s[0]), float(s[1])), float(rng.uniform(0, 180))))
        col = int(rng.integers(20, 236))
        for dx in (-w, 0, w):
            for dy in (-h, 0, h):
                p = box + (dx, dy)
                if p[:, 0].max() >= 0 and p[:, 0].min() < w and p[:, 1].max() >= 0 and p[:, 1].min() < h:
                    cv2.fillConvexPoly(img, p.astype(np.int32), col, cv2.LINE_AA)
    return img


def _marker_img(mid, px=240):
    """ArUco 4x4_50 marker with a white border of 1/4 of its size."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m = cv2.aruco.generateImageMarker(d, int(mid), px)
    b = px // 4
    return cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT, value=235), b


def _face_img(n=200):
    m = np.full((n, n), 205, np.uint8)
    for ex in (0.34, 0.66):
        cv2.circle(m, (int(ex * n), int(0.40 * n)), int(0.08 * n), 30, -1, cv2.LINE_AA)
    cv2.line(m, (n // 2, int(0.45 * n)), (n // 2, int(0.62 * n)), 120, 6, cv2.LINE_AA)
    cv2.ellipse(m, (n // 2, int(0.72 * n)), (int(0.18 * n), int(0.07 * n)), 0, 0, 180, 40, 8, cv2.LINE_AA)
    cv2.ellipse(m, (n // 2, int(0.12 * n)), (int(0.46 * n), int(0.16 * n)), 0, 0, 360, 50, -1, cv2.LINE_AA)   # hair
    return m


ROOM_HALF, ROOM_H = 3.0, 2.5
PERSON_H, PERSON_R = 1.6, 0.15
# default obstacle boxes: (xmin, xmax, ymin, ymax, zmin, zmax)
BOXES = [(-2.8, -1.9, 1.8, 2.8, 0.0, 0.8), (1.6, 2.4, 2.2, 2.9, 0.0, 1.7), (2.0, 2.9, -0.6, 0.6, 0.0, 0.5)]


class SimDrone:
    def __init__(self, params=None, seed=0, floor_markers=None, room=None):
        self.p = load_params(params)
        self.floor_markers = list(floor_markers or [])
        self.room = dict(room or {})
        self.seed = seed
        rng_phys, rng_link, rng_tex = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
        self._rng, self._rng_link, self._rng_tex = rng_phys, rng_link, rng_tex
        self.x = self.y = self.z = self.yaw = 0.0
        self.vx = self.vy = self.vz = 0.0
        self.landed = True
        self._t = 0.0
        self._mode = "idle"                     # idle | takeoff | fly | land
        self._yaw_rate = 0.0
        self._gust, self._bias, self._acc = np.zeros(2), np.zeros(2), np.zeros(2)
        self._cmd = (500, 500, 500, 500, 0)     # roll, pitch, throttle, yaw, flags (in effect)
        self._queue = []                        # heap of (effective time, order, field 0-4, value)
        self._order = 0
        self._last_send = -1e9
        self._n_cap = 0
        self._caps = deque(maxlen=200)          # captured frames: dict(t, pose, lost, n)
        self._cache = {}
        self._floor = _noise_tex(rng_tex, FLOOR_N, FLOOR_N, 2500)
        self._front_tex = None
        self._noise = None
        self._markers = [(m, _marker_img(m["id"])) for m in self.floor_markers]
        self._capture()

    # ------------------------------------------------------------ control and physics
    @property
    def t(self):
        return self._t

    def send(self, roll, pitch, throttle, yaw, flags=0):
        c = tuple(float(min(1000, max(0, v))) for v in (roll, pitch, throttle, yaw)) + (int(flags),)
        self._last_send = self._t
        dflt = self.p["cmd_delay_s"]
        for i, ax in enumerate(("roll", "pitch", "z", "yaw", None)):        # None: flags
            heapq.heappush(self._queue, (self._t + self.p.get(f"delay_{ax}", dflt), self._order, i, c[i]))
            self._order += 1

    def truth(self):
        return {k: getattr(self, k) for k in ("x", "y", "z", "yaw", "vx", "vy", "vz", "landed")}

    def step(self, dt):
        end = self._t + dt
        while end - self._t > 1e-9:
            while self._queue and self._queue[0][0] <= self._t + 1e-9:
                _, _, i, v = heapq.heappop(self._queue)
                self._apply(i, v)
            t_cap = self._n_cap / self.p["video_fps"]
            h = min(0.005, end - self._t, max(t_cap - self._t, 1e-9))
            if self._queue:
                h = min(h, max(self._queue[0][0] - self._t, 1e-9))
            self._physics(h)
            self._t += h
            if self._t >= t_cap - 1e-9:
                self._capture()

    def _apply(self, i, v):
        self._cmd = self._cmd[:i] + (v,) + self._cmd[i + 1:]
        if i != 4:
            return
        flags = v
        if flags & 0x02 and not self.landed:
            self._mode = "land"
        elif flags & 0x01 and self.landed:
            self.landed, self._mode = False, "takeoff"

    def _physics(self, h):
        p = self.p
        n = self._rng.standard_normal(4)        # drawn always, so noise does not depend on the mode
        if self.landed:
            self._acc[:] = 0
            return
        if self._t - self._last_send > p["link_timeout_s"]:
            self._mode = "land"
        roll, pitch, thr, yawst = [(v - 500) / 500 for v in self._cmd[:4]]
        if self._mode == "land" and not p.get("land_sticks", False):   # U whether the drone obeys roll/pitch
            roll = pitch = yawst = 0.0                                  # while landing (land_sticks: it does)
        # yaw
        a = math.exp(-h / p["tau_yaw_s"]); target = p["k_yaw"] * yawst
        self.yaw += target * h + (self._yaw_rate - target) * p["tau_yaw_s"] * (1 - a)
        self._yaw_rate = target + (self._yaw_rate - target) * a
        # horizontal: stick acceleration (body) + gust + bias, linear drag
        k = math.exp(-h / p["gust_tau_s"])
        self._gust = self._gust * k + p["gust_sd"] * math.sqrt(1 - k * k) * n[:2]
        self._bias = self._bias * math.exp(-h / p["bias_tau_s"]) + p["bias_rw_sd"] * math.sqrt(h) * n[2:]
        psi = math.radians(self.yaw)
        ar, af = p["k_roll"] * roll, p["k_pitch"] * pitch
        self._acc = np.array([ar * math.cos(psi) + af * math.sin(psi), -ar * math.sin(psi) + af * math.cos(psi)])
        ax, ay = self._acc + self._gust + self._bias
        # drag per body axis (right, forward)
        right, fwd = np.array([math.cos(psi), -math.sin(psi)]), np.array([math.sin(psi), math.cos(psi)])
        vel2, acc2 = np.array([self.vx, self.vy]), np.array([ax, ay])
        new_v, new_p = np.zeros(2), np.array([self.x, self.y])
        for axis, e_ax in (("roll", right), ("pitch", fwd)):
            d, v, acc = p.get("drag_" + axis, p["drag"]), vel2 @ e_ax, acc2 @ e_ax
            if d > 1e-6:
                e = math.exp(-d * h); vinf = acc / d
                new_p += e_ax * (vinf * h + (v - vinf) * (1 - e) / d)
                new_v += e_ax * (vinf + (v - vinf) * e)
            else:
                new_p += e_ax * (v * h + 0.5 * acc * h * h)
                new_v += e_ax * (v + acc * h)
        self.x, self.y, self.vx, self.vy = map(float, (*new_p, *new_v))
        # vertical: climb-rate setpoint
        if self._mode == "takeoff":
            vz_set = min(p["takeoff_vz"], max(0.0, (p["takeoff_h_m"] - self.z) / p["tau_z_s"] / 2))
            if self.z >= p["takeoff_h_m"] - 0.03:
                self._mode = "fly"
        elif self._mode == "land":
            vz_set = -p["land_vz"]
        else:
            vz_set = p["k_z"] * thr
        self.vz = vz_set + (self.vz - vz_set) * math.exp(-h / p["tau_z_s"])
        self.z += self.vz * h
        if self.z <= 0:
            self.z = 0.0
            self.vz = max(0.0, self.vz)
            if self._mode == "land":
                self.landed, self._mode = True, "idle"
                self.vx = self.vy = self.vz = self._yaw_rate = 0.0
                self._gust[:] = 0; self._acc[:] = 0

    # ------------------------------------------------------------ cameras
    def _capture(self):
        ax, ay = (self._acc if self.p["tilt_in_camera"] else (0.0, 0.0))
        self._caps.append({"t": self._n_cap / self.p["video_fps"], "n": self._n_cap,
                           "pose": (self.x, self.y, self.z, self.yaw, float(ax), float(ay)),
                           "lost": self._rng_link.random() > self.p["complete_share"]})
        self._n_cap += 1

    def _newest(self):
        lim = self._t - self.p["video_delay_s"] + 1e-9
        for c in reversed(self._caps):
            if c["t"] <= lim and not c["lost"]:
                return c
        return None

    def _camera(self, pose, camera):
        """world->camera rotation (rows = camera x, y, z axes) and camera centre."""
        x, y, z, yaw, ax, ay = pose
        psi = math.radians(yaw)
        r = np.array([math.cos(psi), -math.sin(psi), 0.0]); f = np.array([math.sin(psi), math.cos(psi), 0.0])
        u = np.array([0.0, 0.0, 1.0])
        n = np.array([ax, ay, self.p["g"]]); n /= np.linalg.norm(n)           # thrust direction
        axis = np.cross(u, n); s = np.linalg.norm(axis)
        if s > 1e-9:
            R = cv2.Rodrigues(axis / s * math.asin(min(1.0, s)))[0]
            r, f, u = R @ r, R @ f, R @ u
        rows = (r, -f, -u) if camera == "belly" else (r, -u, f)
        return np.array(rows), np.array([x, y, max(z, 0.03)])

    def _K(self):
        p = self.p
        return np.array([[p["f_px"], 0, p["cx"]], [0, p["f_px"], p["cy"]], [0, 0, 1.0]])

    def _add_noise(self, img, n):
        sd = self.p["pixel_noise_sd"]
        if sd <= 0:
            return img
        h, w = img.shape
        if self._noise is None:
            rng = np.random.default_rng(self.seed + 12345)
            self._noise = np.round(rng.standard_normal((h + 64, w + 64)) * sd).astype(np.int16)
        oy, ox = (n * 23) % 64, (n * 41) % 64
        return cv2.add(img, self._noise[oy:oy + h, ox:ox + w], dtype=cv2.CV_8U)

    def _render_belly(self, cap):
        W, H = int(self.p["width"]), int(self.p["height"])
        R, C = self._camera(cap["pose"], "belly")
        G = self._K() @ np.column_stack([R[:, 0], R[:, 1], -R @ C])            # floor (X, Y) -> image
        T = np.array([[FLOOR_RES, 0, 0], [0, -FLOOR_RES, 0], [0, 0, 1.0]])     # texel -> floor
        img = cv2.warpPerspective(self._floor, G @ T, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        for m, (tex, b) in self._markers:
            n = tex.shape[0]; s = m["size_m"] / (n - 2 * b); a = math.radians(m.get("yaw_deg", 0.0))
            c, sn = math.cos(a), math.sin(a)
            # marker texel -> floor: centre, rotated clockwise by yaw, marker top towards +y
            M = np.array([[c * s, -sn * s, m["x"]], [-sn * s, -c * s, m["y"]], [0, 0, 1.0]]) \
                @ np.array([[1, 0, -(n - 1) / 2], [0, 1, -(n - 1) / 2], [0, 0, 1.0]])
            Hm = G @ M
            q = Hm @ np.array([[0, n, n, 0], [0, 0, n, n], [1, 1, 1, 1.0]])
            if q[2].min() <= 1e-6:
                continue
            uv = q[:2] / q[2]
            x0, y0 = np.maximum(np.floor(uv.min(1)).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(uv.max(1)).astype(int) + 1, (W, H))
            if x1 <= x0 or y1 <= y0:
                continue
            Ho = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ Hm
            size = (int(x1 - x0), int(y1 - y0))
            warped = cv2.warpPerspective(tex, Ho, size, flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.full_like(tex, 255), Ho, size, flags=cv2.INTER_NEAREST)
            np.copyto(img[y0:y1, x0:x1], warped, where=mask > 0)
        return self._add_noise(img, cap["n"])

    def _textures_front(self):
        if self._front_tex is None:
            rng = np.random.default_rng(self.seed + 7)
            w, h = int(2 * ROOM_HALF / WALL_RES), int(ROOM_H / WALL_RES)
            self._front_tex = {"walls": [_noise_tex(rng, h, w, 70, (20, 160)) for _ in range(4)],
                               "boxes": _noise_tex(rng, 512, 512, 90, (10, 60)), "face": _face_img()}
        return self._front_tex

    def _render_front(self, cap):
        """Ray casting; returns (gray, mask of the ball, ball shade)."""
        tex = self._textures_front()
        W, H = int(self.p["width"]), int(self.p["height"])
        R, C = self._camera(cap["pose"], "front")
        C = np.clip(C, [-ROOM_HALF + 0.05, -ROOM_HALF + 0.05, 0.03], [ROOM_HALF - 0.05, ROOM_HALF - 0.05, ROOM_H - 0.05])
        C = C.astype(np.float32)
        u = ((np.arange(W, dtype=np.float32) - self.p["cx"]) / self.p["f_px"]).astype(np.float32)
        v = ((np.arange(H, dtype=np.float32) - self.p["cy"]) / self.p["f_px"]).astype(np.float32)[:, None]
        Rf = R.astype(np.float32)
        d = [Rf[0, i] * u + Rf[1, i] * v + Rf[2, i] for i in range(3)]          # world ray, depth = camera z
        d = [np.where(np.abs(a) < 1e-9, np.float32(1e-9), a) for a in d]
        lo, hi = (-ROOM_HALF, -ROOM_HALF, 0.0), (ROOM_HALF, ROOM_HALF, ROOM_H)
        ts = [(np.where(d[i] > 0, np.float32(hi[i]), np.float32(lo[i])) - C[i]) / d[i] for i in range(3)]
        depth = np.minimum(np.minimum(ts[0], ts[1]), ts[2])
        P = [C[i] + depth * d[i] for i in range(3)]
        img = np.full((H, W), 170, np.uint8)                                    # ceiling
        axis = np.where(ts[2] <= depth, 2, np.where(ts[0] <= depth, 0, 1))

        def put(mask, t2d, a, b, res):
            th, tw = t2d.shape
            img[mask] = t2d[(b[mask] / res).astype(np.int32) % th, (a[mask] / res).astype(np.int32) % tw]

        put((axis == 2) & (d[2] < 0), self._floor, P[0], -P[1], FLOOR_RES)
        put((axis == 2) & (d[2] > 0), tex["boxes"], P[0], P[1], 0.02)
        for i, (ax, sign, along) in enumerate(((0, 1, 1), (0, -1, 1), (1, 1, 0), (1, -1, 0))):
            put((axis == ax) & (d[ax] * sign > 0), tex["walls"][i], P[along] + ROOM_HALF, ROOM_H - P[2], WALL_RES)

        for k, box in enumerate(self.room.get("boxes", BOXES)):
            t0, t1 = [], []
            for i in range(3):
                a, b = (box[2 * i] - C[i]) / d[i], (box[2 * i + 1] - C[i]) / d[i]
                t0.append(np.minimum(a, b)); t1.append(np.maximum(a, b))
            tn = np.maximum(np.maximum(t0[0], t0[1]), t0[2]); tf = np.minimum(np.minimum(t1[0], t1[1]), t1[2])
            hit = (tn < tf) & (tn > 0.02) & (tn < depth)
            if not hit.any():
                continue
            h3 = [C[i] + tn[hit] * d[i][hit] for i in range(3)]
            face_x, face_y = t0[0][hit] >= tn[hit], t0[1][hit] >= tn[hit]
            a = np.where(face_x, h3[1], h3[0]); b = np.where(face_x | face_y, h3[2], h3[1])
            img[hit] = tex["boxes"][((b + 5 * k) / WALL_RES).astype(np.int32) % 512, ((a + 5) / WALL_RES).astype(np.int32) % 512]
            depth[hit] = tn[hit]

        def plane(centre, right, up, half_w, half_h, t2d, front_only, disc=False):
            normal = np.cross(right, up)                                       # towards the viewer
            den = sum(np.float32(normal[i]) * d[i] for i in range(3))
            den = np.where(np.abs(den) < 1e-9, np.float32(1e-9), den)
            t = np.float32(np.dot(normal, centre - C)) / den
            q = [C[i] + t * d[i] - np.float32(centre[i]) for i in range(3)]
            a = sum(np.float32(right[i]) * q[i] for i in range(3)); b = sum(np.float32(up[i]) * q[i] for i in range(3))
            hit = (t > 0.02) & (t < depth) & (np.abs(a) < half_w) & (np.abs(b) < half_h)
            if front_only:
                hit &= den < 0
            if disc:
                hit &= a * a + b * b < half_w * half_w
            if hit.any():
                th, tw = t2d.shape
                col = np.clip(((a[hit] / half_w + 1) / 2 * tw).astype(np.int32), 0, tw - 1)
                row = np.clip(((1 - b[hit] / half_h) / 2 * th).astype(np.int32), 0, th - 1)
                img[hit] = t2d[row, col]
                depth[hit] = t[hit]

        up = np.array([0.0, 0.0, 1.0])
        if self.room.get("gate_marker"):
            mid, x, y, z, yaw, size = self.room["gate_marker"]
            mt, b = _marker_img(mid)
            a = math.radians(yaw); half = size / 2 * mt.shape[0] / (mt.shape[0] - 2 * b)
            plane(np.array([x, y, z]), np.array([math.cos(a), -math.sin(a), 0.0]), up, half, half, mt, True)
        if self.room.get("person"):
            px, py = self.room["person"](cap["t"])
            to = np.array([C[0] - px, C[1] - py, 0.0]); to /= max(np.linalg.norm(to), 1e-6)
            plane(np.array([px, py, PERSON_H]), np.cross(up, to), up, PERSON_R, PERSON_R, tex["face"], False, disc=True)

        ball_mask, shade = None, None
        if self.room.get("ball"):
            bx, by, bz, r = self.room["ball"]
            oc = [C[i] - np.float32(c) for i, c in enumerate((bx, by, bz))]
            A = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
            B = sum(d[i] * oc[i] for i in range(3))
            disc = B * B - A * (sum(float(o) ** 2 for o in oc) - r * r)
            t = (-B - np.sqrt(np.maximum(disc, 0))) / A
            ball_mask = (disc > 0) & (t > 0.02) & (t < depth)
            nz = (C[2] + t[ball_mask] * d[2][ball_mask] - bz) / r
            shade = np.clip(0.75 + 0.25 * nz, 0.4, 1.0)
            img[ball_mask] = (70 * shade).astype(np.uint8)
        return self._add_noise(img, cap["n"]), ball_mask, shade

    def _render(self, camera):
        cap = self._newest()
        if cap is None:
            return None
        key = (camera, cap["n"])
        if key not in self._cache:
            self._cache = {k: v for k, v in self._cache.items() if k[1] == cap["n"]}
            self._cache[key] = (self._render_belly(cap),) if camera == "belly" else self._render_front(cap)
        return cap, self._cache[key]

    def frame(self, camera="belly"):
        """None or (gray uint8 480x640, t_capture): newest frame that has arrived by now."""
        if camera not in ("belly", "front"):
            raise ValueError("camera must be 'belly' or 'front'")
        r = self._render(camera)
        return None if r is None else (r[1][0].copy(), r[0]["t"])

    def frame_color(self):
        """None or (BGR uint8 480x640x3, t_capture) of the front camera; the ball is red."""
        r = self._render("front")
        if r is None:
            return None
        gray, mask, shade = r[1]
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if mask is not None and mask.any():
            bgr[mask] = (np.array([20, 20, 230], np.float32) * shade[:, None]).astype(np.uint8)
        return bgr, r[0]["t"]

    def person_bbox(self, t):
        """Truth image box (x0, y0, x1, y1) of the person in the front frame captured at time t
        (current pose if no capture within half a frame). None if not in view. Occlusion ignored."""
        if not self.room.get("person"):
            return None
        near = min(self._caps, key=lambda c: abs(c["t"] - t))
        pose = near["pose"] if abs(near["t"] - t) <= 0.5 / self.p["video_fps"] else \
            (self.x, self.y, self.z, self.yaw, float(self._acc[0]), float(self._acc[1]))
        R, C = self._camera(pose, "front")
        px, py = self.room["person"](t)
        to = np.array([C[0] - px, C[1] - py, 0.0]); to /= max(np.linalg.norm(to), 1e-6)
        right = np.cross([0, 0, 1.0], to); centre = np.array([px, py, PERSON_H])
        ang = np.linspace(0, 2 * math.pi, 32)
        pts = centre + PERSON_R * (np.cos(ang)[:, None] * right + np.sin(ang)[:, None] * np.array([0, 0, 1.0]))
        q = (pts - C) @ R.T
        if q[:, 2].min() <= 0.02:
            return None
        uv = q[:, :2] / q[:, 2:] * self.p["f_px"] + (self.p["cx"], self.p["cy"])
        x0, y0 = np.maximum(uv.min(0), 0); x1, y1 = np.minimum(uv.max(0), (self.p["width"], self.p["height"]))
        return None if x1 <= x0 or y1 <= y0 else (float(x0), float(y0), float(x1), float(y1))


# ---------------------------------------------------------------- selftest
def _fly(d, secs, roll=500, pitch=500, throttle=500, yaw=500, flags=0):
    end = d.t + secs
    while end - d.t > 1e-9:
        d.send(roll, pitch, throttle, yaw, flags)
        d.step(min(1 / d.p["cmd_rate_hz"], end - d.t))


def _airborne(params, seed=0, **kw):
    d = SimDrone(params, seed=seed, **kw)
    _fly(d, 0.4, flags=0x01)
    _fly(d, 3.0)
    return d


def selftest():
    import floor_track
    base = {k: v["value"] for k, v in DEFAULT.items()}          # DEFAULTS, ignoring any sim_params.json
    quiet = dict(base, gust_sd=0.0, bias_rw_sd=0.0)
    rows = []

    def hover_dev(seed):
        d = _airborne(base, seed)
        x0, y0, worst = d.x, d.y, 0.0
        for _ in range(50):
            _fly(d, 0.1); worst = max(worst, math.hypot(d.x - x0, d.y - y0))
        return worst
    devs = [hover_dev(s) for s in range(20)]
    rows.append(("1 hover 5 s, max drift", f"seed0 {devs[0]:.2f} m; 20 seeds median {np.median(devs):.2f} "
                 f"max {max(devs):.2f}, {sum(v < 0.5 for v in devs)}/20 < 0.5 m"))
    assert devs[0] < 0.5 and np.median(devs) < 0.5

    d = _airborne(quiet); y0, x0 = d.y, d.x
    _fly(d, 1.0, pitch=1000)
    T = 1.0 - quiet["cmd_delay_s"]; c = quiet["drag"]; k = quiet["k_pitch"]
    exp = k / c * (T - (1 - math.exp(-c * T)) / c)
    rows.append(("2 full pitch 1 s", f"moved {d.y - y0:.3f} m, expected {exp:.3f}, side {d.x - x0:.4f}"))
    assert abs((d.y - y0) / exp - 1) < 0.10 and abs(d.x - x0) < 1e-6

    d = _airborne(quiet); w0 = d.yaw
    _fly(d, 2.0, yaw=750)
    T = 2.0 - quiet["cmd_delay_s"]; tau = quiet["tau_yaw_s"]
    exp = quiet["k_yaw"] * 0.5 * (T - tau * (1 - math.exp(-T / tau)))
    rows.append(("3 half yaw 2 s", f"turned {d.yaw - w0:.1f} deg, expected {exp:.1f}"))
    assert abs((d.yaw - w0) / exp - 1) < 0.02

    d = _airborne(base)
    z0 = d.z; d.step(0.45); z1 = d.z; d.step(3.0)
    rows.append(("4 link lost", f"z {z0:.2f} -> {z1:.2f} at 0.45 s -> {d.z:.2f} m, landed={d.landed}"))
    assert d.landed and d.z == 0 and abs(z1 - z0) < 0.05

    d = SimDrone(base, seed=3); got, ages = set(), []
    for _ in range(2000):
        d.step(0.01)
        c = d._newest()
        if c and c["n"] not in got:
            got.add(c["n"]); ages.append(d.t - c["t"])
    rate = len(got) / d.t
    f = d.frame("belly")
    rows.append(("5 frame timing", f"{rate:.1f} fps received, age on arrival {min(ages):.3f}-{max(ages):.3f} s"))
    assert abs(rate - 16) < 1.5 and min(ages) >= 0.08 - 1e-6 and f[0].shape == (480, 640) and d.t - f[1] >= 0.08 - 1e-6

    flat = dict(quiet, takeoff_h_m=1.0, complete_share=1.0)
    d = _airborne(flat); _fly(d, 2.0)

    def view(dx=0.0, dy=0.0, dyaw=0.0):
        d.x += dx; d.y += dy; d.yaw += dyaw; _fly(d, 0.2)
        return d.frame("belly")[0]

    tr = floor_track.FloorTracker(); h = d.z
    assert tr.set_reference(view()) >= 100
    r = tr.update(view(dx=0.10))
    rows.append(("6a move right 0.10 m", f"h {h:.2f} m: dx_px {r['dx_px']} (expect {-457 * 0.1 / h:.1f}), move_x_h "
                 f"{r['move_x_h']:+.3f} (expect {0.1 / h:+.3f}), inliers {r['inliers']}"))
    assert abs(r["dx_px"] + 457 * 0.1 / h) < 3 and abs(r["move_x_h"] - 0.1 / h) < 0.01
    r = tr.update(view(dx=-0.10, dy=0.10))
    rows.append(("6b move forward 0.10 m", f"dy_px {r['dy_px']} (expect {457 * 0.1 / h:+.1f}), move_y_h {r['move_y_h']:+.3f}"))
    assert abs(r["dy_px"] - 457 * 0.1 / h) < 3 and abs(r["move_y_h"] + 0.1 / h) < 0.01
    r = tr.update(view(dy=-0.10, dyaw=10))
    rows.append(("6c yaw +10 deg (cw)", f"tracker yaw_deg {r['yaw_deg']:+.1f}, rot_deg {r['rot_deg']:+.1f}"))
    assert abs(r["yaw_deg"] + 10) < 1

    mk = [{"id": 3, "x": 0.1, "y": 0.2, "yaw_deg": 30, "size_m": 0.2}]
    d = _airborne(flat, floor_markers=mk)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners, ids, _ = det.detectMarkers(d.frame("belly")[0])
    assert ids is not None and ids.ravel().tolist() == [3]
    mu, mv = corners[0][0].mean(0)
    eu, ev = 320 + 457 * (0.1 - d.x) / d.z, 240 - 457 * (0.2 - d.y) / d.z
    rows.append(("+ floor ArUco", f"id 3 at ({mu:.0f},{mv:.0f}) px, expect ({eu:.0f},{ev:.0f})"))
    assert math.hypot(mu - eu, mv - ev) < 3

    room = {"ball": (0.5, 2.0, 0.8, 0.15), "gate_marker": (7, -0.6, 2.0, 0.9, 0.0, 0.4), "person": lambda t: (0.0, 2.5)}
    d = _airborne(flat, room=room)
    gray = d.frame("front")[0]; bgr, tc = d.frame_color()
    _, ids, _ = det.detectMarkers(gray)
    red = (bgr[:, :, 2].astype(int) - bgr[:, :, 1] > 40)
    box = d.person_bbox(tc)
    assert ids is not None and 7 in ids.ravel() and red.sum() > 200 and box is not None
    rows.append(("+ front room", f"gate id 7 detected, ball {int(red.sum())} red px, person box {[int(v) for v in box]}"))

    d = _airborne(base, floor_markers=mk, room=room)

    def timing(camera, n=30):
        ms = []
        for _ in range(n):
            _fly(d, 0.1, pitch=600)
            d._cache.clear()
            t0 = time.perf_counter(); d.frame(camera); ms.append(1000 * (time.perf_counter() - t0))
        return np.median(ms), max(ms)
    b = timing("belly"); timing("front", 1); fr = timing("front")
    rows.append(("7 render time", f"belly median {b[0]:.1f} ms (max {b[1]:.1f}), front median {fr[0]:.1f} ms"))
    assert b[0] <= 15

    fit = load_params({"k_pitch": {"value": 2.0}, "drag_pitch": 2.0, "delay_pitch": 0.1, "tau_yaw": 0.2}, path=None)
    d = _airborne(dict(quiet, **{k: fit[k] for k in ("k_pitch", "drag_pitch", "delay_pitch", "tau_yaw_s")}))
    y0 = d.y; _fly(d, 1.0, pitch=1000)
    exp = 1.0 * (0.9 - (1 - math.exp(-1.8)) / 2)
    rows.append(("+ sysid_fit names", f"per-axis k/drag/delay: moved {d.y - y0:.3f} m, expected {exp:.3f}"))
    assert fit["tau_yaw_s"] == 0.2 and abs((d.y - y0) / exp - 1) < 0.02

    for name, text in rows:
        print(f"{name:26s} {text}")
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
