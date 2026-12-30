#!/usr/bin/env python3
"""demos.py - four front-camera demos for the GPS-free toy drone, tested in sim_drone.py only.

Purpose : Panorama (slow 360 deg + stitch), FollowFace, FindBall (red ball), GatePass (vertical ArUco).
          Each is a class with tick(now, frame_gray, frame_bgr, extra) -> (roll, pitch, throttle, yaw, flags)
          (sticks 0..1000, 500 centre; yaw > 500 = clockwise from above, pitch > 500 = forward), done, status.
          Every command passes through safety.Safety: target lost > 1 s -> centre, > 3 s -> land.
Inputs  : front camera frames (gray, BGR); extra = {"frame_t": capture time of the frame}.
Outputs : logs/sim_demos/panorama.jpg (and sweep/ panoramas), printed metrics. No drone or network I/O.
Run     : python3 demos.py --selftest      (nominal run of each demo, <= 3 min)
          python3 demos.py --sweep         (response k x {0.5,1,2}, delay {0.03,0.1} s, 2 seeds)
ASSUMED : f = 457 px, image centre (320,240), no distortion; face width 0.30 m (= sim disc; a real face
          is about 0.15 m); ball radius and gate marker size are the sim scene values.
Safety changes from safety.py defaults: VIDEO_STALE_S 0.5 (default 0.30 lands after 4 lost frames in a row,
          which happens in normal sim runs; each run records whether 0.30 would have tripped).
          GatePass flies blind once the marker leaves the view (about 0.45 m before the gate): that phase (<= BLIND_MAX_S) does not
          count as 'target lost'. Do not fly this without a clear space behind the gate.
Not testable in sim: real faces, real colours and lighting, motion blur, lens distortion, collisions.
"""
import argparse, math, os, sys, time
from multiprocessing import Pool

import cv2, numpy as np

import markers
import safety
import sim_drone

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "logs", "sim_demos")
F, CX, CY = 457.0, 320.0, 240.0             # ASSUMED
RATE_HZ = 28.0
IDLE = (500, 500, 500, 500, 0)
VIDEO_STALE_S = 0.5
BLIND_MAX_S = 4.0


def clip(v, lim):
    return max(-lim, min(lim, v))


def sticks(roll=0.0, pitch=0.0, thr=0.0, yaw=0.0):
    """Offsets from centre -> command tuple."""
    return tuple(int(round(500 + clip(v, 500))) for v in (roll, pitch, thr, yaw)) + (0,)


class AB:
    """Alpha-beta filter: smoothed value x and rate v from timed noisy measurements."""
    def __init__(self, alpha=0.4, beta=0.08):
        self.a, self.b, self.x, self.v, self.t = alpha, beta, None, 0.0, None

    def add(self, t, z):
        if self.x is None or t - self.t > 1.0:
            self.x, self.v, self.t = z, 0.0, t
            return self.x
        dt = max(t - self.t, 1e-3)
        pred = self.x + self.v * dt
        r = z - pred
        self.x, self.v, self.t = pred + self.a * r, self.v + self.b * r / dt, t
        return self.x


class Trim:
    """Small integrator: removes the steady offset a constant drift leaves in a P loop."""
    def __init__(self, gain, lim, window):
        self.g, self.lim, self.window, self.u, self.t = gain, lim, window, 0.0, None

    def add(self, t, err):
        dt = min(t - self.t, 0.2) if self.t is not None else 0.0
        self.t = t
        if abs(err) < self.window:
            self.u = clip(self.u + self.g * err * dt, self.lim)
        return self.u


class Demo:
    """Common part: one decision per new frame, Safety on every tick."""
    name = "demo"

    def __init__(self):
        self.safety = safety.Safety({"POSE_STALE_S": 1.0, "LOST_LAND_S": 2.0, "VIDEO_STALE_S": VIDEO_STALE_S})
        self.done, self.status = False, "start"
        self.frame_t, self.seen_t, self.cmd = None, None, IDLE
        self.landing, self.max_video_age, self._t0 = False, 0.0, None

    def tick(self, now, frame_gray, frame_bgr, extra):
        if self._t0 is None:
            self._t0 = now
            self.safety.takeoff(now)
        t = extra.get("frame_t")
        new = frame_gray is not None and t is not None and t != self.frame_t
        if new:
            self.frame_t = t
            self.cmd = self.control(now, t, frame_gray, frame_bgr)
        if self.frame_t is not None:
            self.max_video_age = max(self.max_video_age, now - self.frame_t)
        # before the first acquisition (searching) there is no target to lose
        pose_t = now if (self.seen_t is None or self.done or self.blind(now)) else self.seen_t
        v = self.safety.update(now, pose_t=pose_t, video_t=self.frame_t)
        if v.action == "land":
            self.landing, self.status = True, "LAND: " + v.reason
        out = safety.apply(v, IDLE if self.done else self.cmd)
        return out

    def blind(self, now):
        return False

    def control(self, now, t, gray, bgr):
        raise NotImplementedError

    def finalize(self):
        """Slow work after the flight loop (never inside tick: the drone lands after 0.5 s of silence)."""


# ------------------------------------------------------------------ 1 panorama
class Panorama(Demo):
    name = "panorama"
    TARGET_DPS, STEP_DEG, TOTAL_DEG = 22.0, 20.0, 372.0

    def __init__(self, path=os.path.join(OUT, "panorama.jpg")):
        super().__init__()
        self.path, self.frames, self.angles = path, [], []
        self.prev, self.angle, self.stick, self.prev_t, self.rate = None, 0.0, 30.0, None, 0.0
        self.width, self.method, self.n_bad = 0, "none", 0

    @staticmethod
    def rotation_deg(a, b):
        """Clockwise rotation between two frames from the horizontal image shift (deg), or None."""
        p0 = cv2.goodFeaturesToTrack(a, 150, 0.01, 8)
        if p0 is None or len(p0) < 8:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(31, 31), maxLevel=4)
        ok = st.ravel() == 1
        if ok.sum() < 8:
            return None
        d = np.arctan((p1[ok, 0, 0] - CX) / F) - np.arctan((p0[ok, 0, 0] - CX) / F)
        return -math.degrees(float(np.median(d)))

    def control(self, now, t, gray, bgr):
        if self.done:
            return IDLE
        if self.prev is None:
            self.prev, self.prev_t, self.seen_t = gray, t, now
            self.frames.append(bgr.copy()); self.angles.append(0.0)
        else:
            d = self.rotation_deg(self.prev, gray)
            if d is None:
                self.n_bad += 1
                return sticks()
            dt = max(t - self.prev_t, 1e-3)
            self.angle += d
            self.rate += min(1.0, dt / 0.4) * (d / dt - self.rate)
            self.prev, self.prev_t, self.seen_t = gray, t, now
            self.stick = max(20.0, min(250.0, self.stick + 1.5 * (self.TARGET_DPS - self.rate) * dt))
            if self.angle - self.angles[-1] >= self.STEP_DEG:
                self.frames.append(bgr.copy()); self.angles.append(self.angle)
        self.status = f"rotated {self.angle:.0f} deg, {len(self.frames)} frames"
        if self.angle >= self.TOTAL_DEG:
            self.done = True
            return IDLE
        return sticks(yaw=self.stick)

    def finalize(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        pano = None
        full = 2 * math.pi * F
        if len(self.frames) >= 2:
            cv2.setRNGSeed(0)
            try:
                st, img = cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch(self.frames)
                # a result much narrower than the swept angle means frames were silently dropped
                if st == cv2.Stitcher_OK and img.shape[1] >= 0.85 * F * math.radians(min(self.angle, 360)):
                    pano, self.method = img, "Stitcher"
                else:
                    self.stitcher_note = f"status {st}" + (f", width {img.shape[1]}" if st == 0 else "")
            except cv2.error as e:
                self.stitcher_note = "cv2.error " + str(e).splitlines()[0][:80]
            if pano is None:
                pano, self.method = self.cylindrical(), "cylindrical+shift"
        if pano is not None:
            self.width = pano.shape[1]
            cv2.imwrite(self.path, pano)
        self.full_width = full

    def cylindrical(self):
        """Fallback: warp to a cylinder, chain horizontal/vertical shifts, feather-blend."""
        h, w = self.frames[0].shape[:2]
        th = (np.arange(w) - CX) / F                       # output column -> angle
        half = math.atan(CX / F)
        th = np.linspace(-half, half, int(2 * half * F))
        xs = (F * np.tan(th) + CX).astype(np.float32)
        ys = np.arange(h, dtype=np.float32) - CY
        mx = np.repeat(xs[None, :], h, 0)
        my = (ys[:, None] / np.cos(th)[None, :] + CY).astype(np.float32)
        warped = [cv2.remap(f, mx, my, cv2.INTER_LINEAR) for f in self.frames]
        ww = mx.shape[1]
        pos = [(0.0, 0.0)]
        for i in range(1, len(warped)):
            guess = F * math.radians(self.angles[i] - self.angles[i - 1])
            a = cv2.cvtColor(warped[i - 1], cv2.COLOR_BGR2GRAY)
            b = cv2.cvtColor(warped[i], cv2.COLOR_BGR2GRAY)
            g = int(round(guess))
            x0, tw = g + 20, max(40, min(200, ww - g - 60))
            tpl = b[60:h - 60, 20:20 + tw]
            lo = max(0, x0 - 40)
            res = cv2.matchTemplate(a[30:h - 30, lo:lo + tw + 80], tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            dx, dy = (lo + loc[0] - 20, loc[1] - 30) if score > 0.3 else (guess, 0)
            pos.append((pos[-1][0] + dx, pos[-1][1] + dy))
        px = np.array([p[0] for p in pos]); py = np.array([p[1] for p in pos])
        px -= px.min(); py -= py.min()
        out = np.zeros((h + int(py.max()) + 1, ww + int(px.max()) + 1, 3), np.float32)
        acc = np.zeros(out.shape[:2], np.float32)
        feather = np.minimum(np.arange(1, ww + 1), np.arange(ww, 0, -1)).astype(np.float32)
        for img, x, y in zip(warped, px, py):
            x, y = int(x), int(y)
            wgt = np.repeat(feather[None, :], h, 0) * (img.sum(2) > 0)
            out[y:y + h, x:x + ww] += img * wgt[..., None]
            acc[y:y + h, x:x + ww] += wgt
        return (out / np.maximum(acc, 1e-6)[..., None]).astype(np.uint8)


# ------------------------------------------------------------------ 2 follow face
YUNET = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")


class FaceDetector:
    """detector(frame) -> (x0, y0, x1, y1) of the largest frontal face, or None.
    Backends: YuNet if its model file is at models/, else OpenCV Haar (OpenCV < 5 only), else none:
    OpenCV 5.x has no CascadeClassifier, so without the model file kind == "unavailable"."""
    def __init__(self):
        self.kind, self.c = "unavailable", None
        if os.path.exists(YUNET):
            self.kind, self.c = "yunet", cv2.FaceDetectorYN_create(YUNET, "", (640, 480))
        elif hasattr(cv2, "CascadeClassifier"):
            xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.exists(xml):
                self.kind, self.c = "haar", cv2.CascadeClassifier(xml)

    def __call__(self, frame):
        if self.kind == "yunet":
            _, r = self.c.detect(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame)
        elif self.kind == "haar":
            r = self.c.detectMultiScale(frame, 1.1, 5, minSize=(30, 30))
        else:
            return None
        if r is None or len(r) == 0:
            return None
        x, y, w, h = max(r, key=lambda b: b[2] * b[3])[:4]
        return float(x), float(y), float(x + w), float(y + h)


class MarkerTarget:
    """Follow-me without a face model: a printed/hand-drawn ArUco marker (markers.py sheet) held at
    chest height. detector(frame) -> box of marker `marker_id`, scaled so FollowFace's distance
    formula (F * FACE_M / size) holds: the box is enlarged by FACE_M / size_m."""
    def __init__(self, marker_id=1, size_m=0.15):
        self.id, self.size_m = marker_id, size_m
        d = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        self.d = d; self.kind = "aruco"

    def __call__(self, frame):
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.d.detectMarkers(g)
        if ids is None:
            return None
        for c, i in zip(corners, ids.ravel()):
            if i == self.id:
                c = c.reshape(4, 2); cx, cy = c.mean(0)
                half = 0.5 * max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) * FollowFace.FACE_M / self.size_m
                return float(cx - half), float(cy - half), float(cx + half), float(cy + half)
        return None


class SimFace:
    """Stand-in detector for the sim: truth box of the captured frame + uniform noise, random misses."""
    def __init__(self, sim, seed=0, noise_px=5.0, miss=0.2):
        self.sim, self.rng, self.noise, self.miss, self.frame_t = sim, np.random.default_rng(seed + 99), noise_px, miss, 0.0

    def __call__(self, frame):
        box = self.sim.person_bbox(self.frame_t)
        if self.rng.random() < self.miss or box is None:
            return None
        return tuple(np.array(box) + self.rng.uniform(-self.noise, self.noise, 4))


class FollowFace(Demo):
    name = "follow"
    FACE_M, DIST_M, MIN_M = 0.30, 2.0, 1.5

    def __init__(self, detector=None):
        super().__init__()
        self.det = detector or FaceDetector()
        self.z, self.b, self.ey = AB(0.3, 0.05), AB(0.6, 0.15), AB(0.5, 0.1)
        self.trim = Trim(20, 50, 0.6)

    def control(self, now, t, gray, bgr):
        if hasattr(self.det, "frame_t"):
            self.det.frame_t = t
        box = self.det(gray)
        if box is None:
            # short gaps: keep the last command; longer gaps: centre
            return self.cmd if self.seen_t is not None and now - self.seen_t < 0.35 else sticks()
        self.seen_t = now
        x0, y0, x1, y1 = box
        size = max(x1 - x0, y1 - y0, 1.0)                  # larger side: less affected by edge clipping
        dist = self.z.add(t, F * self.FACE_M / size)
        bear = self.b.add(t, math.degrees(math.atan(((x0 + x1) / 2 - CX) / F)))
        ey = self.ey.add(t, ((y0 + y1) / 2 - CY) / F)
        yaw = clip(4.0 * bear, 150)
        thr = clip(-250 * ey * dist, 200)
        trim = self.trim.add(t, dist - self.DIST_M)
        pitch = clip(90 * (dist - self.DIST_M) + 110 * self.z.v + trim, 130)
        if dist < self.MIN_M + 0.15:                       # keep-out: box too wide -> back away
            pitch = -120
        self.status = f"dist {dist:.2f} m, bearing {bear:.0f} deg"
        return sticks(pitch=pitch, thr=thr, yaw=yaw)


# ------------------------------------------------------------------ 3 find ball
def red_ball(bgr):
    """(u, v, radius_px, clipped) of the largest red blob, or None."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 120, 50), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 50), (180, 255, 255))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 60:
        return None
    (u, v), r = cv2.minEnclosingCircle(c)
    x, y, w, h = cv2.boundingRect(c)
    return u, v, r, x <= 1 or y <= 1 or x + w >= 639 or y + h >= 479


class FindBall(Demo):
    name = "findball"
    STOP_M, SEARCH_S = 1.0, 45.0

    def __init__(self, ball_radius_m=0.15):
        super().__init__()
        self.R = ball_radius_m
        self.z, self.b, self.ey = AB(0.4, 0.07), AB(0.6, 0.15), AB(0.5, 0.1)
        self.good_since, self.dist = None, None
        self.trim = Trim(25, 60, 0.7)

    def control(self, now, t, gray, bgr):
        if self.done:
            return IDLE
        found = red_ball(bgr)
        if found is None:
            if self.seen_t is None:
                if now - self._t0 > self.SEARCH_S:
                    self.done, self.status = True, "not found"
                    return IDLE
                self.status = "searching"
                return sticks(yaw=100)
            return sticks()                                # lost after acquisition: Safety takes over
        self.seen_t = now
        u, v, r, clipped = found
        dist = self.z.add(t, F * self.R / r) if not clipped or self.z.x is None else self.z.x
        bear = self.b.add(t, math.degrees(math.atan((u - CX) / F)))
        ey = self.ey.add(t, (v - CY) / F)
        self.dist = dist
        yaw = clip(4.0 * bear, 120)
        thr = clip(-300 * ey * dist, 180)
        if abs(bear) < 15:
            pitch = clip(90 * (dist - self.STOP_M) + 110 * self.z.v + self.trim.add(t, dist - self.STOP_M), 110)
        else:
            pitch = clip(110 * self.z.v, 60)
        ok = abs(dist - self.STOP_M) < 0.12 and abs(bear) < 12 and abs(ey) < 0.1 and abs(self.z.v) < 0.15
        self.good_since = (self.good_since or now) if ok else None
        self.status = f"ball {dist:.2f} m, bearing {bear:.0f} deg"
        if self.good_since and now - self.good_since > 1.0:
            self.done, self.status = True, f"arrived, estimated {dist:.2f} m"
            return IDLE
        return sticks(pitch=pitch, thr=thr, yaw=yaw)


# ------------------------------------------------------------------ 4 gate pass
class GatePass(Demo):
    name = "gate"
    FRONT_M, PAST_M, PUSH = 1.0, 1.5, 100.0

    def __init__(self, marker_id=7, size_m=0.4):
        super().__init__()
        self.id, self.size = marker_id, size_m
        self.fx, self.fy, self.fz = AB(0.3, 0.05), AB(0.35, 0.06), AB(0.4, 0.08)
        self.b = AB(0.6, 0.15)
        self.phase, self.good_since, self.t_end = "align", None, None
        self.trim, self.last_t = 0.0, None
        self.ztrim = Trim(15, 40, 0.35)

    def blind(self, now):
        return self.phase == "pass"

    def tick(self, now, frame_gray, frame_bgr, extra):
        if self.phase == "pass" and now >= self.t_end and not self.done:
            self.done, self.status, self.cmd = True, "passed (by dead reckoning)", IDLE
        return super().tick(now, frame_gray, frame_bgr, extra)

    def control(self, now, t, gray, bgr):
        if self.done:
            return IDLE
        if self.phase == "pass":
            return sticks(roll=self.trim, pitch=self.PUSH)
        d = next((d for d in markers.detect(gray, size_m=self.size) if d["id"] == self.id), None)
        if d is None:
            if self.seen_t is None:
                return sticks(yaw=80)                      # search
            if self.phase == "approach" and self.fz.x < 0.9:      # marker too close to see: finish blind
                # ASSUMED drag 1/s. Full speed vinf comes from the distance covered since the approach
                # began (calibrates the unknown response); distance incl. the final coast = vinf*tt + v0
                tau = max(t - self.t_approach, 0.3)
                shape = tau - (1 - math.exp(-tau))
                vinf = max(0.25, min(1.8, (self.z_approach - self.raw_z) / shape))
                v0 = vinf * (1 - math.exp(-tau))
                tt = max(0.0, min((self.raw_z + self.PAST_M - v0) / vinf, BLIND_MAX_S))
                self.phase, self.status, self.t_end = "pass", "passing", now + tt
                return sticks(roll=self.trim, pitch=self.PUSH)
            if self.phase == "align" and self.fz.x < 0.85:    # drifted too close: back off to see it again
                return sticks(pitch=-60)
            return sticks()
        self.seen_t = now
        R = cv2.Rodrigues(d["rvec"])[0]
        cx, cy, cz = -R.T @ d["tvec"]                      # camera in the gate frame: right, up, out
        x, y, z = self.fx.add(t, cx), self.fy.add(t, cy), self.fz.add(t, cz)
        self.raw_z = cz
        bear = self.b.add(t, math.degrees(math.atan(d["tvec"][0] / d["tvec"][2])))
        yaw = clip(4.0 * bear, 100)
        dt = min(t - self.last_t, 0.2) if self.last_t is not None else 0.0
        self.last_t = t
        if abs(x) < 0.3:                                   # integral trim against a steady sideways drift
            self.trim = clip(self.trim - 50 * x * dt, 60)
        roll = clip(-150 * x - 170 * self.fx.v + self.trim, 110)
        thr = clip(-350 * y - 100 * self.fy.v, 180)
        if self.phase == "approach":                       # keep steering on the marker while moving in
            self.status = f"approach x {x:+.2f} y {y:+.2f} z {z:.2f}"
            # heading is frozen (aligned while x ~ 0); yawing after the marker would bend the path
            if abs(x) > 0.13 and z > 0.65:                 # off line while still far: realign first
                self.phase, self.good_since = "align", None
            push = self.PUSH * max(0.3, 1 - abs(x) / 0.15)    # slow down while off line
            return sticks(roll=roll, pitch=push, thr=thr)
        pitch = clip(90 * (z - self.FRONT_M) + 110 * self.fz.v + self.ztrim.u, 90)
        if abs(self.fz.v) < 0.1:                            # integrate only when settled, else it overshoots
            self.ztrim.add(t, z - self.FRONT_M)
        ok = (abs(x) < 0.09 and abs(y) < 0.07 and abs(z - self.FRONT_M) < 0.15 and abs(bear) < 5
              and abs(self.fx.v) < 0.1 and abs(self.fz.v) < 0.15)
        self.good_since = (self.good_since or now) if ok else None
        self.status = f"align x {x:+.2f} y {y:+.2f} z {z:.2f}"
        if self.good_since and now - self.good_since > 0.6:
            self.phase, self.t_approach, self.z_approach = "approach", t, cz
        return sticks(roll=roll, pitch=pitch, thr=thr, yaw=yaw)


# ------------------------------------------------------------------ runner
def run_demo(sim, demo, seconds, probe=None):
    """Take off, run demo.tick at 28 Hz on the frames as the sim delivers them. Returns the truth log."""
    dt = 1.0 / RATE_HZ
    if sim.landed:
        for i in range(int(3.0 * RATE_HZ)):
            sim.send(*IDLE[:4], flags=0x01 if i < 10 else 0)
            sim.step(dt)
    log, t_done, t0 = [], None, sim.t
    while sim.t - t0 < seconds:
        g, c = sim.frame("front"), sim.frame_color()
        extra = {"frame_t": g[1] if g else None}
        cmd = demo.tick(sim.t, g[0] if g else None, c[0] if c else None, extra)
        sim.send(*cmd[:4], flags=cmd[4])
        sim.step(dt)
        log.append(dict(sim.truth(), t=sim.t, probe=probe() if probe else None))
        if demo.landing:
            break
        if demo.done:
            t_done = t_done or sim.t
            if sim.t - t_done > 1.0:                       # coast 1 s so the final state is settled
                break
    demo.finalize()
    return log


# ------------------------------------------------------------------ scenarios and metrics
def params(kf, delay):
    base = sim_drone.load_params()
    p = {k: base[k] * kf for k in ("k_roll", "k_pitch", "k_yaw", "k_z")}
    p["cmd_delay_s"] = delay
    return p


def common(demo, log):
    return {"landed_by_safety": demo.landing, "stale030": demo.max_video_age > 0.30, "status": demo.status,
            "secs": log[-1]["t"] - log[0]["t"]}


def test_panorama(kf, delay, seed, path):
    sim = sim_drone.SimDrone(params(kf, delay), seed=seed)
    demo = Panorama(path)
    log = run_demo(sim, demo, 70)
    true = log[-1]["yaw"] - log[0]["yaw"]
    # true angle at the last estimate (before the coast), so coasting is not counted as estimator error
    at = [r["yaw"] for r in log if r["t"] <= (demo.prev_t or 0)]
    true_est = (at[-1] - log[0]["yaw"]) if at else true
    rates = [(b["yaw"] - a["yaw"]) / (b["t"] - a["t"]) for a, b in zip(log, log[1:])]
    drift = max(math.hypot(r["x"] - log[0]["x"], r["y"] - log[0]["y"]) for r in log)
    m = {"est": demo.angle, "true": true_est, "width": demo.width, "method": demo.method, "drift": drift,
         "max_rate": max(rates), "nframes": len(demo.frames), "note": getattr(demo, "stitcher_note", "")}
    m["ok"] = bool(demo.done and not demo.landing and abs(demo.angle - true_est) < 36
                   and demo.width > 0.85 * 2 * math.pi * F and m["max_rate"] <= 35)
    return dict(m, **common(demo, log))


def walk(seed):
    ph = seed * 1.7
    return lambda t: (0.9 * math.sin(2 * math.pi * t / 22 + ph), 2.1 + 0.4 * math.sin(2 * math.pi * t / 17 + ph))


def test_follow(kf, delay, seed, path=None):
    person = walk(seed)
    sim = sim_drone.SimDrone(params(kf, delay), seed=seed, room={"person": person})
    demo = FollowFace(SimFace(sim, seed))
    log = run_demo(sim, demo, 45, probe=lambda: sim.person_bbox(sim.t))   # must be read during the flight
    errs, cen, dmin, lost = [], [], 9.0, 0
    for r in log:
        px, py = person(r["t"])
        d = math.hypot(px - r["x"], py - r["y"])
        dmin = min(dmin, d)
        if r["t"] - log[0]["t"] < 8:
            continue
        errs.append(abs(d - FollowFace.DIST_M))
        box = r["probe"]
        if box is None:
            lost += 1
        else:
            cen.append(math.hypot((box[0] + box[2]) / 2 - CX, (box[1] + box[3]) / 2 - CY))
    m = {"dist_err": float(np.mean(errs)) if errs else 9.0, "centre_px": float(np.mean(cen)) if cen else 999.0,
         "min_dist": dmin, "out_of_view": lost / max(len(errs), 1)}
    m["ok"] = bool(not demo.landing and m["dist_err"] < 0.35 and m["centre_px"] < 90 and dmin >= 1.45
                   and m["out_of_view"] < 0.05)
    return dict(m, **common(demo, log))


def ball_room(seed, kf):
    rng = np.random.default_rng(1000 + seed)
    bearing = math.radians(rng.uniform(60, 300))           # not in view at the start
    d = rng.uniform(2.0, 2.3)
    return (d * math.sin(bearing), d * math.cos(bearing), rng.uniform(0.5, 1.2), 0.15)


def test_findball(kf, delay, seed, path=None):
    ball = ball_room(seed, kf)
    sim = sim_drone.SimDrone(params(kf, delay), seed=seed, room={"ball": ball, "boxes": []})
    demo = FindBall(ball[3])
    log = run_demo(sim, demo, 70)
    end = log[-1]
    d = math.sqrt((ball[0] - end["x"]) ** 2 + (ball[1] - end["y"]) ** 2 + (ball[2] - end["z"]) ** 2)
    m = {"final_err": abs(d - FindBall.STOP_M), "final_dist": d}
    m["ok"] = bool(demo.done and demo.status.startswith("arrived") and not demo.landing and m["final_err"] < 0.25)
    return dict(m, **common(demo, log))


def test_gate(kf, delay, seed, path=None):
    rng = np.random.default_rng(2000 + seed)
    gx, gy, gz, gyaw = rng.uniform(-0.3, 0.3), rng.uniform(1.3, 1.5), rng.uniform(0.7, 1.1), rng.uniform(-8, 8)
    sim = sim_drone.SimDrone(params(kf, delay), seed=seed, room={"gate_marker": (7, gx, gy, gz, gyaw, 0.4), "boxes": []})
    demo = GatePass(7, 0.4)
    log = run_demo(sim, demo, 60)
    a = math.radians(gyaw)
    right, fwd = np.array([math.cos(a), -math.sin(a)]), np.array([math.sin(a), math.cos(a)])
    cross, prev, past = None, None, -9.0
    for r in log:
        q = np.array([r["x"] - gx, r["y"] - gy])
        cur = (q @ fwd, q @ right, r["z"] - gz)
        if prev is not None and prev[0] < 0 <= cur[0] and cross is None:
            w = -prev[0] / (cur[0] - prev[0])
            cross = (prev[1] + w * (cur[1] - prev[1]), prev[2] + w * (cur[2] - prev[2]))
        prev, past = cur, max(past, cur[0])
    m = {"cross_x": abs(cross[0]) if cross else 9.0, "cross_z": abs(cross[1]) if cross else 9.0, "past_m": past}
    m["ok"] = bool(cross and m["cross_x"] <= 0.15 and m["cross_z"] <= 0.15 and not demo.landing)
    return dict(m, **common(demo, log))


TESTS = {"panorama": test_panorama, "follow": test_follow, "findball": test_findball, "gate": test_gate}


def job(args):
    name, kf, delay, seed = args
    cv2.setNumThreads(1)
    path = os.path.join(OUT, "sweep", f"panorama_k{kf:g}_d{delay:g}_s{seed}.jpg")
    t0 = time.time()
    m = TESTS[name](kf, delay, seed, path)
    return dict(m, name=name, kf=kf, delay=delay, seed=seed, wall=time.time() - t0)


def fmt(m):
    head = f"{m['name']:8s} k x{m['kf']:<3g} delay {m['delay']:<4g} seed {m['seed']} {'OK  ' if m['ok'] else 'FAIL'} "
    if m["name"] == "panorama":
        body = (f"rot est {m['est']:.0f} true {m['true']:.0f} deg, width {m['width']} px ({m['method']}), "
                f"max rate {m['max_rate']:.0f} deg/s, drift {m['drift']:.2f} m {m['note']}")
    elif m["name"] == "follow":
        body = (f"dist err {m['dist_err']:.2f} m, centre err {m['centre_px']:.0f} px, min dist {m['min_dist']:.2f} m, "
                f"out of view {100 * m['out_of_view']:.0f}%")
    elif m["name"] == "findball":
        body = f"final dist {m['final_dist']:.2f} m (err {m['final_err']:.2f}), t {m['secs']:.0f} s"
    else:
        body = f"crossing off x {m['cross_x']:.2f} z {m['cross_z']:.2f} m, {m['past_m']:.2f} m past"
    if m["landed_by_safety"]:
        body += f" [{m['status']}]"
    return head + body + (" (0.30 s video limit would have landed)" if m["stale030"] else "")


def face_on_sim():
    det, hit, n = FaceDetector(), 0, 0
    if det.kind == "unavailable":
        return det.kind, 0, 0
    for dist in (1.5, 2.0, 2.5):
        for seed in (0, 1):
            sim = sim_drone.SimDrone(seed=seed, room={"person": lambda t, d=dist: (0.0, d), "boxes": []})
            sim.landed, sim.z = False, 1.6                 # camera at face height, static view
            sim._mode = "fly"
            for _ in range(10):
                sim.send(*IDLE[:4]); sim.step(0.05)
                f = sim.frame("front")
                if f:
                    n += 1; hit += det(f[0]) is not None
    return det.kind, hit, n


def selftest():
    t0, ok = time.time(), True
    for name in TESTS:
        path = os.path.join(OUT, "panorama.jpg")
        m = TESTS[name](1.0, 0.05, 0, path)
        m.update(name=name, kf=1.0, delay=0.05, seed=0)
        ok &= m["ok"]
        print(fmt(m), flush=True)
    kind, hit, n = face_on_sim()
    print(f"face detector: {kind}; detections on sim frames {hit}/{n}" if n else
          "face detector: unavailable (OpenCV 5 has no Haar, no YuNet model on disk); real-face path NOT run")
    # safety chain: target vanishes -> centre after 1 s, land after 3 s
    d, box, times = FollowFace(lambda f: None), np.zeros((480, 640), np.uint8), {}
    d.det = lambda f: (300.0, 220.0, 340.0, 260.0) if d.frame_t < 1.0 else None
    for i in range(int(6 * RATE_HZ)):
        now = i / RATE_HZ
        d.tick(now, box, None, {"frame_t": now})
        a = d.safety.update(now, pose_t=d.seen_t, video_t=now).action
        times.setdefault(a, now - d.seen_t)
    print(f"lost target: centre after {times.get('centre', -1):.2f} s, land after {times.get('land', -1):.2f} s")
    ok &= 0.99 <= times.get("centre", 0) <= 1.15 and 2.95 <= times.get("land", 0) <= 3.2
    print(f"SELFTEST {'OK' if ok else 'FAIL'} in {time.time() - t0:.0f} s; panorama: {os.path.join(OUT, 'panorama.jpg')}")
    return ok


def sweep(workers, only):
    jobs = [(n, k, d, s) for n in TESTS if not only or n in only
            for k in (0.5, 1.0, 2.0) for d in (0.03, 0.1) for s in (0, 1)]
    os.makedirs(os.path.join(OUT, "sweep"), exist_ok=True)
    t0 = time.time()
    with Pool(workers) as pool:
        res = []
        for m in pool.imap(job, jobs):
            res.append(m)
            print(fmt(m), flush=True)
    print(f"\n--- summary ({time.time() - t0:.0f} s) ---")
    keys = {"panorama": ("est", "true", "width", "max_rate", "drift"), "follow": ("dist_err", "centre_px", "min_dist"),
            "findball": ("final_err", "secs"), "gate": ("cross_x", "cross_z", "past_m")}
    for n in TESTS:
        r = [m for m in res if m["name"] == n]
        if not r:
            continue
        stats = ", ".join(f"{k} med {np.median([m[k] for m in r]):.2f} [{min(m[k] for m in r):.2f}..{max(m[k] for m in r):.2f}]"
                          for k in keys[n])
        byk = " ".join(f"k x{k:g}:{sum(m['ok'] for m in r if m['kf'] == k)}/4" for k in (0.5, 1.0, 2.0))
        print(f"{n:8s} success {sum(m['ok'] for m in r)}/{len(r)} ({byk}); safety landings "
              f"{sum(m['landed_by_safety'] for m in r)}; 0.30 s video limit would trip {sum(m['stale030'] for m in r)}; {stats}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--only", nargs="*", choices=list(TESTS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.sweep:
        sweep(a.workers, a.only)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
