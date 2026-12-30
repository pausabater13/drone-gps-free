#!/usr/bin/env python3
"""floor_track.py - markerless position from the belly camera: compare each frame with a reference floor image.

Purpose : GPS-free position hold without markers. At "hold here" the current belly-camera frame
          becomes the reference; every new frame is matched to it (ORB features + RANSAC
          similarity fit), giving the image shift (px), rotation (deg) and scale of the floor.
          Shift x height / focal length = drone drift; rotation = yaw drift; scale = height change.
          Matching against a fixed reference (not frame to frame) means no slow drift while the
          reference floor patch stays in view.
Inputs  : grayscale frames (numpy uint8), any size; processed at 320 px width.
Outputs : dict dx_px, dy_px (in 640x480 pixels, + = floor moved right/down in the image),
          rot_deg, scale, inliers, matches; None when the floor cannot be matched (too little
          texture, too far from the reference).
Tilt    : the drone sends no attitude, so tilt is measured from the image itself. For a flat floor
          the reference and current views are related by a homography H = K (R + t n^T / h) K^-1;
          decomposing H separates the camera rotation R (roll, pitch, yaw) from the translation
          t / h (drift in units of height h). Needs the focal length f (px): F_PX is ASSUMED from a
          70-degree horizontal field of view (f = 320 / tan 35 deg = 457 px at 640x480) until it
          is measured (sliding test: f = px per cm x height in cm). Principal point assumed at the
          centre, lens distortion ignored (both unverified).
Unknown : the real focal length and distortion of the belly camera.
Run     : python3 floor_track.py --selftest
"""
import math, sys
import cv2, numpy as np

W = 320                                   # processing width (640x480 frames -> 320x240)
def _calibrated_f(camera, default):
    """Focal length from cam_calib.py's calib/camera_<camera>.json when it exists (M), else the assumed value."""
    import json as _j, os as _o
    p = _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "calib", f"camera_{camera}.json")
    try:
        v = _j.load(open(p))["f_px"]; return float(v["value"] if isinstance(v, dict) else v)
    except (OSError, KeyError, ValueError, TypeError):
        return default


F_PX = 457.0                              # ASSUMED focal length in 640-px units (70 deg HFOV), see header
F_PX = _calibrated_f("belly", F_PX)     # measured value replaces the assumption once calibrated


class FloorTracker:
    def __init__(self, nfeat=600):
        self.orb = cv2.ORB_create(nfeatures=nfeat, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ref = None

    def _prep(self, gray):
        k = W / gray.shape[1]
        g = cv2.resize(gray, (W, int(round(gray.shape[0] * k)))) if k != 1 else gray
        g = cv2.equalizeHist(g)                      # dim belly camera: stretch contrast
        kp, des = self.orb.detectAndCompute(g, None)
        return kp, des, 1 / k

    def set_reference(self, gray):
        kp, des, s = self._prep(gray)
        self.ref = (kp, des, s) if des is not None and len(kp) >= 30 else None
        return 0 if self.ref is None else len(kp)

    def update(self, gray):
        if self.ref is None:
            return None
        kp, des, s = self._prep(gray)
        rkp, rdes, _ = self.ref
        if des is None or len(kp) < 20:
            return None
        pairs = self.bf.knnMatch(rdes, des, k=2)
        good = [m for m, *n in pairs if n and m.distance < 0.8 * n[0].distance]
        if len(good) < 12:
            return None
        a = np.float32([rkp[m.queryIdx].pt for m in good])
        b = np.float32([kp[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None or inl is None or inl.sum() < 10:
            return None
        tilt = self._decompose(a * s, b * s)
        sc = math.hypot(M[0, 0], M[1, 0]); rot = math.degrees(math.atan2(M[1, 0], M[0, 0]))
        # shift of the image centre (where the reference centre went), in 640-px units
        cx, cy = W / 2, (W * 3 / 4) / 2
        nx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]; ny = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
        return {"dx_px": round((nx - cx) * s, 1), "dy_px": round((ny - cy) * s, 1), "rot_deg": round(rot, 2),
                "scale": round(sc, 3), "inliers": int(inl.sum()), "matches": len(good), **tilt}

    @staticmethod
    def _decompose(a, b, f=None, size=(640, 480)):
        """a, b: matched points (640-px units) in reference and current frame. Returns camera
        rotation (deg) and drift in units of height, from the floor homography."""
        f = f or F_PX
        H, m = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
        if H is None:
            return {}
        K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
        # Planar pose with the floor normal fixed to the reference camera axis (n = e3, i.e. the
        # reference frame is taken roughly level). Then K^-1 H K = lam (R + t e3^T): columns 1-2
        # give R, column 3 gives t. Unique and well conditioned near the identity, unlike the
        # general 4-solution decomposition (which blew up on a still camera).
        A = np.linalg.inv(K) @ H @ K
        lam = (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1])) / 2
        if lam <= 0:
            return {}
        r1, r2 = A[:, 0] / lam, A[:, 1] / lam
        U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
        R = U @ Vt
        if np.linalg.det(R) < 0:
            return {}
        t = A[:, 2] / lam - R[:, 2]
        # R maps reference-camera coords to current-camera coords; small-angle Euler (x right, y down, z forward)
        roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))      # about x
        pitch = math.degrees(-math.asin(max(-1, min(1, R[2, 0]))))  # about y
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))       # about z (camera axis)
        # camera displacement in reference-camera frame, in units of the reference height
        c = -R.T @ t
        if not np.all(np.isfinite(c)) or np.abs(c).max() > 1.0:
            return {}
        return {"tilt_x_deg": round(roll, 2), "tilt_y_deg": round(pitch, 2), "yaw_deg": round(yaw, 2),
                "move_x_h": round(float(c[0]), 4), "move_y_h": round(float(c[1]), 4), "move_z_h": round(float(c[2]), 4),
                "h_inliers": int(m.sum()) if m is not None else 0}


# Plausibility gate (D): a real axis test showed a fast hand
# move dropping inliers to 23; the old code accepted a +100 cm jump and re-anchored on that bad frame, and the
# height collapsed 50 -> 0.1 cm. Thresholds are design choices (D), to be tuned on flight logs.
GOOD_INLIERS = 28          # fewer = frame rejected
MAX_TILT_DEG = 35.0        # sanity bound only: beyond this the homography is usually garbage (sim k=3 tilts >15)
MAX_DZ_H = 0.4             # height change vs reference, in units of h
MAX_JUMP_H = 0.25          # per-frame position jump, in units of h (12.5 cm/frame at 50 cm = 3 m/s at 25 fps)
REANCHOR_INLIERS = 50      # re-anchor early, while the frame is still good (80: too many re-anchors, h drift)
REANCHOR_SHIFT_H = 0.25
H_LEAK = 0.8               # on re-anchor h_ref = h0 + H_LEAK (h - h0): the E88 holds altitude (baro), so a
                           # small pull toward the Hold height stops scale errors compounding (sim: h 83 -> 167 cm)
LOST_RECOVER_FRAMES = 6    # ~0.25 s lost (safety lands after 1 s): re-anchor on a textured frame, keep the last good pose
H_CLAMP = (0.5, 2.0)       # h_ref stays within this factor of the Hold height


class PoseKeeper:
    """Pose relative to Hold from a FloorTracker, shared by drone_video.worker and missions.FloorPose.
    step(gray) -> (pose dict or None, reason). Rejected frames keep the last good pose (lost=True).
    sign=-1 is the verified re-anchor rotation (sign=+1 = the old bug, kept for missions.reanchor_check)."""
    def __init__(self, tr, h0_cm=80.0, sign=-1):
        self.tr, self.sign = tr, sign
        self.reset(h0_cm)

    def reset(self, h0_cm):
        self.h0, self.off, self.h_ref = h0_cm, [0.0, 0.0, 0.0], h0_cm
        self.last, self.n_lost, self.reanchors, self.relocs, self.rejects = None, 0, 0, 0, {}

    def _reject(self, g, why):
        self.n_lost += 1; self.rejects[why] = self.rejects.get(why, 0) + 1
        if self.last and self.n_lost >= LOST_RECOVER_FRAMES and self.tr.set_reference(g) >= 150:
            L = self.last                            # reference patch gone: restart from the last good pose
            self.off, self.h_ref = [L["x_cm"], L["y_cm"], L["yaw_deg"]], L["h_cm"]
            self.n_lost = 0; self.relocs += 1
        return None, why

    def step(self, g):
        r = self.tr.update(g)
        if not (r and "move_x_h" in r):
            return self._reject(g, "nomatch")
        r = {k: float(v) for k, v in r.items()}
        yaw0 = self.sign * math.radians(self.off[2])
        mx, my = r["move_x_h"] * self.h_ref, r["move_y_h"] * self.h_ref
        x = self.off[0] + mx * math.cos(yaw0) - my * math.sin(yaw0)
        y = self.off[1] + mx * math.sin(yaw0) + my * math.cos(yaw0)
        lim = MAX_JUMP_H * self.h_ref * (1 + min(self.n_lost, 4))
        if r.get("inliers", 0) < GOOD_INLIERS:
            return self._reject(g, "inliers")
        if max(abs(r["tilt_x_deg"]), abs(r["tilt_y_deg"])) > MAX_TILT_DEG:
            return self._reject(g, "tilt")
        if abs(r["move_z_h"]) > MAX_DZ_H:
            return self._reject(g, "height")
        if self.last and math.hypot(x - self.last["x_cm"], y - self.last["y_cm"]) > lim:
            return self._reject(g, "jump")
        h = min(max(self.h_ref * (1 - r["move_z_h"]), H_CLAMP[0] * self.h0), H_CLAMP[1] * self.h0)
        pose = {"x_cm": round(x, 1), "y_cm": round(y, 1), "h_cm": round(h, 1),
                "yaw_deg": round(self.off[2] + r["yaw_deg"], 1),
                "tilt_x_deg": r["tilt_x_deg"], "tilt_y_deg": r["tilt_y_deg"]}
        self.last, self.n_lost = pose, 0
        if r["inliers"] < REANCHOR_INLIERS or math.hypot(r["move_x_h"], r["move_y_h"]) > REANCHOR_SHIFT_H:
            if self.tr.set_reference(g) >= 60:
                self.off, self.h_ref = [x, y, pose["yaw_deg"]], self.h0 + H_LEAK * (h - self.h0); self.reanchors += 1
        return pose, r


def selftest():
    rng = np.random.default_rng(1)
    base = (rng.random((600, 800)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 2)               # smooth random texture
    base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX)
    def view(x, y, ang=0.0):
        M = cv2.getRotationMatrix2D((400, 300), ang, 1.0); M[:, 2] += (x, y)
        return cv2.warpAffine(base, M, (800, 600))[60:540, 80:720]   # 640x480 window
    t = FloorTracker(); assert t.set_reference(view(0, 0)) > 30
    for x, y, ang in ((20, 0, 0), (0, -30, 0), (15, 10, 5)):
        r = t.update(view(x, y, ang))
        assert r and abs(r["dx_px"] - x) < 3 and abs(r["dy_px"] - y) < 3 and abs(r["rot_deg"] + ang) < 1, (x, y, ang, r)
        print("moved", (x, y, ang), "->", r)
    # tilt vs translation with an exact synthetic homography (floor at height 1, f = F_PX)
    rng2 = np.random.default_rng(2)
    P = np.c_[rng2.uniform(-0.6, 0.6, 200), rng2.uniform(-0.45, 0.45, 200), np.ones(200)]   # floor points, ref cam
    K = np.array([[F_PX, 0, 320], [0, F_PX, 240], [0, 0, 1]])
    def proj(X): x = (K @ X.T).T; return (x[:, :2] / x[:, 2:]).astype(np.float32)
    def rot(ax, deg):
        r = np.zeros(3); r[ax] = math.radians(deg); return cv2.Rodrigues(r)[0]
    for name, R, C in (("tilt 6 deg about x, no move", rot(0, 6), np.zeros(3)),
                       ("move 0.1 h in x, no tilt", np.eye(3), np.array([0.1, 0, 0])),
                       ("tilt 5 deg about y + move 0.05 h in y", rot(1, 5), np.array([0, 0.05, 0]))):
        Xc = (R @ (P - C).T).T                      # points in the moved/rotated camera
        r = FloorTracker._decompose(proj(P), proj(Xc))
        print(name, "->", {k: r[k] for k in ("tilt_x_deg", "tilt_y_deg", "move_x_h", "move_y_h", "move_z_h")})
    # PoseKeeper gate: replay of a real failure (inliers 23, pose jump +100 cm, height falling)
    class Fake:
        ref = 1
        def __init__(self, seq): self.seq = list(seq)
        def update(self, g): return self.seq.pop(0)
        def set_reference(self, g): return 300
    ok = {"inliers": 200, "tilt_x_deg": 0.5, "tilt_y_deg": -0.3, "yaw_deg": 0.0, "move_x_h": 0.0, "move_y_h": 0.01, "move_z_h": 0.0}
    bad = [dict(ok, inliers=23, move_y_h=2.0, move_z_h=0.6), dict(ok, inliers=31, move_y_h=1.2, move_z_h=0.9),
           dict(ok, inliers=60, move_y_h=0.9, tilt_x_deg=40.0), {}]
    k = PoseKeeper(Fake([ok] * 20 + bad + [ok] * 5), h0_cm=50.0)
    poses = [k.step(None)[0] for _ in range(29)]
    kept = [p for p in poses if p]
    assert all(abs(p["y_cm"]) < 2 and 45 <= p["h_cm"] <= 55 for p in kept), kept[-3:]
    assert k.rejects == {"inliers": 1, "height": 1, "tilt": 1, "nomatch": 1}, k.rejects
    print("pose gate: real-failure replay rejected", k.rejects, "-> last pose", kept[-1])
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
