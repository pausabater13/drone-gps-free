"""front_pose.py - full 6-axis pose of the drone from the FRONT camera alone (nothing flies with it by default).

Purpose : forward, sideways, height and yaw (plus tilt) relative to the take-off spot, in metres and degrees, from the
          front picture and the monocular depth model, so the drone can be held on every axis from spin-up to motor
          stop. The scale-only front hold (front_hold.py) cannot tell yaw from a sideways slide or height from a tilt;
          with depth, a perspective-n-point (PnP) solve against a reference frame can (depth-based visual odometry;
          monocular depth for MAV navigation: MonoNav, 2024, doi:10.1007/978-3-031-63596-0_37; reference-image hold:
          Li, Garratt & Lambert, J. Field Robot. 2015, doi:10.1002/rob.21574).
Method  : KLT-tracked image points with FIXED world 3-D coordinates (standard depth-based visual odometry): a point
          gets its 3-D position once, from the depth model and the pose at that moment, and never changes, so errors do
          not compound through chained references. Each frame: KLT (forward-backward check) -> solvePnPRansac (EPNP) ->
          iterative refine -> camera pose in the world (= the take-off frame on the ground). New points are added when
          inliers < REKEY_INL; their depths are scaled by the median ratio of the pose-predicted to the model depths, so
          the world scale stays that of the first, on-the-ground depth map (U: the depth model's metric scale).
          Refused (never used, never a reference): blurred frames (Laplacian < SHARP_FRAC of the ground), < ACCEPT_INL
          inliers, jumps above V_MAX / W_MAX. After LOST_REKEY_N refused frames, on a sharp frame with >= RESTART_FEAT
          corners, the points restart at the controller's filter pose (set_prior) or the last good pose.
Frames  : the gate passes only a FLIPPED (rot180) front picture, so every frame is turned upright first. Camera axes
          upright: x right, y down, z forward = body right, down, forward. Height up = -y. Yaw + = nose to the right
          (camera z axis toward +x).
Inputs  : FrontPose.step(t, gray_raw, bgr_raw=None) with the raw 480x640 panel frames; depth_fn(bgr_upright) -> HxW
          metres (default upright.model().depth, ~16 ms per frame after loading, M).
Outputs : .pose = dict(t, fwd, right, up, yaw_deg, pitch_deg, roll_deg, inl) or None; .ok; .n_rekey; .msg.
Numbers : F 540 px focal at 640 wide (U, same as front_hold.F_FRONT), principal point at the centre (U), 400 tracked
          points, PnP reprojection 3 px, REKEY_INL 150, MIN_INL 15, ACCEPT_INL 30, depth kept 0.2-8 m (D/U). Timing on flight
          frames: 7.4 ms median, 58 ms max per frame (M) -> run it off the control loop (front_hold6 thread).
Run     : python3 front_pose.py --selftest  |  python3 front_pose.py --replay <frames dir> <T epoch> [secs]
"""
import math
import sys
import numpy as np

F_PX, CX, CY = 540.0, 320.0, 240.0
REPROJ_PX, REKEY_INL, MIN_INL = 3.0, 150, 15
ACCEPT_INL = 30                   # a pose from fewer inliers is not used and never becomes a reference (flight replay: a
                                  # 21-inlier pose shortly after take-off jumped 1.5 m and, made a reference, spoiled the rest)
V_MAX, W_MAX = 3.0, 120.0         # m/s, deg/s: a pose that implies more than this since the last good one is refused (D:
                                  # this drone's runs peak ~1.2 m/s, M; yaw rate at full stick ~150 deg/s U)
LOST_REKEY_N = 6                  # after this many refused frames in a row, renew the reference at the filter's pose
RESTART_FEAT = 300                # ... but only on a frame with >= this many corners (sharp enough, U)
N_PTS, MIN_DIST, FB_PX = 400, 12, 2.0   # tracked points, min spacing px, forward-backward KLT check px
SHARP_FRAC = 0.1                  # of the ground sharpness: below = refused (M: in the air every frame is 15-60 % of
                                  # the ground, the landing smear 1-3 %; the old 50 % refused 85 % of the air frames)
ADD_FRAC = 0.8                    # new points only from frames >= 80 % of the recent sharpness (the sharper ones; blur
                                  # frame selection, Frontiers 2024 doi:10.3389/frsip.2024.1417363)
N_RECENT = 25                     # frames in the recent-sharpness median (1 s)
Z_MIN, Z_MAX = 0.2, 8.0
KF_MAX, KF_MIN_S, KF_MIN_INL = 6, 0.3, 120   # relocalisation snapshots: at most 6, >= 0.3 s apart, from poses with >= 120
                                             # inliers on frames at least as sharp as the recent median (U)
RELOC_RATIO, RELOC_MIN = 0.8, 30             # ORB ratio test; PnP inliers needed to accept a re-found pose
K_MAT = np.array([[F_PX, 0, CX], [0, F_PX, CY], [0, 0, 1]], float)


def _cv():
    import cv2
    return cv2


class FrontPose:
    """KLT-tracked points with fixed WORLD 3-D coordinates + PnP (standard depth-based VO). Points get their 3-D
    position once, from the depth model (scaled to agree with the points already tracked) and the pose at that
    moment; after that they never change, so references do not chain and errors do not compound."""

    def __init__(self, depth_fn=None, upright=True):
        self.depth_fn, self.upright = depth_fn, upright
        self.prev = None; self.p2 = None; self.P3 = None          # (N,2) last image points, (N,3) world points
        self.T_WC = np.eye(4)
        self.pose, self.ok, self.n_rekey, self.msg, self.inl = None, False, 0, "", 0
        self.n_bad, self.n_refused = 0, 0
        self.lap_ground, self.lap = [], None
        self.lap_recent, self.blur, self.hist = [], 1.0, []     # hist: last accepted (t, T_WC) for the motion prediction
        self.kfs, self.n_reloc = [], 0                          # snapshots (t, ORB descriptors, world 3-D) for re-finding

    prior = None

    def _sharp_ok(self, gray):
        """Sharp enough to measure: Laplacian variance >= SHARP_FRAC of the on-the-ground median (the lift-off blur drops
        it to 12-34 %, M). Blurred frames give bad tracks and bad depth, so they are refused, never added."""
        cv2 = _cv()
        self.lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        self.lap_recent = (self.lap_recent + [self.lap])[-N_RECENT:]
        self.blur = max(1.0, float(np.median(self.lap_recent)) / max(self.lap, 1e-6))
        if len(self.lap_ground) < 5:
            return True
        return self.lap >= SHARP_FRAC * float(np.median(self.lap_ground))

    def _sharp_rel(self, frac):
        return self.lap >= frac * float(np.median(self.lap_recent))

    def _predict_uv(self, t):
        """Where the tracked world points should appear now, from a constant-velocity extrapolation of the last two
        accepted poses (our motion model stands in for the IMU that published blur-robust trackers use to seed KLT:
        Robotics 2025 doi:10.3390/robotics14060071). None if not enough history."""
        if len(self.hist) < 2:
            return None
        (t0, A), (t1, B) = self.hist[-2], self.hist[-1]
        k = min(max((t - t1) / max(t1 - t0, 1e-3), 0.0), 3.0)
        T = B.copy(); T[:3, 3] = B[:3, 3] + k * (B[:3, 3] - A[:3, 3])
        # rotation kept at the last pose (yaw rates seen are a few deg/s, M: a frame's change is < 0.3 deg)
        T_CW = np.linalg.inv(T)
        Pc = (T_CW[:3, :3] @ self.P3.T + T_CW[:3, 3:4]).T
        if np.any(Pc[:, 2] < Z_MIN):
            return None
        return np.stack([F_PX * Pc[:, 0] / Pc[:, 2] + CX, F_PX * Pc[:, 1] / Pc[:, 2] + CY], 1).astype(np.float32)

    def set_prior(self, pose):
        """The controller's filter estimate (dict like .pose): a lost track restarts there."""
        self.prior = pose

    def _depth(self, bgr):
        if self.depth_fn is None:
            import upright
            self.depth_fn = lambda im: upright.model().depth(im)
        return self.depth_fn(bgr)

    def _prep(self, gray, bgr):
        cv2 = _cv()
        if self.upright:
            gray = np.ascontiguousarray(gray[::-1, ::-1])
            bgr = None if bgr is None else np.ascontiguousarray(bgr[::-1, ::-1])
        if bgr is None:
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return gray, bgr

    @staticmethod
    def _T_from_pose(p):
        T = np.eye(4); T[:3, 3] = [p["right"], -p["up"], p["fwd"]]
        a = math.radians(p["yaw_deg"])
        T[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
        return T

    def _scale(self, D, T_WC, keep2, keep3):
        """Depth-model scale: median of pose-predicted / model depth at the tracked points (1.0 without them)."""
        if keep2 is None or len(keep2) < MIN_INL:
            return 1.0
        T_CW = np.linalg.inv(T_WC)
        zp = (T_CW[:3, :3] @ keep3.T + T_CW[:3, 3:4])[2]
        zm = D[np.clip(keep2[:, 1].astype(int), 0, D.shape[0] - 1), np.clip(keep2[:, 0].astype(int), 0, D.shape[1] - 1)]
        g = (zm > Z_MIN) & (zp > Z_MIN)
        return float(np.median(zp[g] / zm[g])) if g.sum() >= MIN_INL else 1.0

    def _snapshot(self, t, gray, bgr, T_WC):
        """Store ORB keypoints of a sharp, well-tracked frame with world 3-D positions (depth model at the current scale),
        so a lost track can be re-found by descriptor matching (relocalisation as in ORB-SLAM, Mur-Artal et al., IEEE
        T-RO 2015, doi:10.1109/TRO.2015.2463671)."""
        cv2 = _cv()
        kp, des = cv2.ORB_create(800).detectAndCompute(gray, None)
        if des is None or len(kp) < RELOC_MIN:
            return
        uv = np.array([k.pt for k in kp], np.float32)
        D = self._depth(bgr)
        z = D[uv[:, 1].astype(int), uv[:, 0].astype(int)] * self._scale(D, T_WC, self.p2, self.P3)
        ok = (z > Z_MIN) & (z < Z_MAX)
        Pc = np.stack([(uv[ok, 0] - CX) * z[ok] / F_PX, (uv[ok, 1] - CY) * z[ok] / F_PX, z[ok]], 1)
        Pw = (T_WC[:3, :3] @ Pc.T + T_WC[:3, 3:4]).T
        self.kfs = (self.kfs + [(t, des[ok], Pw)])[-KF_MAX:]

    def _relocalise(self, t, gray, bgr):
        """Re-find the pose by matching this frame's ORB features to the snapshots (newest first) + PnP. True if found."""
        if not self.kfs:
            return False
        cv2 = _cv()
        kp, des = cv2.ORB_create(1000).detectAndCompute(gray, None)
        if des is None or len(kp) < RELOC_MIN:
            return False
        uv = np.array([k.pt for k in kp], np.float32)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        for tk, dk, Pk in reversed(self.kfs):
            m = bf.knnMatch(des, dk, k=2)
            good = [p[0] for p in m if len(p) == 2 and p[0].distance < RELOC_RATIO * p[1].distance]
            if len(good) < RELOC_MIN:
                continue
            p2 = uv[[g.queryIdx for g in good]]; P3 = Pk[[g.trainIdx for g in good]]
            okp, rvec, tvec, inl = cv2.solvePnPRansac(P3.astype(np.float32), p2, K_MAT, None,
                                                      reprojectionError=REPROJ_PX * 2, iterationsCount=200,
                                                      flags=cv2.SOLVEPNP_EPNP)
            if not okp or inl is None or len(inl) < RELOC_MIN or len(inl) < 0.5 * len(good):
                continue
            R, _ = cv2.Rodrigues(rvec)
            T_CW = np.eye(4); T_CW[:3, :3] = R; T_CW[:3, 3] = tvec[:, 0]
            T_WC = np.linalg.inv(T_CW)
            if self.pose is not None:                 # the tracking plausibility gate, over the whole gap
                dt = max(t - self.pose["t"], 0.02)
                c0 = np.array([self.pose["right"], -self.pose["up"], self.pose["fwd"]])
                if np.linalg.norm(T_WC[:3, 3] - c0) > V_MAX * min(dt, 0.3) + 0.10:   # capped: after a long gap a far re-found pose is refused (observed: a 1.4 m jump passed)
                    continue
            self.p2, self.P3 = self._add_points(gray, bgr, T_WC)
            self.T_WC, self.n_reloc, self.n_bad, self.hist = T_WC, self.n_reloc + 1, 0, []
            return True
        return False

    def _add_points(self, gray, bgr, T_WC, keep2=None, keep3=None):
        """New corners away from the tracked ones; world 3-D from the depth model x scale (median predicted/model
        depth at the tracked points; 1.0 on the first frame)."""
        cv2 = _cv()
        mask = np.full(gray.shape, 255, np.uint8)
        if keep2 is not None:
            for u, v in keep2.astype(int):
                cv2.circle(mask, (int(u), int(v)), MIN_DIST, 0, -1)
        c = cv2.goodFeaturesToTrack(gray, N_PTS - (0 if keep2 is None else len(keep2)), 0.01, MIN_DIST, mask=mask)
        if c is None:
            return keep2, keep3
        uv = c[:, 0, :]
        D = self._depth(bgr)
        s = self._scale(D, T_WC, keep2, keep3)
        z = D[uv[:, 1].astype(int), uv[:, 0].astype(int)] * s
        ok = (z > Z_MIN) & (z < Z_MAX)
        uv, z = uv[ok], z[ok]
        Pc = np.stack([(uv[:, 0] - CX) * z / F_PX, (uv[:, 1] - CY) * z / F_PX, z], 1)
        Pw = (T_WC[:3, :3] @ Pc.T + T_WC[:3, 3:4]).T
        if keep2 is None:
            return uv.astype(np.float32), Pw
        self.n_rekey += 1
        return np.vstack([keep2, uv]).astype(np.float32), np.vstack([keep3, Pw])

    def _restart(self, gray, bgr, why):
        self.n_bad += 1; self.n_refused += 1
        self.msg = f"front pose refused: {why}"
        if self._sharp_ok(gray) and self._relocalise(getattr(self, "_t", 0.0), gray, bgr):
            self.msg += f" -> re-found by snapshot match ({self.n_reloc})"
            self.prev = gray
            return None
        base = self.pose or self.prior    # flight replay: the filter's carried pose ran away (vh 3 m/s) while the
                                          # track was lost, and points restarted there never matched again
        if self.n_bad >= LOST_REKEY_N and base is not None:
            cv2 = _cv()
            c = cv2.goodFeaturesToTrack(gray, 500, 0.01, MIN_DIST)
            if c is not None and len(c) >= RESTART_FEAT and self._sharp_rel(1.0):
                T = self._T_from_pose(base)
                self.p2, self.P3 = self._add_points(gray, bgr, T)
                self.n_bad = 0; self.n_rekey += 1
                self.msg += " -> points restarted at the " + ("last good" if self.pose else "filter") + " pose"
        self.prev = gray
        return None

    def step(self, t, gray, bgr=None):
        cv2 = _cv()
        gray, bgr = self._prep(gray, bgr)
        self.ok, self._t = False, t
        sharp = self._sharp_ok(gray)
        if self.prev is None:
            self.lap_ground.append(self.lap)
            self.p2, self.P3 = self._add_points(gray, bgr, np.eye(4))
            self.prev = gray
            self.pose = dict(t=t, fwd=0.0, right=0.0, up=0.0, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, inl=len(self.p2),
                             blur=1.0)
            self.ok, self.msg = True, f"front pose: reference set ({len(self.p2)} points)"
            return self.pose
        if not sharp:
            return self._restart(gray, bgr, f"smeared (sharpness {self.lap:.0f} < {SHARP_FRAC:.0%} of ground "
                                            f"{float(np.median(self.lap_ground)):.0f})")
        if self.p2 is None or len(self.p2) < MIN_INL:
            return self._restart(gray, bgr, "no points")
        guess = self._predict_uv(t)
        if guess is not None and len(guess) == len(self.p2):
            nxt, st, err = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.p2.reshape(-1, 1, 2), guess.reshape(-1, 1, 2).copy(),
                                                    winSize=(21, 21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        else:
            nxt, st, err = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.p2.reshape(-1, 1, 2), None,
                                                    winSize=(21, 21), maxLevel=3)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, winSize=(21, 21), maxLevel=3)
        fb = np.linalg.norm(back[:, 0] - self.p2, axis=1)
        good = (st[:, 0] == 1) & (st2[:, 0] == 1) & (fb < FB_PX)
        self.p2, self.P3 = nxt[good, 0], self.P3[good]
        if len(self.p2) < MIN_INL:
            return self._restart(gray, bgr, f"{len(self.p2)} tracks")
        okp, rvec, tvec, inl = cv2.solvePnPRansac(self.P3.astype(np.float32), self.p2, K_MAT, None,
                                                  reprojectionError=REPROJ_PX, iterationsCount=100,
                                                  flags=cv2.SOLVEPNP_EPNP)
        if not okp or inl is None or len(inl) < MIN_INL:
            return self._restart(gray, bgr, "PnP failed")
        idx = inl[:, 0]
        okp, rvec, tvec = cv2.solvePnP(self.P3[idx].astype(np.float32), self.p2[idx], K_MAT, None, rvec, tvec, True,
                                       cv2.SOLVEPNP_ITERATIVE)
        R, _ = cv2.Rodrigues(rvec)
        T_CW = np.eye(4); T_CW[:3, :3] = R; T_CW[:3, 3] = tvec[:, 0]
        T_WC = np.linalg.inv(T_CW)
        c = T_WC[:3, 3]; Rw = T_WC[:3, :3]
        yaw = math.degrees(math.atan2(Rw[0, 2], Rw[2, 2]))
        why = None
        if len(idx) < ACCEPT_INL:
            why = f"{len(idx)} inliers < {ACCEPT_INL}"
        elif self.pose is not None:
            dt = max(t - self.pose["t"], 0.02)
            c0 = np.array([self.pose["right"], -self.pose["up"], self.pose["fwd"]])
            dyaw = abs((yaw - self.pose["yaw_deg"] + 180) % 360 - 180)
            if np.linalg.norm(c - c0) > V_MAX * min(dt, 0.3) + 0.05 or dyaw > W_MAX * min(dt, 0.3) + 2.0:
                why = f"jump {np.linalg.norm(c - c0):.2f} m / {dyaw:.1f} deg in {dt:.2f} s"
        if why:
            return self._restart(gray, bgr, why)
        self.n_bad = 0
        if self.pose is not None and abs(c[1]) < 0.02 and np.linalg.norm(c) < 0.03 and len(self.lap_ground) < 40:
            self.lap_ground.append(self.lap)                              # still on the ground: learn its sharpness
        self.p2, self.P3 = self.p2[idx], self.P3[idx]                     # drop the outliers for good
        self.T_WC, self.inl, self.ok = T_WC, len(idx), True
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -Rw[1, 2]))))
        roll = math.degrees(math.atan2(Rw[1, 0], Rw[1, 1]))
        self.pose = dict(t=t, fwd=float(c[2]), right=float(c[0]), up=float(-c[1]), yaw_deg=yaw, pitch_deg=pitch,
                         roll_deg=roll, inl=self.inl, blur=self.blur)
        self.hist = (self.hist + [(t, T_WC.copy())])[-2:]
        sharp_abs = len(self.lap_ground) >= 5 and self.lap >= 0.5 * float(np.median(self.lap_ground))
        if self.inl >= KF_MIN_INL and sharp_abs and self._sharp_rel(1.0) and \
                (not self.kfs or t - self.kfs[-1][0] >= KF_MIN_S):   # snapshots only from truly sharp frames (flight
                                                                        # replay: a blurred one gave re-found poses 2 m off)
            self._snapshot(t, gray, bgr, T_WC)
        if self.inl < REKEY_INL and self._sharp_rel(ADD_FRAC):
            self.p2, self.P3 = self._add_points(gray, bgr, T_WC, self.p2, self.P3)
        self.prev = gray
        self.msg = (f"front pose fwd {c[2]:+.2f} right {c[0]:+.2f} up {-c[1]:+.2f} m yaw {yaw:+.1f} deg inl {self.inl} "
                    f"adds {self.n_rekey}")
        return self.pose


def selftest():
    """Synthetic: a textured wall 2 m ahead with depth known; the camera moves 0.1 m right, 0.3 m up, 0.05 m forward and
    yaws 3 deg; rendered by warping. The solved pose must match within 1 cm / 0.3 deg."""
    cv2 = _cv()
    rng = np.random.default_rng(0)
    H, W = 480, 640
    tex = (cv2.GaussianBlur(rng.random((H * 2, W * 2)).astype(np.float32), (0, 0), 2) * 255)
    tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    Zw = 2.0
    def render(c, yaw_deg):
        # pinhole camera at c (x right, y down, z fwd) yawed by yaw; wall plane z = Zw; texture 1 px = 2 mm on the wall
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        a = math.radians(yaw_deg)
        dx, dy, dz = (xx - CX) / F_PX, (yy - CY) / F_PX, np.ones_like(xx)
        rx = math.cos(a) * dx + math.sin(a) * dz; rz = -math.sin(a) * dx + math.cos(a) * dz
        s = (Zw - c[2]) / rz
        X, Y = c[0] + s * rx, c[1] + s * dy
        mx, my = (X / 0.002 + W).astype(np.float32), (Y / 0.002 + H).astype(np.float32)
        return cv2.remap(tex, mx, my, cv2.INTER_LINEAR)
    def depth_fn(bgr):
        return np.full(bgr.shape[:2], Zw, np.float32)
    fp = FrontPose(depth_fn, upright=False)
    fp.step(0.0, render((0, 0, 0), 0.0))
    truth = (0.10, -0.30, 0.05, 3.0)
    n = 10
    for i in range(1, n + 1):
        k = i / n
        fp.step(0.04 * i, render((truth[0] * k, truth[1] * k, truth[2] * k), truth[3] * k))
    p = fp.pose
    err = (abs(p["right"] - truth[0]), abs(p["up"] + truth[1]), abs(p["fwd"] - truth[2]), abs(p["yaw_deg"] - truth[3]))
    assert err[0] < 0.01 and err[1] < 0.01 and err[2] < 0.01 and err[3] < 0.3, (p, err)
    print(f"front_pose selftest OK: right {p['right']:+.3f} up {p['up']:+.3f} fwd {p['fwd']:+.3f} m yaw "
          f"{p['yaw_deg']:+.2f} deg (truth +0.100 +0.300 +0.050 m, +3.00 deg), inl {p['inl']}")


def replay(d, T, secs=3.0):
    import glob, os
    cv2 = _cv()
    fr = sorted((float(os.path.basename(p).split('_')[0]), p) for p in glob.glob(os.path.join(d, '*front.jpg')))
    fp = FrontPose()
    for t, p in fr:
        if T - 0.3 <= t <= T + secs:
            bgr = cv2.imread(p)
            fp.step(t, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), bgr)
            print(f"T{t - T:+.2f} ok {int(fp.ok)} {fp.msg}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        selftest()
    elif sys.argv[1:2] == ["--replay"]:
        replay(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 3.0)
    else:
        print(__doc__)
