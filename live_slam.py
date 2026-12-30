#!/usr/bin/env python3
"""live_slam.py - real-time monocular mapping (visual odometry + sparse 3D map) from the drone camera.

Purpose : build a 3D point map of the place and the drone's path through it WHILE it flies,
          with one camera and no size/height knowledge (scale-free: the first baseline = 1 unit).
          The offline map_build.py (COLMAP) remains the accurate after-flight version.
Method  : ORB features (sub-pixel). Start: two views with enough sideways motion -> essential
          matrix -> relative pose -> triangulated points, refined by two-view bundle adjustment.
          A flat view (one wall, the floor) is refused (homography check, as in ORB-SLAM): one flat
          surface does not fix the motion, so mapping waits until objects at different depths are seen.
          Tracking: map points projected with a constant-velocity guess and matched nearby, else a
          global descriptor match -> PnP (RANSAC). Keyframes: after moving KF_MOVE x scene depth, or
          when tracking thins; new points from the last 3 keyframes; local bundle adjustment of the
          last BA_WINDOW keyframes with older ones as fixed anchors. Lost for LOST_RESET_S -> a new
          map segment (the old one is kept).
Tested  : --selftest renders a textured 6 x 6 room with 3 boxes; the camera walks a 2-unit circle
          while turning. Result: 149/160 frames tracked, path error after scale alignment median
          0.19 (max 0.40), 55 ms/frame median on the development Mac. With exact synthetic features: error
          median 0.05 at 1 px noise, 0.2-0.4 at 2 px (drift grows with image noise; no loop closure).
Inputs  : grayscale frames (640x480) + timestamps. Focal length F_PX ASSUMED (70 deg view, same
          as floor_track.py) until COLMAP estimates the real one from a recording.
Outputs : .pose (camera centre, rotation, time), .points (Nx3), .path [(t, x, y, z)], .state
Limits  : drift grows with distance (no loop closure yet); frame loss and blur break tracking;
          blank walls give no features. Run: python3 live_slam.py --selftest
"""
import math, sys, time
import cv2, numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

def _calibrated_f(camera, default):
    """Focal length from cam_calib.py's calib/camera_<camera>.json when it exists (M), else the assumed value."""
    import json as _j, os as _o
    p = _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "calib", f"camera_{camera}.json")
    try:
        v = _j.load(open(p))["f_px"]; return float(v["value"] if isinstance(v, dict) else v)
    except (OSError, KeyError, ValueError, TypeError):
        return default


F_PX = 457.0                       # ASSUMED, see header
F_PX = _calibrated_f("front", F_PX)     # measured value replaces the assumption once calibrated
LOST_RESET_S = 2.0
BA_ITERS = 12
BA_ANCHORS = 10                    # older keyframes that may join a BA as fixed anchors
BA_WINDOW = 6                      # keyframes refined together after each new keyframe
MAX_POINTS = 30000
MAX_SEGMENTS = 10                  # old map pieces kept (each subsampled); the live panel ran out of memory without it
MAX_KF_OBS = 40                    # keyframes older than this drop their observation lists (only local BA uses them)
KF_MOVE = 0.03                     # new keyframe after moving this fraction of the scene depth
MIN_TRI_DEG = 2                  # new points need this triangulation angle
INIT_ANGLE_DEG = 3.0                # first map only once the camera has moved enough sideways


class LiveSLAM:
    def __init__(self, f=F_PX, size=(640, 480), nfeat=1200):
        self.K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]], float)
        self.orb = cv2.ORB_create(nfeatures=nfeat, fastThreshold=12)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.segments = []         # finished maps: (points, path)
        self.reset()

    def reset(self):
        if getattr(self, "pts", None) is not None and len(self.pts) > 20:
            keep = self.pts[:: max(1, len(self.pts) // 2000)]          # memory cap: <= ~2000 points per old segment
            self.segments = (self.segments + [(keep.copy(), list(self.path[-2000:]))])[-MAX_SEGMENTS:]
            self.n_segments = getattr(self, "n_segments", 0) + 1
        self.pts = np.zeros((0, 3)); self.des = np.zeros((0, 32), np.uint8)
        self.kf = None             # (kp, des, R, t) of the last keyframe
        self.kfs = []              # keyframes for bundle adjustment: {"R","t","obs": {point id: (u, v)}}
        self.last_obs = ({}, None); self.since_kf = 0
        self.init_frame = None; self.prev = None; self.flat = False
        self.R, self.t = np.eye(3), np.zeros(3)
        self.path, self.state, self.last_ok, self.inliers = [], "init", time.time(), 0

    # ---------- helpers ----------
    def _feat(self, g):
        kp, des = self.orb.detectAndCompute(g, None)
        if kp:                                   # sub-pixel corner positions: ORB's upper pyramid levels
            pts = np.float32([k.pt for k in kp]).reshape(-1, 1, 2)       # are only accurate to 1-2 px
            pts = cv2.cornerSubPix(g, pts, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 10, 0.03))
            kp = [cv2.KeyPoint(float(x), float(y), k.size, k.angle, k.response, k.octave) for (x, y), k in zip(pts.reshape(-1, 2), kp)]
        return kp, des

    def _match(self, d1, d2, ratio=0.75):
        if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
            return []
        return [m for m, *n in self.bf.knnMatch(d1, d2, k=2) if n and m.distance < ratio * n[0].distance]

    def _triangulate(self, R1, t1, R2, t2, p1, p2):
        P1 = self.K @ np.c_[R1, t1]; P2 = self.K @ np.c_[R2, t2]
        X = cv2.triangulatePoints(P1, P2, p1.T, p2.T); X = (X[:3] / X[3]).T
        z1 = (R1 @ X.T).T[:, 2] + t1[2]; z2 = (R2 @ X.T).T[:, 2] + t2[2]
        # keep points in front of both cameras with enough parallax angle
        c1, c2 = -R1.T @ t1, -R2.T @ t2
        a = X - c1; b = X - c2
        cosang = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
        ok = (z1 > 0) & (z2 > 0) & (cosang < math.cos(math.radians(MIN_TRI_DEG))) & (np.abs(X).max(1) < 1e3)
        return X, ok

    # ---------- main ----------
    def step(self, g, t, feats=None):
        kp, des = feats if feats is not None else self._feat(g)
        if des is None or len(kp) < 50:
            return self._lost(t)
        if self.state == "init":
            return self._init(kp, des, t)
        # tracking against the map: first guided by the predicted pose (constant velocity),
        # falling back to a global descriptor match (relocalisation) when that fails
        R0, t0 = self._predict()
        res = self._pnp(*self._guided(kp, des, R0, t0), R0, t0)
        if res is None:
            res = self._pnp(*self._global(kp, des), self.R, self.t)
        if res is None:
            return self._lost(t)
        rv, tv, inl = res
        self.prev = (self.R.copy(), self.t.copy())
        self.R, self.t = cv2.Rodrigues(rv)[0], tv.ravel(); self.inliers = len(inl)
        self.last_ok = t; self.state = "tracking"
        C = -self.R.T @ self.t; self.path.append((t, *C))
        # new keyframe: moved enough relative to the last keyframe, or tracking getting thin
        kR, kt = self.kfs[-1]["R"], self.kfs[-1]["t"]
        moved = np.linalg.norm(C - (-kR.T @ kt))
        self.since_kf += 1
        if moved > KF_MOVE * self._scene_depth() or (len(inl) < 80 and self.since_kf >= 3):
            self._add_keyframe(kp, des); self.since_kf = 0
        return self.pose()

    def _predict(self):
        if self.prev is None:
            return self.R, self.t
        Rp, tp = self.prev                       # pose(k) * pose(k-1)^-1 applied once more
        dR = self.R @ Rp.T; dt = self.t - dR @ tp
        return dR @ self.R, dR @ self.t + dt

    def _guided(self, kp, des, R, t, radius=20.0, maxham=64):
        if len(self.pts) == 0:
            return np.zeros(0, int), np.zeros((0, 2), np.float32), np.zeros(0, int)
        Xc = (R @ self.pts.T).T + t; front = Xc[:, 2] > 0.05
        uv = np.full((len(self.pts), 2), -1e6); uv[front] = (Xc[front, :2] / Xc[front, 2:]) * self.K[0, 0] + self.K[:2, 2]
        kpt = np.float32([k.pt for k in kp])
        W, Hh = 2 * self.K[0, 2], 2 * self.K[1, 2]
        vis = np.flatnonzero((uv[:, 0] > -radius) & (uv[:, 0] < W + radius) & (uv[:, 1] > -radius) & (uv[:, 1] < Hh + radius))
        d2 = ((uv[vis, None, :] - kpt[None, :, :]) ** 2).sum(-1)
        cand = np.argwhere(d2 < radius ** 2)
        cand[:, 0] = vis[cand[:, 0]]
        if len(cand) == 0:
            return np.zeros(0, int), np.zeros((0, 2), np.float32), np.zeros(0, int)
        ham = np.unpackbits(self.des[cand[:, 0]] ^ des[cand[:, 1]], axis=1).sum(1)
        best = {}                                # keypoint -> (ham, map point); one map point per keypoint
        for (i, j), h in zip(cand, ham):
            if h < maxham and (j not in best or h < best[j][0]):
                best[j] = (h, i)
        used = {}
        for j, (h, i) in best.items():           # and one keypoint per map point
            if i not in used or h < used[i][0]:
                used[i] = (h, j)
        if not used:
            return np.zeros(0, int), np.zeros((0, 2), np.float32), np.zeros(0, int)
        ii = np.array(list(used)); jj = np.array([v[1] for v in used.values()])
        return ii, kpt[jj], jj

    def _global(self, kp, des):
        m = self._match(self.des, des)
        return (np.array([x.queryIdx for x in m], int),
                np.float32([kp[x.trainIdx].pt for x in m]).reshape(-1, 2), np.array([x.trainIdx for x in m], int))

    def _pnp(self, ids, img, kidx, R0, t0):
        if len(ids) < 25:
            return None
        obj = self.pts[ids]
        rv0, _ = cv2.Rodrigues(R0)
        ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, self.K, None, rv0.copy(), t0.reshape(3, 1).copy(), True,
                                             iterationsCount=100, reprojectionError=4.0)
        if not ok or inl is None or len(inl) < 20:
            return None
        inl = inl.ravel(); self.last_obs = (dict(zip(ids[inl].tolist(), img[inl].tolist())), set(kidx[inl].tolist()))
        return rv, tv, inl

    def _scene_depth(self):
        if len(self.pts) == 0:
            return 1.0
        C = -self.R.T @ self.t
        return float(np.median(np.linalg.norm(self.pts - C, axis=1)))

    def _init(self, kp, des, t):
        if self.init_frame is None:
            self.init_frame = (kp, des, t); return self.pose()
        kp0, des0, t0 = self.init_frame
        m = self._match(des0, des)
        if len(m) < 80:
            if len(m) < 30:
                self.init_frame = (kp, des, t)       # scene changed: restart init from here
            return self.pose()
        p0 = np.float32([kp0[x.queryIdx].pt for x in m]); p1 = np.float32([kp[x.trainIdx].pt for x in m])
        if np.median(np.linalg.norm(p1 - p0, axis=1)) < 25:          # not enough parallax yet
            return self.pose()
        try:
            E, mask = cv2.findEssentialMat(p0, p1, self.K, cv2.RANSAC, 0.999, 1.0)
        except cv2.error:                                             # degenerate point set
            return self.pose()
        if E is None or E.shape != (3, 3):
            return self.pose()
        # a flat view (one wall, the floor) does not fix the motion: two different motions explain it
        # equally well (same check as ORB-SLAM: homography vs essential). Wait for depth in view.
        H, hmask = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
        self.flat = H is not None and hmask.sum() >= 0.8 * len(p0)
        if self.flat:
            return self.pose()
        n, R, tt, mask2 = cv2.recoverPose(E, p0, p1, self.K, mask=mask)
        good = mask2.ravel() > 0
        if n < 50:
            return self.pose()
        X, ok = self._triangulate(np.eye(3), np.zeros(3), R, tt.ravel(), p0[good], p1[good])
        if ok.sum() < 40:
            return self.pose()
        # the camera must have MOVED, not just turned: median triangulation angle >= INIT_ANGLE_DEG
        c2 = -R.T @ tt.ravel(); a1 = X[ok]; a2 = X[ok] - c2
        ang = np.degrees(np.arccos(np.clip((a1 * a2).sum(1) / (np.linalg.norm(a1, axis=1) * np.linalg.norm(a2, axis=1)), -1, 1)))
        if np.median(ang) < INIT_ANGLE_DEG:
            return self.pose()
        idx = np.array([x.trainIdx for x in m])[good][ok]
        self.pts = X[ok]; self.des = des[idx]
        self.R, self.t = R, tt.ravel(); self.state = "tracking"; self.last_ok = t
        self.path = [(t0, 0.0, 0.0, 0.0), (t, *(-R.T @ tt.ravel()))]
        self.kf = (kp, des, self.R.copy(), self.t.copy())
        ids = list(range(len(self.pts)))
        self.kfs = [{"R": np.eye(3), "t": np.zeros(3), "obs": dict(zip(ids, p0[good][ok].tolist())), "kp": kp0, "des": des0},
                    {"R": self.R.copy(), "t": self.t.copy(), "obs": dict(zip(ids, p1[good][ok].tolist())), "kp": kp, "des": des}]
        self._local_ba(nfix_init=1)              # two-view refinement (first camera fixed)
        n = np.linalg.norm(self.kfs[1]["t"])     # keep the unit: first baseline = 1
        self.kfs[1]["t"] /= n; self.pts /= n
        self.R, self.t = self.kfs[1]["R"].copy(), self.kfs[1]["t"].copy()
        return self.pose()

    def _add_keyframe(self, kp, des):
        """New keyframe: triangulate unmatched features against the last 3 keyframes (the oldest
        gives the widest baseline), never re-creating a point the frame already tracks."""
        obs = dict(self.last_obs[0])             # map points tracked in this frame
        taken = set(self.last_obs[1] or set())
        for kf in self.kfs[-1:-4:-1]:
            if len(self.pts) >= MAX_POINTS or kf.get("des") is None:
                break
            m = [x for x in self._match(kf["des"], des) if x.trainIdx not in taken]
            if len(m) < 20:
                continue
            p0 = np.float32([kf["kp"][x.queryIdx].pt for x in m]); p1 = np.float32([kp[x.trainIdx].pt for x in m])
            X, ok = self._triangulate(kf["R"], kf["t"], self.R, self.t, p0, p1)
            for R_, t_, pp in ((self.R, self.t, p1), (kf["R"], kf["t"], p0)):
                proj, _ = cv2.projectPoints(X, cv2.Rodrigues(R_)[0], t_, self.K, None)
                ok &= np.linalg.norm(proj.reshape(-1, 2) - pp, axis=1) < 3.0
            if ok.any():
                idx = np.array([x.trainIdx for x in m])[ok]
                n0 = len(self.pts)
                self.pts = np.vstack([self.pts, X[ok]]); self.des = np.vstack([self.des, des[idx]])
                new = range(n0, len(self.pts))
                obs.update(zip(new, p1[ok].tolist())); kf["obs"].update(zip(new, p0[ok].tolist()))
                taken.update(idx.tolist())
        for old in self.kfs[:-3]:
            old.pop("kp", None); old.pop("des", None)          # only the last few keep features
        for old in self.kfs[:-MAX_KF_OBS]:
            old["obs"] = {}
        self.kfs.append({"R": self.R.copy(), "t": self.t.copy(), "obs": obs, "kp": kp, "des": des})
        self._local_ba()
        # move the current pose by the BA correction, and the previous pose with it (keeps the velocity)
        dR = self.kfs[-1]["R"] @ self.R.T; dt = self.kfs[-1]["t"] - dR @ self.t
        if self.prev is not None:
            self.prev = (dR @ self.prev[0], dR @ self.prev[1] + dt)
        self.R, self.t = self.kfs[-1]["R"].copy(), self.kfs[-1]["t"].copy()
        self.kf = (kp, des, self.R.copy(), self.t.copy())

    def _local_ba(self, nfix_init=None):
        """Refine the last BA_WINDOW keyframe poses and the points they see (reprojection error,
        Huber loss). Older keyframes that also see those points join as FIXED anchors (as in
        ORB-SLAM's local BA): they hold the map's position, rotation and scale, which is what
        keeps the scale from drifting. The first two keyframes are never moved."""
        if nfix_init:
            win, nfix = self.kfs, nfix_init
        else:
            free = [k for k in self.kfs[-BA_WINDOW:] if k is not self.kfs[0] and k is not self.kfs[1]]
            seen = {p for k in free for p in k["obs"]}
            older = self.kfs[:len(self.kfs) - len(free)][-BA_ANCHORS:]
            fixed = [k for k in older if seen.intersection(k["obs"])]
            win, nfix = fixed + free, len(fixed)
            if nfix == 0:
                return
        free = win[nfix:]
        if not free:
            return
        local = {p for k in free for p in k["obs"]}
        pids = sorted(local)
        if not pids:
            return
        col = {p: i for i, p in enumerate(pids)}
        ci, pi, uv = [], [], []
        for c, k in enumerate(win):
            for p, z in k["obs"].items():
                if p in col:
                    ci.append(c); pi.append(col[p]); uv.append(z)
        ci, pi, uv = np.array(ci), np.array(pi), np.array(uv, float)
        f, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        fixed = np.array([np.r_[cv2.Rodrigues(k["R"])[0].ravel(), k["t"]] for k in win[:nfix]])
        x0 = np.r_[np.array([np.r_[cv2.Rodrigues(k["R"])[0].ravel(), k["t"]] for k in free]).ravel(),
                   self.pts[pids].ravel()]
        nf = len(free)

        def resid(x):
            cams = np.vstack([fixed, x[:6 * nf].reshape(nf, 6)]); P = x[6 * nf:].reshape(-1, 3)
            r, t = cams[ci, :3], cams[ci, 3:]; X = P[pi]
            th = np.linalg.norm(r, axis=1, keepdims=True); k = r / np.maximum(th, 1e-12)
            c, sn = np.cos(th), np.sin(th)
            Xr = X * c + np.cross(k, X) * sn + k * (k * X).sum(1, keepdims=True) * (1 - c) + t
            z = np.where(np.abs(Xr[:, 2:]) < 1e-6, 1e-6, Xr[:, 2:])
            return np.c_[f * Xr[:, 0:1] / z + cx - uv[:, 0:1], f * Xr[:, 1:2] / z + cy - uv[:, 1:2]].ravel()

        A = lil_matrix((2 * len(ci), len(x0)), dtype=int)
        rows = np.arange(len(ci))
        for j in range(6):
            sel = ci >= nfix
            A[2 * rows[sel], 6 * (ci[sel] - nfix) + j] = 1; A[2 * rows[sel] + 1, 6 * (ci[sel] - nfix) + j] = 1
        for j in range(3):
            A[2 * rows, 6 * nf + 3 * pi + j] = 1; A[2 * rows + 1, 6 * nf + 3 * pi + j] = 1
        sol = least_squares(resid, x0, jac_sparsity=A, method="trf", loss="huber", f_scale=2.0,
                            max_nfev=BA_ITERS, x_scale="jac")
        x = sol.x
        for k, v in zip(free, x[:6 * nf].reshape(nf, 6)):
            k["R"], k["t"] = cv2.Rodrigues(v[:3])[0], v[3:].copy()
        self.pts[pids] = x[6 * nf:].reshape(-1, 3)
        # drop observations that still do not fit (moving objects, wrong matches)
        e = np.linalg.norm(resid(x).reshape(-1, 2), axis=1)
        for c, p, ee in zip(ci, pi, e):
            if ee > 5.0:
                win[c]["obs"].pop(pids[p], None)

    def _lost(self, t):
        if self.state == "tracking":
            self.state = "lost"
        if self.state == "lost" and t - self.last_ok > LOST_RESET_S:
            self.reset()
        return self.pose()

    def pose(self):
        C = -self.R.T @ self.t
        return {"state": "init-flat" if self.state == "init" and self.flat else self.state, "x": float(C[0]), "y": float(C[1]), "z": float(C[2]),
                "points": int(len(self.pts)), "inliers": int(self.inliers), "segments": getattr(self, "n_segments", 0)}


def selftest():
    """Synthetic room 6 x 6 x 2.4 (units): textured walls (multi-scale noise + rectangles) rendered by exact perspective warps; the camera walks a circle of
    radius 1 while turning. The estimated path must match the true one after scale alignment."""
    rng = np.random.default_rng(0)
    K = np.array([[F_PX, 0, 320], [0, F_PX, 240], [0, 0, 1]])
    PXM = 200                                                       # texture pixels per unit
    def texture():
        t = np.zeros((480, 1200), np.float32)
        for sc in (4, 8, 16, 32, 64):
            n = rng.random((480 // sc + 2, 1200 // sc + 2)).astype(np.float32)
            t += cv2.resize(n, (1200 + 2 * sc, 480 + 2 * sc))[:480, :1200] * sc
        t = cv2.normalize(t, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        for _ in range(60):
            x, y = int(rng.integers(0, 1150)), int(rng.integers(0, 440))
            cv2.rectangle(t, (x, y), (x + int(rng.integers(10, 80)), y + int(rng.integers(10, 60))),
                          int(rng.integers(0, 255)), -1)
        return t
    # walls: origin corner, u axis (along the wall), v axis (down); tiles of 1 x 1.2 units
    walls = [((-3, -1.2, 3), (1, 0, 0)), ((3, -1.2, -3), (-1, 0, 0)),
             ((3, -1.2, 3), (0, 0, -1)), ((-3, -1.2, -3), (0, 0, 1))]
    tex = [texture() for _ in walls] + [texture() for _ in range(3)]
    tiles = []
    # obstacles: three boxes (x, z centre, half width, height) standing on the floor (y = +1.2)
    for b, (bx, bz, hw, hh) in enumerate(((0.9, 1.6, 0.25, 1.0), (-1.4, 1.8, 0.3, 0.7), (-2.0, -1.2, 0.3, 1.4))):
        corners = [(bx - hw, bz - hw), (bx + hw, bz - hw), (bx + hw, bz + hw), (bx - hw, bz + hw)]
        for f in range(4):
            (x0, z0), (x1, z1) = corners[f], corners[(f + 1) % 4]
            c3 = np.array([(x0, 1.2 - hh, z0), (x1, 1.2 - hh, z1), (x1, 1.2, z1), (x0, 1.2, z0)], float)
            c2 = np.float32([(300 * f, 0), (300 * f + 2 * hw * PXM, 0), (300 * f + 2 * hw * PXM, hh * PXM), (300 * f, hh * PXM)])
            tiles.append((4 + b, c3, c2))
    for w, (o, u) in enumerate(walls):
        o, u, v = np.array(o, float), np.array(u, float), np.array([0, 1.0, 0])
        for i in range(6):
            for j in range(2):
                c3 = [o + u * (i + a) + v * (1.2 * (j + b)) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
                c2 = [(PXM * (i + a), PXM * 1.2 * (j + b)) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
                tiles.append((w, np.array(c3), np.float32(c2)))

    def render(R, t):
        img = np.full((480, 640), 30, np.uint8); todo = []
        for w, c3, c2 in tiles:
            X = (R @ c3.T).T + t
            if (X[:, 2] > 0.2).all():
                todo.append((X[:, 2].mean(), w, X, c2))
        for _, w, X, c2 in sorted(todo, key=lambda q: -q[0]):
            p = (K @ X.T).T; p = np.float32(p[:, :2] / p[:, 2:])
            H = cv2.getPerspectiveTransform(c2, p)
            warped = cv2.warpPerspective(tex[w], H, (640, 480), flags=cv2.INTER_LINEAR)
            mask = np.zeros((480, 640), np.uint8); cv2.fillConvexPoly(mask, np.int32(np.round(p)), 255)
            img[mask > 0] = warped[mask > 0]
        return img

    s = LiveSLAM(); truth = []; ms = []
    for i in range(160):
        a = 2 * math.pi * i / 160
        C = np.array([1.0 * math.cos(a) - 1.0, 0.0, 1.0 * math.sin(a)])      # camera centre on a circle
        yaw = -a * 0.5
        R = cv2.Rodrigues(np.array([0, yaw, 0]))[0]
        t = -R @ C
        img = render(R, t); t0 = time.time()
        r = s.step(img, i * 0.05); ms.append(1000 * (time.time() - t0)); truth.append(C)
    est = np.array([p[1:] for p in s.path]); tru = np.array([truth[int(round(p[0] / 0.05))] for p in s.path])
    # compare shape up to scale: align by similarity (Umeyama)
    mu_e, mu_t = est.mean(0), tru.mean(0); E, T = est - mu_e, tru - mu_t
    U, S, Vt = np.linalg.svd(T.T @ E); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rr = U @ D @ Vt; sc = (S * np.diag(D)).sum() / (E ** 2).sum()
    err = np.linalg.norm((sc * (Rr @ E.T)).T - T, axis=1)
    print(f"state {r['state']}, path {len(est)}/{len(truth)} frames, points {r['points']}, "
          f"path error after scale alignment: median {np.median(err):.3f}, max {err.max():.3f} (loop diameter 2, room 6 x 6); "
          f"compute median {np.median(ms):.0f} ms/frame, 90th pct {np.percentile(ms, 90):.0f} ms")
    # bar = this version's measured result (median 0.19) plus margin, as a regression guard;
    # it is NOT an accuracy claim for real flights (real images: blur, frame loss, unknown focal length)
    assert len(est) > 140 and np.median(err) < 0.25, "tracking too poor"
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
