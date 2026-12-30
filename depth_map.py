#!/usr/bin/env python3
"""depth_map.py - live 3D map from the drone's cameras with a pretrained metric depth model ("lidar analog").

Purpose : each front frame -> metric depth (depth_model.py, Depth Anything V2 Metric-Small, no training) ->
          back-projected points at the camera pose -> 3D voxel grid (VOX_M) -> 2.5D top view (obstacle heights)
          for the panel. Real time: a frame is processed only when the previous one is done (frames DROPPED,
          never queued), so the map always shows the newest view.
Pose    : (a) belly pose (floor_map / room_map, via front_map.PoseBuffer) when one exists within BELLY_GAP_S of
          the front frame (front camera at the drone position, heading from the floor yaw, pitch
          front_map.FRONT_PITCH_DEG = U);
          (b) otherwise front RGB-D odometry: ORB features of the newest keyframe get 3D points from its model
          depth; PnP-RANSAC in the new frame gives the 6-DoF camera move in metres (scale = the model's).
          New keyframe after KF_MOVE_M / KF_ROT_DEG or when inliers drop. No loop closure (drift grows, D).
World   : z up, floor z = 0. At start (and after a reset) the floor plane is fitted (RANSAC) in the lower image:
          it fixes gravity and the camera height. No floor in view -> camera level at H0_M (U).
Intrins.: f = F_DEPTH_PX = 600 px (56 deg HFOV, D from two image cues, see depth_scale.py) unless
          calib/camera_front.json exists (then front_map.F_PX); cx, cy = image centre (U). Distances scale with the model depth; lateral positions also with 1/f.
Orient. : front frames sometimes arrive upside down. ORIENT='auto' turns
          the frame 180 deg when the upper quarter is nearer than the lower quarter for FLIP_N frames in a row.
Inputs  : DepthMap.front(bgr, t) and DepthMap.belly(gray, t) (belly frames optional).
Outputs : top_view() -> BGR image; cells() -> [(x_m, y_m, top_m, hits)]; stats(); points() -> Nx3 occupied voxels.
Safety  : sends nothing to the drone (no camera toggles, no control packets).
Run     : python3 depth_map.py --selftest                     (synthetic room with exact depth + poses)
          python3 depth_map.py --replay logs/<flight> [HH:MM:SS HH:MM:SS] [--short 364] [--speed 1]
             real-speed replay (frame used only if the mapper is idle at its arrival) -> printed fps/latency +
             logs/<YYYYMMDD>_depthmap_<flight>_<start>.png/.json (top view, stats, consistency)
"""
import glob, json, math, os, re, sys, threading, time
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VOX_M = 0.10            # voxel edge
EXTENT_M = (24.0, 24.0, 6.0)   # grid size x, y, z (centred on the start in x, y; z from -1 m)
STEP_PX = 8             # back-project every 8th pixel (80x60 points per 640x480 frame)
MAX_RANGE_M = 6.0       # farther model depth is dropped (relative error grows with range, U)
EDGE_REL = 0.08         # drop 'flying pixels': |depth gradient| / depth per pixel above this
MIN_HITS = 3            # (stats) points that hit a voxel
L_HIT, L_MISS, L_MIN, L_MAX, L_OCC = 0.85, -0.4, -2.0, 3.5, 1.5   # log-odds per frame: endpoint / ray passes through
CARVE_STEP_PX = 16      # rays used for free-space carving: every 16th pixel (40x30 per frame)
OBST_Z_M = 0.15         # above this (and the floor) = obstacle in the top view
OBST_MAX_Z_M = 1.9      # ... and below this (ceilings, 2.4-3 m indoors U, would cover every column)
H0_M = 0.5              # camera height when no floor is in view at start (U)
BELLY_GAP_S = 0.3
KF_MOVE_M, KF_ROT_DEG, KF_MIN_INL = 0.25, 12.0, 60
PNP_MIN_INL = 25
MAX_STEP_M, MAX_STEP_DEG = 0.35, 25.0   # per frame (~8 m/s, 550 deg/s at 22 fps): larger = wrong match
MIN_STD = 8.0
INIT_WAIT_N = 60        # frames to wait for a floor at start before assuming a level camera at H0_M
LEVEL_MAX_DEG, LEVEL_GAIN = 20.0, 0.5           # grey/blank frames are skipped
FLIP_N = 5
ORIENT = "auto"


F_DEPTH_PX = 600.0      # D: wall-floor perpendicularity on 267 static frames, median 600 (p10-p90 540-780),
                        # plus a second image cue (an object of plausible size at 600, not at 457). COLMAP self-cal said
                        # 924 (forward motion, D: poorly constrained). Replace with cam_calib.py when it exists.


def _f_px():
    import front_map, os
    f = front_map.F_PX if os.path.exists(os.path.join(HERE, "calib", "camera_front.json")) else F_DEPTH_PX
    return f, front_map.FRONT_PITCH_DEG, front_map.FRONT_YAW_OFFSET_DEG


def rodrigues(r):
    return cv2.Rodrigues(np.asarray(r, np.float64).reshape(3, 1))[0]


def floor_plane(P, n_iter=150, tol=0.03, rng=np.random.default_rng(0)):
    """RANSAC plane in camera points P (Nx3, camera y down). Returns (n, d) with n pointing UP (n.y < 0) and the
    camera height d = distance camera->plane, or None. Only near-horizontal planes (normal within 35 deg of -y
    for a level camera) are accepted."""
    if len(P) < 50: return None
    best, bi = None, 0
    for _ in range(n_iter):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n /= nn
        if n[1] > 0: n = -n
        if n[1] > -math.cos(math.radians(35)): continue
        d = -n @ s[0]                       # plane n.x + d = 0 ; camera at origin -> height = d
        inl = np.abs(P @ n + d) < tol
        if inl.sum() > bi: bi, best = inl.sum(), inl
    if best is None or bi < 0.3 * len(P): return None
    Q = P[best]; c = Q.mean(0); _, _, vt = np.linalg.svd(Q - c); n = vt[2]
    if n[1] > 0: n = -n
    return n, float(-n @ c), int(bi)


def R_from_floor(n):
    """Camera->world rotation with world z = floor normal (up), world y = camera forward projected on the floor."""
    z = np.asarray(n, float); fwd = np.array([0, 0, 1.0]); y = fwd - (fwd @ z) * z; y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z])             # rows = world axes in camera coordinates -> R_wc = this matrix


def cam_from_heading(x, y, h, heading_deg, pitch_deg):
    """World pose of a camera at (x, y, h) m looking along heading (deg from world x), pitched down by pitch."""
    a, p = math.radians(heading_deg), math.radians(pitch_deg)
    zc = np.array([math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)])
    xc = np.array([math.sin(a), -math.cos(a), 0.0]); yc = np.cross(zc, xc)
    T = np.eye(4); T[:3, :3] = np.stack([xc, yc, zc], 1); T[:3, 3] = (x, y, h)
    return T


class Odom:
    """Front RGB-D odometry against the newest keyframe (depth from the model, metric)."""
    def __init__(s, K):
        s.K = K; s.orb = cv2.ORB_create(1000, fastThreshold=12); s.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        s.kf = None; s.n_kf = s.n_lost = 0; s.inl = 0

    def keyframe(s, gray, depth, T_wc, kp=None, des=None):
        if kp is None: kp, des = s.orb.detectAndCompute(gray, None)
        if des is None or len(kp) < 30: s.kf = None; return
        uv = np.array([k.pt for k in kp], np.float32)
        z = depth[np.clip(uv[:, 1].astype(int), 0, depth.shape[0] - 1), np.clip(uv[:, 0].astype(int), 0, depth.shape[1] - 1)]
        ok = (z > 0.1) & (z < MAX_RANGE_M + 2)
        X = np.c_[(uv[:, 0] - s.K[0, 2]) / s.K[0, 0], (uv[:, 1] - s.K[1, 2]) / s.K[1, 1], np.ones(len(uv))] * z[:, None]
        s.kf = dict(des=des[ok], X=X[ok].astype(np.float32), T=T_wc.copy(), n=int(ok.sum())); s.n_kf += 1

    def step(s, gray, depth):
        """-> (T_wc or None, kp, des)."""
        kp, des = s.orb.detectAndCompute(gray, None)
        if s.kf is None or des is None or len(kp) < 30: return None, kp, des
        m = [p[0] for p in s.bf.knnMatch(s.kf["des"], des, k=2) if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(m) < PNP_MIN_INL: s.n_lost += 1; return None, kp, des
        X = s.kf["X"][[q.queryIdx for q in m]]; uv = np.array([kp[q.trainIdx].pt for q in m], np.float32)
        ok, rv, tv, inl = cv2.solvePnPRansac(X, uv, s.K, None, iterationsCount=100, reprojectionError=3.0,
                                             confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < PNP_MIN_INL: s.n_lost += 1; return None, kp, des
        rv, tv = cv2.solvePnPRefineLM(X[inl[:, 0]], uv[inl[:, 0]], s.K, None, rv, tv)
        T_ck = np.eye(4); T_ck[:3, :3] = rodrigues(rv); T_ck[:3, 3] = tv.ravel()
        s.inl = len(inl)
        return s.kf["T"] @ np.linalg.inv(T_ck), kp, des


class DepthMap:
    def __init__(s, model=None, size=(640, 480), f=None, short=364, depth_fn=None):
        f0, s.pitch, s.yaw_off = _f_px()
        s.f = f or f0; W, H = size
        s.K = np.array([[s.f, 0, W / 2], [0, s.f, H / 2], [0, 0, 1.0]])
        s.depth_fn = depth_fn
        if depth_fn is None:
            import depth_model
            s.model = model or depth_model.DepthModel(short)
            s.depth_fn = s.model.depth
        v, u = np.mgrid[STEP_PX // 2:H:STEP_PX, STEP_PX // 2:W:STEP_PX]
        s.uv = (u.ravel(), v.ravel())
        s.rays = np.c_[(u.ravel() - W / 2) / s.f, (v.ravel() - H / 2) / s.f, np.ones(u.size)]
        s.carve_sel = ((u.ravel() - STEP_PX // 2) % CARVE_STEP_PX == 0) & ((v.ravel() - STEP_PX // 2) % CARVE_STEP_PX == 0)
        s.nx, s.ny, s.nz = (int(e / VOX_M) for e in EXTENT_M)
        s.lock = threading.Lock()
        import front_map
        s.buf = front_map.PoseBuffer(); s.fm = None
        s.reset()

    def reset(s):
        s.hits = np.zeros((s.nx, s.ny, s.nz), np.uint16)
        s.lo = np.zeros((s.nx, s.ny, s.nz), np.float32)          # occupancy log-odds (lidar-style)
        s.t_first = np.full((s.nx, s.ny, s.nz), np.inf, np.float32)   # first hit, s after s.t_ref (pass split)
        s.odom = Odom(s.K); s.T = None; s.path = []
        s.flip = False; s.flip_cnt = 0; s.n_front = s.n_used = s.n_belly_pose = s.n_odom = s.n_lost = 0
        s.n_blank = s.n_jump = s.n_wait_floor = s.n_level = 0; s.t_ref = None
        s.ms = []; s.lat = []; s.floor_h = None; s.depth_last = None

    # ---- belly poses (optional) ----
    def belly(s, gray, t, h0_cm=50.0):
        import floor_map, room_map
        if s.fm is None: s.fm = floor_map.FloorMap(h0_cm)
        p, _ = s.fm.step(gray, t)
        if p: s.buf.add(t, room_map.to_room(p))

    def _vox(s, Pw):
        i = np.floor(Pw[:, 0] / VOX_M + s.nx / 2).astype(int); j = np.floor(Pw[:, 1] / VOX_M + s.ny / 2).astype(int)
        k = np.floor((Pw[:, 2] + 1.0) / VOX_M).astype(int)
        ok = (i >= 0) & (i < s.nx) & (j >= 0) & (j < s.ny) & (k >= 0) & (k < s.nz)
        return i[ok], j[ok], k[ok]

    def front(s, bgr, t, t_arrive=None):
        """One front frame -> map update. Returns the camera pose (4x4) or None."""
        t0 = time.perf_counter(); s.n_front += 1
        img = cv2.rotate(bgr, cv2.ROTATE_180) if s.flip else bgr
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if s.depth_fn.__name__ == "depth" and gray[::8, ::8].std() < MIN_STD:   # blank/grey frame (camera switch)
            s.n_blank += 1; s._done(t0, t, t_arrive); return None
        D = s.depth_fn(img)
        if ORIENT == "auto":                                   # upside-down check (upper quarter nearer = floor on top)
            q = D.shape[0] // 4; top, bot = np.median(D[:q]), np.median(D[-q:])
            s.flip_cnt = s.flip_cnt + 1 if top < 0.7 * bot else 0
            if s.flip_cnt >= FLIP_N:
                s.flip = not s.flip; s.flip_cnt = 0
                if s.T is not None: s.odom.kf = None          # re-keyframe at the last pose on the next frame
                s._done(t0, t, t_arrive); return None
        z = D[s.uv[1], s.uv[0]].astype(np.float64)
        gy, gx = np.gradient(D)
        rel = (np.hypot(gx, gy) / np.maximum(D, 1e-3))[s.uv[1], s.uv[0]]
        Pc = s.rays * z[:, None]
        good = (z > 0.05) & (z < MAX_RANGE_M) & (rel < EDGE_REL)
        # ---- pose ----
        pb = s.buf.at(t, max_gap_s=2 * BELLY_GAP_S) if s.buf.t else None
        if pb and min(abs(t - x) for x in s.buf.t[-50:]) <= BELLY_GAP_S:
            T = cam_from_heading(pb["x_cm"] / 100, pb["y_cm"] / 100, pb["h_cm"] / 100,
                                 pb["yaw_deg"] + s.yaw_off, s.pitch)
            s.n_belly_pose += 1; s.odom.keyframe(gray, D, T)
        else:
            T, kp, des = s.odom.step(gray, D) if (s.T is not None and s.odom.kf is not None) else (None, None, None)
            if T is not None:                                   # implausible jump = wrong match -> lost
                dT = np.linalg.inv(s.T) @ T
                ang = math.degrees(math.acos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)))
                if np.linalg.norm(dT[:3, 3]) > MAX_STEP_M or ang > MAX_STEP_DEG: T = None; s.n_jump += 1
            if T is None and s.T is not None:
                # lost (blur, few features): assume no motion, re-keyframe this frame at the last good pose,
                # add no points from it. Keeps heading and gravity (no reset to the start axes).
                s.n_lost += 1; s.odom.keyframe(gray, D, s.T, kp, des)
                s._done(t0, t, t_arrive); return None
            if T is None:
                if s.T is None:                                 # start / after loss: gravity + height from the floor
                    lower = good & (s.uv[1] > D.shape[0] * 0.45)
                    fp = floor_plane(Pc[lower])
                    if fp and not (0.02 < fp[1] < 3.0): fp = None
                    if not fp and s.n_wait_floor < INIT_WAIT_N:    # wait for a frame that shows the floor
                        s.n_wait_floor += 1; s._done(t0, t, t_arrive); return None
                    if fp:
                        R = R_from_floor(fp[0]).T; h = fp[1]; s.floor_h = round(h, 3)   # R = R_cw
                    else:
                        T0 = cam_from_heading(0, 0, H0_M, 90, s.pitch); R = T0[:3, :3].T; h = H0_M
                    last = s.path[-1][1:4] if s.path else (0.0, 0.0)
                    T = np.eye(4); T[:3, :3] = R.T; T[:3, 3] = (last[0], last[1], h)
                    s.odom.keyframe(gray, D, T, kp, des)
            else:
                s.n_odom += 1
                dT = np.linalg.inv(s.odom.kf["T"]) @ T
                ang = math.degrees(math.acos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)))
                if np.linalg.norm(dT[:3, 3]) > KF_MOVE_M or ang > KF_ROT_DEG or s.odom.inl < KF_MIN_INL:
                    T = s._level(T, Pc[good & (s.uv[1] > D.shape[0] * 0.45)])
                    s.odom.keyframe(gray, D, T, kp, des)
        s.T = T
        Pw = Pc[good] @ T[:3, :3].T + T[:3, 3]
        with s.lock:
            i, j, k = s._vox(Pw)
            np.add.at(s.hits, (i, j, k), 1)
            s._carve(T[:3, 3], Pw[s.carve_sel[good]], (i, j, k))
            if s.t_ref is None: s.t_ref = t
            tf = s.t_first[i, j, k]; s.t_first[i, j, k] = np.minimum(tf, t - s.t_ref)
            fwd = T[:3, 2]
            s.path.append((round(t, 3), float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
                           math.degrees(math.atan2(fwd[1], fwd[0]))))
            s.path = s.path[-50000:]
        s.n_used += 1; s.depth_last = D
        s._done(t0, t, t_arrive)
        return T

    def _carve(s, c, Pe, hit_ijk):
        """Free space along camera->endpoint rays (stops one voxel short), then endpoints occupied; each voxel
        updated at most once per frame."""
        d = Pe - c; L = np.linalg.norm(d, axis=1); n = int(min(MAX_RANGE_M / VOX_M, max(L.max(initial=0) / VOX_M, 1)))
        st = (np.arange(1, n + 1) * VOX_M)[None, :]
        ok = st < (L[:, None] - 1.5 * VOX_M)
        Q = c + d[:, None, :] * (st / np.maximum(L[:, None], 1e-6))[..., None]
        i, j, k = s._vox(Q[ok])
        free = np.unique(np.ravel_multi_index((i, j, k), s.lo.shape))
        occ = np.unique(np.ravel_multi_index(hit_ijk, s.lo.shape))
        free = np.setdiff1d(free, occ, assume_unique=True)
        f = s.lo.reshape(-1)
        f[free] = np.maximum(f[free] + L_MISS, L_MIN); f[occ] = np.minimum(f[occ] + L_HIT, L_MAX)

    def _level(s, T, Pfloor):
        """Gravity drift fix at keyframes: if the lower image shows a floor plane whose world normal is within
        LEVEL_MAX_DEG of up, rotate the pose (about the camera) by LEVEL_GAIN of the tilt error."""
        fp = floor_plane(Pfloor) if len(Pfloor) > 50 else None
        if not fp or not (0.02 < fp[1] < 3.0): return T
        nw = T[:3, :3] @ fp[0]; ang = math.degrees(math.acos(np.clip(nw[2], -1, 1)))
        if ang < 0.5 or ang > LEVEL_MAX_DEG: return T
        ax = np.cross(nw, [0, 0, 1.0]); ax /= np.linalg.norm(ax)
        Rc = rodrigues(ax * math.radians(ang) * LEVEL_GAIN)
        T = T.copy(); T[:3, :3] = Rc @ T[:3, :3]; s.n_level += 1
        return T

    def _done(s, t0, t, t_arrive):
        ms = (time.perf_counter() - t0) * 1e3; s.ms.append(ms); s.ms = s.ms[-500:]

    # ---- outputs ----
    def occupied(s):
        return np.argwhere(s.lo >= L_OCC)

    def points(s):
        o = s.occupied()
        return np.c_[(o[:, 0] - s.nx / 2 + 0.5) * VOX_M, (o[:, 1] - s.ny / 2 + 0.5) * VOX_M, (o[:, 2] + 0.5) * VOX_M - 1.0]

    def cells(s):
        """2.5D: per x, y column with an occupied voxel above OBST_Z_M -> (x, y, top height, hits)."""
        P = s.points(); o = s.occupied(); out = {}
        for (x, y, z), (a, b, c) in zip(P, o):
            if z <= OBST_Z_M or z >= OBST_MAX_Z_M: continue
            k = (round(x, 2), round(y, 2)); h = int(s.hits[a, b, c])
            top, n = out.get(k, (-9, 0)); out[k] = (max(top, z), n + h)
        return [(x, y, round(t, 2), n) for (x, y), (t, n) in out.items()]

    def top_view(s, px_per_m=40, pad_m=0.5):
        with s.lock:
            P = s.points(); spath = list(s.path)
        path = np.array([p[1:3] for p in spath]) if spath else np.zeros((0, 2))
        allxy = np.vstack([P[:, :2], path]) if len(P) else (path if len(path) else np.zeros((1, 2)))
        lo = allxy.min(0) - pad_m; hi = allxy.max(0) + pad_m
        W, H = (int((hi - lo)[0] * px_per_m) + 1, int((hi - lo)[1] * px_per_m) + 1)
        W, H = min(max(W, 100), 2000), min(max(H, 100), 2000)
        img = np.full((H, W, 3), 18, np.uint8)
        tp = lambda x, y: (int((x - lo[0]) * px_per_m), int(H - 1 - (y - lo[1]) * px_per_m))
        r = max(1, int(VOX_M * px_per_m / 2))
        fl = P[P[:, 2] <= OBST_Z_M]; ob = P[(P[:, 2] > OBST_Z_M) & (P[:, 2] < OBST_MAX_Z_M)]
        for x, y, _ in fl: cv2.rectangle(img, tp(x - VOX_M / 2, y + VOX_M / 2), tp(x + VOX_M / 2, y - VOX_M / 2), (70, 70, 70), -1)
        if len(ob):
            ob = ob[np.argsort(ob[:, 2])]
            col = cv2.applyColorMap(np.uint8(np.clip(ob[:, 2] / OBST_MAX_Z_M, 0, 1) * 255)[:, None], cv2.COLORMAP_TURBO)[:, 0]
            for (x, y, _), c in zip(ob, col):
                cv2.rectangle(img, tp(x - VOX_M / 2, y + VOX_M / 2), tp(x + VOX_M / 2, y - VOX_M / 2), tuple(int(v) for v in c), -1)
        for a, b in zip(spath, spath[1:]):
            if abs(b[0] - a[0]) < 1.0: cv2.line(img, tp(a[1], a[2]), tp(b[1], b[2]), (255, 255, 255), 1)
        if spath:
            t, x, y, _, hd = spath[-1]; p0 = tp(x, y)
            cv2.arrowedLine(img, p0, tp(x + 0.4 * math.cos(math.radians(hd)), y + 0.4 * math.sin(math.radians(hd))), (0, 255, 255), 2)
        for m in range(int(math.ceil(lo[0])), int(hi[0]) + 1):           # 1 m ticks
            cv2.line(img, (tp(m, 0)[0], H - 6), (tp(m, 0)[0], H - 1), (200, 200, 200), 1)
        for m in range(int(math.ceil(lo[1])), int(hi[1]) + 1):
            cv2.line(img, (0, tp(0, m)[1]), (5, tp(0, m)[1]), (200, 200, 200), 1)
        cv2.putText(img, "1 m ticks; colour = height 0.15-1.9 m; grey = floor", (5, 14), 0, 0.4, (220, 220, 220), 1)
        return img

    def stats(s):
        ms = np.array(s.ms) if s.ms else np.array([np.nan])
        return {"front": s.n_front, "used": s.n_used, "pose_belly": s.n_belly_pose, "pose_odom": s.n_odom,
                "lost": s.n_lost, "jumps_rejected": s.n_jump, "blank": s.n_blank, "wait_floor": s.n_wait_floor, "levelled_kf": s.n_level, "keyframes": s.odom.n_kf, "voxels": int((s.lo >= L_OCC).sum()),
                "ms_median": round(float(np.median(ms)), 1), "flip": s.flip, "floor_h_m": s.floor_h, "f_px": s.f}


# ---------------- panel worker (drone_video.py) ----------------
def worker(st, stop):
    """drone_video thread: while st.depth_on, map the NEWEST frame (older ones are skipped, never queued).
    Front frames -> depth map; belly frames -> floor pose (used for front frames within BELLY_GAP_S).
    Uses the panel's camera label; sends nothing to the drone."""
    seq = -1
    while not stop.is_set():
        if not getattr(st, "depth_on", False):
            stop.wait(0.2); continue
        try:
            if getattr(st, "depth", None) is None:
                st.depth_msg = "loading model"; st.depth = DepthMap(); st.depth_msg = "mapping"
            gf = getattr(st, "glance_front", None)           # a front glance (already turned upright)
            if gf is not None and gf[2] != getattr(st, "_depth_glance_seq", None):
                st._depth_glance_seq = gf[2]
                st.depth.front(gf[0], gf[1]); st.depth_lat_ms = round((time.time() - gf[1]) * 1e3, 1)
                st.depth_msg = f"mapping (front glance {gf[2]})"
            with st.lock:
                while st.seq == seq and not stop.is_set():
                    st.lock.wait(0.5)
                seq, jpeg, t, cam = st.seq, st.jpeg, st.t_frame, st.camera
            if not jpeg: continue
            im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if im is None: continue
            dm = st.depth
            if cam.startswith("front"):
                dm.front(im, t); st.depth_lat_ms = round((time.time() - t) * 1e3, 1); st.depth_msg = "mapping"
            elif cam.startswith("belly"):
                dm.belly(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), t, getattr(st, "h0_cm", 50.0) or 50.0)
                st.depth_msg = "belly camera: pose only (switch to front to map)"
            else:
                st.depth_msg = "camera unknown: set the label (It shows: front / floor)"; stop.wait(0.5)
        except Exception as e:                     # never take the panel down
            st.depth_msg = f"error: {e!r}"[:200]; stop.wait(1.0)


def depth_json(st):
    dm = getattr(st, "depth", None)
    out = {"on": getattr(st, "depth_on", False), "msg": getattr(st, "depth_msg", "off")}
    if dm is not None:
        out.update(dm.stats()); out["latency_ms"] = getattr(st, "depth_lat_ms", None)
        out["units"] = "m from the depth model (D); f %.0f px (D from image cues, not calibrated)" % dm.f
    return out


def depth_png(st):
    dm = getattr(st, "depth", None)
    img = dm.top_view() if dm is not None else np.full((100, 300, 3), 18, np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


# ---------------- real-speed replay ----------------
def _frames(flight, t0=None, t1=None):
    out = []
    for p in glob.glob(os.path.join(flight, "frames", "*.jpg")):
        m = re.match(r"([\d.]+)_(\w+)\.jpg", os.path.basename(p))
        if m: out.append((float(m.group(1)), m.group(2), p))
    out.sort()
    if t0: out = [o for o in out if t0 <= o[0] <= t1]
    return out


def _hms(flight, s):
    d = re.search(r"(\d{8})_\d{6}", flight).group(1)
    return time.mktime(time.strptime(d + s, "%Y%m%d%H:%M:%S"))


def consistency(dm, t_split):
    """Pass consistency: occupied obstacle voxels first hit before vs after t_split; for each 'after' voxel
    inside the area the 'before' pass already covered, the distance to the nearest 'before' voxel (m)."""
    from scipy.spatial import cKDTree
    o = dm.occupied(); P = dm.points(); tf = dm.t_first[o[:, 0], o[:, 1], o[:, 2]].astype(np.float64) + (dm.t_ref or 0.0)
    band = (P[:, 2] > OBST_Z_M) & (P[:, 2] < OBST_MAX_Z_M)               # obstacle band only (no floor/ceiling)
    P, tf = P[band], tf[band]
    A, B = P[tf < t_split], P[tf >= t_split]
    if len(A) < 20 or len(B) < 20: return {"n_before": len(A), "n_after": len(B)}
    cov = cKDTree(A[:, :2]); near = cov.query(B[:, :2])[0] < 0.3          # 'after' voxels over covered floor area
    d = cKDTree(A).query(B[near])[0] if near.any() else np.array([np.nan])
    return {"n_before": int(len(A)), "n_after": int(len(B)), "n_after_in_covered": int(near.sum()),
            "new_voxels_after_frac": round(float(1 - near.mean()), 3),
            "nn_m_median": round(float(np.median(d)), 3), "nn_m_p90": round(float(np.percentile(d, 90)), 3)}


def render3d(dm, path, title=""):
    """Oblique 3D view of the occupied voxels below the ceiling cut (matplotlib, offline only)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    P = dm.points(); P = P[P[:, 2] < OBST_MAX_Z_M + 0.3]
    if len(P) > 60000: P = P[np.random.default_rng(0).choice(len(P), 60000, replace=False)]
    fig = plt.figure(figsize=(8, 6), dpi=110); ax = fig.add_subplot(projection="3d")
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=P[:, 2], cmap="turbo", s=1, vmin=0, vmax=OBST_MAX_Z_M)
    if dm.path:
        Q = np.array([p[1:4] for p in dm.path]); ax.plot(Q[:, 0], Q[:, 1], Q[:, 2], "k-", lw=1)
    r = np.ptp(P[:, :2], axis=0).max() / 2 if len(P) else 1; c = P[:, :2].mean(0) if len(P) else (0, 0)
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(0, max(2 * r * 0.4, 2.2))
    ax.set_xlabel("x m"); ax.set_ylabel("y m"); ax.set_zlabel("z m"); ax.view_init(35, -60)
    ax.set_title(title + f" (model metres D, f {dm.f:.0f} px D)", fontsize=9); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def replay(flight, a=None, b=None, short=364, speed=1.0, out_tag=None):
    t0 = _hms(flight, a) if a else None; t1 = _hms(flight, b) if b else None
    fr = _frames(flight, t0, t1)
    fr = [f for f in fr if f[1] in ("front", "belly")]
    if not fr: print("no frames"); return
    dm = DepthMap(short=short)
    busy_until = -1e18; lat = []; n_drop = 0; vox_t = []; n_in = 0
    wall0 = time.perf_counter(); tA = fr[0][0]
    for t, cam, p in fr:
        tv = tA + (t - tA) / speed                        # arrival on the replay clock
        if cam == "front": n_in += 1
        if tv < busy_until:
            n_drop += cam == "front"; continue
        im = cv2.imread(p)
        if im is None: continue
        c0 = time.perf_counter()
        if cam == "belly": dm.belly(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), t)
        else: dm.front(im, t)
        dt = time.perf_counter() - c0
        busy_until = tv + dt
        if cam == "front": lat.append(dt * 1e3)
        if cam == "front" and dm.n_front % 50 == 0: vox_t.append((round(t - tA, 1), int((dm.lo >= L_OCC).sum())))
    span = fr[-1][0] - tA
    lat = np.array(lat)
    st = dm.stats()
    st.update({"flight": os.path.basename(flight), "start": a, "end": b, "short": short, "span_s": round(span, 1),
               "front_in": n_in, "front_dropped": n_drop, "fps_in": round(n_in / max(span, 1e-6), 1),
               "fps_mapped": round(st["used"] / max(span, 1e-6), 1),
               "latency_ms_median": round(float(np.median(lat)), 1), "latency_ms_p90": round(float(np.percentile(lat, 90)), 1),
               "latency_ms_max": round(float(lat.max()), 1),
               "latency_first_vs_last_quarter_ms": [round(float(np.median(lat[:len(lat) // 4])), 1), round(float(np.median(lat[-len(lat) // 4:])), 1)],
               "voxels_vs_time": vox_t, "wall_s": round(time.perf_counter() - wall0, 1),
               "path_len_m": round(float(sum(math.dist(p[1:4], q[1:4]) for p, q in zip(dm.path, dm.path[1:]))), 2),
               "start_to_end_m": round(math.dist(dm.path[0][1:4], dm.path[-1][1:4]), 3) if dm.path else None,
               "consistency_halves": consistency(dm, tA + span / 2)})
    day = time.strftime("%Y%m%d")
    tag = out_tag or (a or "all").replace(":", "")
    base = os.path.join(HERE, "logs", f"{day}_depthmap_{os.path.basename(flight).split('_flight')[0]}_{tag}")
    cv2.imwrite(base + ".png", dm.top_view())
    render3d(dm, base + "_3d.png", title=f"{os.path.basename(flight)} {a or ''}-{b or ''}")
    json.dump(st, open(base + ".json", "w"), indent=1)
    np.save(base + "_points.npy", dm.points().astype(np.float32))
    np.save(base + "_path.npy", np.array(dm.path, np.float64))
    print(json.dumps(st))
    print("saved", base + ".png")
    return dm, st


# ---------------- selftest: synthetic box room, exact depth, belly poses ----------------
def selftest():
    W, H, f = 640, 480, 457.0
    room = (-2.0, 3.0, -1.5, 4.0, 2.5)            # x0 x1 y0 y1 ceiling (m)
    box = (0.5, 1.0, 2.0, 2.5, 0.8)                # x0 x1 y0 y1 height

    def render(T):
        """Exact depth (camera z) of the room + box for camera pose T."""
        v, u = np.mgrid[0:H, 0:W]; d = np.c_[((u - W / 2) / f).ravel(), ((v - H / 2) / f).ravel(), np.ones(u.size)]
        dw = d @ T[:3, :3].T; o = T[:3, 3]; tbest = np.full(len(d), np.inf)
        def planes(axis, val, lo, hi):
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = (val - o[axis]) / dw[:, axis]
            p = o + dw * tt[:, None]; ok = (tt > 0)
            for ax, (a, b) in zip([x for x in range(3) if x != axis], zip(lo, hi)):
                ok &= (p[:, ax] >= a - 1e-6) & (p[:, ax] <= b + 1e-6)
            np.minimum(tbest, np.where(ok, tt, np.inf), out=tbest)
        x0, x1, y0, y1, zc = room
        planes(2, 0.0, (x0, y0), (x1, y1)); planes(2, zc, (x0, y0), (x1, y1))
        planes(0, x0, (y0, 0), (y1, zc)); planes(0, x1, (y0, 0), (y1, zc)); planes(1, y0, (x0, 0), (x1, zc)); planes(1, y1, (x0, 0), (x1, zc))
        bx0, bx1, by0, by1, bh = box
        planes(0, bx0, (by0, 0), (by1, bh)); planes(0, bx1, (by0, 0), (by1, bh))
        planes(1, by0, (bx0, 0), (bx1, bh)); planes(1, by1, (bx0, 0), (bx1, bh)); planes(2, bh, (bx0, by0), (bx1, by1))
        return np.where(np.isfinite(tbest), tbest, 30.0).reshape(H, W).astype(np.float32)

    poses = [(0.0 + 0.02 * i, 0.0 + 0.03 * i, 50.0, 90.0 - 1.5 * i) for i in range(40)]   # x, y (m), h cm, heading
    cur = {}
    dm = DepthMap(f=f, depth_fn=lambda img: render(cur["T"]))
    dm.pitch = 0.0; dm.yaw_off = 0.0
    global ORIENT; ORIENT = "off"
    for i, (x, y, h, hd) in enumerate(poses):
        t = 100.0 + 0.1 * i
        q = {"x_cm": x * 100, "y_cm": y * 100, "h_cm": h, "yaw_deg": hd}
        dm.buf.add(t - 0.01, q); dm.buf.add(t + 0.01, q)
        cur["T"] = cam_from_heading(x, y, h / 100, hd, 0.0)
        dm.front(np.zeros((H, W, 3), np.uint8), t)
    P = dm.points(); ok = True
    inbox = P[(P[:, 0] > box[0] - 0.15) & (P[:, 0] < box[1] + 0.15) & (P[:, 1] > box[2] - 0.15) & (P[:, 1] < box[3] + 0.15)]
    top = inbox[:, 2].max() if len(inbox) else -1
    far_wall = P[np.abs(P[:, 1] - room[3]) < 0.15]
    print(f"selftest: voxels {len(P)}, box top {top:.2f} m (true {box[4]} +- {VOX_M}), far-wall voxels {len(far_wall)}, "
          f"belly poses used {dm.n_belly_pose}/{len(poses)}")
    ok &= abs(top - box[4]) <= VOX_M + 1e-6 and len(far_wall) > 50 and dm.n_belly_pose == len(poses)
    print("selftest (geometry, belly-pose path):", "OK" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--selftest": sys.exit(0 if selftest() else 1)
    elif a and a[0] == "--replay":
        kw = {}
        if "--short" in a: i = a.index("--short"); kw["short"] = int(a[i + 1]); del a[i:i + 2]
        if "--speed" in a: i = a.index("--speed"); kw["speed"] = float(a[i + 1]); del a[i:i + 2]
        if "--tag" in a: i = a.index("--tag"); kw["out_tag"] = a[i + 1]; del a[i:i + 2]
        replay(a[1], *(a[2:4] if len(a) >= 4 else (None, None)), **kw)
    else: print(__doc__)
