#!/usr/bin/env python3
"""front_map.py - real-time walls + objects map from front-camera glances, using the belly-camera pose.

Purpose : the belly camera (floor_map.py) says WHERE the drone is; short front-camera glances (cam_scheduler.py)
          see walls and objects of any height. Because the pose comes from the belly, the front camera does no
          SLAM of its own: each front feature matched between two glance frames is triangulated directly from the
          two known camera poses. A single flat wall maps fine (live_slam refuses it), and the map has the same
          units as the floor pose (cm once the flight height is known). From zero, no prior map.
Method  : ORB per front frame; match against the N_PAIR kept front frames with the longest baseline in
          [MIN_BASE_CM, MAX_BASE_CM];
          relative rotation refined from the matches (belly gives translation); keep matches within EPI_PX of the
          epipolar line; triangulate (DLT); keep
          points in front of both cameras, reprojection < REPROJ_PX, parallax >= MIN_PARALLAX_DEG, range <
          MAX_RANGE_CM. Points go into a 2.5D grid (CELL_CM): per cell hits and heights; a cell is an obstacle
          when >= MIN_HITS points land in it with height > FLOOR_CM; its height = 95th percentile of its points.
Frames  : world x, y on the floor (cm, same axes as the floor pose), z up, floor z = 0. The front camera looks
          along heading = yaw + FRONT_YAW_OFFSET_DEG, pitched down by FRONT_PITCH_DEG, at the drone position
          (x, y, h). Both angles are ASSUMED 0 (U) until a hand check: they depend on how the belly image axes
          sit relative to the drone's nose. Drone roll/pitch ignored (flight tilt median 1.2 deg, M).
Inputs  : add(gray, t, pose) with pose = dict x_cm, y_cm, h_cm, yaw_deg at the front frame's time
          (PoseBuffer.at(t) interpolates belly poses across the glance blind time).
Limits  : an object's mapped height is a lower bound when its top was seen from few angles (synthetic 120 cm box
          mapped ~91 cm from a 60 cm flight height, D); fly higher than the obstacles you want measured.
Outputs : add() -> number of new points; grid() -> list of (x_cm, y_cm, height_cm, hits) obstacle cells;
          points (Nx3 cm); stats().
Run     : python3 front_map.py --selftest   (synthetic room with walls and boxes of 3 heights; exact and
                                              noisy poses; checks wall and box heights)
"""
import bisect, math, sys, time
import cv2, numpy as np
from scipy.optimize import least_squares

F_PX = 457.0              # ASSUMED front focal length (70 deg HFOV at 640 px) until cam_calib.py measures it
FRONT_YAW_OFFSET_DEG = 0.0  # U: front-camera heading minus floor-pose yaw (hand check needed)
FRONT_PITCH_DEG = 0.0     # U: front camera pitched down (+) from horizontal
N_KEEP = 24              # front frames kept (about 6 glances)
N_PAIR = 3               # each new frame is paired with the 3 kept frames of LONGEST baseline <= MAX_BASE_CM
MIN_BASE_CM = 10.0       # shorter baselines are dominated by belly position noise (2 cm noise: wall error 31 cm at 30 cm baseline, D)
MAX_BASE_CM = 150.0
EPI_PX = 1.5
EPI_PRE_PX = 15.0        # loose epipolar gate with the raw belly poses (1 deg yaw error = 8 px)
REPROJ_PX = 2.5
MIN_PARALLAX_DEG = 1.5
MAX_RANGE_CM = 700.0
CELL_CM = 10.0
FLOOR_CM = 8.0            # points below this height are floor texture, not obstacles
MIN_HITS = 3
MAX_DROT_DEG = 5.0        # image-refined and belly relative rotations must agree this well (else the pair is skipped)


def _calibrated_f(default):
    import json, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib", "camera_front.json")
    try:
        v = json.load(open(p))["f_px"]; return float(v["value"] if isinstance(v, dict) else v)
    except (OSError, KeyError, ValueError, TypeError):
        return default


F_PX = _calibrated_f(F_PX)


def cam_pose(pose, yaw_off=None, pitch=None):
    """World->camera rotation R and camera centre C (cm) for the front camera at a floor pose."""
    psi = math.radians(pose["yaw_deg"] + (FRONT_YAW_OFFSET_DEG if yaw_off is None else yaw_off))
    ph = math.radians(FRONT_PITCH_DEG if pitch is None else pitch)
    f = np.array([math.cos(psi), math.sin(psi), 0.0]); r = np.array([math.sin(psi), -math.cos(psi), 0.0])
    dn = np.array([0.0, 0.0, -1.0])
    fwd = math.cos(ph) * f + math.sin(ph) * dn; down = -math.sin(ph) * f + math.cos(ph) * dn
    R = np.vstack([r, down, fwd])                    # rows: camera x (right), y (down), z (forward) in world
    return R, np.array([pose["x_cm"], pose["y_cm"], pose["h_cm"]], float)


class PoseBuffer:
    """Belly poses by time; at(t) interpolates (yaw unwrapped) across a front glance's blind time."""
    def __init__(self, keep_s=5.0):
        self.t, self.p, self.keep = [], [], keep_s

    def add(self, t, pose):
        if pose:
            self.t.append(t); self.p.append(pose)
            while self.t and self.t[0] < t - self.keep:
                self.t.pop(0); self.p.pop(0)

    def at(self, t, max_gap_s=1.0):
        i = bisect.bisect_left(self.t, t)
        if i == 0 or i == len(self.t):
            return None                              # no pose on both sides yet
        t0, t1, a, b = self.t[i - 1], self.t[i], self.p[i - 1], self.p[i]
        if t1 - t0 > max_gap_s:
            return None
        w = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        out = {k: a[k] + w * (b[k] - a[k]) for k in ("x_cm", "y_cm", "h_cm")}
        dy = (b["yaw_deg"] - a["yaw_deg"] + 180) % 360 - 180
        out["yaw_deg"] = a["yaw_deg"] + w * dy
        return out


class FrontMapper:
    def __init__(self, f=F_PX, size=(640, 480), yaw_off=None, pitch=None):
        self.K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
        self.Ki = np.linalg.inv(self.K)
        self.orb = cv2.ORB_create(nfeatures=1000, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.prev, self.pts, self.cells = [], [], {}
        self.yaw_off, self.pitch = yaw_off, pitch
        self.n_frames, self.ms, self.rej = 0, [], {}

    def add(self, gray, t, pose):
        a = time.perf_counter()
        if pose is None:
            return 0
        R, C = cam_pose(pose, self.yaw_off, self.pitch)
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or len(kp) < 20:
            return 0
        pts = np.float32([k.pt for k in kp])
        cur = {"R": R, "C": C, "kp": pts, "des": des, "t": t}
        new = 0
        cand = [(np.linalg.norm(C - pv["C"]), i) for i, pv in enumerate(self.prev)]
        cand = sorted([c for c in cand if MIN_BASE_CM <= c[0] <= MAX_BASE_CM], reverse=True)[:N_PAIR]
        for _, i in cand:
            new += self._pair(self.prev[i], cur)
        self.prev = (self.prev + [cur])[-N_KEEP:]
        self.n_frames += 1; self.ms.append(1000 * (time.perf_counter() - a))
        return new

    def _pair(self, A, B):
        ms = self.bf.knnMatch(A["des"], B["des"], k=2)
        good = [m for m, *n in ms if n and m.distance < 0.8 * n[0].distance]
        if len(good) < 8:
            return 0
        pa = A["kp"][[m.queryIdx for m in good]]; pb = B["kp"][[m.trainIdx for m in good]]
        # relative pose A->B: translation (direction + length) from the belly poses, ROTATION refined from the image
        # matches (3 parameters, robust Sampson error). A 1 deg belly yaw error alone ruins triangulation
        # (synthetic wall depth error 6 -> 49 cm); a full essential matrix was worse on wall/floor scenes (36 cm).
        Rb = B["R"] @ A["R"].T; tb = B["R"] @ (A["C"] - B["C"])
        xa = np.c_[pa, np.ones(len(pa))] @ self.Ki.T; xb = np.c_[pb, np.ones(len(pb))] @ self.Ki.T
        f = self.K[0, 0]
        def samp(w, xa=xa, xb=xb):
            R = cv2.Rodrigues(w)[0] @ Rb
            E = np.array([[0, -tb[2], tb[1]], [tb[2], 0, -tb[0]], [-tb[1], tb[0], 0]]) @ R
            Ea = xa @ E.T; Eb = xb @ E
            num = (xb * Ea).sum(1)
            return f * num / np.sqrt(Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Eb[:, 0] ** 2 + Eb[:, 1] ** 2 + 1e-18)
        pre = np.abs(samp(np.zeros(3))) < EPI_PRE_PX
        if pre.sum() < 12:
            self.rej["few"] = self.rej.get("few", 0) + 1; return 0
        xa, xb, pa, pb = xa[pre], xb[pre], pa[pre], pb[pre]
        sol = least_squares(lambda w: samp(w, xa, xb), np.zeros(3), loss="soft_l1", f_scale=1.0)
        if math.degrees(np.linalg.norm(sol.x)) > MAX_DROT_DEG:
            self.rej["disagree"] = self.rej.get("disagree", 0) + 1; return 0
        keep = np.abs(samp(sol.x, xa, xb)) < EPI_PX
        if keep.sum() < 8:
            return 0
        pa, pb = pa[keep], pb[keep]
        Rn = cv2.Rodrigues(sol.x)[0] @ Rb
        B = dict(B, R=Rn @ A["R"]); B["C"] = A["C"] - B["R"].T @ tb
        PA = self.K @ np.c_[A["R"], -A["R"] @ A["C"]]; PB = self.K @ np.c_[B["R"], -B["R"] @ B["C"]]
        X = cv2.triangulatePoints(PA, PB, pa.T.astype(np.float64), pb.T.astype(np.float64))
        X = (X[:3] / X[3]).T
        ok = np.ones(len(X), bool)
        for P, R, Cc, p in ((PA, A["R"], A["C"], pa), (PB, B["R"], B["C"], pb)):
            Xc = (R @ (X - Cc).T).T
            ok &= Xc[:, 2] > 10
            q = (P @ np.c_[X, np.ones(len(X))].T).T
            q = q[:, :2] / q[:, 2:3]
            ok &= np.linalg.norm(q - p, axis=1) < REPROJ_PX
        ra, rb = X - A["C"], X - B["C"]
        cosang = (ra * rb).sum(1) / np.maximum(np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1), 1e-9)
        ok &= np.degrees(np.arccos(np.clip(cosang, -1, 1))) >= MIN_PARALLAX_DEG
        ok &= np.linalg.norm(ra, axis=1) < MAX_RANGE_CM
        X = X[ok]
        for x, y, z in X:
            c = self.cells.setdefault((int(math.floor(x / CELL_CM)), int(math.floor(y / CELL_CM))), [])
            if len(c) < 200:
                c.append(z)
        self.pts.extend(X.tolist())
        return len(X)

    def grid(self):
        out = []
        for (i, j), zs in self.cells.items():
            hi = [z for z in zs if z > FLOOR_CM]
            if len(hi) >= MIN_HITS:
                out.append(((i + 0.5) * CELL_CM, (j + 0.5) * CELL_CM, float(np.percentile(hi, 95)), len(hi)))
        return out

    def stats(self):
        return {"frames": self.n_frames, "points": len(self.pts), "obstacle_cells": len(self.grid()),
                "ms_med": round(float(np.median(self.ms)), 1) if self.ms else None, "rejected_pairs": self.rej}


# ---------------- synthetic room (selftest) ----------------
def _room(rng):
    """Textured quads (world cm): 4 walls 240 high around a 600 x 600 room, floor, boxes 40 / 80 / 120 high."""
    def tex():
        t = np.zeros((400, 400), np.float32)
        for sc in (4, 8, 16, 32):
            n = rng.random((400 // sc + 2, 400 // sc + 2)).astype(np.float32)
            t += cv2.resize(n, (400 + 2 * sc, 400 + 2 * sc))[:400, :400] * sc
        t = cv2.normalize(t, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        for _ in range(25):
            x, y = (int(v) for v in rng.integers(0, 360, 2))
            cv2.rectangle(t, (x, y), (x + int(rng.integers(8, 40)), y + int(rng.integers(8, 40))), int(rng.integers(0, 255)), -1)
        return t
    quads = []
    def wall(p0, p1, z0, z1, n=1):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        for k in range(n):
            a, b = p0 + (p1 - p0) * k / n, p0 + (p1 - p0) * (k + 1) / n
            for zz in range(int(z0), int(z1), 120):
                ze = min(zz + 120, z1)
                quads.append((np.array([[*a, ze], [*b, ze], [*b, zz], [*a, zz]]), tex()))
    S = 300
    for p0, p1 in (((-S, S), (S, S)), ((S, S), (S, -S)), ((S, -S), (-S, -S)), ((-S, -S), (-S, S))):
        wall(p0, p1, 0, 240, n=6)
    for gx in range(-S, S, 100):                     # textured floor tiles
        for gy in range(-S, S, 100):
            quads.append((np.array([[gx, gy + 100, 0], [gx + 100, gy + 100, 0], [gx + 100, gy, 0], [gx, gy, 0]], float), tex()))
    boxes = [(-120, 180, 30, 40), (60, 200, 30, 80), (180, 120, 30, 120)]   # cx, cy, half width, height (cm)
    for cx, cy, hw, hh in boxes:
        c = [(cx - hw, cy - hw), (cx + hw, cy - hw), (cx + hw, cy + hw), (cx - hw, cy + hw)]
        for k in range(4):
            wall(c[k], c[(k + 1) % 4], 0, hh)
        quads.append((np.array([[cx - hw, cy + hw, hh], [cx + hw, cy + hw, hh], [cx + hw, cy - hw, hh], [cx - hw, cy - hw, hh]], float), tex()))
    return quads, boxes


def _render(quads, K, R, C):
    img = np.full((480, 640), 25, np.uint8); todo = []
    for Q, t in quads:
        X = (R @ (Q - C).T).T
        if (X[:, 2] > 15).all():
            todo.append((X[:, 2].mean(), X, t))
    src = np.float32([[0, 0], [399, 0], [399, 399], [0, 399]])
    for _, X, t in sorted(todo, key=lambda q: -q[0]):
        p = (K @ X.T).T; p = np.float32(p[:, :2] / p[:, 2:])
        if np.abs(p).max() > 5000:
            continue
        H = cv2.getPerspectiveTransform(src, p)
        w = cv2.warpPerspective(t, H, (640, 480))
        m = np.zeros((480, 640), np.uint8); cv2.fillConvexPoly(m, np.int32(np.round(p)), 255)
        img[m > 0] = w[m > 0]
    return img


def selftest():
    rng = np.random.default_rng(0)
    quads, boxes = _room(rng)
    K = np.array([[F_PX, 0, 320], [0, F_PX, 240], [0, 0, 1.0]])
    # drone 60 cm high, sliding sideways along x and back while slowly turning to face +y (the boxes);
    # front glances of 4 frames at 20 fps every 1.5 s (cam_scheduler-like), drone speed 20 cm/s
    def truth(t):
        x = -150 + 20 * t if t < 15 else 150 - 20 * (t - 15)
        return {"x_cm": x, "y_cm": -100.0, "h_cm": 60.0, "yaw_deg": 90 + 15 * math.sin(t / 3)}
    times = [(g, g * 1.5 + k * 0.05) for g in range(20) for k in range(4)]
    imgs = [(g, t, truth(t), _render(quads, K, *cam_pose(truth(t)))) for g, t in times]
    # pose error is one offset per glance (the glance's poses are interpolated between the same belly poses)
    for label, noise in (("exact poses", 0.0), ("pose noise 2 cm / 1 deg per glance", 1.0)):
        fm = FrontMapper(f=F_PX); nrng = np.random.default_rng(1); off = {}
        for g, t, p, img in imgs:
            if g not in off:
                off[g] = (nrng.normal(0, 2 * noise), nrng.normal(0, 2 * noise), nrng.normal(0, noise))
            o = off[g]
            fm.add(img, t, dict(p, x_cm=p["x_cm"] + o[0], y_cm=p["y_cm"] + o[1], yaw_deg=p["yaw_deg"] + o[2]))
        g = fm.grid()
        def cells_in(cx, cy, hw):
            return [c for c in g if abs(c[0] - cx) <= hw + 5 and abs(c[1] - cy) <= hw + 5]
        res = []
        for cx, cy, hw, hh in boxes:
            cs = cells_in(cx, cy, hw); hs = [c[2] for c in cs]
            res.append((hh, len(cs), round(float(max(hs)), 1) if hs else None))
        wall = [c for c in g if c[1] > 285]
        wh = round(float(np.percentile([c[2] for c in wall], 90)), 1) if wall else None
        P = np.array(fm.pts); wp = P[P[:, 1] > 250]
        werr = round(float(np.median(np.abs(wp[:, 1] - 300))), 1) if len(wp) else None
        print(f"{label}: {fm.stats()}; boxes (true h, cells, max cell h) {res}; far wall cells {len(wall)}, "
              f"p90 height {wh} (true 240), wall depth error median {werr} cm")
        # heights are LOWER bounds where the top was barely seen (box 120: top points rare from 60 cm, mapped ~91)
        if not noise:   # with pose noise, wall points scatter in depth into nearby cells (box 80 is 65 cm from the wall)
            assert all(r[2] is not None and 0.7 * r[0] < r[2] < r[0] + 5 for r in res), res
        assert wall and wh > 150 and werr < 8 + 10 * noise, (wh, werr)
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
