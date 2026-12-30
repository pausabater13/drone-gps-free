#!/usr/bin/env python3
"""floor_map.py - real-time floor keyframe map from the belly camera: self-location from zero, no prior map.

Purpose : floor_track.PoseKeeper chains reference frames (each re-anchor starts from the last one), so every
          re-anchor adds drift (observed: 108 re-anchors in 36 s of flight). FloorMap keeps every reference frame it
          has made (a keyframe: floor features + the pose it was taken at). When the current anchor weakens or
          is lost (blur, a front-camera glance, a fast move), it first tries the stored keyframes near the last
          pose and re-anchors to an OLD one when that matches better: flying back over known floor removes the
          drift gathered since, instead of adding a new link. A new keyframe is made only for new floor.
Method  : FloorTracker (ORB + homography with the floor normal fixed, floor_track.py) against one keyframe;
          pose = keyframe pose + measured move (same formula, sign and gates as PoseKeeper). Candidates: up to
          N_CAND keyframes within CAND_RADIUS_H heights of the last pose (all keyframes, nearest first, when lost).
          No pose-graph optimisation yet: keyframes keep the pose they were made with (D, v1).
Inputs  : grayscale belly frames (any size) + time; h0_cm = height at start (U until measured).
Outputs : step(gray, t) -> (pose dict or None, info); pose keys x_cm, y_cm, h_cm, yaw_deg, tilt_x_deg,
          tilt_y_deg, kf (anchor id); stats(): keyframes, snaps (re-anchors to an old keyframe), snap_cm (size
          of each correction = drift removed), new_kf, relocs.
Run     : python3 floor_map.py --selftest
          python3 floor_map.py --replay logs/<recording>_flight <start HH:MM:SS> <end HH:MM:SS> [--h0 60]
            real-time emulation (a frame is used only if the previous step finished before it arrived),
            FloorMap vs PoseKeeper on the same frames -> printed table + logs/<date>_floor_map_<start>.json
"""
import datetime, glob, json, math, os, sys, time
import cv2, numpy as np
import floor_track as ft

N_CAND = 4               # old keyframes tried per frame when the anchor is weak (cost ~2-4 ms each, M on replay)
N_CAND_LOST = 6          # per frame while lost (cycles through the whole map, nearest first)
CAND_RADIUS_H = 0.8      # candidate keyframes within this many heights of the last pose
SNAP_JUMP_H = 1.0        # a snap to an old keyframe may move the pose this far (= drift it corrects)
NEW_KF_MIN_KP = 60
G_PER_KF = 200           # strongest descriptors per keyframe kept in the appearance index
G_MIN_VOTES = 8          # a keyframe needs this many nearest-descriptor votes to be tried
BIG_SNAP_INLIERS = 50    # a snap that moves the pose more than SNAP_JUMP_H needs this many inliers


class _Tracker(ft.FloorTracker):
    """FloorTracker that computes the features of a frame once, however many keyframes it is matched against."""
    _last = (None, None)

    def _prep(self, gray):
        if self._last[0] is gray:
            return self._last[1]
        v = super()._prep(gray); self._last = (gray, v); return v


class FloorMap:
    def __init__(self, h0_cm=60.0, sign=-1):
        self.tr, self.sign, self.h0 = _Tracker(), sign, h0_cm
        self.kfs, self.anchor, self.last, self.n_lost = [], None, None, 0
        self.snaps, self.snap_cm, self.new_kf, self.relocs, self._cyc = 0, [], 0, 0, 0
        self.gdb, self.glab, self.bf = None, None, cv2.BFMatcher(cv2.NORM_HAMMING)

    # ---- one keyframe match -> pose (PoseKeeper formula and gates) ----
    def _match(self, kf, g):
        self.tr.ref = kf["ref"]
        r = self.tr.update(g)
        if not (r and "move_x_h" in r):
            return None, "nomatch"
        r = {k: float(v) for k, v in r.items()}
        if r["inliers"] < ft.GOOD_INLIERS:
            return None, "inliers"
        if max(abs(r["tilt_x_deg"]), abs(r["tilt_y_deg"])) > ft.MAX_TILT_DEG:
            return None, "tilt"
        if abs(r["move_z_h"]) > ft.MAX_DZ_H:
            return None, "height"
        yaw0 = self.sign * math.radians(kf["yaw"])
        mx, my = r["move_x_h"] * kf["h"], r["move_y_h"] * kf["h"]
        h = min(max(kf["h"] * (1 - r["move_z_h"]), ft.H_CLAMP[0] * self.h0), ft.H_CLAMP[1] * self.h0)
        pose = {"x_cm": kf["x"] + mx * math.cos(yaw0) - my * math.sin(yaw0),
                "y_cm": kf["y"] + mx * math.sin(yaw0) + my * math.cos(yaw0), "h_cm": h,
                "yaw_deg": kf["yaw"] + r["yaw_deg"], "tilt_x_deg": r["tilt_x_deg"], "tilt_y_deg": r["tilt_y_deg"],
                "kf": kf["id"]}
        return (pose, r), "ok"

    def _jump_ok(self, pose, lim_h):
        if not self.last:
            return True
        return math.hypot(pose["x_cm"] - self.last["x_cm"], pose["y_cm"] - self.last["y_cm"]) <= lim_h * self.last["h_cm"]

    def _add_kf(self, g, pose, t):
        self.tr.ref = None
        if self.tr.set_reference(g) < NEW_KF_MIN_KP:
            return False
        h = self.h0 + ft.H_LEAK * (pose["h_cm"] - self.h0)
        self.kfs.append({"id": len(self.kfs), "ref": self.tr.ref, "x": pose["x_cm"], "y": pose["y_cm"],
                         "yaw": pose["yaw_deg"], "h": h, "t": t})
        kp, des, _ = self.tr.ref                    # appearance index: strongest descriptors of this keyframe
        top = np.argsort([-k.response for k in kp])[:G_PER_KF]
        d, lab = des[top], np.full(len(top), len(self.kfs) - 1, np.int32)
        self.gdb = d if self.gdb is None else np.vstack([self.gdb, d])
        self.glab = lab if self.glab is None else np.concatenate([self.glab, lab])
        self.anchor = self.kfs[-1]; self.new_kf += 1
        return True

    def _retrieve(self, g, n):
        """Keyframes that LOOK like this frame (descriptor votes), independent of the (drifting) pose."""
        if self.gdb is None or len(self.kfs) < 2:
            return []
        _, des, _ = self.tr._prep(g)
        if des is None:
            return []
        votes = np.zeros(len(self.kfs), int)
        for m in self.bf.knnMatch(des, self.gdb, k=2):
            if len(m) == 2 and m[0].distance < 0.8 * m[1].distance and m[0].distance < 64:
                votes[self.glab[m[0].trainIdx]] += 1
        if self.anchor is not None:
            votes[self.anchor["id"]] = 0
        order = [int(i) for i in np.argsort(-votes) if votes[i] >= G_MIN_VOTES]
        return [self.kfs[i] for i in order[:n]]

    def _candidates(self, lost, g=None):
        if g is not None:                           # appearance first, then pose neighbours (deduplicated)
            got = self._retrieve(g, N_CAND_LOST if lost else N_CAND)
            ids = {k["id"] for k in got}
            near = [k for k in self._candidates(lost) if k["id"] not in ids]
            return (got + near)[:N_CAND_LOST if lost else N_CAND]
        others = [k for k in self.kfs if k is not self.anchor]
        if not others or not self.last:
            return []
        d = lambda k: math.hypot(k["x"] - self.last["x_cm"], k["y"] - self.last["y_cm"])
        others.sort(key=d)
        if lost:                                    # cycle through the whole map, nearest first
            n = min(N_CAND_LOST, len(others)); i = self._cyc % len(others); self._cyc += n
            return (others[i:] + others[:i])[:n]
        R = CAND_RADIUS_H * self.last["h_cm"]
        return [k for k in others if d(k) <= R][:N_CAND]

    def step(self, g, t=0.0):
        if not self.kfs:                            # start: the first textured frame is the origin
            ok = self._add_kf(g, {"x_cm": 0.0, "y_cm": 0.0, "h_cm": self.h0, "yaw_deg": 0.0}, t)
            if ok:
                self.last = {"x_cm": 0.0, "y_cm": 0.0, "h_cm": self.h0, "yaw_deg": 0.0, "tilt_x_deg": 0.0,
                             "tilt_y_deg": 0.0, "kf": 0}
            return (dict(self.last) if ok else None), {"why": "start" if ok else "notexture"}
        lim = ft.MAX_JUMP_H * (1 + min(self.n_lost, 4))
        best, why = self._match(self.anchor, g)
        if best and not self._jump_ok(best[0], lim):
            best, why = None, "jump"
        weak = best is None or best[1]["inliers"] < ft.REANCHOR_INLIERS or \
            math.hypot(best[1]["move_x_h"], best[1]["move_y_h"]) > ft.REANCHOR_SHIFT_H
        snapped = False
        if weak:                                    # try the stored map before making a new link
            lost = best is None and self.n_lost >= ft.LOST_RECOVER_FRAMES
            for kf in self._candidates(lost, g):
                m, _ = self._match(kf, g)
                if not m:
                    continue
                if not self._jump_ok(m[0], max(lim, SNAP_JUMP_H)) and m[1]["inliers"] < BIG_SNAP_INLIERS:
                    continue
                if best is None or m[1]["inliers"] > best[1]["inliers"]:
                    if best is not None:
                        self.snap_cm.append(math.hypot(m[0]["x_cm"] - best[0]["x_cm"], m[0]["y_cm"] - best[0]["y_cm"]))
                    best, snapped = m, True
            if snapped:
                self.anchor = self.kfs[best[0]["kf"]]
                self.snaps += 1
                if self.n_lost:
                    self.relocs += 1
        if best is None:
            self.n_lost += 1
            if self.last and self.n_lost >= ft.LOST_RECOVER_FRAMES:
                # nothing in the map matches for ~0.25 s: new floor, start a keyframe at the last good pose
                if self._add_kf(g, self.last, t):
                    self.n_lost = 0; self.relocs += 1
            return None, {"why": why}
        pose = best[0]
        pose = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in pose.items()}
        self.last, self.n_lost = pose, 0
        r = best[1]
        if r["inliers"] < ft.REANCHOR_INLIERS or math.hypot(r["move_x_h"], r["move_y_h"]) > ft.REANCHOR_SHIFT_H:
            self._add_kf(g, pose, t)                # the best match is still weak: this floor is new
        return pose, {"why": "snap" if snapped else "ok", "inliers": int(r["inliers"])}

    def stats(self):
        s = np.array(self.snap_cm) if self.snap_cm else np.zeros(0)
        return {"keyframes": len(self.kfs), "new_kf": self.new_kf, "snaps": self.snaps, "relocs": self.relocs,
                "snap_cm_med": round(float(np.median(s)), 1) if len(s) else None,
                "snap_cm_max": round(float(s.max()), 1) if len(s) else None}


# ---------------- replay scoring (real-time emulation) ----------------
def pk_step(pk, g):
    """PoseKeeper as the panel uses it: Hold sets the first textured frame as the reference."""
    if pk.tr.ref is None:
        if pk.tr.set_reference(g) < 60:
            return None
        pk.last = {"x_cm": 0.0, "y_cm": 0.0, "h_cm": pk.h0, "yaw_deg": 0.0, "tilt_x_deg": 0.0, "tilt_y_deg": 0.0}
        return pk.last
    return pk.step(g)[0]


def frames(sess, t0, t1):
    out = []
    for f in glob.glob(os.path.join(sess, "frames", "*.jpg")):
        t = float(os.path.basename(f).split("_")[0])
        if t0 <= t <= t1:
            out.append((t, f))
    return sorted(out)


def run(fs, algo):
    busy, ms, poses, n = -1e9, [], [], 0
    for t, f in fs:
        if t < busy:
            continue
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        a = time.perf_counter(); p = algo(g, t); d = time.perf_counter() - a
        busy = t + d; ms.append(1000 * d); n += 1
        if p:
            poses.append((t, p["x_cm"], p["y_cm"], p["h_cm"], p["yaw_deg"]))
    return poses, ms, n


def direct(fs, i, j, h0):
    """Ground-truth-free check: match frame j straight against frame i (no chain). Returns move in cm or None."""
    tr = ft.FloorTracker()
    gi, gj = (cv2.imread(fs[k][1], cv2.IMREAD_GRAYSCALE) for k in (i, j))
    if tr.set_reference(gi) < 30:
        return None
    r = tr.update(gj)
    if not (r and "move_x_h" in r) or r["inliers"] < ft.GOOD_INLIERS:
        return None
    return (r["move_x_h"] * h0, r["move_y_h"] * h0, r["inliers"])


def replay(sess, start, end, h0):
    day = datetime.datetime.fromtimestamp(json.load(open(os.path.join(sess, "meta.json")))["start"])
    ts = lambda hms: datetime.datetime.combine(day.date(), datetime.time(*map(int, hms.split(":")))).timestamp()
    fs = frames(sess, ts(start), ts(end))
    if not fs:
        sys.exit("no frames in window")
    T = fs[-1][0] - fs[0][0]
    res = {"window": [start, end], "frames": len(fs), "h0_cm": h0, "h0_label": "U"}
    fm = FloorMap(h0)
    pk = ft.PoseKeeper(ft.FloorTracker(), h0_cm=h0)
    for name, algo, obj in (("floor_map", lambda g, t: fm.step(g, t)[0], fm), ("posekeeper", lambda g, t: pk_step(pk, g), pk)):
        poses, ms, n = run(fs, algo)
        r = {"processed": n, "posed": len(poses), "tracked_pct": round(100 * len(poses) / max(n, 1), 1),
             "ms_med": round(float(np.median(ms)), 1), "ms_p95": round(float(np.percentile(ms, 95)), 1),
             "path_cm": round(float(sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(poses, poses[1:]))), 1),
             "end_xy_cm": [round(poses[-1][1], 1), round(poses[-1][2], 1)] if poses else None}
        r.update(fm.stats() if obj is fm else {"reanchors": pk.reanchors, "relocs": pk.relocs})
        res[name] = r
        res[name + "_poses"] = poses
    # consistency check without ground truth: pairs of frames > 5 s apart that match DIRECTLY; the chained
    # estimate of their separation should agree with the direct one. Error = |chained - direct|, cm.
    pts = {"floor_map": res["floor_map_poses"], "posekeeper": res["posekeeper_poses"]}
    idx = list(range(0, len(fs), max(1, len(fs) // 120)))
    pairs = []
    for a in idx:
        for b in idx:
            if fs[b][0] - fs[a][0] > 5.0 and len(pairs) < 400:
                d = direct(fs, a, b, h0)
                if d:
                    pairs.append((fs[a][0], fs[b][0], d))
    near = lambda P, t: min(P, key=lambda p: abs(p[0] - t)) if P else None
    for name, P in pts.items():
        errs = []
        for ta, tb, (dx, dy, _) in pairs:
            pa, pb = near(P, ta), near(P, tb)
            if pa and pb and abs(pa[0] - ta) < 0.2 and abs(pb[0] - tb) < 0.2:
                # direct move is in the frame-a camera axes; compare lengths (yaw-free)
                errs.append(abs(math.hypot(pb[1] - pa[1], pb[2] - pa[2]) - math.hypot(dx, dy)))
        res[name]["loop_pairs"] = len(errs)
        res[name]["loop_err_cm_med"] = round(float(np.median(errs)), 1) if errs else None
        res[name]["loop_err_cm_p90"] = round(float(np.percentile(errs, 90)), 1) if errs else None
    res["window_s"] = round(T, 1)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs",
                       f"{day:%Y%m%d}_floor_map_{start.replace(':', '')}.json")
    json.dump({k: v for k, v in res.items() if not k.endswith("_poses")}, open(out, "w"), indent=1)
    for k in ("floor_map", "posekeeper"):
        print(k, json.dumps(res[k]))
    print(f"{len(pairs)} direct pairs > 5 s apart; units cm with h0 = {h0} cm (U); saved {out}")
    return res


def selftest():
    rng = np.random.default_rng(1)
    base = cv2.normalize(cv2.GaussianBlur((rng.random((1400, 1800)) * 255).astype(np.uint8), (0, 0), 2),
                         None, 0, 255, cv2.NORM_MINMAX)
    def view(x, y):                                  # 640x480 window of a big textured floor (pixels)
        x0, y0 = int(600 + x), int(460 + y)
        return base[y0:y0 + 480, x0:x0 + 640].copy()
    fm = FloorMap(60.0); pk = ft.PoseKeeper(ft.FloorTracker(), h0_cm=60.0)
    # out along +x for 400 px, a blind spell (blank frames = front-camera glance), then back to the start
    path = [(i * 8, 0) for i in range(51)] + [None] * 8 + [(400 - i * 8, 0) for i in range(51)]
    blank = np.full((480, 640), 128, np.uint8)
    out_fm = out_pk = None
    for i, p in enumerate(path):
        g = blank if p is None else view(*p)
        a = fm.step(g, i * 0.04)[0]; b = pk_step(pk, g)
        out_fm, out_pk = a or out_fm, b or out_pk
    f = ft.F_PX
    far_cm = 400 / f * 60                           # true outward distance in cm at h0 = 60 cm (D)
    print(f"true out-and-back: {far_cm:.1f} cm out, end at 0; FloorMap end {out_fm['x_cm']:.1f},{out_fm['y_cm']:.1f} cm "
          f"stats {fm.stats()}; PoseKeeper end {out_pk['x_cm']:.1f},{out_pk['y_cm']:.1f} cm reanchors {pk.reanchors}")
    assert fm.snaps >= 1, "never re-used an old keyframe"
    assert math.hypot(out_fm["x_cm"], out_fm["y_cm"]) < 3.0, out_fm
    assert fm.stats()["keyframes"] <= pk.reanchors + 1
    print("selftest OK")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    elif "--replay" in a:
        i = a.index("--replay"); h0 = float(a[a.index("--h0") + 1]) if "--h0" in a else 60.0
        replay(a[i + 1], a[i + 2], a[i + 3], h0)
    else:
        print(__doc__)
