#!/usr/bin/env python3
"""front_anchor.py - room-fixed position from short FRONT-camera glances while the BELLY camera holds the drone.

Purpose : belly plus front camera plan. Small GPS-free drones hold position with a
          downward camera (floor flow + map; PX4Flow, Honegger et al. ICRA 2013, doi:10.1109/ICRA.2013.6630805; SVO,
          Forster et al. ICRA 2014, doi:10.1109/ICRA.2014.6906584) and use the forward view to place themselves in the
          room. The drone streams one camera at a time (drone_video.py, M), so the front view comes as glances
          (glance.py: one front frame per glance, belly blind median 0.45 s, max 0.84 s, 17/17 ok, M).
Method  : the first glance that is sharp and textured (>= REF_MIN_KP ORB keypoints, sharpness >= REF_MIN_LAP) becomes
          the REFERENCE: ORB keypoints + 3-D from the pretrained depth model on that frame (Depth Anything V2 Metric,
          Doc; on sharp frames it is consistent, on blurred ones it is not: depth heatmaps, M). Every later glance:
          ORB ratio-test matches to the reference -> PnP RANSAC -> camera position in the reference camera frame
          (relocalisation as in ORB-SLAM, Mur-Artal et al. T-RO 2015, doi:10.1109/TRO.2015.2463671).
Axes    : upright picture; reference camera frame x right, y down, z forward -> right = x, up = -y, fwd = z (metres,
          depth-model scale, U).
Inputs  : FrontAnchor.feed(t, bgr_upright) -> dict(t, right, up, fwd, yaw_deg, inl, n_match) or None (+ .msg why).
Outputs : .ref (set once), .n_ok, .n_fail, .msg.
Run     : python3 front_anchor.py --selftest   (synthetic textured scene, known camera shift; seconds)
"""
import math, sys
import numpy as np

F_PX, CX, CY = 540.0, 320.0, 240.0     # same intrinsics as front_pose (U: module shared with the belly camera)
K_MAT = np.array([[F_PX, 0, CX], [0, F_PX, CY], [0, 0, 1.0]])
N_ORB = 1500
REF_CAND, REF_MIN_KP = 3, 100          # reference = the glance with the most ORB keypoints among the first 3 usable ones
                                       # (>= 100 = 4x MIN_INL). A fixed sharpness bar (80, the on-ground gate's) refused all
                                       # 17 glances of one flight: settled but dim (mean ~71) and soft (sharpness 28-48), M
Z_MIN, Z_MAX = 0.2, 30.0               # m kept from the depth model
RATIO = 0.8
REPROJ_PX = 4.0
MIN_INL, MIN_INL_FRAC = 12, 0.4        # accept a glance's pose. 25 -> 12: low-light glances have 100-220
                                       # keypoints and 7-25 ratio-test matches (M, saved glances); a wrong pose is still
                                       # kept out of the filter by the 3-glance / 15 cm agreement with the belly
MAX_STEP_M = 1.0                       # a pose > 1 m from the previous accepted one is refused (hover, D)


def _cv():
    import cv2
    return cv2


class FrontAnchor:
    def __init__(self, depth_fn=None):
        self.depth_fn = depth_fn
        self.ref = None                 # (descriptors, 3-D points in the reference camera frame, t)
        self.cands = []                 # (n keypoints, t, bgr) of the first glances, before the reference is chosen
        self.last = None
        self.n_ok = self.n_fail = 0
        self.msg = "front anchor: no glance yet"

    def _depth(self, bgr):
        if self.depth_fn is None:
            import upright
            self.depth_fn = lambda im: upright.model().depth(im)
        return self.depth_fn(bgr)

    def feed(self, t, bgr):
        cv2 = _cv()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        kp, des = cv2.ORB_create(N_ORB).detectAndCompute(gray, None)
        nkp = 0 if des is None else len(kp)
        if self.ref is None:
            if nkp < REF_MIN_KP:
                self.msg = f"front anchor: glance not usable as reference (kp {nkp}, sharpness {lap:.0f})"
                return None
            self.cands.append((nkp, t, bgr, kp, des))
            if len(self.cands) < REF_CAND:
                self.msg = f"front anchor: reference candidate {len(self.cands)}/{REF_CAND} (kp {nkp}, sharpness {lap:.0f})"
                return None
            nkp, t, bgr, kp, des = max(self.cands, key=lambda c: c[0]); self.cands = []
            uv = np.array([k.pt for k in kp], np.float32)
            D = self._depth(bgr)
            if D.shape[:2] != gray.shape[:2]:
                D = cv2.resize(D, (gray.shape[1], gray.shape[0]))
            z = D[uv[:, 1].astype(int), uv[:, 0].astype(int)]
            ok = (z > Z_MIN) & (z < Z_MAX)
            P = np.stack([(uv[ok, 0] - CX) * z[ok] / F_PX, (uv[ok, 1] - CY) * z[ok] / F_PX, z[ok]], 1)
            self.ref = (des[ok], P.astype(np.float32), t)
            self.last = dict(t=t, right=0.0, up=0.0, fwd=0.0, yaw_deg=0.0, inl=int(ok.sum()), n_match=int(ok.sum()),
                             ref=True)          # not fused: the filter aligns on the first MATCHED glance (its own time)
            self.msg = (f"front anchor: reference set ({int(ok.sum())} points, median depth {np.median(z[ok]):.1f} m, "
                        f"best of {REF_CAND}; poses are relative to that glance's time)")
            return dict(self.last)
        if nkp < MIN_INL:
            self.n_fail += 1; self.msg = f"front anchor: {nkp} keypoints"
            return None
        dr, Pr, _ = self.ref
        m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des, dr, k=2)
        good = [p[0] for p in m if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
        if len(good) < MIN_INL:
            self.n_fail += 1; self.msg = f"front anchor: {len(good)} matches"
            return None
        p2 = np.array([kp[g.queryIdx].pt for g in good], np.float32); P3 = Pr[[g.trainIdx for g in good]]
        okp, rv, tv, inl = cv2.solvePnPRansac(P3, p2, K_MAT, None, reprojectionError=REPROJ_PX, iterationsCount=300,
                                              flags=cv2.SOLVEPNP_EPNP)
        if not okp or inl is None or len(inl) < MIN_INL or len(inl) < MIN_INL_FRAC * len(good):
            self.n_fail += 1
            self.msg = f"front anchor: PnP {0 if inl is None else len(inl)} inliers of {len(good)}"
            return None
        i = inl[:, 0]
        okp, rv, tv = cv2.solvePnP(P3[i], p2[i], K_MAT, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        R, _ = cv2.Rodrigues(rv); c = -R.T @ tv[:, 0]
        yaw = math.degrees(math.atan2(R[2, 0], R[2, 2]))      # rotation about the camera y axis (D sign: selftest)
        pose = dict(t=t, right=float(c[0]), up=float(-c[1]), fwd=float(c[2]), yaw_deg=-yaw, inl=int(len(i)),
                    n_match=len(good))
        if self.last is not None and math.dist((pose["right"], pose["up"], pose["fwd"]),
                                               (self.last["right"], self.last["up"], self.last["fwd"])) > MAX_STEP_M:
            self.n_fail += 1
            self.msg = f"front anchor: jump refused ({pose['right']:+.2f},{pose['up']:+.2f},{pose['fwd']:+.2f} m)"
            return None
        self.last = pose; self.n_ok += 1
        self.msg = (f"front anchor: right {pose['right']:+.2f} up {pose['up']:+.2f} fwd {pose['fwd']:+.2f} m yaw "
                    f"{pose['yaw_deg']:+.1f} deg inl {pose['inl']}/{len(good)}")
        return dict(pose)


class GlanceClient:
    """Panel side of the anchor: /glance_on?every=E, then polls /glance (json) every POLL_S; for each new successful
    glance fetches /glance.jpg (already upright), runs FrontAnchor.feed in this thread and calls on_result(t, pose).
    windows() = predicted blind windows (the panel starts a glance at last start + every, glance.worker), for the
    watchdog's lost rule. Sends nothing to the drone itself (the panel's glance worker sends only 42 79)."""
    POLL_S, WIN_S = 0.25, 2.3            # window >= glance switch 0.8 + settle 0.35 + back 1.0 timeouts (glance.py) + margin

    def __init__(self, panel_url, on_result, log=print, anchor=None, get=None):
        import threading
        self.base = panel_url.rsplit("/panel", 1)[0]
        self.on_result, self.log, self.fa = on_result, log, anchor or FrontAnchor()
        self.get = get or self._get
        self.every, self.t_on, self.last_n, self.last_t = None, None, None, None
        self._stop = threading.Event(); self._th = None

    def _get(self, path, timeout=1.0):
        import urllib.request
        return urllib.request.urlopen(self.base + path, timeout=timeout).read()

    def start(self, every_s, now):
        import threading, json
        if self._th is not None:
            return
        self.every, self.t_on = float(every_s), now
        try:
            j = json.loads(self.get(f"/glance_on?every={every_s:g}"))
            self.last_n = j.get("n"); self.last_t = (j.get("last") or {}).get("t")
            self.log(f"front anchor: glances on every {every_s:g} s (panel n {self.last_n})")
        except Exception as e:
            self.log("front anchor: /glance_on failed", type(e).__name__); return
        self._th = threading.Thread(target=self._run, daemon=True); self._th.start()

    def stop(self):
        if self._th is None:
            return
        self._stop.set(); self._th = None
        try:
            self.get("/glance_off")
            self.log("front anchor: glances off")
        except Exception as e:
            self.log("front anchor: /glance_off failed", type(e).__name__)

    def windows(self):
        w = []
        if self.t_on is not None:
            w.append((self.t_on, self.t_on + self.WIN_S))
        if self.last_t is not None and self.every:
            w.append((self.last_t, self.last_t + self.WIN_S))
            w.append((self.last_t + self.every, self.last_t + self.every + self.WIN_S))
        return w

    def _run(self):
        import json, cv2
        while not self._stop.wait(self.POLL_S):
            try:
                j = json.loads(self.get("/glance", 0.5))
            except Exception:
                continue
            n, last = j.get("n"), j.get("last") or {}
            if n == self.last_n:
                continue
            self.last_n, self.last_t = n, last.get("t", self.last_t)
            if not last.get("ok"):
                self.log(f"front anchor: glance failed ({last.get('why', '')})"); continue
            try:
                jp = self.get("/glance.jpg")
                im = cv2.imdecode(np.frombuffer(jp, np.uint8), cv2.IMREAD_COLOR)
            except Exception as e:
                self.log("front anchor: /glance.jpg failed", type(e).__name__); continue
            if im is None:
                continue
            tf = float(last.get("t", 0.0)) + float(last.get("front_after_s") or 0.0)
            try:                                 # every glance kept for diagnosis (without saved images, 1-10 match failures cannot be diagnosed)
                if self.get != self._get:            # not from a selftest's fake panel
                    raise RuntimeError("fake panel")
                import os, time as _t
                d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", _t.strftime("%Y%m%d") + "_glances")
                os.makedirs(d, exist_ok=True)
                open(os.path.join(d, f"{tf:.3f}_glance.jpg"), "wb").write(jp)
            except Exception:
                pass
            m = self.fa.feed(tf, im)
            self.log(self.fa.msg + f" (glance blind {last.get('blind_s')} s)")
            if m is not None and not m.get("ref"):
                self.on_result(tf, m)


def selftest():
    """Synthetic: a textured wall 3 m ahead + textured floor; the camera moves 0.10 m right, 0.05 m up, 0.20 m forward;
    the anchor must report it within 2 cm, and a blank glance must not set the reference."""
    cv2 = _cv()
    rng = np.random.default_rng(2)
    tex = cv2.resize((rng.random((240, 320)) * 255).astype(np.uint8), (2400, 1600), interpolation=cv2.INTER_NEAREST)
    tex = cv2.GaussianBlur(tex, (3, 3), 0)
    W, Hh = 2400, 1600; S = 0.0025                        # wall texture: 2.5 mm per texel pixel, centred on the axis

    def render(cam):                                     # camera centre (x right, y down, z fwd), no rotation
        Zw = 3.0 - cam[2]
        xs, ys = np.meshgrid(np.arange(640), np.arange(480))
        X = (xs - CX) * Zw / F_PX + cam[0]; Y = (ys - CY) * Zw / F_PX + cam[1]
        mx, my = (X / S + W / 2).astype(np.float32), (Y / S + Hh / 2).astype(np.float32)
        g = cv2.remap(tex, mx, my, cv2.INTER_LINEAR)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    depth = lambda im: np.full(im.shape[:2], 3.0, np.float32)
    fa = FrontAnchor(depth)
    assert fa.feed(0.0, np.zeros((480, 640, 3), np.uint8)) is None and fa.ref is None, "blank glance = no reference"
    for k in range(REF_CAND):
        r0 = fa.feed(0.1 + 0.01 * k, render((0.0, 0.0, 0.0)))
    assert r0 is not None and fa.ref is not None, fa.msg
    truth = (0.10, -0.05, 0.20)                          # x right, y down (-0.05 = up 5 cm), z forward
    r = fa.feed(1.0, render(truth))
    assert r is not None, fa.msg
    err = (r["right"] - 0.10, r["up"] - 0.05, r["fwd"] - 0.20)
    assert max(abs(e) for e in err) < 0.02, (r, fa.msg)
    print(f"front_anchor selftest OK: right {r['right']:+.3f} up {r['up']:+.3f} fwd {r['fwd']:+.3f} m "
          f"(truth +0.100 +0.050 +0.200), inl {r['inl']}/{r['n_match']}")
    return True


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
