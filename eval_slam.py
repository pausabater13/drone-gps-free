#!/usr/bin/env python3
"""eval_slam.py - how ACCURATE is the real-time 3D map on real drone video?

Purpose : score live_slam.py against an offline reference built from the same frames.
Reference: COLMAP (pycolmap, SIMPLE_RADIAL, one shared camera) on every --every-th frame: the best this footage
          allows without ground truth (global bundle adjustment, its own focal length estimate). Not ground truth:
          its reprojection error is printed.
Live    : LiveSLAM fed in REAL TIME emulation: a frame is processed only if the previous step has finished by its
          arrival time (as in the panel's slam_worker), using the measured step time on this Mac.
Scores  : tracked % of the window; ATE = camera-centre error after a similarity (scale+rotation+shift) alignment,
          as % of the reference path length (scale-free, one camera has no metric scale); ms per frame.
          Run twice: with the assumed focal length and with COLMAP's.
Inputs  : recorder session dir (logs/<ts>_flight), window start/end as local HH:MM:SS, camera name filter.
Outputs : printed table + logs/<date>_eval_slam_<start>.json
Run     : python3 eval_slam.py logs/<ts>_flight HH:MM:SS HH:MM:SS [--cam unknown] [--every 3]
"""
import argparse, datetime, glob, json, os, shutil, sys, time
import cv2, numpy as np


def frames(sess, t0, t1, cam):
    fs = []
    for f in glob.glob(os.path.join(sess, "frames", "*.jpg")):
        b = os.path.basename(f); t = float(b.split("_")[0])
        if t0 <= t <= t1 and (not cam or b.split("_", 1)[1].startswith(cam)):
            fs.append((t, f))
    return sorted(fs)


def colmap(fs, every, work):
    import pycolmap
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work + "/img")
    for t, f in fs[::every]:
        shutil.copy(f, f"{work}/img/{t:.3f}.jpg")
    ro = pycolmap.ImageReaderOptions(); ro.camera_model = "SIMPLE_RADIAL"
    db = work + "/db.db"
    pycolmap.extract_features(db, work + "/img", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro)
    pycolmap.match_sequential(db)
    recs = pycolmap.incremental_mapping(db, work + "/img", work + "/sparse")
    if not recs:
        sys.exit("COLMAP: no reconstruction")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    cam = next(iter(rec.cameras.values()))
    C = {round(float(os.path.splitext(i.name)[0]), 3): np.array(i.projection_center()) for i in rec.images.values()}
    return C, float(cam.params[0]), float(cam.params[3]) if len(cam.params) > 3 else None, rec.compute_mean_reprojection_error(), len(fs[::every])


def run_live(fs, f_px):
    import live_slam
    s = live_slam.LiveSLAM(f=f_px); busy_until = -1e9; out = {}; ms = []; n = 0
    for t, f in fs:
        if t < busy_until:
            continue
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        if g.shape[1] != 640:
            g = cv2.resize(g, (640, 480))
        a = time.time(); r = s.step(g, t); d = time.time() - a
        ms.append(1000 * d); busy_until = t + d; n += 1
        if r["state"] == "tracking":
            out[round(t, 3)] = (np.array([r["x"], r["y"], r["z"]]), getattr(s, "n_segments", 0))
    return out, ms, n


def umeyama(A, B):
    """similarity s,R,t minimising |s R A + t - B|"""
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def score(live, ref, span):
    # compare per live map segment (a new segment has its own unknown scale); report the largest
    best = None
    for seg in sorted(set(v[1] for v in live.values())):
        pairs = []
        for t, (p, sg) in live.items():
            if sg != seg:
                continue
            k = min(ref, key=lambda r: abs(r - t))
            if abs(k - t) < 0.025:
                pairs.append((p, ref[k]))
        if len(pairs) < 6:
            continue
        A, B = np.array([p for p, _ in pairs]), np.array([q for _, q in pairs])
        s, R, tr = umeyama(A, B); e = np.linalg.norm((s * (R @ A.T)).T + tr - B, axis=1)
        L = np.linalg.norm(np.diff(B, axis=0), axis=1).sum() or 1
        r = dict(segment=seg, pairs=len(pairs), path_len=round(L, 3), ate_med_pct=round(100 * np.median(e) / L, 1),
                 ate_max_pct=round(100 * e.max() / L, 1))
        if best is None or r["pairs"] > best["pairs"]:
            best = r
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("sess"); ap.add_argument("start"); ap.add_argument("end")
    ap.add_argument("--cam", default=""); ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--date", default=os.path.basename(ap.parse_known_args()[0].sess.rstrip("/"))[:8])
    a = ap.parse_args()
    day = datetime.datetime.strptime(a.date, "%Y%m%d")
    ts = lambda hms: day.replace(**dict(zip(("hour", "minute", "second"), map(int, hms.split(":"))))).timestamp()
    fs = frames(a.sess, ts(a.start), ts(a.end), a.cam)
    print(f"{len(fs)} frames, {fs[-1][0] - fs[0][0]:.1f} s")
    work = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", f"eval_{a.start.replace(':', '')}")
    ref, f_ref, k1, reproj, n_used = colmap(fs, a.every, work)
    span = fs[-1][0] - fs[0][0]
    import live_slam
    res = dict(window=[a.start, a.end], frames=len(fs), colmap=dict(images=n_used, registered=len(ref), f_px=round(f_ref, 1),
               k1=k1, reproj_px=round(reproj, 2)))
    for name, f in (("assumed_f", live_slam.F_PX), ("colmap_f", f_ref)):
        live, ms, n = run_live(fs, f)
        tr = sorted(live); trk = 100 * len(live) / max(n, 1)
        res[name] = dict(f_px=round(f, 1), processed=n, tracked_pct=round(trk, 1), ms_med=round(float(np.median(ms)), 1),
                         ms_p95=round(float(np.percentile(ms, 95)), 1), segments=len(set(v[1] for v in live.values())),
                         score=score(live, ref, span))
        print(name, json.dumps(res[name]))
    print("colmap", res["colmap"])
    out = f"logs/{datetime.datetime.now():%Y%m%d_%H%M%S}_eval_slam_{a.start.replace(':', '')}.json"
    json.dump(res, open(out, "w"), indent=1, default=float); print(out)
