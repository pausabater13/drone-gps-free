#!/usr/bin/env python3
"""depth_scale.py - offline checks of the metric depth scale and the front focal length, with nothing measured by hand.

Purpose : depth_map.py trusts (1) the model's metres and (2) f = 457 px (U). This script checks both against
          independent evidence in the recorded frames, offline (not part of the live loop):
  colmap  : COLMAP SfM (pycolmap, SIFT, sequential matching, SIMPLE_RADIAL self-calibration) on a moving clip ->
            focal length f (D, from the images alone) and, per COLMAP 3D point, model depth / COLMAP depth: the
            spread of that ratio across points and images = how consistent the model's scale is (COLMAP has no
            scale of its own). Also aligns the depth_map.py odometry path (saved *_path.npy) with the COLMAP
            camera path (similarity, Umeyama) -> path error and scale ratio (odometry metres / COLMAP units * s).
  ortho   : floor plane (lower image) and wall plane (upper image) from the model depth; the f that makes them
            perpendicular (D; assumes the wall is vertical, U).
  floorh  : camera height above the floor plane per frame (model metres, f) on a static clip (drone standing).
  frontmap: front_map.py triangulation with the same poses vs the depth voxels (agreement, m).
  belly   : model depth on belly frames (camera looks at the floor) -> median floor distance = height (D).
Run     : python3 depth_scale.py colmap <flight> HH:MM:SS HH:MM:SS [step=10] [path.npy] [fixed_f]
          python3 depth_scale.py ortho  <flight> HH:MM:SS HH:MM:SS
          python3 depth_scale.py floorh <flight> HH:MM:SS HH:MM:SS
          python3 depth_scale.py belly  <flight> HH:MM:SS HH:MM:SS
          python3 depth_scale.py frontmap <flight> HH:MM:SS HH:MM:SS logs/<date>_depthmap_<tag>
Outputs : printed JSON line (M = from the frames, D = derived) + logs/<date>_depthscale_<mode>_<flight>.json
"""
import json, math, os, shutil, sys, time
import cv2, numpy as np
import depth_map as dmap

HERE = os.path.dirname(os.path.abspath(__file__))
SCR = os.environ.get("DEPTH_SCRATCH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "colmap"))


def frames(flight, a, b, cam="front", step=1):
    fr = [f for f in dmap._frames(flight, dmap._hms(flight, a), dmap._hms(flight, b)) if f[1] == cam]
    return fr[::step]


def save(mode, flight, out):
    p = os.path.join(HERE, "logs", f"{time.strftime('%Y%m%d')}_depthscale_{mode}_{os.path.basename(flight).split('_flight')[0]}.json")
    json.dump(out, open(p, "w"), indent=1); print(json.dumps(out)); print("saved", p)


def _sfm(root, fix_f=None):
    """Subprocess without torch (pycolmap and torch each load their own libomp): SfM -> root/sfm.npz."""
    import pycolmap
    img, db = os.path.join(root, "images"), os.path.join(root, "db.db")
    ro = pycolmap.ImageReaderOptions(); ro.camera_model = "SIMPLE_RADIAL"
    opt = pycolmap.IncrementalPipelineOptions()
    if fix_f:                                   # known focal length: COLMAP keeps it (k1 still refined)
        ro.camera_params = f"{float(fix_f)},320,240,0"; opt.ba_refine_focal_length = False
    pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro)
    pycolmap.match_sequential(db)
    recs = pycolmap.incremental_mapping(db, img, os.path.join(root, "sparse"), options=opt)
    if not recs: return
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    cam = next(iter(rec.cameras.values()))
    names, Rs, ts, obs = [], [], [], []
    for iid, im in rec.images.items():
        T = im.cam_from_world() if callable(getattr(im, "cam_from_world", None)) else im.cam_from_world
        names.append(im.name); Rs.append(T.rotation.matrix()); ts.append(np.asarray(T.translation))
        o = [(len(names) - 1, *p2.xy, *rec.points3D[p2.point3D_id].xyz) for p2 in im.points2D if p2.has_point3D()]
        obs += o
    np.savez(os.path.join(root, "sfm.npz"), names=np.array(names), R=np.array(Rs), t=np.array(ts), obs=np.array(obs),
             params=np.asarray(cam.params), n_points=rec.num_points3D())


def colmap(flight, a, b, step=10, path_npy=None, fix_f=None):
    import subprocess
    fr = frames(flight, a, b, step=int(step))
    root = os.path.join(SCR, os.path.basename(flight) + "_" + a.replace(":", ""))
    if os.path.exists(root): shutil.move(root, root + f"_old{int(time.time())}")     # never delete
    img = os.path.join(root, "images"); os.makedirs(img)
    for t, _, p in fr: shutil.copy(p, os.path.join(img, os.path.basename(p)))
    subprocess.run([sys.executable, os.path.abspath(__file__), "_sfm", root] + ([str(fix_f)] if fix_f else []), check=False)
    if not os.path.exists(os.path.join(root, "sfm.npz")): save("colmap", flight, {"error": "no reconstruction"}); return
    S = np.load(os.path.join(root, "sfm.npz")); par = S["params"]; obs = S["obs"]
    import depth_model
    m = depth_model.DepthModel(364)
    ratios, per_img, cams = [], [], []
    for k, name in enumerate(S["names"]):
        R, tt = S["R"][k], S["t"][k]; cams.append((float(str(name).split("_")[0]), *(-R.T @ tt)))
        o = obs[obs[:, 0] == k]
        if len(o) < 10: continue
        D = m.depth(cv2.imread(os.path.join(img, str(name))))
        zc = (o[:, 3:6] @ R.T + tt)[:, 2]; u, v = o[:, 1].astype(int), o[:, 2].astype(int)
        ok = (zc > 0) & (u >= 0) & (u < D.shape[1]) & (v >= 0) & (v < D.shape[0])
        r = D[v[ok], u[ok]] / zc[ok]
        if len(r) >= 10: per_img.append(np.median(r)); ratios += list(r)
    ratios = np.array(ratios); s = float(np.median(ratios)); rel = np.abs(ratios / s - 1); per_img = np.array(per_img)
    out = {"flight": os.path.basename(flight), "clip": [a, b], "step": int(step), "fixed_f": fix_f, "frames_in": len(fr),
           "registered": int(len(S["names"])), "points3D": int(S["n_points"]), "camera_model": "SIMPLE_RADIAL",
           "f_px_colmap_D": round(float(par[0]), 1), "cx_cy": [round(float(par[1]), 1), round(float(par[2]), 1)],
           "k1": round(float(par[3]), 4), "hfov_deg_D": round(math.degrees(2 * math.atan(320 / par[0])), 1),
           "scale_model_per_colmap_unit": round(s, 4), "n_depth_pairs": int(len(ratios)),
           "rel_depth_err_median": round(float(np.median(rel)), 3), "rel_depth_err_p90": round(float(np.percentile(rel, 90)), 3),
           "per_image_scale_sd_over_mean": round(float(per_img.std() / per_img.mean()), 3)}
    if path_npy and os.path.exists(path_npy):
        P = np.load(path_npy); C = np.array(sorted(cams))
        tq = C[:, 0]; ok = (tq >= P[0, 0]) & (tq <= P[-1, 0])
        if ok.sum() >= 5:
            O = np.c_[[np.interp(tq[ok], P[:, 0], P[:, k]) for k in (1, 2, 3)]].T; Q = C[ok, 1:] * s   # COLMAP in model metres
            mo, mq = O.mean(0), Q.mean(0); Oc, Qc = O - mo, Q - mq
            U, S_, Vt = np.linalg.svd(Qc.T @ Oc); dd = np.sign(np.linalg.det(U @ Vt))
            Rr = U @ np.diag([1, 1, dd]) @ Vt
            sc = float(np.sum(S_ * [1, 1, dd]) / np.sum(Oc ** 2))     # Q ~ sc * R O
            err = np.linalg.norm(Qc - sc * Oc @ Rr.T, axis=1)
            out.update({"odom_vs_colmap_n": int(ok.sum()), "odom_scale_vs_colmap_x_s": round(sc, 3),
                        "odom_path_err_m_median": round(float(np.median(err)), 3), "odom_path_err_m_max": round(float(err.max()), 3),
                        "colmap_path_len_m": round(float(np.sum(np.linalg.norm(np.diff(Q, axis=0), axis=1))), 2),
                        "odom_path_len_m": round(float(np.sum(np.linalg.norm(np.diff(O, axis=0), axis=1))), 2)})
    save("colmap" + (f"_f{fix_f}" if fix_f else ""), flight, out)


def _planes(P, K_rows):
    """Floor (normal ~ -y) in lower rows, wall (normal ~ -z, facing the camera) in upper rows; RANSAC; returns normals."""
    rng = np.random.default_rng(0)

    def fit(Q, want, cos_min):
        best, bi = None, 0
        for _ in range(200):
            s = Q[rng.choice(len(Q), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
            if nn < 1e-9: continue
            n /= nn; n = n if n @ want > 0 else -n
            if n @ want < cos_min: continue
            inl = np.abs((Q - s[0]) @ n) < 0.02 * np.median(Q[:, 2])
            if inl.sum() > bi: bi, best = inl.sum(), inl
        if best is None or bi < 0.3 * len(Q): return None
        R = Q[best]; _, _, vt = np.linalg.svd(R - R.mean(0)); n = vt[2]
        return n if n @ want > 0 else -n
    return fit


def ortho(flight, a, b):
    import depth_model
    m = depth_model.DepthModel(364); fs = frames(flight, a, b)[::25]
    res = []
    for t, _, p in fs:
        D = m.depth(cv2.imread(p)); H, W = D.shape
        v, u = np.mgrid[4:H:8, 4:W:8]; z = D[v, u]
        lowm = v > 0.6 * H; upm = v < 0.25 * H
        best = None
        fit = _planes(None, None)
        angs = []
        for f in np.arange(250, 901, 10):
            P = np.c_[(u.ravel() - W / 2) / f, (v.ravel() - H / 2) / f, np.ones(u.size)] * z.ravel()[:, None]
            nf = fit(P[lowm.ravel()], np.array([0, -1.0, 0]), 0.6); nw = fit(P[upm.ravel()], np.array([0, 0, -1.0]), 0.6)
            if nf is None or nw is None: angs.append(np.nan); continue
            angs.append(math.degrees(math.acos(abs(nf @ nw))))
        angs = np.array(angs); fgrid = np.arange(250, 901, 10)
        if np.all(np.isnan(angs)): continue
        i = int(np.nanargmin(np.abs(angs - 90)))
        res.append({"t": round(t, 2), "f_px": int(fgrid[i]), "angle_at_457": round(float(angs[np.argmin(np.abs(fgrid - 457))]), 1)})
    fv = np.array([r["f_px"] for r in res]) if res else np.array([np.nan])
    save("ortho", flight, {"flight": os.path.basename(flight), "clip": [a, b], "n_frames": len(res),
                           "f_px_median_D": float(np.median(fv)), "f_px_p10_p90": [float(np.percentile(fv, 10)), float(np.percentile(fv, 90))],
                           "per_frame": res[:40]})


def floorh(flight, a, b, f=None):
    import depth_model
    f = f or dmap._f_px()[0]
    m = depth_model.DepthModel(364); fs = frames(flight, a, b)[::10]
    hs = []
    for t, _, p in fs:
        D = m.depth(cv2.imread(p)); H, W = D.shape; v, u = np.mgrid[4:H:8, 4:W:8]
        P = np.c_[(u.ravel() - W / 2) / f, (v.ravel() - H / 2) / f, np.ones(u.size)] * D[v, u].ravel()[:, None]
        r = dmap.floor_plane(P[(v.ravel() > 0.45 * H)])
        if r: hs.append(r[1])
    hs = np.array(hs)
    save("floorh", flight, {"flight": os.path.basename(flight), "clip": [a, b], "f_px": f, "n_frames": len(fs),
                            "n_with_floor": int(len(hs)), "cam_height_m_median_D": round(float(np.median(hs)), 4) if len(hs) else None,
                            "cam_height_m_sd": round(float(hs.std()), 4) if len(hs) else None,
                            "cam_height_m_p10_p90": [round(float(np.percentile(hs, q)), 4) for q in (10, 90)] if len(hs) else None})


def belly(flight, a, b):
    import depth_model
    m = depth_model.DepthModel(364); fs = frames(flight, a, b, cam="belly")[::20]
    rows = []
    for t, _, p in fs:
        im = cv2.imread(p)
        if im is None or im.std() < 8: continue                     # grey frame (on the ground / dark)
        D = m.depth(im); c = D[120:360, 160:480]
        rows.append((round(t, 2), round(float(np.median(c)), 3), round(float(np.percentile(c, 90) / np.percentile(c, 10)), 2)))
    h = np.array([r[1] for r in rows]) if rows else np.array([np.nan])
    save("belly", flight, {"flight": os.path.basename(flight), "clip": [a, b], "n_frames": len(rows),
                           "floor_dist_m_median_D": round(float(np.median(h)), 3),
                           "floor_dist_m_p10_p90": [round(float(np.percentile(h, 10)), 3), round(float(np.percentile(h, 90)), 3)],
                           "rows": rows[::max(1, len(rows) // 40)]})


def frontmap(flight, a, b, base):
    """front_map.py triangulation (ORB pairs, poses given) on the same frames with the depth_map odometry poses
    (base = logs/..._depthmap_<tag> prefix: *_path.npy, *_points.npy) -> distance of each triangulated point to the
    nearest depth-map voxel. Same f (depth_map F_DEPTH_PX) for both. Pitch/roll of the odometry are dropped
    (front_map assumes a level camera; it refines the relative rotation from the image)."""
    import front_map
    from scipy.spatial import cKDTree
    P = np.load(base + "_path.npy"); V = np.load(base + "_points.npy"); f = dmap._f_px()[0]
    fm = front_map.FrontMapper(f=f, yaw_off=0.0, pitch=0.0)
    for t, _, p in frames(flight, a, b):
        if t < P[0, 0] or t > P[-1, 0]: continue
        i = int(np.searchsorted(P[:, 0], t))
        if i >= len(P) or abs(P[i, 0] - t) > 0.06: continue          # only frames the depth map used
        q = {"x_cm": P[i, 1] * 100, "y_cm": P[i, 2] * 100, "h_cm": P[i, 3] * 100, "yaw_deg": P[i, 4]}
        fm.add(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY), t, q)
    T = np.array(fm.pts, float).reshape(-1, 3) / 100.0
    out = {"flight": os.path.basename(flight), "clip": [a, b], "base": os.path.basename(base), "f_px": f,
           "frontmap": fm.stats(), "n_tri_points": int(len(T))}
    if len(T) >= 10 and len(V):
        d = cKDTree(V).query(T)[0]
        out.update({"nn_to_depth_voxel_m_median": round(float(np.median(d)), 3), "nn_p90": round(float(np.percentile(d, 90)), 3),
                    "frac_within_0.3m": round(float((d < 0.3).mean()), 3)})
    save("frontmap", flight, out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit()
    {"colmap": colmap, "ortho": ortho, "floorh": floorh, "belly": belly, "_sfm": _sfm, "frontmap": frontmap}[a[0]](*a[1:])
