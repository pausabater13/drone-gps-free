#!/usr/bin/env python3
"""replay.py - run any algorithm on a recorded flight, frame by frame, the same way every time.

Purpose : every flight recorded by flight_recorder.py becomes a reusable test: tune floor
          tracking, live SLAM, marker reading or controllers on real frames without flying again.
Inputs  : a session folder logs/<time>_flight/ (frames/, commands_*.csv, pose.csv, link.csv, events.csv)
Outputs : Session.summary() numbers; run(session, fn, out_csv) writes fn's dicts per frame.
Run     : python3 replay.py <session> --summary
          python3 replay.py <session> --floor     floor tracking on the belly frames -> <session>/replay_floor.csv
          python3 replay.py <session> --slam      live SLAM on the front frames      -> <session>/replay_slam.csv
          python3 replay.py --selftest
"""
import bisect, csv, glob, json, os, sys

import cv2, numpy as np


class Session:
    def __init__(self, path):
        self.dir = path
        self.frame_list = []
        for p in sorted(glob.glob(os.path.join(path, "frames", "*.jpg"))):
            name = os.path.basename(p)[:-4]; t, cam = name.split("_", 1)
            self.frame_list.append((float(t), cam, p))
        self.frame_list.sort()
        self.tables = {}
        for p in glob.glob(os.path.join(path, "*.csv")):
            name = os.path.basename(p)[:-4]
            if name.startswith("replay_"):
                continue
            rows = list(csv.DictReader(open(p)))
            for r in rows:
                r["t"] = float(r["t"])
                if "json" in r:
                    r.update(json.loads(r.pop("json")))
            rows.sort(key=lambda r: r["t"])
            self.tables[name] = (rows, [r["t"] for r in rows])

    def frames(self, camera=None):
        for t, cam, p in self.frame_list:
            if camera and cam != camera:
                continue
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is not None:
                yield t, cam, g

    def at(self, table, t):
        """Newest row of `table` (e.g. 'pose', 'link', 'commands_keys') at or before t, else None."""
        if table not in self.tables:
            return None
        rows, ts = self.tables[table]; i = bisect.bisect_right(ts, t) - 1
        return rows[i] if i >= 0 else None

    @property
    def duration(self):
        ts = [f[0] for f in self.frame_list]
        return ts[-1] - ts[0] if len(ts) > 1 else 0.0

    def summary(self):
        out = {"frames": len(self.frame_list), "duration_s": round(self.duration, 2)}
        for cam in sorted({c for _, c, _ in self.frame_list}):
            ts = [t for t, c, _ in self.frame_list if c == cam]
            gaps = np.diff(ts) if len(ts) > 1 else np.array([])
            out[cam] = {"n": len(ts), "fps": round(len(ts) / (ts[-1] - ts[0]), 1) if len(ts) > 1 and ts[-1] > ts[0] else None,
                        "gaps_over_150ms": int((gaps > 0.15).sum())}
        for name, (rows, ts) in self.tables.items():
            rate = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else None
            out[name] = {"rows": len(rows), "rate_hz": round(rate, 1) if rate else None}
        return out


def run(session, fn, out_csv, camera=None):
    """fn(t, camera, gray, session) -> dict or None; rows written in frame order (deterministic)."""
    rows = []
    for t, cam, g in session.frames(camera):
        r = fn(t, cam, g, session)
        if r:
            rows.append(dict(t=f"{t:.3f}", camera=cam, **r))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("t", "camera"), k))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    return rows


def floor_algo():
    from floor_track import FloorTracker
    tr = FloorTracker(); state = {"ref": False}
    def fn(t, cam, g, s):
        if not state["ref"]:
            state["ref"] = tr.set_reference(g) >= 150
            return {"ref_set": int(state["ref"])}
        r = tr.update(g)
        return {k: round(float(v), 4) for k, v in (r or {}).items() if isinstance(v, (int, float, np.floating))} or {"lost": 1}
    return fn


def slam_algo():
    from live_slam import LiveSLAM
    s = LiveSLAM()
    def fn(t, cam, g, sess):
        p = s.step(g, t); return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()}
    return fn


def selftest():
    import tempfile
    from flight_recorder import synth_session
    with tempfile.TemporaryDirectory() as tmp:
        d = synth_session(tmp); s = Session(d); sm = s.summary()
        assert sm["frames"] == 100 and sm["belly"]["n"] == 60 and sm["front"]["n"] == 40, sm
        assert s.at("pose", 1_800_000_001.02)["x_cm"] == 2.0 * 1.0
        assert s.at("commands_keys", 1_799_999_999.0) is None
        a = run(s, floor_algo(), os.path.join(tmp, "a.csv"), camera="belly")
        b = run(Session(d), floor_algo(), os.path.join(tmp, "b.csv"), camera="belly")
        assert open(os.path.join(tmp, "a.csv")).read() == open(os.path.join(tmp, "b.csv")).read(), "not deterministic"
        dx = [float(r["dx_px"]) for r in a if "dx_px" in r]
        assert len(dx) > 40 and dx[-1] < -50, dx[-5:]     # texture moves left in the image by ~118 px
        print(f"summary {json.dumps({k: sm[k] for k in ('frames', 'belly', 'front')})}; floor replay last dx {dx[-1]:.1f} px; deterministic")
    print("selftest OK")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest(); sys.exit()
    s = Session(a[0])
    if "--summary" in a:
        print(json.dumps(s.summary(), indent=1))
    if "--floor" in a:
        run(s, floor_algo(), os.path.join(a[0], "replay_floor.csv"), camera="belly")
    if "--slam" in a:
        run(s, slam_algo(), os.path.join(a[0], "replay_slam.csv"), camera="front")
