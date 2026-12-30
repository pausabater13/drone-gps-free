#!/usr/bin/env python3
"""flight_recorder.py - black box: every flight saved on one clock, so it can be replayed and used to fit the simulator.

Purpose : without synchronised logs a flight teaches nothing. One session folder holds every
          video frame, every command sent, every pose estimate, every link reading and events.
Outputs : logs/<YYYYMMDD_HHMMSS>_flight/
            frames/<epoch>_<camera>.jpg    JPEG bytes exactly as received
            commands_<source>.csv          t, mono, roll, pitch, throttle, yaw, flags   (one file per
                                           process, so drone_keys.py and missions can write in parallel)
            pose.csv                       t, mono, json (the pose dict)
            link.csv                       t, mono, rssi_dbm, ping_ms, complete_pct, fps
            events.csv                     t, mono, text  (camera switch, hold, takeoff, land ...)
            meta.json                      start, versions, dropped frame count
Clock   : t = time.time() (epoch, comparable across processes on this Mac); mono = time.monotonic().
Use     : rec = Recorder(); rec.frame(jpeg, t, "belly"); rec.cmd(t, r, p, th, y, flags, "keys"); ...
          another process: Recorder(session=latest_session()) appends its own commands file.
Run     : python3 flight_recorder.py --selftest
"""
import shutil, csv, datetime, json, os, queue, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "logs")


def latest_session(root=ROOT):
    s = sorted(d for d in os.listdir(root) if d.endswith("_flight")) if os.path.isdir(root) else []
    return os.path.join(root, s[-1]) if s else None


MIN_FREE_GB = 8.0          # stop saving frames below this much free disk (commands/pose/events keep logging)


class Recorder:
    def __init__(self, root=ROOT, session=None, info=None):
        self.dir = session or os.path.join(root, datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_flight")
        os.makedirs(os.path.join(self.dir, "frames"), exist_ok=True)
        self.lock = threading.Lock(); self.files = {}; self.dropped = 0; self.n_frames = 0; self.disk_full = False
        self.q = queue.Queue(maxsize=200)
        self.writer = threading.Thread(target=self._write_frames, daemon=True); self.writer.start()
        meta = os.path.join(self.dir, "meta.json")
        if not os.path.exists(meta):
            import numpy, cv2
            json.dump({"start": time.time(), "clock": "t = epoch (time.time), mono = time.monotonic",
                       "numpy": numpy.__version__, "cv2": cv2.__version__, "info": info or {}}, open(meta, "w"), indent=1)

    def _csv(self, name, header):
        if name not in self.files:
            path = os.path.join(self.dir, name); new = not os.path.exists(path)
            f = open(path, "a", newline="", buffering=1); w = csv.writer(f)
            if new:
                w.writerow(header)
            self.files[name] = (f, w)
        return self.files[name][1]

    def _row(self, name, header, row):
        with self.lock:
            self._csv(name, header).writerow(row)

    def frame(self, jpeg, t, camera="unknown"):
        try:
            self.q.put_nowait((jpeg, t, camera))
        except queue.Full:
            self.dropped += 1

    def _write_frames(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            jpeg, t, cam = item
            if self.n_frames % 250 == 0:             # every ~10 s: keep the Mac's disk from filling
                free_gb = shutil.disk_usage(self.dir).free / 1e9
                if free_gb < MIN_FREE_GB and not self.disk_full:
                    self.disk_full = True
                    self.event(time.time(), f"frames STOPPED: disk free {free_gb:.1f} GB < {MIN_FREE_GB} GB")
                elif free_gb >= MIN_FREE_GB + 1:
                    self.disk_full = False
            if self.disk_full:
                self.dropped += 1; continue          # n_frames stays put, so free space is re-checked every frame
            with open(os.path.join(self.dir, "frames", f"{t:.3f}_{cam}.jpg"), "wb") as f:
                f.write(jpeg)
            self.n_frames += 1

    def cmd(self, t, roll, pitch, throttle, yaw, flags=0, source="keys"):
        self._row(f"commands_{source}.csv", ["t", "mono", "roll", "pitch", "throttle", "yaw", "flags"],
                  [f"{t:.4f}", f"{time.monotonic():.4f}", roll, pitch, throttle, yaw, flags])

    def pose(self, t, d):
        self._row("pose.csv", ["t", "mono", "json"], [f"{t:.4f}", f"{time.monotonic():.4f}", json.dumps(d)])

    def flow(self, t, d):
        self._row("flow.csv", ["t", "mono", "vx", "vy", "resp", "ok"],
                  [f"{t:.4f}", f"{time.monotonic():.4f}"] + [d.get(k) for k in ("vx", "vy", "resp", "ok")])

    def link(self, t, d):
        self._row("link.csv", ["t", "mono", "rssi_dbm", "ping_ms", "complete_pct", "fps"],
                  [f"{t:.4f}", f"{time.monotonic():.4f}"] + [d.get(k) for k in ("rssi_dbm", "ping_ms", "complete_pct", "fps")])

    def event(self, t, text):
        self._row("events.csv", ["t", "mono", "text"], [f"{t:.4f}", f"{time.monotonic():.4f}", text])

    def close(self):
        self.q.put(None); self.writer.join(timeout=5)
        with self.lock:
            for f, _ in self.files.values():
                f.close()
            self.files = {}
        meta = os.path.join(self.dir, "meta.json"); m = json.load(open(meta))
        m.setdefault("closed", []).append({"t": time.time(), "frames": self.n_frames, "dropped": self.dropped})
        json.dump(m, open(meta, "w"), indent=1)


def synth_session(root, seconds=5.0, seed=0):
    """Fake 5-s flight for tests: drifting noise texture (belly), commands from two 'processes'."""
    import cv2, numpy as np
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur((rng.random((900, 1200)) * 255).astype(np.uint8), (0, 0), 2)
    tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX)
    rec = Recorder(root=root); t0 = 1_800_000_000.0
    def frames():
        for i in range(int(seconds * 20)):
            t = t0 + i * 0.05; cam = "belly" if t - t0 < seconds * 0.6 else "front"
            ox = int(100 + 40 * (t - t0))                      # moving right 40 px/s
            img = tex[100:580, ox:ox + 640]
            rec.frame(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), t, cam)
            rec.pose(t, {"x_cm": 2.0 * (t - t0), "y_cm": 0.0})
            if i % 60 == 0:
                rec.link(t, {"rssi_dbm": -40, "ping_ms": 2.0, "complete_pct": 85, "fps": 20})
    th = threading.Thread(target=frames); th.start()
    rec2 = Recorder(session=rec.dir)
    for k in range(int(seconds * 28)):
        rec2.cmd(t0 + k / 28, 500, 520, 500, 500, 0, source="keys")
    rec.event(t0 + seconds * 0.6, "camera switch -> front")
    th.join(); rec.close(); rec2.close()
    return rec.dir


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        d = synth_session(tmp)
        n = len(os.listdir(os.path.join(d, "frames")))
        cmds = sum(1 for _ in open(os.path.join(d, "commands_keys.csv"))) - 1
        m = json.load(open(os.path.join(d, "meta.json")))
        assert n == 100 and cmds == 140, (n, cmds)
        assert latest_session(tmp) == d
        print(f"frames {n}, commands {cmds}, dropped {sum(c['dropped'] for c in m['closed'])}")
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
