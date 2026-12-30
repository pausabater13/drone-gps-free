#!/usr/bin/env python3
"""drone_video.py - live video from the WIFI_4K drone in the browser, with quality and latency numbers.

Purpose : show the drone camera live on the Mac and measure it: frames per second, share of
          complete frames, bitrate, frame age, and glass-to-glass latency.
Source  : via the phone (default; Mac stays online, see drone_phone.py) or --direct (Mac on
          the drone WiFi). The drone streams 640x480 JPEGs after 42 76 to UDP 8080.
Cameras (found by probing the video port): 42 79 toggles front <-> belly camera, 42 78
          toggles a 180-degree image flip. Only one camera streams at a time; a switch blanks the
          picture and settles in ~0.1-0.3 s (auto-exposure).
Stream format (measured from stream dumps): every datagram starts with an
          8-byte header  [frame id][last 0/1][n][02 54 5A 48 00]; on the last datagram n = number
          of datagrams in the frame; non-last datagrams are 1472 B; the last ends with a 5-byte
          trailer after FF D9. The pipe through the phone loses datagram boundaries, so datagrams
          are found by their header signature. Frames with a missing datagram are dropped
          (shown as 'incomplete'), never displayed half grey.
Drone type: the drone answers 42 76 on the video socket with an 8-byte packet 55 00 0N 00 00 00 0N 99. It is the
          PROTOCOL / hardware type, NOT the active camera (Doc: app's BaseCmd.setCameraType: type 1 = 8-byte
          control packet, 2 = 20-byte). The Assembler strips these packets from the byte stream (they would corrupt
          the datagram around them) -> /panel "drone_type" + "drone_type_age_s", changes in the black-box events and
          logs/<date>_drone_type.csv. The video header bytes are the same for both cameras: the drone never says which
          camera it shows, so the label comes from the picture (below).
Camera label (/panel "camera" + "camera_source"; only the label, nothing is sent; every change goes to the events):
          a. flat frame (sd < 3 on a 64x48 thumbnail) for 0.5 s -> belly (M: belly on the ground
             streams flat grey 128, sd < 0.01; in another run it streamed dark, mean 19, sd 1.05).
          b. textured (sd > 8) for 1 s within 5 s after start or a /cam toggle, and no take-off reported by
             drone_keys (POST /autohold "takeoff"; if it never reported, assumed on the ground) -> front.
          c. /cam flips the label only if the picture changes within 1.5 s (flat <-> textured, or mean thumbnail
             difference > 20 grey levels, U); else the label is kept and "toggle not confirmed" is logged.
          The label buttons override until a or b fires again. a and b are off with --sim.
Mapping : 'Map on' runs live_slam.py on the picture (front camera): a scale-free 3D point map of
          the place plus the camera path, each path point coloured by the link quality measured at
          that moment (phone RSSI, share of complete frames). GET /slam returns it as JSON.
Flow    : every belly frame -> floor_flow.FloorFlow (camera px/s, no map) -> /panel "flow" (auto-trim, drone_keys B).
Overlay : drone_keys POSTs its auto-hold state to /autohold (~10 Hz); the page draws it on the belly video: crosshair =
          the drone, ring = the hold spot (where the floor point under the drone at B is now), cyan arrow = forward now,
          orange dashed arrow = forward at B (heading reference), error text; the belly frame at B = /autohold_ref.
Hold    : 'Hold here' starts floor_map.FloorMap at that frame (pose for hold_ctrl via /panel); --posekeeper = old chain.
Room map: 'Room map on' runs room_map.py: belly camera -> floor_map (where the drone is), timed front-camera
          glances (camera toggles only) -> front_map (walls and objects); GET /room = top view with heights.
Depth map: 'Depth map on' (default off) runs depth_map.py on the newest FRONT frame: pretrained metric depth
          (Depth Anything V2 Small) -> 3D voxel map; belly frames give the pose when present, else front odometry.
          Sends nothing to the drone. GET /depth (json), /depth.png (top view).
Pages   : http://127.0.0.1:8770/         live view + numbers + camera buttons
          http://127.0.0.1:8770/latency  point the drone camera at this page: it flips black/white
                                         every 1.5 s; the server times when the flip arrives in the video.
Outputs : logs/<time>_video_stats.csv (one row per second: video quality, phone-drone RSSI and ping,
          camera, belly-camera pose); --record = black box (flight_recorder.py): every complete JPEG,
          pose, link reading and camera switch in logs/<time>_flight/, replayable with replay.py.
          /checker shows the calibration checkerboard (cam_calib.py).
Missions: the panel only measures; drone_keys.py flies them. /panel carries "markers" (marker_worker:
          camera pose on markers/layout.json and relative to pad id 0, each with its frame time "t"; also in
          the black box as "markers {json}" events) and "complete_pct_1s"; /frame returns the newest JPEG
          (header X-Frame-T) for the front-camera demos. --sim adds "sim_truth"; --sim-scene layout puts the
          layout markers + pad on the simulated floor (or a .json {"floor": [...], "room": {...}}).
Run     : python3 drone_video.py            then open http://127.0.0.1:8770/
          python3 drone_video.py --selftest
"""
import argparse, json, math, os, re, socket, statistics, sys, threading, time, datetime
import glance                                   # front glances while on the belly camera
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drone_wifi import LOGDIR

DRONE, VPORT, HTTP_PORT = "192.168.4.153", 8080, 8770
JPEG_NOISE = re.compile(rb"^Corrupt JPEG data: \d+ extraneous bytes? before marker 0xd9\s*$")
jpeg_noise_n = [0]


def quiet_jpeg_warning():
    """libjpeg (inside cv2.imdecode) prints 'Corrupt JPEG data: 1 extraneous bytes before marker 0xd9' to the C
    stderr for many drone frames. The stray byte sits before the end marker and varies (00, 01, 63, ...: measured on
    3000 recorded frames), so it cannot be cut safely without parsing the entropy data (cutting a guessed
    byte made 'premature end' errors). Instead fd 2 goes through a pipe that drops exactly that line (counted in
    jpeg_noise_n) and forwards everything else, real JPEG errors and tracebacks included. Restored at exit."""
    import atexit
    orig = os.dup(2); r, w = os.pipe(); os.dup2(w, 2); os.close(w)

    def pump():
        buf = b""
        while True:
            d = os.read(r, 65536)
            if not d:
                break
            buf += d
            *lines, buf = buf.split(b"\n")
            keep = [l for l in lines if not JPEG_NOISE.match(l)]
            jpeg_noise_n[0] += len(lines) - len(keep)
            out = [l + b"\n" for l in keep]
            if out:
                os.write(orig, b"".join(out))
        if buf:
            os.write(orig, buf)
    th = threading.Thread(target=pump, daemon=True); th.start()

    def restore():
        sys.stderr.flush(); os.dup2(orig, 2); th.join(1.0)   # last write end closed -> pump drains and stops
        if jpeg_noise_n[0]:
            os.write(orig, f"(dropped {jpeg_noise_n[0]} libjpeg 'extraneous bytes before 0xd9' warnings)\n".encode())
    atexit.register(restore)
SIG = re.compile(rb"\x02\x54\x5a\x48\x00")     # header bytes 3..7
DRONETYPE_RE = re.compile(rb"\x55\x00([\x01\x02])\x00\x00\x00\1\x99")   # drone -> app: protocol type (Doc, app)


class Assembler:
    """Feeds raw bytes, yields (jpeg, complete, t_last_datagram)."""
    def __init__(self):
        self.buf = b""; self.fid = None; self.parts = []
        self.trailer = None                         # bytes after FF D9 of the newest complete frame (5 B; telemetry? U)
        self.drone_types = []                       # (N, t) drone-type packets found since the caller last emptied it

    def _finish(self, now):
        out = None
        if self.parts:
            last = [d for d in self.parts if d[1] == 1]
            n_want = last[0][2] if last else None
            ok = n_want == len(self.parts) and all(len(d) == 1472 for d in self.parts if d[1] == 0)
            if ok:
                body = b"".join(d[8:] for d in self.parts if d[1] == 0) + last[0][8:]
                end = body.rfind(b"\xff\xd9")
                self.trailer = body[end + 2:]
                out = (body[:end + 2], True, now)
            else:
                out = (None, False, now)
        self.parts = []
        return out

    def feed(self, data, now):
        self.buf += data; out = []
        if b"\x55\x00" in self.buf:              # drone-type packets: record and cut out (a split one waits in buf;
            for m in DRONETYPE_RE.finditer(self.buf):  # a chance match inside JPEG data is ~2^-55 per byte, D)
                self.drone_types.append((m.group(1)[0], now))
            self.buf = DRONETYPE_RE.sub(b"", self.buf)
        starts = [m.start() - 3 for m in SIG.finditer(self.buf) if m.start() >= 3]
        for i in range(len(starts) - 1):            # every datagram except the newest (may be partial)
            d = self.buf[starts[i]:starts[i + 1]]
            if self.fid is not None and d[0] != self.fid:
                r = self._finish(now)
                if r: out.append(r)
            self.fid = d[0]; self.parts.append(d)
            if d[1] == 1:
                r = self._finish(now); self.fid = None
                if r: out.append(r)
        if starts:
            self.buf = self.buf[starts[-1]:]
            # a lone final datagram that is the last of its frame and already ends with FF D9 + 5
            d = self.buf
            if len(d) > 8 and d[1] == 1 and d[-7:-5] == b"\xff\xd9":
                if self.fid is not None and d[0] != self.fid:
                    r = self._finish(now)
                    if r: out.append(r)
                self.parts.append(d); self.buf = b""; r = self._finish(now); self.fid = None
                if r: out.append(r)
        return out


class State:
    def __init__(self):
        self.lock = threading.Condition()
        self.jpeg, self.t_frame, self.seq = None, 0.0, 0
        self.times, self.complete, self.incomplete, self.bytes = [], 0, 0, 0
        self.marks = []                             # (epoch, colour) from the latency page
        self.lat = []                               # measured latencies, ms
        self.lum = []                               # (t, mean luma) recent
        self.last_edge = 0.0
        self.byte_log = []
        self.cmds = []                              # bytes to send on the video socket (camera switch)
        self.camera = "unknown (press Switch to toggle)"  # the drone keeps its camera across restarts
        self.want_ref = False; self.track = None; self.track_hist = []; self.track_ok = 0; self.track_fail = 0
        self.ref_t = None; self.ref_feats = 0; self.track_ms = None
        self.h0_cm = 30.0                           # camera height above the floor at Hold (typed in the panel)
        self.off = [0.0, 0.0, 0.0]                  # x, y (cm), yaw (deg) accumulated over re-anchors
        self.h_ref = 30.0; self.reanchors = 0; self.pose = None
        self.link = {}
        self.rec = None                             # flight_recorder.Recorder when --record
        self.sim_markers = None; self.sim_room = None; self.sim_truth = None    # --sim only
        self.markers = None                         # {"t", "pose": layout pose, "pad": pad-relative pose}
        self.slam_on = False; self.slam = None; self.slam_ms = None
        self.slam_path = []                         # (t, x, y, z, rssi_dbm, complete_pct of the last 3 s)
        self.recent_ok = []                         # (t, complete?) per frame, for the 3-s quality window
        self.room_on = False; self.room = None; self.room_auto = True; self.room_msg = "off"   # room_map.py
        self.depth_on = False; self.depth = None; self.depth_msg = "off"                         # depth_map.py (default off)
        self.autohold, self.autohold_t, self.ah_ref, self.ah_t_on = None, 0.0, None, None   # drone_keys auto-hold state
        self.trailer, self.trailer_hist = ("", 0.0), []   # video frame trailer (after FF D9) + its changes
        self.floor_std = None                       # (t, belly frame std): drone_keys warns "too dark" when < 5
        self.flow = None                            # floor_flow.FloorFlow on every belly frame (auto-trim)
        self.drone_type = None                      # (N, t of the newest 55 .. 99 drone-type packet)
        self.cam_source = "not set"                 # why st.camera has its value
        self.cam_auto = {}                          # state of the automatic label (cam_sample)
        self.takeoff = None                         # (in the air?, t) as last reported by drone_keys


def source_phone(st, stop):
    from drone_phone import nc
    while not stop.is_set():
        try:
            p = nc(VPORT); p.stdin.write(b"\x42\x76"); p.stdin.flush()
        except OSError:                             # no phone yet: retry every 2 s
            stop.wait(2); continue
        os.set_blocking(p.stdout.fileno(), False)
        yield_until = last_data = time.time()
        while not stop.is_set():
            try:
                d = p.stdout.read(65536)
            except BlockingIOError:
                d = None
            except OSError:                         # drone rebooted (battery swap) -> refused/unreachable
                break
            now = time.time()
            if d:
                last_data = now
            elif now - last_data > RELINK_S:        # no frame for RELINK_S -> pick the link again. A battery
                break                               # swap drops the Mac's drone WiFi for a moment; nc() then fell back
                                                    # to the phone relay and stayed there with no frames (M)
            try:
                while st.cmds:
                    p.stdin.write(st.cmds[0]); p.stdin.flush(); st.cmds.pop(0)
            except OSError:                         # phone unplugged / adb died: reconnect, keep the command
                break
            if d:
                yield_until = now; yield d, now
            else:
                if now - yield_until > 1.5:         # stream stalled: ask again
                    try:
                        p.stdin.write(b"\x42\x76"); p.stdin.flush()
                    except OSError:
                        break
                    yield_until = now
                time.sleep(0.002)
        try:
            p.stdin.write(b"\x42\x77"); p.stdin.flush()
        except OSError:
            pass
        p.kill()
        stop.wait(0.5)


RELINK_S = 4.0                                      # s without any video byte before the link is re-picked (D: stream
                                                    # is ~20 frames/s; the stall re-ask fires at 1.5 s first)
SIM_CMD_PORT = 8090                                 # --sim: drone_keys.py --sim sends its packets here (localhost)


def unbyte(b):                                      # 0x00..0xff (0x80 centre) -> stick 0..1000
    return max(0, min(1000, round(500 + (b - 0x80) * 500 / 127)))


def packetize(jpeg, fid):
    """Cut a JPEG into datagrams exactly as the drone does (8-byte header, 1464-byte payloads)."""
    parts, data = [], jpeg
    while len(data) > 1464:
        parts.append(bytes([fid & 0xFF, 0, 0]) + b"\x02TZH\x00" + data[:1464]); data = data[1464:]
    parts.append(bytes([fid & 0xFF, 1, len(parts) + 1]) + b"\x02TZH\x00" + data + b"\x00\x00\x00\x00\x00")
    return b"".join(parts)


def source_sim(st, stop):
    """Simulated drone (sim_drone.py) instead of the real one: real-time physics, belly/front frames
    with the measured delay and loss, commands from drone_keys.py --sim on UDP localhost:8090.
    Lets the whole chain (panel, floor tracking, hold, recorder, SLAM) run with the drone off."""
    import cv2
    from sim_drone import SimDrone
    sim = SimDrone(seed=1, floor_markers=st.sim_markers, room=st.sim_room)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", SIM_CMD_PORT)); s.setblocking(False)
    cam, fid, last_t = "belly", 0, None; t_wall = time.time()
    st.camera, st.cam_source = "belly (sim)", "sim start"
    while not stop.is_set():
        try:
            while True:
                d = s.recv(64)
                if len(d) == 8 and d[0] == 0x66:
                    sim.send(unbyte(d[1]), unbyte(d[2]), unbyte(d[3]), unbyte(d[4]), d[5])
        except BlockingIOError:
            pass
        while st.cmds:
            c = st.cmds.pop(0)
            if c == b"\x42\x79":
                cam = "front" if cam == "belly" else "belly"
        now = time.time(); sim.step(now - t_wall); t_wall = now
        st.sim_truth = sim.truth()
        f = sim.frame(cam)
        if f is not None and f[1] != last_t:
            last_t = f[1]; fid += 1
            yield packetize(cv2.imencode(".jpg", f[0], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), fid), now
        stop.wait(0.005)
    s.close()


def source_direct(st, stop):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20); s.bind(("", 0)); s.settimeout(0.5)
    s.sendto(b"\x42\x76", (DRONE, VPORT))
    while not stop.is_set():
        try:
            d, _ = s.recvfrom(2048); yield d, time.time()
        except socket.timeout:
            s.sendto(b"\x42\x76", (DRONE, VPORT))
    s.sendto(b"\x42\x77", (DRONE, VPORT))


def luma(jpeg):
    import cv2, numpy as np
    im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    return float(im.mean()) if im is not None else None


def latency_check(st, t, y):
    """A flip on the latency page makes the whole picture jump in brightness: time the jump."""
    st.lum = [(a, b) for a, b in st.lum if t - a < 3.0] + [(t, y)]
    if len(st.lum) < 6 or t - st.last_edge < 0.7:
        return
    prev = [b for a, b in st.lum[:-1] if t - a < 0.5]
    if not prev:
        return
    jump = y - statistics.mean(prev[-3:])
    lo, hi = min(b for _, b in st.lum), max(b for _, b in st.lum)
    if hi - lo < 25 or abs(jump) < 0.5 * (hi - lo):
        return
    colour = "white" if jump > 0 else "black"
    marks = [m for m in st.marks if m[1] == colour and 0 < t - m[0] < 1.4]
    if marks:
        st.lat.append(1000 * (t - marks[-1][0])); st.last_edge = t


def reader(st, stop, src, rec_dir):
    asm = Assembler()
    for data, now in src(st, stop):
        with st.lock:
            st.bytes += len(data); st.byte_log.append((now, st.bytes)); st.byte_log = st.byte_log[-400:]
        frames = asm.feed(data, now)
        while asm.drone_types:
            note_drone_type(st, *asm.drone_types.pop(0))
        for jpeg, ok, t in frames:
            with st.lock:
                st.recent_ok = [x for x in st.recent_ok[-200:] if t - x[0] < 3] + [(t, ok)]
                tk = None if asm.trailer is None else (asm.trailer[:1] + asm.trailer[3:]).hex(" ")   # bytes 1-2 = JPEG
                if ok and tk is not None and tk != st.trailer[0]:                   # length (M): log only the rest
                    st.trailer = (tk, round(t, 3))   # looking for battery/flags in the frame trailer
                    st.trailer_hist = (st.trailer_hist + [st.trailer])[-30:]
                    try:
                        with open(os.path.join(LOGDIR, time.strftime("%Y%m%d") + "_video_trailer.csv"), "a") as fh:
                            fh.write(f"{t:.3f},{st.camera.split()[0]},{st.trailer[0]}\n")
                    except OSError:
                        pass
                if ok:
                    st.complete += 1; st.times.append(t); st.times = st.times[-60:]
                    if glance.intake(st, jpeg, t):          # front glance in progress: not published (a plain gap)
                        continue
                    st.jpeg, st.t_frame = jpeg, t; st.seq += 1; st.lock.notify_all()
                else:
                    st.incomplete += 1
            if ok and rec_dir:                       # rec_dir = flight_recorder.Recorder (black box)
                rec_dir.frame(jpeg, t, st.camera.split()[0])


def note_drone_type(st, n, t, log=True):
    """A drone-type packet arrived: keep it, log a change. It says nothing about the active camera."""
    old = st.drone_type[0] if st.drone_type else None
    st.drone_type = (n, t)
    if n == old or not log:
        return
    if st.rec:
        st.rec.event(t, f"drone_type {old} -> {n}")
    try:
        path = os.path.join(LOGDIR, time.strftime("%Y%m%d") + "_drone_type.csv")
        new = not os.path.exists(path)
        with open(path, "a") as fh:
            fh.write(("t,drone_type\n" if new else "") + f"{t:.3f},{n}\n")
    except OSError:
        pass


FLAT_SD, FLAT_S, TEX_SD, TEX_S, AFTER_S = 3.0, 0.5, 8.0, 1.0, 5.0   # FLAT_SD 1 -> 3 (M: belly on the ground
#   after the e-stop drop streamed dark, mean 19, thumbnail sd 1.05, so it was never confirmed; front sd ~48)   # auto camera label (header: Camera label)
TOGGLE_S, CHANGE_DIFF, SAMPLE_S, TAKEOFF_KEEP_S = 1.5, 20.0, 0.19, 60.0


def thumbnail(gray):
    import cv2, numpy as np
    return cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def set_camera(st, name, source, t):
    """Set the camera label and why; a change of either goes to the recorder events."""
    label = name + (" (sim)" if a_sim[0] else "")
    changed = (label, source) != (st.camera, st.cam_source)
    st.camera, st.cam_source = label, source
    st.cam_auto["label"] = label
    if changed and st.rec:
        st.rec.event(t, f"camera {label} (source {source})")


def cam_toggled(st, t):
    """/cam was pressed: remember the picture and the wanted label; cam_sample flips it once the scene changes."""
    import cv2, numpy as np
    g = cv2.imdecode(np.frombuffer(st.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE) if st.jpeg else None
    target = "front" if st.camera.startswith("belly") else "belly"
    st.cam_auto = {"label": st.camera, "ref": t,
                   "pending": (t, None if g is None else thumbnail(g), target)}


def cam_label_set(st, name, t):
    """Label buttons: override; the automatic runs start again from zero."""
    st.cam_auto = {"ref": None}
    set_camera(st, name, "label set by hand", t)


def cam_sample(st, gray, t, now):
    """Automatic label from the newest frame (arrival time t; gray None = no new frame), at most ~5 Hz."""
    if getattr(st, "glancing", False):              # glance.py owns the camera for < ~1 s: keep the belly label
        return
    c = st.cam_auto
    if "label" in c and c["label"] != st.camera:     # someone else changed the label (room_map toggle): start over
        c.pop("flat", None); c.pop("tex", None); c.pop("pending", None)
        c["label"], st.cam_source = st.camera, "toggle by another part of the panel"
    p = c.get("pending")
    if p and now - p[0] > TOGGLE_S + 0.2:
        c.pop("pending"); p = None
        st.cam_source = "toggle not confirmed (label kept)"
        if st.rec:
            st.rec.event(now, f"toggle not confirmed: no scene change in {TOGGLE_S} s, camera stays {st.camera}")
    if gray is None or t - c.get("t", 0.0) < SAMPLE_S:
        return
    c["t"] = t
    if c.get("ref", 0) == 0:                         # first frame after the panel started
        c["ref"] = t
    a = thumbnail(gray)
    sd = float(a.std())
    for key, on in (("flat", sd < FLAT_SD), ("tex", sd > TEX_SD)):
        if not on or (p and t <= p[0]):
            c.pop(key, None)
        else:
            c.setdefault(key, t)
    if p:                                            # until the toggle is settled the other rules wait
        before = p[1]
        if before is not None and 0 < t - p[0] <= TOGGLE_S and (
                (sd < FLAT_SD) != (float(before.std()) < FLAT_SD) or float(abs(a - before).mean()) > CHANGE_DIFF):
            c.pop("pending"); c["ref"] = t
            set_camera(st, p[2], "button toggle, scene change seen", t)
        return
    if a_sim[0]:
        return
    k = st.takeoff
    in_air = bool(k and k[0] and now - k[1] < TAKEOFF_KEEP_S)
    if "flat" in c and t - c["flat"] >= FLAT_S:
        set_camera(st, "belly", "auto: flat grey = belly on the ground", t)
    elif "tex" in c and t - c["tex"] >= TEX_S and c.get("ref") is not None and t - c["ref"] <= AFTER_S and not in_air:
        c["ref"] = None                              # once per start / toggle
        set_camera(st, "front", "auto: textured on the ground = front", t)


def worker(st, stop):
    """Per new frame (skipping frames when busy): latency flip detection + floor tracking."""
    import cv2, numpy as np
    from floor_track import FloorTracker, PoseKeeper
    from floor_map import FloorMap
    from floor_flow import FloorFlow
    tr, seq = FloorTracker(), -1
    keeper = PoseKeeper(tr)
    flow = FloorFlow()                              # live floor velocity (px/s) for drone_keys auto-trim (key B)
    fmap = None                                     # Hold pose from floor_map (keyframe map, re-uses
    use_map = "--posekeeper" not in sys.argv        # old floor; replay drift 114 -> 5.6 cm median, M)
    while not stop.is_set():
        with st.lock:
            st.lock.wait_for(lambda: st.seq != seq or stop.is_set(), timeout=1)
            seq, jpeg, t = st.seq, st.jpeg, st.t_frame
        if not jpeg:
            continue
        g = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        cam_sample(st, g, t, time.time())            # an unchanged frame (stream stalled) is skipped by its time
        latency_check(st, t, float(cv2.resize(g, (80, 60)).mean()))
        t0 = time.time()
        if "belly" in st.camera:
            st.floor_std = (round(t, 3), round(float(g.std()), 1))   # < 5 = plain grey: too dark, no floor flow
            fl = flow.step(g, t)
            st.flow = fl
            if fl and st.rec:
                st.rec.flow(t, fl)
        else:
            flow.reset(); st.flow = None
        if st.want_ref:
            st.ref_feats = tr.set_reference(g); st.ref_t = t
            st.ref_std = float(g.std())
            # blurred/blank frame (camera switch) or a dark/plain view (std < 8: ORB then "finds" sensor noise,
            # measured: std 3.9 on the belly camera against a dark static surface gave 561 useless features): retry
            st.want_ref = st.ref_feats < 150 or st.ref_std < 8
            st.track_hist, st.track_ok, st.track_fail, st.track = [], 0, 0, None
            st.off, st.h_ref, st.reanchors, st.pose = [0.0, 0.0, 0.0], st.h0_cm, 0, None
            keeper.reset(st.h0_cm)
            fmap = None
            if use_map and not st.want_ref:
                fmap = FloorMap(st.h0_cm); fmap.step(g, t)       # this frame = Hold origin (same axes as PoseKeeper)
        elif fmap is not None:
            pose, r = fmap.step(g, t)
            S = fmap.stats(); st.reanchors = S["keyframes"]
            if pose:
                pose = {k: pose[k] for k in ("x_cm", "y_cm", "h_cm", "yaw_deg", "tilt_x_deg", "tilt_y_deg")}
                pose = dict(pose, t=round(t, 3))
                st.pose = pose; st.track = dict(r, t=t, map=S); st.track_ok += 1
                if st.rec:
                    st.rec.pose(t, pose)
                st.track_hist = st.track_hist[-300:] + [(round(t, 3), pose["x_cm"], pose["y_cm"])]
            else:
                st.track_fail += 1
                st.track = dict(st.track or {}, lost=True, why=r.get("why"), map=S)
        elif tr.ref is not None:
            # composition, plausibility gate and re-anchoring live in floor_track.PoseKeeper (shared with
            # missions.FloorPose); rejected frames keep the last good pose and show LOST
            pose, r = keeper.step(g)
            st.off, st.h_ref, st.reanchors = keeper.off, keeper.h_ref, keeper.reanchors
            if pose:
                pose = dict(pose, t=round(t, 3))
                st.pose = pose; st.track = dict(r, t=t); st.track_ok += 1
                if st.rec:
                    st.rec.pose(t, pose)
                st.track_hist = st.track_hist[-300:] + [(round(t, 3), pose["x_cm"], pose["y_cm"])]
            else:
                st.track_fail += 1
                st.track = dict(st.track or {}, lost=True, why=r, relocs=keeper.relocs, rejects=dict(keeper.rejects))
        st.track_ms = round(1000 * (time.time() - t0), 1)


def verify_flip(st, timeout=1.0):
    """Check in the video that a flip really happened (M: one flip sent ~1.5 s after a camera switch was
    ignored by the drone). The Hold axis mapping (hold_config.json) is only valid in one orientation, so an
    unnoticed flip would make Hold push the wrong way. Result in st.flip_check, shown under the video."""
    import cv2, numpy as np
    def small(j):
        g = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_GRAYSCALE)
        return None if g is None else cv2.resize(g, (80, 60)).astype(np.float32)
    with st.lock:
        f0, t0 = small(st.jpeg) if st.jpeg else None, st.t_frame or 0.0
    t_send = time.time()
    while f0 is not None and time.time() - t_send < timeout:
        with st.lock:
            st.lock.wait_for(lambda: (st.t_frame or 0) > t0 + 0.001, timeout=0.3)
            j, t0 = st.jpeg, st.t_frame or t0
        f = small(j) if j else None
        if f is not None and np.mean(np.abs(f - np.rot90(f0, 2))) < 0.6 * np.mean(np.abs(f - f0)):
            st.flips_verified = getattr(st, "flips_verified", 0) + 1
            st.flip_check = {"ok": True, "ms": round(1000 * (t0 - t_send)), "t": time.time(),
                             "verified": st.flips_verified}
            return
    st.flip_check = {"ok": False, "t": time.time(), "verified": getattr(st, "flips_verified", 0),
                     "why": "no rotated frame within 1 s (flip ignored or scene too plain): CHECK the picture"}


def objects_worker(st, stop, period=0.25):
    """Object identification on the newest frame, ~4 Hz, with Apple Vision's built-in on-device models
    (vision_helper/objects, compiled from objects.swift; no download): scene labels, people, animals
    (cats/dogs) and salient-object boxes. Results in st.objects; the page draws them over the video."""
    import struct, subprocess
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision_helper", "objects")
    if not os.path.exists(exe):
        print("objects: helper missing, build with: swiftc -O vision_helper/objects.swift -o vision_helper/objects")
        return
    proc, seq = None, -1
    try:
        from detect_objects import Detector
        det = Detector()
    except Exception as e:                       # model file missing: Apple Vision labels only
        print("objects: no NanoDet:", type(e).__name__, e); det = None
    while not stop.is_set():
        time.sleep(period)
        with st.lock:
            if st.seq == seq or not st.jpeg:
                continue
            seq, jpeg, t = st.seq, st.jpeg, st.t_frame
        try:
            if proc is None or proc.poll() is not None:
                proc = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            proc.stdin.write(struct.pack(">I", len(jpeg)) + jpeg); proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                proc = None; continue
            o = json.loads(line)
            if det is not None:                  # named boxes (NanoDet, COCO 80 classes), ~11 ms on this Mac (M)
                import cv2, numpy as np
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    t1 = time.time()
                    o["boxes"] = [b for b in o.get("boxes", []) if not b["kind"].startswith("tile:")] + \
                        [{"kind": "coco:" + d["name"], "conf": d["conf"], "x": float(d["x"]), "y": float(d["y"]),
                          "w": float(d["w"]), "h": float(d["h"])} for d in det(img)]
                    o["det_ms"] = round(1000 * (time.time() - t1))
            st.objects = dict(o, t=t)
        except (OSError, ValueError) as e:
            print("objects error:", type(e).__name__, e); proc = None; time.sleep(1)
    if proc:
        proc.kill()


def marker_worker(st, stop):
    """Floor / pad markers in the newest frame (own thread, skips frames when busy; floor pose untouched).
    Poses seen from too steep an angle (front camera) or with a bad fit are not published."""
    import cv2, numpy as np
    import markers
    try:
        layout = markers.load_layout()
    except (OSError, ValueError) as e:
        print("markers: no layout:", type(e).__name__); layout = {}
    pad = {str(markers.PAD_ID): {"x": 0, "y": 0, "yaw_deg": 0, "size_m": markers.PAD_SIZE_M}}
    good = lambda p: p is not None and p["reproj_px"] <= 3 and p["tilt_deg"] <= 35
    seq = -1
    while not stop.is_set():
        with st.lock:
            st.lock.wait_for(lambda: st.seq != seq or stop.is_set(), timeout=1)
            if st.seq == seq:
                continue
            seq, jpeg, t = st.seq, st.jpeg, st.t_frame
        g = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE) if jpeg else None
        if g is None:
            continue
        try:
            found = markers.detect(g)
            if not found:
                continue
            p, q = markers.camera_pose(found, layout), markers.camera_pose(found, pad)
        except Exception as e:                   # never let marker maths take the thread down
            print("markers error:", type(e).__name__, e); continue
        new = {}
        if good(p):
            new["pose"] = dict(p, ids=[int(i) for i in p["ids"]], t=round(t, 3))
        if good(q):                              # same convention as markers.relative_to_pad
            a = math.radians(q["yaw_deg"])
            new["pad"] = {"dx_m": q["x"] * math.cos(a) + q["y"] * math.sin(a),
                          "dy_m": -q["x"] * math.sin(a) + q["y"] * math.cos(a), "h_m": q["z"],
                          "yaw_deg": q["yaw_deg"], "t": round(t, 3)}
        if new:
            st.markers = dict(st.markers or {}, **new, t=round(t, 3))
            if st.rec:
                st.rec.event(t, "markers " + json.dumps(new))


def slam_worker(st, stop):
    """While 'Map on': feed the newest frame to the live SLAM (skips frames when busy); every
    tracked pose is stored with the link quality of that moment."""
    import cv2, numpy as np
    from live_slam import LiveSLAM
    seq = -1
    while not stop.is_set():
        if not st.slam_on:
            stop.wait(0.2); continue
        if st.slam is None:
            st.slam = LiveSLAM(); st.slam_path = []
        with st.lock:
            st.lock.wait_for(lambda: st.seq != seq or stop.is_set(), timeout=1)
            seq, jpeg, t = st.seq, st.jpeg, st.t_frame
        if not jpeg:
            continue
        g = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        t0 = time.time(); segs = len(st.slam.segments)
        try:
            r = st.slam.step(g, t)
        except Exception as e:                   # never let mapping take the video down
            print("slam error:", type(e).__name__, e); st.slam.reset(); continue
        st.slam_ms = round(1000 * (time.time() - t0), 1)
        if len(st.slam.segments) > segs:         # tracking lost: a new map segment starts
            st.slam_path.append(None)
        if r["state"] == "tracking":
            L = st.link or {}; rec = st.recent_ok
            cp = round(100 * sum(o for _, o in rec) / len(rec)) if rec else None
            st.slam_path = st.slam_path[-5000:] + [(round(t, 3), round(r["x"], 3), round(r["y"], 3), round(r["z"], 3),
                                                    L.get("rssi_dbm"), cp)]


def slam_json(st):
    s = st.slam
    if s is None:
        return {"on": st.slam_on, "state": "off"}
    pts = s.pts
    if len(pts) > 4000:
        pts = pts[:: len(pts) // 4000 + 1]
    p = s.pose()
    return {"on": st.slam_on, "state": p["state"], "points_n": p["points"], "inliers": p["inliers"],
            "keyframes": len(s.kfs), "segments": p["segments"], "ms": st.slam_ms,
            "points": [[round(float(v), 3) for v in q] for q in pts], "path": st.slam_path[-3000:],
            "cam": [p["x"], p["y"], p["z"]]}


def link_monitor(st, stop):
    """Every 3 s: phone WiFi signal and ping time to the drone (via adb)."""
    import subprocess
    while not stop.is_set():
        try:
            out = subprocess.run(["adb", "shell", f"cmd wifi status | grep -o 'RSSI: -[0-9]*' | head -1; "
                                  f"ping -c 3 -i 0.2 -W 1 {DRONE} | tail -1"],
                                 capture_output=True, text=True, timeout=8).stdout
            rssi = re.search(r"RSSI: (-\d+)", out); rtt = re.search(r"= [\d.]+/([\d.]+)/", out)
            st.link = {"rssi_dbm": int(rssi.group(1)) if rssi else None,
                       "ping_ms": float(rtt.group(1)) if rtt else None, "t": time.time()}
            if st.rec:
                s = stats(st); st.rec.link(time.time(), dict(st.link, complete_pct=s["complete_pct"], fps=s["fps"]))
        except Exception as e:
            st.link = {"error": type(e).__name__, "t": time.time()}
        stop.wait(3)


_DRY = {}


def dry_hold(st):
    """What hold_ctrl would send for the current pose (hold_config.json). Computed only, never sent."""
    import hold_ctrl
    p = st.pose
    if st.want_ref and getattr(st, "ref_std", 99) < 8:
        return {"on": False, "why": "floor not visible (image too dark or plain): hold the drone over a textured floor"}
    if not p or st.want_ref:
        return {"on": False, "why": "press Hold here" if not (st.track or {}).get("lost") else "tracking lost: move back over the Hold spot or press Hold here"}
    if "h" not in _DRY or time.time() - _DRY.get("cfg_t", 0) > 5:
        _DRY["h"], _DRY["cfg_t"] = hold_ctrl.Hold(hold_ctrl.load_cfg()), time.time()
    h = _DRY["h"]
    sticks = h.compute(p, time.time())
    if not sticks:
        return {"on": False, "why": "pose stale (tracking lost) -> hold would centre the sticks"}
    r, f = h.body(p["x_cm"], p["y_cm"])
    yw = p.get("yaw_deg", 0.0)
    where = (f"{abs(f):.0f} cm {'forward' if f >= 0 else 'back'}, {abs(r):.0f} cm {'right' if r >= 0 else 'left'}, "
             f"turned {abs(yw):.0f} deg {'clockwise' if yw < 0 else 'anticlockwise'}")   # yaw_deg < 0 = clockwise (axis test 2)
    return {"on": True, "roll": sticks[0], "pitch": sticks[1], "yaw": sticks[2], "right_cm": round(r, 1),
            "fwd_cm": round(f, 1), "yaw_deg": yw, "where": where, "cam_deg": h.c["cam_to_body_deg"],
            "flip_yaw": h.c["flip_yaw"]}


def panel(st):
    s = stats(st)
    tk = st.track or {}
    s.update({"camera": st.camera, "camera_source": st.cam_source, "link": st.link,
              "drone_type": st.drone_type[0] if st.drone_type else None,
              "drone_type_age_s": round(time.time() - st.drone_type[1], 1) if st.drone_type else None,
              "pose": st.pose, "h0_cm": st.h0_cm, "reanchors": st.reanchors,
              "track": {"on": st.ref_t is not None, "ref_features": st.ref_feats, "ok": st.track_ok,
                        "fail": st.track_fail, "ms_per_frame": st.track_ms, "lost": bool(tk.get("lost")),
                        **{k: tk.get(k) for k in ("dx_px", "dy_px", "rot_deg", "scale", "inliers")}},
              "trail": st.track_hist[-150:], "markers": st.markers, "flow": st.flow,
              "floor_std": st.floor_std, "trailer": st.trailer[0], "trailer_hist": st.trailer_hist[-10:]})
    with st.lock:
        now = time.time(); w = [ok for t, ok in st.recent_ok if now - t < 1.0]
    s["complete_pct_1s"] = round(100 * sum(w) / len(w)) if w else None
    if st.sim_truth is not None:
        s["sim_truth"] = st.sim_truth
    s["battery"] = battery_panel(st)
    return s


def battery_panel(st):
    """Motor-time gauge written by drone_keys (battery.py, logs/battery_state[_sim].json); levels in battery.py (U)."""
    try:
        import battery
        p = battery.PATH_SIM if getattr(st, "sim_truth", None) is not None else battery.PATH
        s = json.load(open(p)) if os.path.exists(p) else battery._blank()
        return battery.status_of(s, time.time())
    except Exception as e:
        return {"level": "unknown", "text": f"battery gauge unreadable ({type(e).__name__})"}


def stats(st):
    with st.lock:
        ts = st.times[-30:]
        fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0.0
        gaps = [1000 * (b - a) for a, b in zip(ts, ts[1:])]
        tot = st.complete + st.incomplete
        bl = [x for x in st.byte_log if time.time() - x[0] < 3]
        mbit = 8 * (bl[-1][1] - bl[0][1]) / (bl[-1][0] - bl[0][0]) / 1e6 if len(bl) > 2 and bl[-1][0] > bl[0][0] else None
        return {"fps": round(fps, 1), "complete_pct": round(100 * st.complete / tot, 1) if tot else 0,
                "frames": st.complete, "dropped": st.incomplete,
                "gap_ms_mean": round(statistics.mean(gaps), 1) if gaps else None,
                "gap_ms_max": round(max(gaps), 1) if gaps else None,
                "age_ms": round(1000 * (time.time() - st.t_frame), 0) if st.t_frame else None,
                "latency_ms_last": round(st.lat[-1]) if st.lat else None,
                "latency_ms_median": round(statistics.median(st.lat)) if st.lat else None,
                "latency_n": len(st.lat), "mbit_s": round(mbit, 2) if mbit else None}


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone panel</title><style>
*{box-sizing:border-box}body{background:#101214;color:#d8dde3;font:13px -apple-system,system-ui;margin:10px}
.main{display:grid;grid-template-columns:minmax(0,3fr) minmax(380px,2fr);gap:12px;align-items:start}
.left{min-width:0}.right{display:flex;flex-direction:column;gap:8px;min-width:0}
#vid{width:min(100%,calc((100vh - 96px)*4/3));aspect-ratio:4/3;height:auto;background:#000;display:block;border-radius:6px}
.btns{margin:6px 0;display:flex;gap:6px;flex-wrap:wrap;align-items:center}
button{background:#2a2f36;color:#e6e9ee;border:1px solid #3a414a;border-radius:6px;padding:5px 11px;font:inherit;cursor:pointer}
button:hover{background:#353c45}input,select{background:#0b0d0f;color:#e6e9ee;border:1px solid #3a414a;border-radius:4px;padding:3px 5px;font:inherit}
.card{background:#181b1f;border:1px solid #262b31;border-radius:8px;padding:8px 10px}
.card h3,summary h3{margin:0 0 4px;font-size:11px;letter-spacing:.05em;text-transform:uppercase;color:#8b95a1;display:inline}
.card>h3{display:block}
.row{display:flex;justify-content:space-between;gap:10px;padding:1px 0}.row>span:first-child{color:#9aa4ae}
.v,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums;font-weight:600}
.ok{color:#5bd68a}.warn{color:#f0b54a}.bad{color:#ef6b6b}canvas{background:#0b0d0f;border-radius:6px;display:block;max-width:100%}
.muted{color:#6c7681}.line{font-size:12px;margin:2px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.strip{display:grid;grid-template-columns:repeat(4,1fr);gap:4px}
.chip{background:#0f1215;border:1px solid #262b31;border-radius:6px;padding:4px 7px;min-width:0}
.chip b{display:block;font-size:10px;font-weight:500;letter-spacing:.04em;text-transform:uppercase;color:#7c8792}
.chip span{display:block;font-family:ui-monospace,Menlo,monospace;font-weight:600;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chip.cam{grid-column:span 2}.chip.ah{grid-column:span 4}
#fps{width:100%;height:36px}#trail{width:100%;height:auto}
#pose{display:grid;grid-template-columns:repeat(3,1fr);gap:0 16px}
.q{display:inline-block;width:16px;height:16px;line-height:16px;text-align:center;border-radius:50%;background:#262b31;color:#9aa4ae;font-size:11px;cursor:help;margin-left:6px;vertical-align:middle}
.help{display:none;color:#6c7681;font-size:12px;margin-top:4px}.help.show{display:block}
details>summary{cursor:pointer;list-style:none}details>summary::-webkit-details-marker{display:none}
details>summary::before{content:'▸ ';color:#6c7681}details[open]>summary::before{content:'▾ '}
.tools{margin-top:12px}.tools>summary{font-size:12px;letter-spacing:.05em;text-transform:uppercase;color:#8b95a1;padding:6px 0}
.tgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:10px;align-items:start}
.tool>summary .st{float:right;font-size:12px;font-family:ui-monospace,Menlo,monospace}.tool[open]>summary{margin-bottom:6px}
.tool canvas{width:100%;height:auto}#depthimg{width:100%;max-height:420px;object-fit:contain;image-rendering:pixelated;background:#0b0d0f}
@media (max-width:1200px){.main{grid-template-columns:1fr}#vid{width:min(100%,calc((100vh - 140px)*4/3))}.tgrid{grid-template-columns:1fr}}
</style>
<div class="main"><div class="left">
<canvas id="vid" width="640" height="480"></canvas>
<div class="btns"><button onclick="fetch('/cam')">Switch camera</button><button onclick="fetch('/label?cam=front')" title="label only, sends nothing">It shows: front</button><button onclick="fetch('/label?cam=belly')" title="label only, sends nothing">It shows: floor</button>
<label class="muted">height now <input id="h0" value="30" size="3"> cm</label>
<button onclick="fetch('/hold?h='+document.getElementById('h0').value)">Hold here</button></div>
<div id="flipchk" class="line muted"></div>
<div id="ahline" class="line muted">auto-hold: off (B in drone_keys)</div>
<div id="vstat" class="line muted">video: starting</div>
</div>
<div class="right">
<div class="strip" id="status">
<div class="chip cam"><b>camera</b><span id="s_cam" class="warn">–</span></div><div class="chip"><b>fps</b><span id="s_fps">–</span></div><div class="chip"><b>complete</b><span id="s_cp">–</span></div>
<div class="chip"><b>frame age</b><span id="s_age">–</span></div><div class="chip"><b>RSSI</b><span id="s_rssi">–</span></div><div class="chip"><b>ping</b><span id="s_ping">–</span></div><div class="chip"><b>bitrate</b><span id="s_mb">–</span></div>
<div class="chip ah"><b>auto-hold</b><span id="s_ah">off</span></div><div class="chip"><b>battery</b><span id="s_bat">–</span></div>
<button onclick="if(confirm('A freshly charged battery is in the drone? This sets the motor-time gauge to 0 s.'))fetch('/fresh_battery')" title="reset the motor-time gauge (battery.py) after putting in a charged battery; sends nothing to the drone">Fresh battery</button></div>
<div class="card"><h3 title="fps, last 60 s">fps, last 60 s</h3><canvas id="fps" width="640" height="50"></canvas></div>
<div class="card"><h3>Position from belly camera (relative to Hold)<span class="q" title="distances scale with the height typed at Hold · focal length ASSUMED (70° view) until measured · tilt and drift separated from the floor's perspective" onclick="help(this)">?</span></h3><div id="pose"></div>
<div class="help">distances scale with the height typed at Hold · focal length ASSUMED (70° view) until measured · tilt and drift separated from the floor's perspective</div></div>
<div class="card"><h3>Drift from Hold (cm, top view)<span class="q" title="centre = Hold point · grid 5 cm" onclick="help(this)">?</span></h3><canvas id="trail" width="500" height="260"></canvas><div class="help">centre = Hold point · grid 5 cm</div></div>
<div class="card"><h3>Floor tracking</h3><div id="trk"></div></div>
</div></div>
<details class="tools" id="tools"><summary>Tools <span id="tools_on" class="muted"></span></summary><div class="tgrid">
<details class="card tool" id="t_vid"><summary><h3>Video and WiFi details</h3></summary><div id="video"></div><div id="link"></div></details>
<details class="card tool" id="t_lat"><summary><h3>Latency</h3><span class="st" id="lat_s"></span></summary><div id="lat"></div>
<div class="btns"><a href="/latency" target="_blank"><button>Latency test</button></a><span class="q" title="open the test page and point the drone camera at it: it flips black/white" onclick="help(this)">?</span></div>
<div class="help">open the test page and point the drone camera at it: it flips black/white</div></details>
<details class="card tool" id="t_dry"><summary><h3>Hold, dry run (nothing is sent)</h3><span class="st" id="dry_s"></span></summary><canvas id="drysticks" width="300" height="140" style="width:300px"></canvas><div id="dry"></div></details>
<details class="card tool" id="t_obj"><summary><h3>Objects</h3></summary><div id="objs" class="muted">objects: starting</div></details>
<details class="card tool" id="t_slam"><summary><h3>Live 3D map (front camera)</h3><span class="st" id="slam_s"></span></summary>
<div class="btns"><button onclick="fetch('/slam_on')">Map on</button><button onclick="fetch('/slam_off')">Pause</button><button onclick="fetch('/slam_new')">New map</button>
<select id="mcol"><option value="cp">colour: complete frames</option><option value="rssi">colour: RSSI</option></select><span class="q" title="drag = rotate · wheel = zoom · grey dots = mapped surfaces · path green → red = link getting worse · white dot = camera now · size unknown (1 unit = first sideways move) · walk slowly, sideways moves help" onclick="help(this)">?</span></div>
<div class="help">drag = rotate · wheel = zoom · grey dots = mapped surfaces · path green → red = link getting worse · white dot = camera now · size unknown (1 unit = first sideways move) · walk slowly, sideways moves help</div>
<canvas id="map3d" width="500" height="340" style="cursor:grab"></canvas><div id="slam"></div></details>
<details class="card tool" id="t_room"><summary><h3>Room map (top view)</h3><span class="st" id="room_s"></span></summary>
<div class="btns"><button onclick="fetch('/room_on')">Room map on</button><button onclick="fetch('/room_off')">Pause</button><button onclick="fetch('/room_new')">New</button>
<button onclick="fetch('/room_auto')">Glances on/off</button><span class="q" title="floor = where, front glances = walls + objects · start with the belly camera showing (label right) · cells = obstacles, colour = height (blue low → red high) · line = drone path · arrow = drone and nose · grey dots = floor keyframes · cm if the typed height is right · camera angles between belly and front ASSUMED" onclick="help(this)">?</span></div>
<div class="help">floor = where, front glances = walls + objects · start with the belly camera showing (label right) · cells = obstacles, colour = height (blue low → red high) · line = drone path · arrow = drone and nose · grey dots = floor keyframes · cm if the typed height is right · camera angles between belly and front ASSUMED</div>
<canvas id="room" width="500" height="380"></canvas><div id="roomtxt"></div></details>
<details class="card tool" id="t_depth"><summary><h3>Depth map (lidar analog)</h3><span class="st" id="depth_s"></span></summary>
<div class="btns"><button onclick="fetch('/depth_on')">Depth map on</button><button onclick="fetch('/depth_off')">Pause</button><button onclick="fetch('/depth_new')">New</button><span class="q" title="pretrained metric depth on the front camera, top view · default off · front camera only (label must say front) · metres from the model (D), focal length 600 px (D, not calibrated) · colour = height 0.15-1.9 m (no ceiling), grey = floor, white = camera path, yellow = camera now · nothing is sent to the drone" onclick="help(this)">?</span></div>
<div class="help">pretrained metric depth on the front camera, top view · default off · front camera only (label must say front) · metres from the model (D), focal length 600 px (D, not calibrated) · colour = height 0.15-1.9 m (no ceiling), grey = floor, white = camera path, yellow = camera now · nothing is sent to the drone</div>
<img id="depthimg"><div id="depthtxt"></div></details>
<div class="card tool"><h3>Control</h3><div class="muted">WiFi control works (motors tested). Parked: no commands are sent from this panel.</div></div>
</div></details>
<script>
function help(q){const c=q.closest('.card');const h=c&&c.querySelector('.help');if(h)h.classList.toggle('show')}
const ON={};function feat(id,on,txt,c){const d=document.getElementById(id);const s=document.getElementById(id.slice(2)+'_s');if(s){s.textContent=txt||'';s.className='st '+(c||'')}
 if(on&&!ON[id]){d.open=true;document.getElementById('tools').open=true}ON[id]=on;
 document.getElementById('tools_on').textContent=Object.keys(ON).filter(k=>ON[k]).map(k=>({t_slam:'3D map',t_room:'room map',t_depth:'depth',t_dry:'dry run'})[k]).join(' · ')}
function chip(id,v,c){const e=document.getElementById(id);e.textContent=v??'–';e.className=c||''}
const fpsHist=[];
function row(k,v,c){return `<div class="row"><span>${k}</span><span class="v ${c||''}">${v??'–'}</span></div>`}
function cls(v,good,bad,lower){if(v==null)return'';return lower?(v<=good?'ok':v<=bad?'warn':'bad'):(v>=good?'ok':v>=bad?'warn':'bad')}
async function tick(){let j;try{j=await (await fetch('/panel')).json()}catch(e){return}
fpsHist.push(j.fps);if(fpsHist.length>120)fpsHist.shift();
{const B=j.battery||{};chip('s_bat',B.level==null?null:B.level==='unknown'?'UNKNOWN (press Fresh battery)':Math.round(B.used_s)+' s'+(B.level==='land'?' · LAND NOW':B.level==='warn'?' · warn':'')+' (U)',{ok:'ok',warn:'warn',land:'bad',unknown:'warn'}[B.level]||'')}
document.getElementById('video').innerHTML=row('camera',j.camera)+row('label from',j.camera_source)+row('drone type',j.drone_type==null?null:j.drone_type+' ('+j.drone_type_age_s+' s ago)')+row('fps',j.fps,cls(j.fps,15,8))+
row('complete frames',j.complete_pct+' %',cls(j.complete_pct,85,65))+row('bitrate',j.mbit_s+' Mbit/s')+
row('frame gap mean / max',`${j.gap_ms_mean} / ${j.gap_ms_max} ms`,cls(j.gap_ms_max,120,300,true))+
row('newest frame age',j.age_ms+' ms',cls(j.age_ms,100,300,true));
const L=j.link||{};document.getElementById('link').innerHTML=row('signal (RSSI)',L.rssi_dbm!=null?L.rssi_dbm+' dBm':null,cls(L.rssi_dbm,-60,-75))+
row('ping phone→drone',L.ping_ms!=null?L.ping_ms+' ms':null,cls(L.ping_ms,10,40,true))+(L.error?row('error',L.error,'bad'):'');
document.getElementById('lat').innerHTML=row('camera → Mac, median',j.latency_ms_median!=null?j.latency_ms_median+' ms':null,cls(j.latency_ms_median,120,250,true))+
row('last',j.latency_ms_last!=null?j.latency_ms_last+' ms':null)+row('flips measured',j.latency_n);
const cs=String(j.camera_source||'');chip('s_cam',(j.camera||'?')+' · '+(j.camera_source||'?'),String(j.camera||'').startsWith('belly')&&cs.startsWith('auto')?'ok':'warn');
document.getElementById('s_cam').title='camera label: '+j.camera+' · from: '+j.camera_source;
chip('s_fps',j.fps,cls(j.fps,15,8));chip('s_cp',j.complete_pct!=null?j.complete_pct+' %':null,cls(j.complete_pct,85,65));
chip('s_age',j.age_ms!=null?j.age_ms+' ms':null,cls(j.age_ms,100,300,true));chip('s_rssi',L.rssi_dbm!=null?L.rssi_dbm+' dBm':null,cls(L.rssi_dbm,-60,-75));
chip('s_ping',L.ping_ms!=null?L.ping_ms+' ms':null,cls(L.ping_ms,10,40,true));chip('s_mb',j.mbit_s!=null?j.mbit_s+' Mb/s':null);
document.getElementById('lat_s').textContent=j.latency_ms_median!=null?j.latency_ms_median+' ms':'';
const T=j.track;const fr=T.ok+T.fail?Math.round(100*T.ok/(T.ok+T.fail)):null;
document.getElementById('trk').innerHTML=row('status',!T.on?'press Hold here':T.lost?'LOST':'tracking',!T.on?'':T.lost?'bad':'ok')+
row('image shift',T.dx_px!=null?`${T.dx_px} / ${T.dy_px} px`:null)+row('re-anchors',j.reanchors)+row('inliers',T.inliers,cls(T.inliers,40,15))+row('frames matched',fr!=null?fr+' %':null,cls(fr,90,70))+
row('compute',T.ms_per_frame!=null?T.ms_per_frame+' ms/frame':null);
const P=j.pose||{};document.getElementById('pose').innerHTML=row('x (right)',P.x_cm!=null?P.x_cm+' cm':null)+
row('y (forward/back)',P.y_cm!=null?P.y_cm+' cm':null)+row('height',P.h_cm!=null?P.h_cm+' cm':null)+
row('tilt x',P.tilt_x_deg!=null?P.tilt_x_deg+'°':null,cls(Math.abs(P.tilt_x_deg),5,15,true))+row('tilt y',P.tilt_y_deg!=null?P.tilt_y_deg+'°':null,cls(Math.abs(P.tilt_y_deg),5,15,true))+row('yaw',P.yaw_deg!=null?P.yaw_deg+'°':null);
const c=document.getElementById('trail'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
const cx=c.width/2,cy=c.height/2,k=5;x.strokeStyle='#1f2429';x.lineWidth=1;
for(let g=-50;g<=50;g+=5){x.beginPath();x.moveTo(cx+g*k,0);x.lineTo(cx+g*k,c.height);x.stroke();x.beginPath();x.moveTo(0,cy+g*k);x.lineTo(c.width,cy+g*k);x.stroke()}
x.strokeStyle='#4aa3ff';x.lineWidth=2;x.beginPath();(j.trail||[]).forEach((p,i)=>{const X=cx+p[1]*k,Y=cy+p[2]*k;i?x.lineTo(X,Y):x.moveTo(X,Y)});x.stroke();
const last=(j.trail||[]).slice(-1)[0];if(last){x.fillStyle=T.lost?'#ef6b6b':'#5bd68a';x.beginPath();x.arc(cx+last[1]*k,cy+last[2]*k,5,0,7);x.fill()}
x.fillStyle='#e6e9ee';x.beginPath();x.arc(cx,cy,3,0,7);x.fill();
const f=document.getElementById('fps'),y=f.getContext('2d');y.clearRect(0,0,f.width,f.height);y.strokeStyle='#5bd68a';y.lineWidth=2;y.beginPath();
fpsHist.forEach((v,i)=>{const X=i*f.width/120,Y=f.height-(v/25)*f.height;i?y.lineTo(X,Y):y.moveTo(X,Y)});y.stroke()}
setInterval(tick,500);tick();
async function dryTick(){try{const D=await (await fetch('/dry')).json();const el=document.getElementById('dry');
feat('t_dry',D.on,D.on?D.where:'off');if(!D.on){el.innerHTML=row('status',D.why||'press Hold here','warn');return}
const pc=v=>Math.round(Math.abs(v-500)/5),w=(v,a,b)=>v==500?'centre':(v<500?a:b)+' '+pc(v)+'%';
el.innerHTML=row('drone vs Hold',D.where,'')+row('right stick (roll)',w(D.roll,'LEFT','RIGHT'),pc(D.roll)>2?'warn':'ok')+
row('right stick (pitch)',w(D.pitch,'BACK','FORWARD'),pc(D.pitch)>2?'warn':'ok')+row('left stick (yaw)',w(D.yaw,'ANTICLOCKWISE','CLOCKWISE'),pc(D.yaw)>2?'warn':'ok')+
row('config','cam '+D.cam_deg+'°, flip_yaw '+D.flip_yaw,'');
const c=document.getElementById('drysticks'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
[[75,500,D.yaw,'yaw'],[225,D.pitch,D.roll,'roll/pitch']].forEach(([cx,py,px,lab],i)=>{const cy=70,R=55;
x.strokeStyle='#2a3038';x.lineWidth=2;x.strokeRect(cx-R,cy-R,2*R,2*R);x.beginPath();x.moveTo(cx-R,cy);x.lineTo(cx+R,cy);x.moveTo(cx,cy-R);x.lineTo(cx,cy+R);x.stroke();
const X=cx+(px-500)/500*R,Y=cy-((i?py:500)-500)/500*R;x.strokeStyle='#f0b429';x.beginPath();x.moveTo(cx,cy);x.lineTo(X,Y);x.stroke();
x.fillStyle='#f0b429';x.beginPath();x.arc(X,Y,7,0,7);x.fill();x.fillStyle='#9aa4ae';x.font='11px sans-serif';x.fillText(lab,cx-R,cy+R+12)})}catch(e){}}
setInterval(dryTick,200);dryTick();
// video: one JPEG per request (no endless MJPEG stream: browsers stall on it after minutes), self-pacing, auto-retry
let vT=0,vN=0,vLast=performance.now();const vc=document.getElementById('vid').getContext('2d');
async function vloop(){try{const ac=new AbortController();const to=setTimeout(()=>ac.abort(),3000);
 const r=await fetch('/frame?after='+vT,{signal:ac.signal,cache:'no-store'});clearTimeout(to);
 if(r.ok){vT=parseFloat(r.headers.get('X-Frame-T'))||vT;const b=await createImageBitmap(await r.blob());const cam=r.headers.get('X-Camera')||'';
 if(cam=='front'){vc.save();vc.translate(640,480);vc.rotate(Math.PI);vc.drawImage(b,0,0,640,480);vc.restore()}   // front arrives upside down: shown upright, nothing sent to the drone
 else vc.drawImage(b,0,0,640,480);b.close();drawObjs();drawHold();vN++;vLast=performance.now()}
 else await new Promise(z=>setTimeout(z,500))}catch(e){await new Promise(z=>setTimeout(z,500))}setTimeout(vloop,0)}
let OBJ={};setInterval(async()=>{try{OBJ=await (await fetch('/objects')).json();const el=document.getElementById('objs');
const FC=OBJ.flip_check;const fe=document.getElementById('flipchk');if(FC&&fe){fe.textContent=FC.ok?'last flip confirmed in video ('+FC.ms+' ms)':'⚠ last flip NOT seen in video: check the picture orientation before Hold';fe.style.color=FC.ok?'#5bd68a':'#ef6b6b'}
el.textContent=OBJ.age_s==null?'objects: none yet':'objects ('+OBJ.ms+' ms): '+((OBJ.labels||[]).map(l=>l[0].replace(/_/g,' ')+' '+Math.round(l[1]*100)+'%').join(', ')||'nothing recognised')+
((OBJ.boxes||[]).filter(b=>b.kind.startsWith('coco:')).map(b=>' | '+b.kind.slice(5).replace(/_/g,' ')).join(''))}catch(e){}},250);
function drawObjs(){if(OBJ.age_s==null||OBJ.age_s>1.5)return;(OBJ.boxes||[]).forEach(b=>{const T=b.kind.startsWith('tile:');const C=b.kind.startsWith('coco:');const c=C?'#ff5fd2':T?'#5bd68a':b.kind=='object'?'#4aa3ff':'#f0b429';vc.setLineDash(T?[6,4]:[]);
vc.strokeStyle=c;vc.lineWidth=2;vc.strokeRect(b.x*640,b.y*480,b.w*640,b.h*480);vc.fillStyle=c;vc.font='13px sans-serif';
vc.fillText(C||T?b.kind.slice(5).replace(/_/g,' ')+' '+Math.round(b.conf*100)+'%':(b.kind=='object'?((OBJ.labels||[])[0]||['object'])[0].replace(/_/g,' '):b.kind)+' '+Math.round(b.conf*100)+'%',b.x*640+4,b.y*480+15);vc.setLineDash([])})}
// auto-hold overlay (state from drone_keys via /autohold, 10 Hz)
let AH={},AHref=null,AHt=null;setInterval(async()=>{try{AH=await (await fetch('/autohold',{cache:'no-store'})).json();
 if(AH.on&&AH.t_on!==AHt){AHt=AH.t_on;const r=await fetch('/autohold_ref?'+AHt,{cache:'no-store'});AHref=r.ok?await createImageBitmap(await r.blob()):null}
 const el=document.getElementById('ahline');const live=AH.age_s!=null&&AH.age_s<1;
 if(!live||!AH.on){el.textContent='auto-hold: '+(live?(AH.msg||'off'):'off (B in drone_keys)');el.style.color='';chip('s_ah',live?(AH.msg||'off'):'off (B in drone_keys)','');return}
 chip('s_ah','ON · spot '+AH.off_cm_05m+' cm · yaw err '+(AH.yaw_err>0?'+':'')+AH.yaw_err.toFixed(0)+'°'+(AH.yaw_on?'':' · YAW OFF'),AH.off_cm_05m<5&&Math.abs(AH.yaw_err)<10?'ok':'warn');
 el.textContent='auto-hold ON · off the spot '+AH.off_cm_05m+' cm (if 0.5 m up) = '+Math.hypot(...AH.spot_img).toFixed(0)+' px · heading '+AH.psi.toFixed(0)+'° set '+AH.psi_sp.toFixed(0)+'° error '+(AH.yaw_err>0?'+':'')+AH.yaw_err.toFixed(0)+'°'+(AH.yaw_on?'':' · YAW OFF (sign?)')+' · trim '+AH.trim.join(',');
 el.style.color=AH.off_cm_05m<5&&Math.abs(AH.yaw_err)<10?'#5bd68a':'#f0b54a'}catch(e){}},100);
function arrow(x0,y0,ux,uy,L,c,dash){const x1=x0+ux*L,y1=y0+uy*L,a=Math.atan2(uy,ux);vc.strokeStyle=c;vc.fillStyle=c;vc.lineWidth=3;vc.setLineDash(dash?[8,6]:[]);
 vc.beginPath();vc.moveTo(x0,y0);vc.lineTo(x1,y1);vc.stroke();vc.setLineDash([]);vc.beginPath();vc.moveTo(x1,y1);
 vc.lineTo(x1-12*Math.cos(a-0.4),y1-12*Math.sin(a-0.4));vc.lineTo(x1-12*Math.cos(a+0.4),y1-12*Math.sin(a+0.4));vc.closePath();vc.fill()}
function drawHold(){if(!AH.on||AH.age_s==null||AH.age_s>1||!String(AH.camera||'').startsWith('belly'))return;
 const cx=320,cy=240,sx=cx+AH.spot_img[0],sy=cy+AH.spot_img[1],near=AH.off_cm_05m<5;
 if(AHref){vc.globalAlpha=0.9;vc.drawImage(AHref,640-170,10,160,120);vc.globalAlpha=1;vc.strokeStyle='#f0b429';vc.lineWidth=2;vc.strokeRect(640-170,10,160,120);
  vc.fillStyle='#f0b429';vc.font='12px sans-serif';vc.fillText('reference (belly at B)',640-168,144)}
 vc.strokeStyle='#fff';vc.lineWidth=2;vc.beginPath();vc.moveTo(cx-14,cy);vc.lineTo(cx+14,cy);vc.moveTo(cx,cy-14);vc.lineTo(cx,cy+14);vc.stroke();
 const qx=Math.max(14,Math.min(626,sx)),qy=Math.max(14,Math.min(466,sy)),inside=qx==sx&&qy==sy,col=near?'#5bd68a':'#ff5f5f';
 vc.strokeStyle=col;vc.lineWidth=2;vc.setLineDash([4,4]);vc.beginPath();vc.moveTo(cx,cy);vc.lineTo(qx,qy);vc.stroke();vc.setLineDash([]);
 vc.lineWidth=3;vc.beginPath();vc.arc(qx,qy,inside?16:10,0,7);vc.stroke();if(!inside){vc.fillStyle=col;vc.fill()}
 arrow(cx,cy,AH.ref_fwd_img[0],AH.ref_fwd_img[1],90,'#f0b429',true);arrow(cx,cy,AH.fwd_img[0],AH.fwd_img[1],70,'#38d0ff',false);
 vc.fillStyle='rgba(0,0,0,.6)';vc.fillRect(8,8,300,64);vc.font='14px sans-serif';vc.fillStyle=col;
 vc.fillText('spot error '+AH.off_cm_05m+' cm (if 0.5 m)  '+Math.hypot(...AH.spot_img).toFixed(0)+' px',16,28);
 vc.fillStyle=Math.abs(AH.yaw_err)<10?'#5bd68a':'#ff5f5f';vc.fillText('heading error '+(AH.yaw_err>0?'+':'')+AH.yaw_err.toFixed(0)+'°  (now '+AH.psi.toFixed(0)+'°, set '+AH.psi_sp.toFixed(0)+'°)',16,48);
 vc.fillStyle='#ccc';vc.font='12px sans-serif';vc.fillText('ring = hold spot · orange = heading at B · cyan = now',16,66)}
vloop();setInterval(()=>{const a=performance.now()-vLast;const el=document.getElementById('vstat');
 el.textContent=a>1500?'video STALLED '+(a/1000).toFixed(1)+' s (retrying)':'video ok · '+vN+' frames shown';el.className=a>1500?'bad':'muted'},500);
let M=null,yaw=0.6,pit=0.4,zoom=1,drag=null;const mc=document.getElementById('map3d');
mc.onmousedown=e=>drag=[e.clientX,e.clientY];window.onmouseup=()=>drag=null;
window.onmousemove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*0.01;pit+=(e.clientY-drag[1])*0.01;drag=[e.clientX,e.clientY];draw3d()};
mc.onwheel=e=>{e.preventDefault();zoom*=e.deltaY<0?1.15:1/1.15;draw3d()};
function qcol(p){const m=document.getElementById('mcol').value;let q;
 if(m==='rssi'){if(p[4]==null)return'#888';q=Math.min(1,Math.max(0,(p[4]+80)/30))}else{if(p[5]==null)return'#888';q=Math.min(1,Math.max(0,(p[5]-50)/50))}
 return `hsl(${Math.round(120*q)},75%,55%)`}
function draw3d(){const x=mc.getContext('2d');x.clearRect(0,0,mc.width,mc.height);if(!M||!M.points)return;
 const P=M.points;let c=[0,0,0];P.forEach(p=>{c[0]+=p[0];c[1]+=p[1];c[2]+=p[2]});if(P.length)c=c.map(v=>v/P.length);
 let r=0;P.forEach(p=>r+=Math.hypot(p[0]-c[0],p[1]-c[1],p[2]-c[2]));r=P.length?r/P.length:1;const s=zoom*150/(r||1);
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pit),sp=Math.sin(pit);
 const pr=p=>{const X=p[0]-c[0],Y=p[1]-c[1],Z=p[2]-c[2];const x1=cy*X+sy*Z,z1=-sy*X+cy*Z;const y2=cp*Y-sp*z1;return[mc.width/2+s*x1,mc.height/2+s*y2]};
 x.fillStyle='rgba(200,205,212,0.45)';P.forEach(p=>{const q=pr(p);x.fillRect(q[0],q[1],1.5,1.5)});
 x.lineWidth=2;let prev=null;(M.path||[]).forEach(p=>{if(!p){prev=null;return}const q=pr([p[1],p[2],p[3]]);
  if(prev){x.strokeStyle=qcol(p);x.beginPath();x.moveTo(prev[0],prev[1]);x.lineTo(q[0],q[1]);x.stroke()}prev=q});
 if(M.cam&&M.state==='tracking'){const q=pr(M.cam);x.fillStyle='#fff';x.beginPath();x.arc(q[0],q[1],4,0,7);x.fill()}}
async function tick3d(){try{M=await (await fetch('/slam')).json()}catch(e){return}
 feat('t_slam',M.state&&M.state!=='off',M.state,M.state==='tracking'?'ok':M.state==='lost'?'bad':'');
 document.getElementById('slam').innerHTML=row('status',M.state==='off'?'off (press Map on)':M.state==='init'?'starting: move sideways slowly':M.state,
 M.state==='tracking'?'ok':M.state==='lost'?'bad':'warn')+row('map points / keyframes',M.points_n!=null?M.points_n+' / '+M.keyframes:null)+
 row('tracked features',M.inliers)+row('compute',M.ms!=null?M.ms+' ms/frame':null)+row('lost → new segments',M.segments);draw3d()}
setInterval(tick3d,1000);tick3d();
async function tickRoom(){let R;try{R=await (await fetch('/room')).json()}catch(e){return}
 feat('t_room',!!R.on,R.on?'on':'off',R.on?'ok':'');
 const c=document.getElementById('room'),x=c.getContext('2d');x.fillStyle='#0b0d0f';x.fillRect(0,0,c.width,c.height);
 document.getElementById('roomtxt').innerHTML=row('status',R.on?(R.msg||'mapping'):'off',R.on?'ok':'')+
  (R.floor?row('floor keyframes / re-used',R.floor.keyframes+' / '+R.floor.snaps)+row('belly / front frames',R.belly_frames+' / '+R.front_frames)+
  row('wall/object points, cells',R.front.points+', '+R.cells.length)+row('compute',R.ms!=null?R.ms+' ms/frame':null)+row('glances',R.auto?'on':'off'):'');
 if(!R.path)return;const pts=R.path.map(p=>[p[1],p[2]]).concat(R.cells.map(q=>[q[0],q[1]]));if(!pts.length)return;
 let x0=Math.min(...pts.map(p=>p[0])),x1=Math.max(...pts.map(p=>p[0])),y0=Math.min(...pts.map(p=>p[1])),y1=Math.max(...pts.map(p=>p[1]));
 const s=Math.min((c.width-30)/Math.max(x1-x0,50),(c.height-30)/Math.max(y1-y0,50)),X=v=>15+(v-x0)*s,Y=v=>c.height-15-(v-y0)*s;
 x.fillStyle='#2a3038';x.font='10px system-ui';x.fillText('1 m',8,12);x.fillRect(30,8,100*s,2);
 (R.kfs||[]).forEach(k=>{x.fillStyle='#3a414a';x.fillRect(X(k[0])-1,Y(k[1])-1,2,2)});
 const cw=Math.max(2,R.cell_cm*s);R.cells.forEach(q=>{const v=Math.max(0,Math.min(1,q[2]/200));
  x.fillStyle=`hsl(${240-240*v},80%,55%)`;x.fillRect(X(q[0])-cw/2,Y(q[1])-cw/2,cw,cw)});
 x.strokeStyle='#5bd68a';x.lineWidth=1.5;x.beginPath();R.path.forEach((p,i)=>i?x.lineTo(X(p[1]),Y(p[2])):x.moveTo(X(p[1]),Y(p[2])));x.stroke();
 const L=R.path[R.path.length-1];if(L){const a=L[3]*Math.PI/180;x.strokeStyle='#fff';x.lineWidth=2;x.beginPath();x.moveTo(X(L[1]),Y(L[2]));
  x.lineTo(X(L[1])+14*Math.cos(a),Y(L[2])-14*Math.sin(a));x.stroke();x.fillStyle='#fff';x.beginPath();x.arc(X(L[1]),Y(L[2]),3,0,7);x.fill()}}
setInterval(tickRoom,1000);tickRoom();
async function tickDepth(){let D;try{D=await (await fetch('/depth')).json()}catch(e){return}
 feat('t_depth',!!D.on,D.on?'on':'off',D.on?'ok':'');
 document.getElementById('depthtxt').innerHTML=row('status',D.on?D.msg:'off',D.on?'ok':'')+(D.used!=null?
  row('front frames mapped / seen',D.used+' / '+D.front)+row('compute',D.ms_median+' ms/frame')+row('frame → map',D.latency_ms!=null?D.latency_ms+' ms':null)+
  row('pose: belly / odometry / lost',D.pose_belly+' / '+D.pose_odom+' / '+D.lost)+row('occupied voxels (10 cm)',D.voxels):'');
 if(D.on&&D.used)document.getElementById('depthimg').src='/depth.png?'+Date.now()}
setInterval(tickDepth,1000);tickDepth();
document.getElementById('mcol').onchange=draw3d;
</script>"""

LAT_PAGE = """<!doctype html><title>Latency target</title><style>html,body{margin:0;height:100%;background:#000}
#t{position:fixed;left:8px;top:8px;color:#888;font:14px system-ui}</style><div id="t"></div>
<script>let w=false;function flip(){w=!w;document.body.style.background=w?'#fff':'#000';
requestAnimationFrame(()=>requestAnimationFrame(()=>{fetch('/mark?c='+(w?'white':'black')+'&t='+Date.now()/1000)}));}
setInterval(flip,1500);setInterval(async()=>{const j=await (await fetch('/stats')).json();
document.getElementById('t').textContent='latency median '+(j.latency_ms_median??'–')+' ms, n='+j.latency_n},1000)</script>"""


a_sim = [False]


def make_handler(st):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_POST(self):
            if self.path != "/autohold":
                return self._send(404, b"no", "text/plain")
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)) or b"{}")
            except ValueError:
                return self._send(400, b"bad json", "text/plain")
            st.autohold, st.autohold_t = d, time.time()
            if "takeoff" in d:
                st.takeoff = (bool(d["takeoff"]), st.autohold_t)
            if d.get("on") and d.get("t_on") != st.ah_t_on and st.jpeg:   # new engagement: keep the belly frame at B
                st.ah_ref, st.ah_t_on = st.jpeg, d.get("t_on")
                if st.rec:
                    st.rec.event(time.time(), "auto-hold engaged: reference frame kept")
            self._send(200, b"ok", "text/plain")

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE.encode(), "text/html")
            elif self.path == "/latency":
                self._send(200, LAT_PAGE.encode(), "text/html")
            elif self.path == "/flip":                                   # flip is never sent
                self._send(403, b"flip disabled (never send 42 78)", "text/plain")
            elif self.path in ("/cam", "/flip") and time.time() - getattr(st, "t_cam_any", 0.0) < 2.0:
                self._send(200, b"ignored (pressed again within 2 s)", "text/plain")   # double presses toggled
            elif self.path in ("/cam", "/flip"):                                        # the camera straight back
                st.t_cam_any = time.time()
                if self.path == "/flip":
                    threading.Thread(target=verify_flip, args=(st,), daemon=True).start()
                st.t_cam_cmd = time.time() if self.path == "/cam" else getattr(st, "t_cam_cmd", 0.0)
                st.cmds.append(b"\x42\x79")                 # camera toggle only; 42 78 (flip) is never sent
                if self.path == "/cam":
                    cam_toggled(st, st.t_cam_any)           # the label flips when the picture changes
                if st.rec:
                    st.rec.event(time.time(), self.path + " sent, camera label " + st.camera)
                self._send(200, b"ok", "text/plain")
            elif self.path.startswith("/glance_on"):                     # automatic front glances (42 79 only)
                q = self.path.split("every=", 1)
                if len(q) == 2:
                    try:
                        st.glance["every_s"] = max(glance.MIN_EVERY_S, float(q[1]))
                    except ValueError:
                        pass
                st.glance["on"] = True
                self._send(200, json.dumps(glance.json_state(st)).encode(), "application/json")
            elif self.path == "/glance_off":
                st.glance["on"] = False
                self._send(200, json.dumps(glance.json_state(st)).encode(), "application/json")
            elif self.path == "/glance":
                self._send(200, json.dumps(glance.json_state(st)).encode(), "application/json")
            elif self.path == "/glance.jpg":
                j = getattr(st, "glance_jpeg", None)
                self._send(200 if j else 404, j or b"no glance yet", "image/jpeg" if j else "text/plain")
            elif self.path.startswith("/label?cam="):                  # correct the camera label only: sends NOTHING
                c = self.path.split("=", 1)[1]
                if c in ("front", "belly"):
                    cam_label_set(st, c, time.time())
                self._send(200, st.camera.encode(), "text/plain")
            elif self.path == "/autohold":
                d = dict(st.autohold or {}, age_s=round(time.time() - st.autohold_t, 2) if st.autohold else None,
                         camera=st.camera)
                self._send(200, json.dumps(d).encode(), "application/json")
            elif self.path.startswith("/autohold_ref"):
                if st.ah_ref:
                    self._send(200, st.ah_ref, "image/jpeg")
                else:
                    self._send(404, b"none", "text/plain")
            elif self.path.startswith("/hold"):
                if "?h=" in self.path:
                    try:
                        st.h0_cm = max(1.0, float(self.path.split("?h=")[1]))
                    except ValueError:
                        pass
                st.want_ref = True
                self._send(200, b"ok", "text/plain")
            elif self.path in ("/slam_on", "/slam_off", "/slam_new"):
                st.slam_on = self.path != "/slam_off"
                if self.path == "/slam_new":
                    st.slam = None
                self._send(200, b"ok", "text/plain")
            elif self.path == "/checker":
                from cam_calib import checker_html
                self._send(200, checker_html().encode(), "text/html")
            elif self.path == "/calib_status":
                from cam_calib import calib_status
                self._send(200, json.dumps(calib_status()).encode(), "application/json")
            elif self.path == "/room":
                import room_map
                self._send(200, json.dumps(room_map.room_json(st)).encode(), "application/json")
            elif self.path in ("/room_on", "/room_off", "/room_new", "/room_auto"):
                if self.path == "/room_auto":
                    st.room_auto = not st.room_auto
                else:
                    st.room_on = self.path != "/room_off"
                if self.path == "/room_new":
                    st.room = None
                self._send(200, b"ok", "text/plain")
            elif self.path == "/slam":
                self._send(200, json.dumps(slam_json(st)).encode(), "application/json")
            elif self.path == "/depth":
                import depth_map
                self._send(200, json.dumps(depth_map.depth_json(st)).encode(), "application/json")
            elif self.path.split("?")[0] == "/depth.png":
                import depth_map
                self._send(200, depth_map.depth_png(st), "image/png")
            elif self.path in ("/depth_on", "/depth_off", "/depth_new"):    # map only: nothing is sent to the drone
                st.depth_on = self.path != "/depth_off"
                if self.path == "/depth_new" and st.depth is not None:
                    st.depth.reset()
                self._send(200, b"ok", "text/plain")
            elif self.path.split("?")[0] == "/frame":
                # ?after=<t>: wait (<= 1 s) for a frame newer than t, so the page never redraws the same one
                after = float(self.path.split("after=")[1]) if "after=" in self.path else 0.0
                with st.lock:
                    st.lock.wait_for(lambda: st.t_frame > after + 0.001, timeout=1.0)   # header has 3 decimals
                    jpeg, t = st.jpeg, st.t_frame
                if not jpeg:
                    self._send(404, b"", "text/plain"); return
                self.send_response(200); self.send_header("Content-Type", "image/jpeg")
                self.send_header("X-Frame-T", f"{t:.3f}"); self.send_header("X-Camera", st.camera.split()[0]); self.send_header("Content-Length", str(len(jpeg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers(); self.wfile.write(jpeg)
            elif self.path == "/objects":
                o = dict(getattr(st, "objects", None) or {})
                o["age_s"] = round(time.time() - o["t"], 2) if "t" in o else None
                o["flip_check"] = getattr(st, "flip_check", None)
                self._send(200, json.dumps(o).encode(), "application/json")
            elif self.path == "/fresh_battery":                        # motor-time gauge reset; sends NOTHING
                import battery
                g = battery.Gauge(battery.PATH_SIM if st.sim_truth is not None else battery.PATH); g.fresh(time.time())
                self._send(200, json.dumps(g.status(time.time())).encode(), "application/json")
            elif self.path == "/dry":
                self._send(200, json.dumps(dry_hold(st)).encode(), "application/json")
            elif self.path == "/panel":
                self._send(200, json.dumps(panel(st)).encode(), "application/json")
            elif self.path == "/stats":
                self._send(200, json.dumps(stats(st)).encode(), "application/json")
            elif self.path.startswith("/mark"):
                q = dict(x.split("=") for x in self.path.split("?", 1)[1].split("&"))
                # Date.now() at the 2nd animation frame after the flip ~ when the screen showed it
                with st.lock:
                    st.marks = st.marks[-20:] + [(float(q["t"]), q["c"])]
                self._send(200, b"ok", "text/plain")
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
                seq = -1
                try:
                    while True:
                        with st.lock:
                            st.lock.wait_for(lambda: st.seq != seq, timeout=2)
                            seq, jpeg = st.seq, st.jpeg
                        if jpeg:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._send(404, b"", "text/plain")
    return H


def csv_logger(st, stop):
    path = os.path.join(LOGDIR, datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_video_stats.csv")
    os.makedirs(LOGDIR, exist_ok=True)
    with open(path, "w") as f:
        keys = list(stats(st).keys()); extra = ["rssi_dbm", "ping_ms", "camera", "x_cm", "y_cm", "h_cm"]
        f.write("time," + ",".join(keys + extra) + "\n")
        while not stop.is_set():
            time.sleep(1); s = stats(st); L = st.link or {}; P = st.pose or {}
            vals = [s[k] for k in keys] + [L.get("rssi_dbm"), L.get("ping_ms"), st.camera.split()[0],
                                           P.get("x_cm"), P.get("y_cm"), P.get("h_cm")]
            f.write(f"{time.time():.3f}," + ",".join(str(v) for v in vals) + "\n"); f.flush()
    return path


def selftest_camera_label():
    """Rules a-c of the automatic camera label on synthetic frames at 10 Hz."""
    import cv2, numpy as np
    flat = np.full((480, 640), 128, np.uint8)
    room = cv2.resize(np.random.default_rng(1).integers(0, 255, (12, 16), np.uint8), (640, 480))
    dim = np.clip(128 + (room.astype(float) - 128) * 0.12, 0, 255).astype(np.uint8)    # sd between 1 and 20
    jpg = lambda g: cv2.imencode(".jpg", g)[1].tobytes()
    events = []
    class Rec:
        def event(self, t, text):
            events.append(text)
    def run(st, g, t0, secs):
        for i in range(int(round(secs * 10))):
            st.jpeg = jpg(g); cam_sample(st, g, t0 + i / 10, t0 + i / 10)
        return t0 + secs
    st = State(); st.rec = Rec()                                     # a: flat
    t = run(st, flat, 100.0, 0.4); assert st.camera.startswith("unknown")
    t = run(st, flat, t, 0.6); assert st.camera == "belly" and st.cam_source == "auto: flat grey = belly on the ground"
    n = len(events); t = run(st, flat, t, 1.0); assert len(events) == n, "only changes are logged"
    st = State(); t = run(st, room, 100.0, 0.8); assert st.camera.startswith("unknown")   # b: textured after start
    t = run(st, room, t, 0.8); assert st.camera == "front" and st.cam_source == "auto: textured on the ground = front"
    cam_label_set(st, "belly", t); t = run(st, room, t, 3.0); assert st.camera == "belly", "manual override holds"
    t = run(st, flat, t, 1.0); assert st.cam_source.startswith("auto: flat")
    st = State(); st.takeoff = (True, 100.0); run(st, room, 100.0, 3.0); assert st.camera.startswith("unknown")
    st = State(); run(st, flat, 100.0, 0.2); run(st, room, 102.0, 2.0); assert st.camera == "front"      # flat blip, then texture
    st = State(); st.cam_auto = {"ref": None}; run(st, room, 100.0, 3.0); assert st.camera.startswith("unknown")
    st = State(); st.rec = Rec(); st.takeoff = (True, 100.0)          # c: toggle
    st.camera, st.jpeg = "front", jpg(room); cam_toggled(st, 100.0)
    assert st.camera == "front", "no flip before a scene change"
    t = run(st, room, 100.05, 0.3); assert st.camera == "front"
    t = run(st, room[::-1, ::-1], t, 0.4); assert st.camera == "belly" and "scene change" in st.cam_source
    st.takeoff = (True, 110.0); st.jpeg = jpg(room); cam_toggled(st, 110.0)     # nothing changes
    run(st, room, 110.05, 2.5); assert st.camera == "belly" and "toggle not confirmed" in events[-1], events[-1]
    st = State(); st.camera, st.jpeg = "belly", jpg(flat); cam_toggled(st, 100.0)   # flat -> dim texture still counts
    t = run(st, flat, 100.05, 0.2); run(st, dim, t, 0.4); assert st.camera == "front"
    st = State(); st.camera, st.jpeg = "front", jpg(room); cam_toggled(st, 100.0)   # front -> blank belly
    run(st, flat, 100.3, 1.0); assert st.camera == "belly" and st.cam_source.startswith("auto: flat")
    st.camera = "front"; run(st, flat, 101.35, 0.2); assert st.camera == "front", "other toggles restart the runs"


def selftest():
    jpg = b"\xff\xd8" + bytes(range(256)) * 12 + b"\xff\xd9"
    def frame(fid):
        parts, data = [], jpg
        while len(data) > 1464:
            parts.append(bytes([fid, 0, 0]) + b"\x02TZH\x00" + data[:1464]); data = data[1464:]
        parts.append(bytes([fid, 1, len(parts) + 1]) + b"\x02TZH\x00" + data + b"TRAIL")
        return parts
    f0, f1, f2 = frame(0), frame(1), frame(2)
    stream = b"".join(f0) + b"".join(f1[:1] + f1[2:]) + b"".join(f2)   # frame 1 loses a datagram
    asm, got = Assembler(), []
    for i in range(0, len(stream), 1000):
        got += asm.feed(stream[i:i + 1000], 0.0)
    oks = [g[1] for g in got]
    assert oks == [True, False, True], oks
    assert got[0][0] == jpg and got[2][0] == jpg
    # drone-type packets (55 00 0N 00 00 00 0N 99) between and inside datagram runs, one split across chunks:
    # all found, stripped, frames still complete; a near-miss (01 ... 02) is ignored
    ct = lambda n: bytes([0x55, 0, n, 0, 0, 0, n, 0x99])
    g0, g1 = frame(3), frame(4)
    stream = ct(1) + b"".join(g0[:1]) + ct(2) + b"".join(g0[1:]) + ct(1) + b"".join(g1)
    asm, got = Assembler(), []
    for i in range(0, len(stream), 997):
        got += asm.feed(stream[i:i + 997], float(i))
    assert [g[1] for g in got] == [True, True] and all(g[0] == jpg for g in got), [g[1] for g in got]
    assert [n for n, _ in asm.drone_types] == [1, 2, 1], asm.drone_types
    asm = Assembler(); asm.feed(ct(2)[:3], 0.0); asm.feed(ct(2)[3:] + b"".join(frame(6)), 1.0)   # split packet
    assert [n for n, _ in asm.drone_types] == [2], asm.drone_types
    asm = Assembler(); asm.feed(b"\x55\x00\x01\x00\x00\x00\x02\x99" + b"".join(frame(5)), 0.0)
    assert asm.drone_types == []
    st = State(); note_drone_type(st, 2, 1.0, log=False)
    assert st.drone_type == (2, 1.0) and st.camera.startswith("unknown")
    selftest_camera_label()
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--direct", action="store_true"); ap.add_argument("--record", action="store_true")
    ap.add_argument("--sim", action="store_true", help="simulated drone (no hardware); fly it with drone_keys.py --sim")
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--camera", choices=("belly", "front"), help="label only: the camera the drone is showing now "
                    "(it keeps its camera across panel restarts); sends nothing to the drone")
    ap.add_argument("--sim-scene", help="--sim only: 'layout' (markers/layout.json + pad at 0,0) or a .json file")
    a = ap.parse_args()
    quiet_jpeg_warning()
    if a.selftest:
        selftest(); sys.exit()
    st, stop = State(), threading.Event()
    if a.camera:
        st.camera, st.cam_source = a.camera, "--camera option"
    rec = None
    if a.record:
        from flight_recorder import Recorder
        rec = st.rec = Recorder(info={"source": "drone_video.py", "direct": a.direct})
        print("recording to", rec.dir)
    a_sim[0] = a.sim
    if a.sim and a.sim_scene == "layout":
        import markers
        st.sim_markers = [{"id": int(k), "x": v["x"], "y": v["y"], "yaw_deg": -v.get("yaw_deg", 0),
                           "size_m": v["size_m"]} for k, v in markers.load_layout().items()]
        st.sim_markers.append({"id": markers.PAD_ID, "x": 0.0, "y": 0.0, "yaw_deg": 0, "size_m": markers.PAD_SIZE_M})
    elif a.sim and a.sim_scene:
        scene = json.load(open(a.sim_scene)); st.sim_markers, st.sim_room = scene.get("floor"), scene.get("room")
    src = source_sim if a.sim else source_direct if a.direct else source_phone
    threading.Thread(target=reader, args=(st, stop, src, rec), daemon=True).start()
    threading.Thread(target=csv_logger, args=(st, stop), daemon=True).start()
    threading.Thread(target=worker, args=(st, stop), daemon=True).start()
    threading.Thread(target=slam_worker, args=(st, stop), daemon=True).start()
    import room_map
    threading.Thread(target=room_map.worker, args=(st, stop), daemon=True).start()
    import depth_map
    threading.Thread(target=depth_map.worker, args=(st, stop), daemon=True).start()
    glance.init(st)
    threading.Thread(target=glance.worker, args=(st, stop), daemon=True).start()
    threading.Thread(target=marker_worker, args=(st, stop), daemon=True).start()
    threading.Thread(target=objects_worker, args=(st, stop), daemon=True).start()
    if not a.direct and not a.sim:
        threading.Thread(target=link_monitor, args=(st, stop), daemon=True).start()
    if a.sim:
        HTTP_PORT = int(os.environ.get("SIM_PANEL_PORT", 8771))   # keep the real panel's port free
    srv = ThreadingHTTPServer(("127.0.0.1", HTTP_PORT), make_handler(st))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"live: http://127.0.0.1:{HTTP_PORT}/   latency target: http://127.0.0.1:{HTTP_PORT}/latency")
    try:
        t0 = time.time()
        while not a.seconds or time.time() - t0 < a.seconds:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    stop.set(); time.sleep(0.5); print(json.dumps(stats(st)))
    if rec:
        rec.close()
