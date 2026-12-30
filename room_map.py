#!/usr/bin/env python3
"""room_map.py - live room map for the panel: belly camera = where the drone is, front glances = walls and objects.

Purpose : ties floor_map.FloorMap (self-location from the floor, from zero) and front_map.FrontMapper (walls and
          objects triangulated from the belly poses) into one real-time worker for drone_video.py, plus the
          camera glance timer. Output = a 2.5D top view: obstacle cells with heights, the drone path, the drone now.
Cycle   : belly BELLY_S s, toggle (42 79), front FRONT_S s, toggle back. Frames within SETTLE_S of a toggle are
          dropped (switch: 54-114 ms to the first changed frame, ~200 ms until stable; M, n=6). Front frames
          wait until a belly pose exists after them, then get the interpolated pose (front_map.PoseBuffer).
Frames  : room axes from the floor pose: X = belly-image right at the start, Y = belly-image up at the start
          (= the drone's nose IF the belly image top points to the nose, U), z up, origin at the start.
          Front heading = 90 deg + YAW_SIGN * floor yaw + front_map.FRONT_YAW_OFFSET_DEG. YAW_SIGN fixed by the
          synthetic end-to-end test (pinhole belly camera); the real mount needs the hand check (U).
Inputs  : drone_video State (newest JPEG, st.camera, st.t_cam_cmd, st.cmds, st.h0_cm); toggles only while on.
Outputs : room_json(st) for GET /room; the worker keeps st.room = {"fm", "front", "path", ...}.
Safety  : sends only camera toggles (42 79), never control packets. The camera label is tracked blind (like
          /cam); a lost toggle swaps belly/front until the next 'New' (U, not detected yet).
Run     : python3 room_map.py --selftest   (synthetic room: belly + front frames, full chain, checks the map)
"""
import math, sys, threading, time
import cv2, numpy as np
import floor_map, front_map

BELLY_S, FRONT_S, SETTLE_S = 1.1, 0.4, 0.3
YAW_SIGN = 1.0          # room heading = 90 + YAW_SIGN * FloorMap yaw (synthetic test, D)


def to_room(pose):
    """FloorMap pose (belly image axes, x right, y down) -> room pose for front_map (x right, y nose, heading)."""
    return {"x_cm": pose["x_cm"], "y_cm": -pose["y_cm"], "h_cm": pose["h_cm"],
            "yaw_deg": 90.0 + YAW_SIGN * pose["yaw_deg"]}


class Room:
    def __init__(self, h0_cm):
        self.fm = floor_map.FloorMap(h0_cm)
        self.front = front_map.FrontMapper()
        self.buf = front_map.PoseBuffer()
        self.wait = []                    # front frames waiting for a belly pose after them
        self.path = []                    # (t, X, Y, heading)
        self.n_belly = self.n_front = self.n_drop = 0

    def belly(self, g, t):
        p, info = self.fm.step(g, t)
        self.n_belly += 1
        if p:
            q = to_room(p)
            self.buf.add(t, q)
            self.path = self.path[-3000:] + [(round(t, 2), round(q["x_cm"], 1), round(q["y_cm"], 1), round(q["yaw_deg"], 1))]
            done = [w for w in self.wait if w[1] < t]
            self.wait = [w for w in self.wait if w[1] >= t]
            for fg, ft in done:
                self.front.add(fg, ft, self.buf.at(ft, max_gap_s=1.6))
        return p

    def frontframe(self, g, t):
        self.n_front += 1
        self.wait = self.wait[-12:] + [(g, t)]


def _toggle(st):
    st.t_cam_cmd = time.time()
    st.cmds.append(b"\x42\x79")
    st.camera = "front" if st.camera.startswith("belly") else "belly"
    if getattr(st, "rec", None):
        st.rec.event(time.time(), "/room toggle -> camera " + st.camera)


def worker(st, stop):
    """drone_video thread: while st.room_on, run the glance cycle and both mappers on the newest frames."""
    seq, last_switch = -1, 0.0
    while not stop.is_set():
        if not getattr(st, "room_on", False):
            stop.wait(0.2); continue
        if not (st.camera.startswith("belly") or st.camera.startswith("front")):
            st.room_msg = "camera unknown: press Switch camera until the label is right, then Room map on"
            stop.wait(0.5); continue
        if getattr(st, "room", None) is None:
            st.room = Room(st.h0_cm); st.room_msg = "mapping"
        R = st.room
        with st.lock:
            st.lock.wait_for(lambda: st.seq != seq or stop.is_set(), timeout=1)
            seq, jpeg, t = st.seq, st.jpeg, st.t_frame
        now = time.time(); tc = getattr(st, "t_cam_cmd", 0.0)
        if st.room_auto:                       # glance timer
            if st.camera.startswith("belly") and now - tc > BELLY_S and R.fm.last is not None:
                _toggle(st); continue
            if st.camera.startswith("front") and now - tc > SETTLE_S + FRONT_S:
                _toggle(st); continue
        if not jpeg or t < tc + SETTLE_S:
            R.n_drop += 1; continue
        g = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        try:
            a = time.perf_counter()
            if st.camera.startswith("belly"):
                R.belly(g, t)
            else:
                R.frontframe(g, t)
            st.room_ms = round(1000 * (time.perf_counter() - a), 1)
        except Exception as e:                 # never let mapping take the video down
            print("room map error:", type(e).__name__, e)


def room_json(st):
    R = getattr(st, "room", None)
    if R is None:
        return {"on": getattr(st, "room_on", False), "msg": getattr(st, "room_msg", "off")}
    cells = [[round(x), round(y), round(h), n] for x, y, h, n in R.front.grid()]
    kfs = [[round(k["x"], 1), round(-k["y"], 1)] for k in R.fm.kfs]
    return {"on": st.room_on, "auto": st.room_auto, "msg": getattr(st, "room_msg", ""), "cells": cells,
            "cell_cm": front_map.CELL_CM, "path": R.path[-1500:], "kfs": kfs, "floor": R.fm.stats(),
            "front": R.front.stats(), "belly_frames": R.n_belly, "front_frames": R.n_front, "dropped": R.n_drop,
            "ms": getattr(st, "room_ms", None), "h0_cm": R.fm.h0, "units": "cm if the Hold height is right (U)"}


# ---------------- synthetic end-to-end test ----------------
def selftest():
    rng = np.random.default_rng(0)
    quads, boxes = front_map._room(rng)
    K = np.array([[front_map.F_PX, 0, 320], [0, front_map.F_PX, 240], [0, 0, 1.0]])
    def belly_cam(x, y, h, psi):
        n = np.array([math.cos(psi), math.sin(psi), 0.0]); right = np.array([math.sin(psi), -math.cos(psi), 0.0])
        return np.vstack([right, -n, [0, 0, -1.0]]), np.array([x, y, h])     # image up = nose
    # true drone path: start (-150, -100) facing +y, slide right to +150 and back while yawing +-15 deg
    def truth(t):
        x = -150 + 20 * t if t < 15 else 150 - 20 * (t - 15)
        return x, -100.0, 60.0, math.radians(90 + 15 * math.sin(t / 3))
    room = Room(60.0); tail = []
    t, cam, tsw = 0.0, "belly", 0.0
    while t < 30.0:                                   # 20 fps stream, glance cycle as in the worker
        if cam == "belly" and t - tsw > BELLY_S and room.fm.last is not None:
            cam, tsw = "front", t
        elif cam == "front" and t - tsw > SETTLE_S + FRONT_S:
            cam, tsw = "belly", t
        if t >= tsw + SETTLE_S:
            x, y, h, psi = truth(t)
            if cam == "belly":
                p = room.belly(_render_floor(quads, K, *belly_cam(x, y, h, psi)), t)
                if p:
                    tail.append((t, x, y, psi, to_room(p)))
            else:
                Rf, C = front_map.cam_pose({"x_cm": x, "y_cm": y, "h_cm": h, "yaw_deg": math.degrees(psi)})
                room.frontframe(front_map._render(quads, K, Rf, C), t)
        t = round(t + 0.05, 3)
    # room frame = start-relative: compare with the truth shifted to the start pose
    x0, y0 = truth(tail[0][0])[0], truth(tail[0][0])[1]   # the map origin is the first posed frame
    ex = [math.hypot(q["x_cm"] - (x - x0), q["y_cm"] - (y - y0)) for _, x, y, psi, q in tail]
    eh = [abs(((q["yaw_deg"] - math.degrees(psi)) + 180) % 360 - 180) for _, x, y, psi, q in tail]
    g = room.front.grid()
    wall = [c for c in g if abs((c[1] + y0) - 300) < 20]
    P = np.array(room.front.pts) if room.front.pts else np.zeros((0, 3))
    wp = P[np.abs(P[:, 1] + y0 - 300) < 60] if len(P) else P
    werr = float(np.median(np.abs(wp[:, 1] + y0 - 300))) if len(wp) else None
    print(f"floor pose: {len(tail)} poses, position error median {np.median(ex):.1f} cm (max {max(ex):.1f}), "
          f"heading error median {np.median(eh):.1f} deg; FloorMap {room.fm.stats()}")
    print(f"front: {room.front.stats()}; wall cells {len(wall)}, wall depth error median "
          f"{werr if werr is None else round(werr, 1)} cm; belly {room.n_belly} / front {room.n_front} frames")
    if "--diag" in sys.argv:
        for r in tail[::25]: print(round(r[0],2), round(r[1]-x0), round(r[2]-y0), round(math.degrees(r[3])), r[4])
    assert np.median(eh) < 3, "heading convention wrong (YAW_SIGN)"
    assert np.median(ex) < 10, "floor pose off"
    assert werr is not None and werr < 25, werr
    print("selftest OK")


def _render_floor(quads, K, R, C):
    return front_map._render(quads, K, R, C)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
