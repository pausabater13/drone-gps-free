#!/usr/bin/env python3
"""glance.py - short automatic looks through the FRONT camera while flying on the BELLY camera (one look
every several belly frames, so obstacles are still seen).

Why    : the drone streams one camera at a time (Doc: WiFi_CAM app; M). A glance = camera switch (42 79) ->
         keep the first front frame that differs from the last belly frame -> switch back -> resume when a frame looks
         like the belly view again. While glancing, NO frame is published to the rest of the panel, so the floor
         tracker / hold see a plain gap (as in a dropped-frame gap), never a front frame labelled belly.
         After any camera switch the drone's front picture is rotated 180 deg (M), so glance frames are
         turned upright before use (depth map).
Inputs : st (drone_video State): st.jpeg/st.t_frame (newest published frame), st.cmds (commands to the drone),
         st.camera (label), st.depth_on. Only 42 79 is ever sent (camera toggle; never 42 78 flip, never control).
Outputs: st.glance (state + last result), st.glance_front = (upright BGR image, t, seq) for depth_map.worker,
         logs/<date>_glance_v1.csv (one row per glance: times, blind gap, result).
Run    : started by drone_video.py; GET /glance_on?every=3, /glance_off, /glance (json). Selftest: python3 glance.py --selftest
Limits : the scene-change test (thumbnail mean abs diff > CHANGE) assumes the front and belly views differ; on a
         uniform floor in the air that is untested (U). If the first switch shows no change in SWITCH_TIMEOUT_S the
         glance is aborted WITHOUT a second switch (the toggle may have been dropped); if the belly view does not come
         back in BACK_TIMEOUT_S glancing turns itself off and the result says NOT BACK.
"""
import os, sys, threading, time

CHANGE = 20.0                 # thumbnail mean abs difference that counts as 'other camera' (same as drone_video CHANGE_DIFF)
SWITCH_TIMEOUT_S = 0.8        # front view must appear within this after the first switch
BACK_TIMEOUT_S = 1.0          # belly view must come back within this after the second switch
MIN_EVERY_S = 1.0
SETTLE_N, SETTLE_TIMEOUT_S = 3, 0.35   # after the change, look at up to 3 more front frames and keep the most STABLE one
                                       # (least change from the frame before): the first frame after a switch is the
                                       # transition (pink, striped, overexposed; FT-10b, M). Cost
                                       # ~0.15 s more blind at ~20 fps (D)
LOGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
TOGGLE = b"\x42\x79"


def _thumb(jpeg):
    import cv2, numpy as np
    g = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    return None if g is None else cv2.resize(g, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def init(st):
    st.glance = {"on": False, "every_s": 3.0, "busy": False, "n": 0, "n_ok": 0, "last": None, "blind_s": []}
    st.glancing, st.glance_buf, st.glance_front = False, [], None


def intake(st, jpeg, t):
    """Called by the reader for every complete frame (under st.lock). True = taken by the glance (not published)."""
    if getattr(st, "glancing", False):
        st.glance_buf.append((jpeg, t)); st.lock.notify_all()
        return True
    return False


def _wait(st, pred, timeout, t_min=0.0):
    """Wait for a buffered frame (jpeg, t, thumb) arriving after t_min with pred(thumb) True; returns it or None.
    t_min matters for the way back: frames still in flight from before the second switch must not count (M:
    one glance read 'back' 0.09 s BEFORE the second switch)."""
    end, i = time.time() + timeout, 0
    while time.time() < end:
        with st.lock:
            if i >= len(st.glance_buf):
                st.lock.wait(0.05); continue
            jpeg, t = st.glance_buf[i]
        i += 1
        if t <= t_min:
            continue
        th = _thumb(jpeg)
        if th is not None and pred(th):
            return jpeg, t, th
    return None


def glance_once(st, log=True):
    """One look. Returns the result dict (also kept in st.glance['last'])."""
    import numpy as np
    with st.lock:
        jb, tb = st.jpeg, st.t_frame
    r = {"t": time.time(), "ok": False}
    belly = _thumb(jb) if jb else None
    if belly is None:
        r["why"] = "no belly frame"; return _done(st, r, log)
    with st.lock:
        st.glance_buf, st.glancing = [], True
    t1 = time.time(); st.cmds.append(TOGGLE)
    fr = _wait(st, lambda th: float(np.abs(th - belly).mean()) > CHANGE, SWITCH_TIMEOUT_S)
    if fr is None:                                   # toggle dropped or views alike: do NOT toggle again
        with st.lock:
            st.glancing = False
        r.update(why=f"no front view within {SWITCH_TIMEOUT_S} s (no second switch sent)", blind_s=round(time.time() - tb, 3))
        return _done(st, r, log)
    jf, tf, front = fr
    best, prev, score = fr, front, None                # settle: the next SETTLE_N front frames, most stable one
    end, i = time.time() + SETTLE_TIMEOUT_S, 0
    seen = 0
    while seen < SETTLE_N and time.time() < end:
        with st.lock:
            buf = [x for x in st.glance_buf if x[1] > tf]
            if i >= len(buf):
                st.lock.wait(0.03); continue
            jpeg, t = buf[i]
        i += 1
        th = _thumb(jpeg)
        if th is None or float(np.abs(th - belly).mean()) <= CHANGE:
            continue
        seen += 1
        d = float(np.abs(th - prev).mean()); prev = th
        if score is None or d < score:
            best, score = (jpeg, t, th), d
    jf, tf, front = best
    t2 = time.time(); st.cmds.append(TOGGLE)
    back = _wait(st, lambda th: float(np.abs(th - belly).mean()) < float(np.abs(th - front).mean()) and
                 float(np.abs(th - front).mean()) > CHANGE / 2, BACK_TIMEOUT_S, t_min=t2 + 0.03)
    with st.lock:
        st.glancing = False
        n_buf = len(st.glance_buf)
        if back:                                     # publish the first belly frame again
            st.jpeg, st.t_frame = back[0], back[1]; st.seq += 1; st.lock.notify_all()
    import cv2
    im = cv2.imdecode(np.frombuffer(jf, np.uint8), cv2.IMREAD_COLOR)
    if im is not None:
        st.glance_front = (cv2.rotate(im, cv2.ROTATE_180), tf, st.glance["n"] + 1)   # upright (post-switch flip)
        st.glance_jpeg = cv2.imencode(".jpg", st.glance_front[0])[1].tobytes()
    r.update(front_after_s=round(tf - t1, 3), back_after_s=round(back[1] - t2, 3) if back else None,
             blind_s=round((back[1] if back else time.time()) - tb, 3), frames_during=n_buf, ok=bool(back),
             why="" if back else f"belly view NOT BACK within {BACK_TIMEOUT_S} s: glancing turned off, CHECK the camera")
    if not back:
        st.glance["on"] = False
    return _done(st, r, log)


def _done(st, r, log):
    g = st.glance
    g["n"] += 1; g["n_ok"] += bool(r.get("ok")); g["last"] = r
    if r.get("ok"):
        g["blind_s"] = (g["blind_s"] + [r["blind_s"]])[-50:]
    if log:
        p = os.path.join(LOGDIR, time.strftime("%Y%m%d") + "_glance_v1.csv")
        new = not os.path.exists(p)
        with open(p, "a") as f:
            if new:
                f.write("t,ok,front_after_s,back_after_s,blind_s,frames_during,camera_label,why\n")
            f.write(f"{r['t']:.3f},{r.get('ok')},{r.get('front_after_s')},{r.get('back_after_s')},{r.get('blind_s')},"
                    f"{r.get('frames_during')},{getattr(st, 'camera', '')},\"{r.get('why', '')}\"\n")
        if getattr(st, "rec", None):
            st.rec.event(time.time(), f"glance {'ok' if r.get('ok') else 'FAILED'} blind {r.get('blind_s')} s {r.get('why', '')}")
    return r


def worker(st, stop):
    """Glance every st.glance['every_s'] while on and the label says belly."""
    while not stop.is_set():
        g = st.glance
        if not g["on"] or not str(getattr(st, "camera", "")).startswith("belly"):
            stop.wait(0.2); continue
        last = (g["last"] or {}).get("t", 0.0)
        if time.time() - last < max(MIN_EVERY_S, g["every_s"]):
            stop.wait(0.05); continue
        g["busy"] = True
        try:
            glance_once(st)
        finally:
            g["busy"] = False


def json_state(st):
    g = st.glance; b = sorted(g["blind_s"])
    return {"on": g["on"], "every_s": g["every_s"], "n": g["n"], "n_ok": g["n_ok"], "last": g["last"],
            "blind_s_median": b[len(b) // 2] if b else None, "blind_s_max": b[-1] if b else None}


def selftest():
    """Fake panel state + fake drone: a toggle swaps a flat belly view and a textured, rotated front view."""
    import cv2, numpy as np
    class St: pass
    st = St(); st.lock = threading.Condition(); st.cmds = []; st.camera = "belly"; st.seq = 0
    rng = np.random.default_rng(1)
    room = (rng.random((480, 640)) * 255).astype(np.uint8); flat = np.full((480, 640), 20, np.uint8)
    J = lambda g: cv2.imencode(".jpg", g)[1].tobytes()
    st.jpeg, st.t_frame = J(flat), time.time(); init(st)
    global LOGDIR
    import tempfile; LOGDIR = tempfile.mkdtemp()
    cam = ["belly"]; stop = threading.Event()
    stripes = np.tile(((np.arange(640) % 6) * 40).astype(np.uint8), (480, 1))
    def drone(drop_first=False, never_back=False):
        n = 0; fresh = 0
        while not stop.is_set():
            while st.cmds:
                st.cmds.pop(0); n += 1
                if not (drop_first and n == 1) and not (never_back and n == 2):
                    cam[0] = "front" if cam[0] == "belly" else "belly"; fresh = 1
            with st.lock:
                g = (stripes if fresh else room) if cam[0] == "front" else flat; fresh = 0
                j, t = J(g), time.time()
                if not intake(st, j, t):
                    st.jpeg, st.t_frame = j, t; st.seq += 1
            time.sleep(0.045)
    ok = True
    for name, kw, want in (("normal", {}, True), ("first switch dropped", {"drop_first": True}, False),
                           ("never back", {"never_back": True}, False)):
        stop.clear(); cam[0] = "belly"; st.glance["on"] = True
        th = threading.Thread(target=drone, kwargs=kw, daemon=True); th.start(); time.sleep(0.2)
        r = glance_once(st); stop.set(); th.join()
        good = r["ok"] == want and (want or r["why"])
        if name == "first switch dropped":
            good = good and cam[0] == "belly"           # only one toggle was sent (dropped) -> still on belly
        if name == "normal":
            good = good and cam[0] == "belly" and r["blind_s"] < 0.6 and st.glance_front is not None
            kept = cv2.cvtColor(cv2.rotate(st.glance_front[0], cv2.ROTATE_180), cv2.COLOR_BGR2GRAY).astype(float)
            good = good and np.abs(kept - room).mean() < np.abs(kept - stripes).mean()   # settled frame, not the stripes
        print(f"{name}: ok={r['ok']} blind={r.get('blind_s')} why={r.get('why','')!r} cam_end={cam[0]} -> {'OK' if good else 'FAIL'}")
        ok &= bool(good)
    print("selftest", "OK" if ok else "FAIL"); return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
