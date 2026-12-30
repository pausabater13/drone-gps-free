#!/usr/bin/env python3
"""hand_proof.py - dry proof of the hold controller before any flight: move the drone BY HAND, nothing is sent.

Purpose : reads the live pose from drone_video.py (GET /panel), runs hold_ctrl.Hold with hold_config.json and logs
          the roll/pitch/yaw sticks it WOULD send. Sends nothing to the drone (no UDP, no relay).
Inputs  : http://127.0.0.1:8770/panel (pose), hold_config.json.
Outputs : logs/<date>_hand_proof.csv (t, pose, body right/forward cm, sticks) and, with --score, a verdict per
          hand move: the correction must oppose the displacement (forward -> pitch back, right -> roll left,
          clockwise -> yaw anticlockwise, assuming stick > 500 = right/forward/clockwise).
Limits  : proves the camera -> body mapping and the controller signs on NEW data. It cannot prove the stick
          polarity of the drone itself (does pitch > 500 fly forward?): that needs motors (U).
Run     : python3 hand_proof.py run 120          (log 120 s)
          python3 hand_proof.py score <csv>
"""
import csv, json, math, sys, time, urllib.request
from datetime import datetime
import hold_ctrl


def run(dur):
    out = f"logs/{datetime.now():%Y%m%d_%H%M%S}_hand_proof.csv"
    h = hold_ctrl.Hold(hold_ctrl.load_cfg())
    with open(out, "w") as f:
        f.write("t,x_cm,y_cm,h_cm,yaw_deg,right_cm,fwd_cm,roll,pitch,yaw\n"); f.flush()
        t0 = time.time()
        while time.time() - t0 < dur:
            try:
                p = json.load(urllib.request.urlopen("http://127.0.0.1:8770/panel", timeout=1)).get("pose")
            except Exception:
                p = None
            if p:
                s = h.compute(p, time.time())
                r, fw = h.body(p["x_cm"], p["y_cm"])
                if s:
                    f.write(",".join(str(v) for v in (round(time.time() - t0, 2), p["x_cm"], p["y_cm"], p["h_cm"],
                            p["yaw_deg"], round(r, 1), round(fw, 1), *s)) + "\n"); f.flush()
            time.sleep(0.1)
    print(out)


def score(path, min_cm=8.0, min_deg=8.0):
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(path))]
    checks = {"forward->pitch back": [], "back->pitch forward": [], "right->roll left": [], "left->roll right": [],
              "clockwise->yaw anticlockwise": [], "anticlockwise->yaw clockwise": []}
    for r in rows:
        if r["fwd_cm"] > min_cm: checks["forward->pitch back"].append(r["pitch"] < 500)
        if r["fwd_cm"] < -min_cm: checks["back->pitch forward"].append(r["pitch"] > 500)
        if r["right_cm"] > min_cm: checks["right->roll left"].append(r["roll"] < 500)
        if r["right_cm"] < -min_cm: checks["left->roll right"].append(r["roll"] > 500)
        # yaw_deg < 0 = turned clockwise (hand axis test, M)
        if r["yaw_deg"] < -min_deg: checks["clockwise->yaw anticlockwise"].append(r["yaw"] < 500)
        if r["yaw_deg"] > min_deg: checks["anticlockwise->yaw clockwise"].append(r["yaw"] > 500)
    for k, v in checks.items():
        print(f"{k:32s} {'NO DATA' if not v else f'{sum(v)}/{len(v)} correct'}")
    return checks


def selftest():
    import tempfile, os
    c = hold_ctrl.load_cfg(); h = hold_ctrl.Hold(c)
    # invert the mapping: image displacement that the config reads as forward / right
    a = math.radians(c["cam_to_body_deg"])
    fwd_img = (-math.sin(a) * 20, -math.cos(a) * 20); right_img = (math.cos(a) * 20, -math.sin(a) * 20)
    assert abs(h.body(*fwd_img)[1] - 20) < 1e-6 and abs(h.body(*right_img)[0] - 20) < 1e-6
    p = tempfile.mktemp(suffix=".csv")
    with open(p, "w") as f:
        f.write("t,x_cm,y_cm,h_cm,yaw_deg,right_cm,fwd_cm,roll,pitch,yaw\n")
        for i, (x, y, yw) in enumerate(((*fwd_img, 0.0), (*right_img, 0.0), (0.0, 0.0, -20.0))):
            hh = hold_ctrl.Hold(c); s = hh.compute({"x_cm": x, "y_cm": y, "yaw_deg": yw, "t": 5.0}, 5.0)
            r, fw = hh.body(x, y)
            f.write(f"{i},{x},{y},50,{yw},{r},{fw},{s[0]},{s[1]},{s[2]}\n")
    ch = score(p); os.remove(p)
    assert all(all(v) for v in ch.values() if v), ch
    print("selftest OK")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]: run(float(a[1]) if len(a) > 1 else 120)
    elif a[:1] == ["score"]: score(a[1])
    else: selftest()
