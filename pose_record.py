#!/usr/bin/env python3
"""pose_record.py - record the belly-camera pose from the panel server to CSV (for axis checks / flights).
Run: python3 pose_record.py 60      -> logs/<time>_pose.csv (t, x_cm, y_cm, h_cm, yaw, tilt_x, tilt_y)."""
import json, os, sys, time, datetime, urllib.request
sec = float(sys.argv[1]) if len(sys.argv) > 1 else 60
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_pose.csv")
last = None
with open(path, "w") as f:
    f.write("t,x_cm,y_cm,h_cm,yaw_deg,tilt_x_deg,tilt_y_deg\n"); t0 = time.time()
    while time.time() - t0 < sec:
        try:
            p = json.load(urllib.request.urlopen("http://127.0.0.1:8770/panel", timeout=0.5)).get("pose")
        except Exception:
            p = None
        if p and p.get("t") != last:
            last = p["t"]; f.write(",".join(str(p[k]) for k in ("t", "x_cm", "y_cm", "h_cm", "yaw_deg", "tilt_x_deg", "tilt_y_deg")) + "\n"); f.flush()
        time.sleep(0.03)
print(path)
