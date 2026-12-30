#!/usr/bin/env python3
"""safety.py - watchdog that decides when an autonomous behaviour must stop and the drone must land.

Purpose : one place for every 'stop now' rule, used by every mission (hold, waypoints, pad,
          follow, panorama) and by the simulator tests. The drone itself lands when commands stop
          for ~0.5 s (measured), so the Mac must actively send LAND, never just go quiet
          while still sending stale corrections.
Inputs  : update(now, pose_t, tracking_ok, video_t, complete_pct, link, manual_override, ...)
          all optional; missing inputs count as 'no data'.
Outputs : Verdict(action, reason): action is "ok", "centre" (send centred sticks: the drone's own
          barometer hold keeps height, it only drifts) or "land" (send the land flag, then stop).
Rules   : (thresholds in LIMITS; values are first choices, U, to be checked in flight)
          video older than VIDEO_STALE_S             -> land  (we are blind; 0.5 s, not 0.3: at the measured
                                                       ~20 % frame loss, 4 lost frames in a row (0.2 s) are normal, sim)
          pose older than POSE_STALE_S               -> centre, and land if it lasts LOST_LAND_S
          tracking lost (no inliers / marker gone)   -> centre, land after LOST_LAND_S
          complete frames < MIN_COMPLETE over 1 s    -> centre, land after LINK_LAND_S
          phone RSSI < MIN_RSSI_DBM (when known)     -> centre (the link-safety fence acts first)
          flight time > MAX_FLIGHT_S                 -> land  (no battery telemetry: time guard;
                                                       toy LiPo ~5-7 min, U)
          speed estimate > MAX_SPEED_M_S             -> centre (runaway)
          manual override (a key pressed)            -> "manual": the human has the sticks
          'land' latches: once landing, only reset() clears it.
Run     : python3 safety.py --selftest
"""
import sys
from dataclasses import dataclass

LIMITS = {"VIDEO_STALE_S": 0.50, "POSE_STALE_S": 0.30, "LOST_LAND_S": 1.0, "MIN_COMPLETE": 50.0,
          "LINK_LAND_S": 2.0, "MIN_RSSI_DBM": -80, "MAX_FLIGHT_S": 240.0, "MAX_SPEED_M_S": 1.0}


@dataclass
class Verdict:
    action: str
    reason: str = ""


class Safety:
    def __init__(self, limits=None):
        self.L = dict(LIMITS, **(limits or {}))
        self.reset()

    def reset(self):
        self.t_takeoff = None; self.bad_since = {}; self.latched = None; self.log = []

    def takeoff(self, now):
        self.t_takeoff = now

    def _hold_bad(self, key, bad, now):
        """How long condition `key` has been continuously bad (0 if fine now)."""
        if not bad:
            self.bad_since.pop(key, None); return 0.0
        self.bad_since.setdefault(key, now)
        return now - self.bad_since[key]

    def update(self, now, pose_t=None, tracking_ok=None, video_t=None, complete_pct=None,
               rssi_dbm=None, speed_m_s=None, manual=False):
        if self.latched:
            return self.latched
        L = self.L
        if manual:
            return Verdict("manual", "key pressed")
        land, centre = [], []
        if video_t is None or now - video_t > L["VIDEO_STALE_S"]:
            land.append("video stale")
        lost = pose_t is None or now - pose_t > L["POSE_STALE_S"] or tracking_ok is False
        d = self._hold_bad("lost", lost, now)
        if lost:
            (land if d >= L["LOST_LAND_S"] else centre).append(f"tracking lost {d:.1f}s")
        weak = complete_pct is not None and complete_pct < L["MIN_COMPLETE"]
        d = self._hold_bad("link", weak, now)
        if weak:
            (land if d >= L["LINK_LAND_S"] else centre).append(f"complete frames {complete_pct:.0f}%")
        if rssi_dbm is not None and rssi_dbm < L["MIN_RSSI_DBM"]:
            centre.append(f"RSSI {rssi_dbm} dBm")
        if self.t_takeoff is not None and now - self.t_takeoff > L["MAX_FLIGHT_S"]:
            land.append("flight time limit")
        if speed_m_s is not None and speed_m_s > L["MAX_SPEED_M_S"]:
            centre.append(f"speed {speed_m_s:.2f} m/s")
        if land:
            self.latched = Verdict("land", "; ".join(land)); self.log.append((now, self.latched.reason))
            return self.latched
        if centre:
            return Verdict("centre", "; ".join(centre))
        return Verdict("ok")


def apply(verdict, cmd):
    """Turn a mission command (roll, pitch, throttle, yaw, flags) into what is actually sent."""
    if verdict.action == "land":
        return (500, 500, 500, 500, 0x02)
    if verdict.action == "centre":
        return (500, 500, 500, 500, 0)
    return cmd


def selftest():
    good = dict(tracking_ok=True, complete_pct=90, rssi_dbm=-40, speed_m_s=0.1)
    s = Safety(); s.takeoff(0.0)
    assert s.update(1.0, pose_t=0.95, video_t=0.97, **good).action == "ok"
    # pose stale: centre first, land after LOST_LAND_S
    a = [s.update(1.0 + k * 0.05, pose_t=0.95, video_t=1.0 + k * 0.05, **good).action for k in range(30)]
    first_land = a.index("land") * 0.05
    assert a[0] == "ok" and "centre" in a and 1.0 <= first_land <= 1.4, (a, first_land)
    assert s.update(5.0, pose_t=5.0, video_t=5.0, **good).action == "land"      # latched
    # video stale -> land at once
    s = Safety(); assert s.update(2.0, pose_t=2.0, video_t=1.4, **good).action == "land"
    # weak link: centre, then land after 2 s
    s = Safety(); g = dict(good, complete_pct=30)
    acts = [s.update(t / 10, pose_t=t / 10, video_t=t / 10, **g).action for t in range(0, 30)]
    assert acts[0] == "centre" and acts[-1] == "land" and acts.index("land") == 20, acts
    # flight-time guard, speed, manual, apply()
    s = Safety(); s.takeoff(0)
    assert s.update(241, pose_t=241, video_t=241, **good).action == "land"
    s = Safety(); assert s.update(1, pose_t=1, video_t=1, **dict(good, speed_m_s=2)).action == "centre"
    assert s.update(1, manual=True).action == "manual"
    assert apply(Verdict("land"), (600, 400, 500, 500, 0))[4] == 0x02
    assert apply(Verdict("ok"), (600, 400, 500, 500, 0)) == (600, 400, 500, 500, 0)
    print(f"stale pose -> centre, land after {first_land:.2f} s; stale video -> land at once; "
          f"weak link -> land after 2.0 s; time guard {LIMITS['MAX_FLIGHT_S']:.0f} s")
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
