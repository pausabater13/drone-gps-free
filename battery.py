#!/usr/bin/env python3
"""battery.py - motor-time battery gauge (the drone sends no battery data: Doc, app code; no
recorded signal was found that tracks the charge, so the live estimate is motor-on seconds since a fresh battery).

What    : seconds with motors on per charge. On = take-off sent (0x01). Off = land (0x02) + LAND_TAIL_S, e-stop (0x04),
          ESC/X, Q, a belly view that has gone flat grey (on the floor) for TOUCH_S after AIR_MIN_S, or the program
          ending. Saved in logs/battery_state.json after every change and every HEARTBEAT_S while on, so it survives
          restarts within one charge (a crash closes the open flight at its last heartbeat).
Reset   : by hand only: panel button "Fresh battery" (drone_video.py /fresh_battery) or
          `python3 drone_keys.py --fresh-battery`. Never reset: state 'unknown' (charge unknown).
Levels  : WARN_S and LAND_S below, both U (observed: charges ran out after ~200 s (M, "no spin" at 201 s) and
          ~367 s; 180 s keeps a margin on the shorter one; no controlled discharge flown yet).
Inputs  : drone_keys.Pilot calls flags(now, f), key_end(now, why), touch(now, floor_std), tick(now), close(now).
Outputs : status(now) -> dict(level 'ok'|'warn'|'land'|'unknown', used_s, text); the JSON file (panel reads it).
Run     : python3 battery.py --selftest | --status | --fresh
"""
import json, os, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "logs", "battery_state.json")
PATH_SIM = os.path.join(HERE, "logs", "battery_state_sim.json")
WARN_S = 100.0          # s motor-on: warn (U)
LAND_S = 180.0          # s motor-on: land now; --cautious refuses T from here (U)
LAND_TAIL_S = 2.0       # s from the land command to motors off (L + 2 s, D +-3 s)
AIR_MIN_S, TOUCH_S = 3.0, 1.5   # self-landing: belly flat grey (std < 5) for 1.5 s, at least 3 s after T (U)
HEARTBEAT_S = 1.0


def _blank():
    return {"reset_t": None, "used_s": 0.0, "on_since": None, "last_seen": None, "off_at": None, "flights": []}


class Gauge:
    def __init__(self, path=PATH):
        """path None = in memory only (selftests, --dry-run)."""
        self.path, self.s, self.t_save, self.grey_since = path, _blank(), 0.0, None
        if path and os.path.exists(path):
            try:
                self.s.update(json.load(open(path)))
            except Exception:
                pass
        if self.s["on_since"] is not None:                       # left open by a crash: close at the last heartbeat
            self._close(self.s["last_seen"] or self.s["on_since"], "closed at last heartbeat (program ended)")

    def save(self, now=None):
        self.t_save = now or time.time()
        if not self.path:
            return
        try:                                                     # a reset made elsewhere (panel button,
            disk = json.load(open(self.path))                    # --fresh) while this program ran wins over the
            if (disk.get("reset_t") or 0) > (self.s.get("reset_t") or 0):   # old count held in memory
                on = self.s.get("on_since")
                self.s = disk
                if on is not None and self.s.get("on_since") is None:
                    self.s["on_since"] = max(on, disk["reset_t"])
        except Exception:
            pass
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path), suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(self.s, f, indent=1)
        os.replace(tmp, self.path)                                # atomic: the panel never reads half a file

    def fresh(self, now, why="fresh battery (by hand)"):
        if self.s["on_since"] is not None:
            self._close(now, "fresh battery pressed while on")
        self.s = _blank(); self.s["reset_t"] = now; self.s["reset_why"] = why; self.save(now)

    @property
    def on(self):
        return self.s["on_since"] is not None

    def used(self, now):
        u = self.s["used_s"]
        if self.on:
            u += max(0.0, now - self.s["on_since"])
        return u

    def _close(self, t_end, why):
        t0 = self.s["on_since"]; d = max(0.0, t_end - t0)
        self.s["used_s"] += d; self.s["on_since"] = None; self.s["off_at"] = None
        self.s["flights"] = (self.s["flights"] + [{"T": round(t0, 3), "on_s": round(d, 2), "end": why}])[-200:]
        self.grey_since = None
        self.save(t_end)

    def flags(self, now, f):
        """Every packet: 0x01 take-off -> on; 0x02 land -> off LAND_TAIL_S later; 0x04 e-stop -> off now."""
        if f & 0x01 and not self.on:
            self.s["on_since"], self.s["last_seen"], self.s["off_at"] = now, now, None; self.save(now)
        elif self.on and f & 0x04:
            self._close(now, "e-stop 0x04")
        elif self.on and f & 0x02 and self.s["off_at"] is None:
            self.s["off_at"] = now + LAND_TAIL_S
        if self.on and self.s["off_at"] is not None and now >= self.s["off_at"]:
            self._close(self.s["off_at"], "land 0x02 + %.0f s" % LAND_TAIL_S)

    def key_end(self, now, why):
        if self.on:
            self._close(now + (LAND_TAIL_S if why.startswith("Q") else 0.0), why)

    def touch(self, now, floor_std):
        """Self-landing: the belly view goes flat grey (std < 5, the floor_note rule) for TOUCH_S while on."""
        if not self.on or floor_std is None or now - self.s["on_since"] < AIR_MIN_S:
            self.grey_since = None; return
        if floor_std < 5:
            self.grey_since = self.grey_since or now
            if now - self.grey_since >= TOUCH_S:
                self._close(self.grey_since, "touchdown (belly view flat grey)")
        else:
            self.grey_since = None

    def tick(self, now):
        if self.on and now - self.t_save >= HEARTBEAT_S:
            self.s["last_seen"] = now; self.save(now)

    def close(self, now):
        if self.on:
            self._close(now, "program ended while on")

    def status(self, now):
        return status_of(self.s, now)


def status_of(s, now):
    """Also used by the panel (drone_video.py) on the JSON file."""
    u = s.get("used_s", 0.0) + (max(0.0, now - s["on_since"]) if s.get("on_since") else 0.0)
    if s.get("reset_t") is None:
        lvl, txt = "unknown", f"battery UNKNOWN (never reset: press Fresh battery after charging) - {u:.0f} s counted"
    elif u >= LAND_S:
        lvl, txt = "land", f"battery {u:.0f} s motor time >= {LAND_S:.0f} s (U): LAND NOW"
    elif u >= WARN_S:
        lvl, txt = "warn", f"battery {u:.0f} s motor time (warn {WARN_S:.0f} s, land {LAND_S:.0f} s; U)"
    else:
        lvl, txt = "ok", f"battery {u:.0f} s motor time of {LAND_S:.0f} s (U)"
    return {"level": lvl, "used_s": round(u, 1), "text": txt, "warn_s": WARN_S, "land_s": LAND_S,
            "on": s.get("on_since") is not None, "reset_t": s.get("reset_t")}


def takeoff_ok(st, battery_ok=False):
    """--cautious pre-check: (ok, text). Refuse at LAND_S or unknown charge unless --battery-ok."""
    if st["level"] in ("land", "unknown") and not battery_ok:
        return False, st["text"] + " (override: --battery-ok)"
    return True, st["text"] + (" [--battery-ok]" if st["level"] in ("land", "unknown") else "")


def selftest():
    p = os.path.join(tempfile.mkdtemp(), "b.json")
    g = Gauge(p); assert g.status(0)["level"] == "unknown"
    assert not takeoff_ok(g.status(0))[0] and takeoff_ok(g.status(0), True)[0]
    g.fresh(100.0); assert g.status(100)["level"] == "ok"
    g.flags(110.0, 0x01); g.tick(111.5); assert abs(g.used(130.0) - 20.0) < 1e-6
    g.flags(150.0, 0x02); g.flags(151.0, 0); assert g.on; g.flags(152.1, 0); assert not g.on
    assert abs(g.used(200) - 42.0) < 1e-6, g.used(200)                 # 110 -> 152 (L at 150 + 2 s)
    g2 = Gauge(p); assert abs(g2.used(300) - 42.0) < 1e-6, "survives a restart"
    g2.flags(300.0, 0x01); g2.tick(301.5); g2.tick(330.0)               # crash while on: last heartbeat 330
    g3 = Gauge(p); assert not g3.on and abs(g3.used(400) - 72.0) < 1e-6, g3.used(400)
    g3.flags(400.0, 0x01); g3.flags(410.0, 0x04); assert abs(g3.used(500) - 82.0) < 1e-6   # e-stop
    g3.flags(500.0, 0x01); g3.touch(501.0, 2.0); assert g3.on            # grey before AIR_MIN_S: still flying
    for i in range(30):
        g3.touch(504.0 + 0.1 * i, 2.0)
    assert not g3.on and abs(g3.used(600) - 86.0) < 1e-6, g3.used(600)  # down at 504 (grey since)
    g3.flags(600.0, 0x01); assert g3.status(700.0)["level"] == "land" and not takeoff_ok(g3.status(700.0))[0]
    g3.key_end(700.0, "ESC/X"); assert abs(g3.used(800) - 186.0) < 1e-6
    assert g3.status(800)["level"] == "land"; g3.fresh(900.0); assert g3.used(900) == 0 and g3.status(900)["level"] == "ok"
    assert status_of(json.load(open(p)), 900)["level"] == "ok"
    print("selftest OK")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    elif "--fresh" in a:
        g = Gauge(); g.fresh(time.time()); print("fresh battery:", g.status(time.time())["text"], "->", PATH)
    else:
        print(Gauge().status(time.time())["text"])
