#!/usr/bin/env python3
"""fly.py - ONE command for a flight: checks and starts everything, keeps the drone WiFi joined, then flies.

Purpose : every failure so far that was not the drone itself was the set-up: the Mac left the drone WiFi after a
          battery swap (seen repeatedly), the panel was on the wrong link, the battery gauge kept the old count, the
          disk fell below the panel's 8 GB frame guard. This script does each check in order, fixes what it can and
          stops with one plain line when it cannot. Then it runs the flight program in this terminal.
Steps   : 1 disk >= 8 GB free (else frames are not saved).
          2 Mac WiFi on and joined to the drone network; a keeper re-joins it every 2 s for the whole session if the
            Mac drops off (battery swap = the drone's network disappears; macOS does not reliably re-join).
          3 the drone answers (ping); if not: "turn the drone on" and keep waiting.
          4 the panel (drone_video.py --record from THIS folder) answers with live frames (< 2 s old); started if not
            running. A stale panel gets 20 s to re-link by itself (it re-picks the link after 4 s without data).
          5 battery gauge: --fresh-battery resets it (do it after every battery swap).
          6 runs the flight command (default: the best tested one) in the foreground.
Inputs  : none; flags below. Network names: drone WiFi WIFI_4K__XXXXXX (set your own: env
          DRONE_SSID), drone 192.168.4.153.
Outputs : the flight program's own logs (logs/), panel log logs/<date>_panel_fly.log when it starts the panel.
Run     : python3 fly.py [--fresh-battery] [--check] [--cmd "<flight args>"]
          --check = steps 1-5 only, no flight. Ctrl-C or Q in the flight program ends; the panel stays running.
"""
import argparse, os, shutil, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
# Set DRONE_SSID to your drone's Wi-Fi name (XXXXXX is a placeholder).
SSID = os.environ.get("DRONE_SSID", "WIFI_4K__XXXXXX")
DRONE, PANEL = "192.168.4.153", "http://127.0.0.1:8770"
MIN_FREE_GB = 8.0
BEST = ("--record --cautious --pkf --phys --front-takeoff --front-hold --front-kf --ft-switch 2.5 --room 3.0 "
        "--battery-ok")          # best tested: 27 s, no watchdog land, hold median ~4 cm after T+8 s (n=1)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e:
        return f"ERR {e}"


def wifi_dev():
    out = run(["/usr/sbin/networksetup", "-listallhardwareports"])
    lines = out.splitlines()
    for i, l in enumerate(lines):
        if "Wi-Fi" in l and i + 1 < len(lines) and lines[i + 1].startswith("Device:"):
            return lines[i + 1].split(":", 1)[1].strip()
    return "en0"


def on_drone_net(dev):
    return f"inet 192.168.4." in run(["/sbin/ifconfig", dev])


def join(dev):
    run(["/usr/sbin/networksetup", "-setairportpower", dev, "on"])
    run(["/usr/sbin/networksetup", "-setairportnetwork", dev, SSID], timeout=20)


def drone_up():
    return subprocess.run(["/sbin/ping", "-c", "1", "-t", "1", DRONE], capture_output=True).returncode == 0


def frame_age():
    """Seconds since the panel's newest frame, or None when the panel does not answer."""
    try:
        r = urllib.request.urlopen(PANEL + "/frame", timeout=3)
        t = float(r.headers.get("X-Frame-T") or 0)
        r.read()
        return time.time() - t if t else 1e9
    except Exception:
        return None


class WifiKeeper(threading.Thread):
    """Re-joins the drone WiFi whenever the Mac is off it (checked every 2 s) until stop()."""
    def __init__(self, dev):
        super().__init__(daemon=True); self.dev, self.stop_ev, self.n = dev, threading.Event(), 0

    def run(self):
        while not self.stop_ev.wait(2.0):
            if not on_drone_net(self.dev):
                self.n += 1
                say(f"WiFi keeper: Mac off the drone WiFi -> re-joining {SSID} ({self.n})")
                join(self.dev)

    def stop(self):
        self.stop_ev.set()


def main():
    ap = argparse.ArgumentParser(description="one command: check + start everything, then fly")
    ap.add_argument("--fresh-battery", action="store_true", help="reset the battery gauge (after a battery swap)")
    ap.add_argument("--check", action="store_true", help="checks only, no flight")
    ap.add_argument("--cmd", default=BEST, help="drone_keys.py arguments (default: the best tested flight)")
    a = ap.parse_args()
    os.chdir(HERE)

    free = shutil.disk_usage(HERE).free / 1e9
    if free < MIN_FREE_GB:
        sys.exit(f"STOP: only {free:.1f} GB free; the panel stops saving frames below {MIN_FREE_GB:.0f} GB. Free space first.")
    say(f"1 disk: {free:.0f} GB free")

    dev = wifi_dev()
    if not on_drone_net(dev):
        say(f"2 WiFi: joining {SSID} on {dev} ...")
        join(dev)
    keeper = WifiKeeper(dev); keeper.start()
    t0 = time.time()
    while not (on_drone_net(dev) and drone_up()):
        if time.time() - t0 > 3:
            say("3 drone not answering: turn the drone on (waiting; Ctrl-C to give up)")
            t0 = time.time() + 7                      # repeat the hint every ~10 s
        if not on_drone_net(dev):
            join(dev)
        time.sleep(1.0)
    say(f"2-3 WiFi joined, drone answers ({DRONE})")

    age = frame_age()
    if age is None:
        log = os.path.join(HERE, "logs", time.strftime("%Y%m%d") + "_panel_fly.log")
        say(f"4 panel not running: starting drone_video.py --record (log {log})")
        subprocess.Popen([sys.executable, "drone_video.py", "--record"], cwd=HERE, stdout=open(log, "a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while True:
        age = frame_age()
        if age is not None and age < 2.0:
            break
        if time.time() - t0 > 20:
            keeper.stop()
            sys.exit(f"STOP: the panel has no live frames after 20 s (newest {age if age is None else round(age)} s old). "
                     "Check the drone is on; if it still fails, restart the panel (Ctrl-C in its window, then run fly.py).")
        time.sleep(0.5)
    say(f"4 panel live (newest frame {age:.1f} s old): {PANEL}/")

    import battery
    if a.fresh_battery:
        g = battery.Gauge(); g.fresh(time.time(), "fresh battery (fly.py --fresh-battery)")
    st = battery.Gauge().status(time.time())
    say("5 battery:", st["text"], "" if a.fresh_battery else "(after a battery swap: run with --fresh-battery)")

    if a.check:
        keeper.stop(); say("checks done (--check: no flight)"); return
    cmd = [sys.executable, "drone_keys.py"] + a.cmd.split()
    say("6 flight:", " ".join(cmd[1:]))
    try:
        subprocess.call(cmd, cwd=HERE)
    finally:
        keeper.stop()
        say(f"flight program ended; WiFi re-joins during the session: {keeper.n}; the panel keeps running")


if __name__ == "__main__":
    main()
