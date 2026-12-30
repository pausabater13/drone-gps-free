#!/usr/bin/env python3
"""remote_app.py - keyboard "remote" on the Mac for the KY-601T drone remote, via stick_dac.ino.

Purpose : send stick positions at 50 Hz over USB serial to the Uno running stick_dac/stick_dac.ino,
          which turns them into voltages on the original remote's stick inputs.
Inputs  : keyboard. Arrows = pitch/roll, W/S = climb/descend, A/D = yaw,
          C = centre all, SPACE = STOP (throttle min = descend, others centred), Q = quit (sends STOP).
          Every axis springs back to centre when no key is held, like this remote's sticks
          (its throttle stick is spring-centred too: centre = hold height).
Outputs : lines "S <roll> <pitch> <throttle> <yaw>" (0..1000) to the serial port; "X" on STOP/quit.
Run     : python3 remote_app.py                 # finds /dev/cu.usbmodem* / cu.usbserial*
          python3 remote_app.py --port /dev/cu.usbmodem1101
          python3 remote_app.py --dry-run       # no Arduino, just shows what it would send
          python3 remote_app.py --calibrate     # move every real stick to its ends for 15 s;
                                                # the Uno reads the wipers on A0..A3 and stores the ranges
          python3 remote_app.py --watch         # live A0..A3 voltages: move one stick, see which pin changes
          python3 remote_app.py --selftest      # checks the packet logic, no terminal UI
No dependencies beyond the Python standard library (serial port set up with termios).
Props OFF until every axis has been checked on the bench.
"""
import argparse
import curses
import glob
import os
import termios
import time

RATE_HZ = 50
STEP_RP = 250          # roll/pitch/yaw deflection while a key is held (of 500 max)
RELEASE_S = 0.15       # no key for this long -> roll/pitch/yaw return to centre


def clamp(v, lo=0, hi=1000):
    return max(lo, min(hi, int(v)))


class Sticks:
    def __init__(self):
        self.roll, self.pitch, self.yaw, self.throttle = 500, 500, 500, 500
        self.last_key = 0.0

    def stop(self):
        self.roll = self.pitch = self.yaw = 500
        self.throttle = 0

    def key(self, k, now):
        moves = {curses.KEY_LEFT: ("roll", -STEP_RP), curses.KEY_RIGHT: ("roll", STEP_RP),
                 curses.KEY_UP: ("pitch", STEP_RP), curses.KEY_DOWN: ("pitch", -STEP_RP),
                 ord("a"): ("yaw", -STEP_RP), ord("d"): ("yaw", STEP_RP),
                 ord("w"): ("throttle", STEP_RP), ord("s"): ("throttle", -STEP_RP)}
        if k in moves:
            axis, d = moves[k]
            setattr(self, axis, clamp(500 + d))
            self.last_key = now
        elif k in (ord("c"), ord("C")):
            self.roll = self.pitch = self.yaw = self.throttle = 500

    def tick(self, now):
        if now - self.last_key > RELEASE_S:
            self.roll = self.pitch = self.yaw = self.throttle = 500

    def line(self):
        return f"S {self.roll} {self.pitch} {self.throttle} {self.yaw}\n"


class Port:
    """Raw serial port at 115200 8N1 using termios (no pyserial needed)."""

    def __init__(self, path):
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        a = termios.tcgetattr(self.fd)
        a[0] = 0                                   # iflag
        a[1] = 0                                   # oflag
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        a[3] = 0                                   # lflag (raw)
        a[4] = a[5] = termios.B115200
        termios.tcsetattr(self.fd, termios.TCSANOW, a)
        time.sleep(2.0)                            # Uno resets when the port opens

    def write(self, s):
        os.write(self.fd, s.encode())

    def read(self):
        try:
            return os.read(self.fd, 256).decode(errors="replace")
        except BlockingIOError:
            return ""

    def close(self):
        os.close(self.fd)


class DryPort:
    def __init__(self):
        self.sent = []

    def write(self, s):
        self.sent.append(s)

    def read(self):
        return ""

    def close(self):
        pass


def find_port():
    ports = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*"))
    if not ports:
        raise SystemExit("No Arduino port found (/dev/cu.usbmodem*). Plug in the Uno or use --port.")
    return ports[0]


def ui(scr, port):
    curses.curs_set(0)
    scr.nodelay(True)
    st = Sticks()
    period, reply = 1.0 / RATE_HZ, ""
    try:
        while True:
            now = time.monotonic()
            k = scr.getch()
            while k != -1:
                if k in (ord("q"), ord("Q")):
                    return
                if k == ord(" "):
                    st.stop()
                    port.write("X\n")
                else:
                    st.key(k, now)
                k = scr.getch()
            st.tick(now)
            port.write(st.line())
            reply = (port.read().strip().splitlines() or [reply])[-1]
            scr.erase()
            scr.addstr(0, 0, "KY-601T keyboard remote   (props OFF until checked)")
            scr.addstr(2, 0, f"roll {st.roll:4d}   pitch {st.pitch:4d}   yaw {st.yaw:4d}   throttle {st.throttle:4d}")
            scr.addstr(4, 0, "arrows roll/pitch · A/D yaw · W/S throttle · C centre · SPACE STOP · Q quit")
            scr.addstr(6, 0, f"arduino: {reply[:60]}")
            scr.refresh()
            time.sleep(max(0.0, period - (time.monotonic() - now)))
    finally:
        st.stop()
        port.write("X\n")


AXES = ["roll", "pitch", "throttle", "yaw"]


def ranges(samples, margin_mV=30):
    """min/max per axis from R readings, shrunk by a small margin so output stays inside the real range."""
    out = []
    for i in range(4):
        vals = [s[i] for s in samples]
        lo, hi = min(vals) + margin_mV, max(vals) - margin_mV
        out.append((lo, hi) if hi - lo > 200 else None)    # < 0.2 V of travel = not wired or not moved
    return out


def calibrate(port, seconds=15):
    print(f"Move EVERY stick slowly to all its ends for {seconds} s (remote ON, drone OFF)...")
    samples, t_end, rx = [], time.monotonic() + seconds, ""
    while time.monotonic() < t_end:
        port.write("R\n")
        time.sleep(0.05)
        rx += port.read()
        *lines, rx = rx.split("\n")
        for ln in lines:
            p = ln.split()
            if len(p) >= 5 and p[0] == "R":
                samples.append([int(x) for x in p[1:]])
    if not samples:
        raise SystemExit("No readings from the Uno. Is stick_dac.ino uploaded and A0..A3 wired?")
    for i, r in enumerate(ranges(samples)):
        if r is None:
            print(f"  {AXES[i]:8s}: no travel seen, unchanged (keeps any earlier calibration; never calibrated = output off)")
            continue
        port.write(f"L {i} {r[0]} {r[1]}\n")
        time.sleep(0.1)
        print(f"  {AXES[i]:8s}: {r[0]} .. {r[1]} mV stored")
    print("Done. Check the centre: release the sticks and run --calibrate again only if a range looks wrong.")


def watch(port):
    print("Live wiper voltages (mV). Move one stick direction at a time. Ctrl-C to stop.")
    rx = ""
    try:
        while True:
            port.write("R\n")
            time.sleep(0.1)
            rx += port.read()
            *lines, rx = rx.split("\n")
            for ln in lines:
                p = ln.split()
                if len(p) >= 5 and p[0] == "R":
                    print("\r" + "  ".join(f"{AXES[i]:8s} {int(v):5d}" for i, v in enumerate(p[1:])), end="", flush=True)
    except KeyboardInterrupt:
        print()


def selftest():
    st = Sticks()
    assert st.line() == "S 500 500 500 500\n"
    st.key(curses.KEY_RIGHT, 0.0)
    st.key(ord("w"), 0.0)
    assert st.line() == "S 750 500 750 500\n", st.line()
    st.tick(0.1)
    assert st.roll == 750            # still held
    st.tick(1.0)
    assert st.line() == "S 500 500 500 500\n"   # all spring back
    st.stop()
    assert st.line() == "S 500 500 0 500\n"
    r = ranges([[1000, 2000, 500, 2200], [3000, 2010, 3500, 2210], [2000, 2005, 2000, 2205]])
    assert r[0] == (1030, 2970) and r[1] is None and r[2] == (530, 3470) and r[3] is None, r
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--watch", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    port = DryPort() if a.dry_run else Port(a.port or find_port())
    if a.calibrate or a.watch:
        try:
            return calibrate(port) if a.calibrate else watch(port)
        finally:
            port.close()
    try:
        curses.wrapper(ui, port)
    finally:
        port.close()


if __name__ == "__main__":
    main()
