#!/usr/bin/env python3
"""drone_phone.py - reach the drone through an Android phone over USB (adb), Mac stays online.

Why    : the Mac cannot be on the internet and on the drone WiFi at once. The phone joins the
         drone WiFi (WIFI_4K__XXXXXX, drone 192.168.4.153); the Mac talks to it through
         `adb shell -T toybox nc -u ...`, which forwards bytes between adb and the drone.
Needs  : USB debugging allowed for this Mac; phone WiFi on the drone; phone mobile data OFF
         (so the phone routes 192.168.4.x over WiFi).
Phases : --check      phone WiFi address + ping drone
         --video      start the stream (42 76 to UDP 8080), save a few JPEGs to logs/, stop (42 77)
         --motortest  PROPS OFF, remote OFF: 1 s centred, 0.5 s takeoff (01), 1.5 s centred,
                      1 s land (02), then silence (the drone stops on its own without commands)
Protocol (drone side) is the WIFI_4K one in drone_wifi.py (pkt_c); source: Reinkubjas, MSc
thesis, Univ. Tartu 2025.
Outputs: logs/<time>_phone_<phase>.log (+ JPEGs for --video).
Run    : python3 drone_phone.py --check
"""
import argparse, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drone_wifi import Log, LOGDIR, pkt_c, hexs

DRONE = "192.168.4.153"


def adb(cmd):
    return subprocess.run(["adb", "shell", cmd], capture_output=True, text=True, timeout=20).stdout.strip()


def mac_on_drone_wifi():
    """True when this Mac itself has an address on the drone network (192.168.4.x): then talk to the drone
    directly over the Mac's WiFi (no phone relay, less delay). Internet then comes from the phone over USB."""
    try:
        out = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return False
    return "inet 192.168.4." in out


class _Direct:
    """Same interface as the adb nc pipe (stdin.write/flush, stdout.read/fileno, kill), over a UDP socket
    from this Mac. Replies (video) come back to the socket's port, as with nc."""
    def __init__(self, port):
        import socket
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.s.connect((DRONE, port))
        me = self

        class _In:
            def write(self, b):
                me.s.send(b); return len(b)

            def flush(self):
                pass

        class _Out:
            def read(self, n=65536):
                return me.s.recv(n)

            def fileno(self):
                return me.s.fileno()
        self.stdin, self.stdout = _In(), _Out()

    def kill(self):
        try:
            self.s.close()
        except OSError:
            pass

    def poll(self):
        return None


def nc(port):
    """Binary-safe pipe: our stdin -> UDP datagrams to the drone port; replies -> our stdout.
    Direct from the Mac when it is on the drone WiFi (DRONE_LINK=direct forces, =phone forces the relay)."""
    mode = os.environ.get("DRONE_LINK", "auto")
    if mode == "direct" or (mode == "auto" and mac_on_drone_wifi()):
        return _Direct(port)
    return subprocess.Popen(["adb", "shell", "-T", f"toybox nc -u {DRONE} {port}"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)


def check(log):
    log("phone wlan0:", adb("ip -4 addr show wlan0 | grep inet") or "no address (join the drone WiFi)")
    log("phone routes:", adb("ip route").replace("\n", " | "))
    log("ping drone from phone:", adb(f"ping -c 3 -W 2 {DRONE} | tail -2").replace("\n", " | "))


def frames_from_stream(buf):
    """Datagram boundaries are lost in the pipe. Every datagram is 1472 B except the last of a
    frame; each starts with an 8-byte header (byte 1 = 1 on the last piece); the last piece ends
    with FF D9 + 5-byte trailer. Returns (list of JPEG bytes, leftover)."""
    out, i, start = [], 0, 0
    cur = bytearray()
    while len(buf) - i >= 8:
        if buf[i + 1] != 1:
            if len(buf) - i < 1472:
                break
            cur += buf[i + 8:i + 1472]; i += 1472
        else:
            end = buf.find(b"\xff\xd9", i + 8)
            if end < 0 or len(buf) < end + 2 + 5:
                break
            cur += buf[i + 8:end + 2]; out.append(bytes(cur)); cur = bytearray()
            i = end + 2 + 5; start = i
    return out, buf[start:]          # keep the unfinished frame for the next call


def video(log, secs=3.0):
    log("phase: video via phone (no control packets)")
    p = nc(8080); p.stdin.write(bytes([0x42, 0x76])); p.stdin.flush()
    os.set_blocking(p.stdout.fileno(), False)
    buf, t0, total, saved, nframes = b"", time.time(), 0, 0, 0
    stamp = os.path.basename(log.path).split("_phone")[0]
    while time.time() - t0 < secs:
        try:
            d = p.stdout.read(65536)
        except BlockingIOError:
            d = None
        if d:
            total += len(d); buf += d
            fr, buf = frames_from_stream(buf)
            for jpg in fr:
                nframes += 1
                if jpg[:2] == b"\xff\xd8" and saved < 4:
                    fn = os.path.join(LOGDIR, f"{stamp}_phoneframe{saved}.jpg"); open(fn, "wb").write(jpg)
                    log(f"[V] saved {fn} ({len(jpg)} B)"); saved += 1
        else:
            time.sleep(0.01)
    p.stdin.write(bytes([0x42, 0x77])); p.stdin.flush(); time.sleep(0.3); p.kill()
    log(f"[V] bytes {total}, frames {nframes} in {secs} s")


def motortest(log):
    log("phase: motortest via phone (PROPS OFF, remote OFF). Watch the motors.")
    p = nc(8090)
    for name, flags, secs in (("centred", 0x00, 1.0), ("TAKEOFF 01", 0x01, 0.5), ("centred", 0x00, 1.5), ("LAND 02", 0x02, 1.0)):
        log(f"[M] {name}: {hexs(pkt_c(flags=flags))} for {secs} s")
        t0 = time.time()
        while time.time() - t0 < secs:
            p.stdin.write(pkt_c(flags=flags)); p.stdin.flush(); time.sleep(1 / 28)
    p.kill(); log("[M] stopped sending")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("check", "video", "motortest"):
        g.add_argument("--" + f, action="store_true")
    a = ap.parse_args()
    phase = "check" if a.check else "video" if a.video else "motortest"
    log = Log(phase); log.f.close()
    log.path = log.path.replace("_wifi_", "_phone_"); log.f = open(log.path, "w")
    {"check": check, "video": video, "motortest": motortest}[phase](log)
    print("log saved:", log.path)
