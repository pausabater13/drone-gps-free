#!/usr/bin/env python3
"""drone_wifi.py - talk to the FOLD DRONE (E88-class) over its own WiFi, offline-safe.

Purpose : find out which WiFi control protocol this drone speaks, without flying it.
          Run these tests with the Mac joined to the drone's WiFi
          (no internet then). Every run writes a log to logs/.
Phases  :
  --discover  sends NO control packets. Logs Mac IP/gateway, pings the drone, tries TCP
              ports, asks RTSP servers for their stream, listens for anything the drone sends.
  --neutral   PROPS OFF. Sends only centred sticks with no flags (no takeoff, no arming) for
              a few seconds in each known protocol and logs every reply:
                A  RC-UFO/E88: UDP 7099, 03 66 RR PP TT YY FF XX 99, centre 0x80,
                   XX = XOR(RR..FF), handshake 08 01, heartbeat 01 01, ~33 Hz.
                   Source: cie.uoc.ac.in/projects/hack_a_drone (decompiled app).
                B  MINI RC: UDP 8080 ff 08 thr yaw pitch roll trims flags chk, idle
                   ff087f404040101010 0187, handshake 0f c0 a8 01 01, TCP 8888 heartbeat.
                   Source: github.com/Matchstic/mini-drone-lib.
  --video     sends 42 76 to UDP 8080 (start video), collects ~3 s, saves JPEG frames to logs/,
              sends 42 77 (stop). No control packets.
              C  WIFI_4K drones (THIS drone: SSID WIFI_4K__XXXXXX, drone 192.168.4.153, Mac .100):
                 control UDP 8090, 8 bytes 66 RX RY LY LX FF XX 99 (right stick x=roll, y=pitch;
                 left y=throttle, x=yaw), centre 0x80, FF: 01 takeoff, 02 land, 10 trim,
                 XX = XOR of the 5 middle bytes (not checked by the drone), ~28 Hz; no commands ->
                 drone lands. Video: JPEG 640x480 split in UDP datagrams, 8-byte header (byte 0 =
                 frame id, byte 1 = 1 on the last piece), last piece has a 5-byte trailer.
                 A paired, switched-on remote has priority: the drone ignores the app.
                 Source: Reinkubjas, "Security Analysis of a Low-Cost Drone", MSc thesis, Univ. Tartu 2025.
  --motortest PROPS OFF, remote OFF: 1 s centred, 0.5 s takeoff (01), 1.5 s centred, 1 s land (02).
  --selftest  runs both phases against fake drones on 127.0.0.1 (no WiFi needed).
Outputs : logs/<YYYYMMDD_HHMMSS>_wifi_<phase>.log (also printed).
Run     : python3 drone_wifi.py --discover        (then --neutral, props off)
Inputs  : --ip <drone ip> (default: the Mac's WiFi gateway, else 192.168.4.153).
"""
import argparse, os, socket, subprocess, sys, threading, time, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(HERE, "logs")


class Log:
    def __init__(self, phase):
        os.makedirs(LOGDIR, exist_ok=True)
        self.path = os.path.join(LOGDIR, datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + f"_wifi_{phase}.log")
        self.f = open(self.path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        line = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3] + " " + s
        print(line); self.f.write(line + "\n"); self.f.flush()


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def gateway():
    out = sh("route -n get default 2>/dev/null | awk '/gateway/{print $2}'")
    return out or None


def hexs(b):
    return b.hex(" ")


# ---------- protocol A: RC-UFO / E88, UDP 7099 ----------
def pkt_a(roll=0x80, pitch=0x80, thr=0x80, yaw=0x80, flags=0):
    body = bytes([roll, pitch, thr, yaw, flags])
    x = 0
    for v in body:
        x ^= v
    return bytes([0x03, 0x66]) + body + bytes([x, 0x99])


# ---------- protocol B: MINI RC, UDP 8080 ----------
def pkt_b(thr=0x7F, yaw=0x40, pitch=0x40, roll=0x40, tt=0x10, pt=0x10, rt=0x10, cmd=0x01):
    chk = (0x87 + (0x7F - thr) + (0x40 - yaw) + (0x40 - pitch) + (0x40 - roll)
           + (0x10 - tt) + (0x10 - rt) + (0x10 - pt) + (0x01 - cmd)) & 0xFF
    return bytes([0xFF, 0x08, thr, yaw, pitch, roll, tt, pt, rt, cmd, chk])


# ---------- protocol C: WIFI_4K, UDP 8090 (this drone) ----------
def pkt_c(roll=0x80, pitch=0x80, thr=0x80, yaw=0x80, flags=0):
    body = bytes([roll, pitch, thr, yaw, flags])
    x = 0
    for v in body:
        x ^= v
    x = _fix(x)        # the app adds 1 when the XOR equals 0x66 or 0x99 (Doc: WiFi_CAM BaseCmd); before, ~2/256 packets broke this
    return bytes([0x66]) + body + bytes([x, 0x99])


def _fix(v):
    return v + 1 if v in (0x66, 0x99) else v


def pkt20(roll=0x80, pitch=0x80, thr=0x80, yaw=0x80, flags=0, flags2=0x02):
    """WIFI_CAM 20-byte control packet (Doc: github.com/kerolinux/vita-drone-slam python/drone.py packet_20 and
    docs/protocol.md; the only format with a takeoff confirmed on a real drone there; sent at 50 Hz by the app).
    66 14 roll pitch thr yaw flags flags2 00*10 xor(bytes 2-17) 99. flags: 0x01 fly AND land (same bit), 0x02
    emergency (from app code, NOT seen in their capture). flags2: 0x01 headless, 0x02 stay-high (doc: on by default
    after unlock; their code leaves it 0). Default here: stay-high on."""
    body = [_fix(roll), _fix(pitch), _fix(thr), _fix(yaw), flags, flags2] + [0] * 10
    x = 0
    for v in body:
        x ^= v
    return bytes([0x66, 0x14] + body + [_fix(x), 0x99])


def video(ip, log, port=8080, secs=3.0):
    log("phase: video (no control packets)")
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("", 0)); s.settimeout(0.3)
    s.sendto(bytes([0x42, 0x76]), (ip, port))
    frames, cur, n, t0, nbytes = 0, bytearray(), 0, time.time(), 0
    stamp = os.path.basename(log.path).split("_wifi")[0]
    while time.time() - t0 < secs:
        try:
            d, a = s.recvfrom(2048)
        except socket.timeout:
            continue
        n += 1; nbytes += len(d)
        if n <= 5:
            log(f"[V] datagram {n} from {a[0]}:{a[1]} len {len(d)} header {hexs(d[:8])} next {hexs(d[8:12])}")
        cur += d[8:]
        if len(d) > 1 and d[1] == 1:
            jpg = bytes(cur[:-5]) if len(cur) > 5 else bytes(cur); cur = bytearray()
            if jpg[:2] == b"\xff\xd8" and frames < 5:
                fn = os.path.join(LOGDIR, f"{stamp}_frame{frames}.jpg"); open(fn, "wb").write(jpg)
                log(f"[V] saved {fn} ({len(jpg)} B)")
            frames += 1
    s.sendto(bytes([0x42, 0x77]), (ip, port)); s.close()
    log(f"[V] datagrams {n}, bytes {nbytes}, complete frames {frames} in {secs} s")


def motortest(ip, log):
    """PROPS OFF, remote OFF. 1 s centred, 0.5 s takeoff flag, 1.5 s centred, 1 s land flag, then silence."""
    log("phase: motortest (PROPS OFF, remote OFF). Watch the motors.")
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for name, flags, secs in (("centred", 0x00, 1.0), ("TAKEOFF 01", 0x01, 0.5), ("centred", 0x00, 1.5), ("LAND 02", 0x02, 1.0)):
        log(f"[M] {name}: {hexs(pkt_c(flags=flags))} for {secs} s")
        t0 = time.time()
        while time.time() - t0 < secs:
            s.sendto(pkt_c(flags=flags), (ip, 8090)); time.sleep(1 / 28)
    s.close(); log("[M] stopped sending (drone should stop/land on its own)")


def listen_udp(sock, log, tag, stop):
    sock.settimeout(0.2)
    seen = 0
    while not stop.is_set():
        try:
            d, a = sock.recvfrom(4096)
        except socket.timeout:
            continue
        except OSError:
            break
        seen += 1
        if seen <= 20 or seen % 50 == 0:
            log(f"[{tag}] reply #{seen} from {a[0]}:{a[1]} len {len(d)}: {hexs(d[:48])}")
    log(f"[{tag}] replies total: {seen}")


def discover(ip, log, tcp_ports=(7070, 8888, 554, 8080, 80, 23), ping=True):
    log("phase: discover (no control packets)")
    log("mac wifi ip:", sh("ipconfig getifaddr en0"), "| gateway:", gateway(), "| drone ip used:", ip)
    if ping:
        log("ping:", sh(f"ping -c 3 -t 4 {ip} | tail -2").replace("\n", " | "))
    for p in tcp_ports:
        s = socket.socket(); s.settimeout(1.5)
        try:
            s.connect((ip, p)); log(f"tcp {p}: OPEN")
            if p in (7070, 554):
                for path in ("/webcam", "/"):
                    req = f"OPTIONS rtsp://{ip}:{p}{path} RTSP/1.0\r\nCSeq: 1\r\n\r\n"
                    s.sendall(req.encode()); s.settimeout(1.5)
                    try:
                        log(f"  rtsp {path} reply:", s.recv(400).decode(errors="replace").replace("\r\n", " / "))
                    except socket.timeout:
                        log(f"  rtsp {path}: no reply")
                    break
            else:
                s.settimeout(1.0)
                try:
                    d = s.recv(200); log(f"  tcp {p} sent first: {hexs(d[:48])}")
                except socket.timeout:
                    log(f"  tcp {p}: silent")
        except Exception as e:
            log(f"tcp {p}: {type(e).__name__}")
        finally:
            s.close()


def neutral(ip, log, port_a=7099, port_b=8080, tcp_b=8888, secs=4.0):
    log("phase: neutral (centred sticks, NO flags: no takeoff). PROPS OFF.")
    # C (this drone family first)
    sc = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sc.bind(("", 0))
    stop = threading.Event(); th = threading.Thread(target=listen_udp, args=(sc, log, "C", stop)); th.start()
    log(f"[C] UDP {ip}:8090 idle {hexs(pkt_c())} at 28 Hz for {secs} s")
    t0 = time.time()
    while time.time() - t0 < secs:
        sc.sendto(pkt_c(), (ip, 8090)); time.sleep(1 / 28)
    time.sleep(0.5); stop.set(); th.join(); sc.close()
    # A
    sa = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sa.bind(("", 0))
    stop = threading.Event(); th = threading.Thread(target=listen_udp, args=(sa, log, "A", stop)); th.start()
    log(f"[A] UDP {ip}:{port_a} handshake 08 01, then idle {hexs(pkt_a())} at 33 Hz for {secs} s")
    sa.sendto(bytes([0x08, 0x01]), (ip, port_a))
    t0 = time.time(); hb = t0
    while time.time() - t0 < secs:
        sa.sendto(pkt_a(), (ip, port_a))
        if time.time() - hb > 1.0:
            sa.sendto(bytes([0x01, 0x01]), (ip, port_a)); hb = time.time()
        time.sleep(0.03)
    time.sleep(0.5); stop.set(); th.join(); sa.close()
    # B
    sb = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sb.bind(("", 0))
    stop = threading.Event(); th = threading.Thread(target=listen_udp, args=(sb, log, "B", stop)); th.start()
    tcp = socket.socket(); tcp.settimeout(1.5)
    try:
        tcp.connect((ip, tcp_b)); log(f"[B] tcp {tcp_b} connected")
    except Exception as e:
        log(f"[B] tcp {tcp_b}: {type(e).__name__}"); tcp = None
    log(f"[B] UDP {ip}:{port_b} handshake 0f c0 a8 01 01, then idle {hexs(pkt_b())} at 100 Hz for {secs} s")
    sb.sendto(bytes([0x0F, 0xC0, 0xA8, 0x01, 0x01]), (ip, port_b))
    t0 = time.time(); hb = t0
    while time.time() - t0 < secs:
        sb.sendto(pkt_b(), (ip, port_b))
        if tcp and time.time() - hb > 0.1:
            try:
                tcp.sendall(bytes.fromhex("0001020304050607080925 25".replace(" ", ""))); hb = time.time()
            except OSError as e:
                log(f"[B] tcp heartbeat: {e}"); tcp = None
        time.sleep(0.01)
    if tcp:
        tcp.settimeout(0.5)
        try:
            d = tcp.recv(400); log(f"[B] tcp {tcp_b} data: len {len(d)} {hexs(d[:48])}")
        except Exception:
            log(f"[B] tcp {tcp_b}: no data")
        tcp.close()
    time.sleep(0.5); stop.set(); th.join(); sb.close()


def selftest():
    assert pkt_a() == bytes.fromhex("036680808080000099"), pkt_a().hex()
    assert pkt_c() == bytes.fromhex("6680808080000099"), pkt_c().hex()
    assert pkt_b() == bytes.fromhex("ff087f40404010101001 87".replace(" ", "")), pkt_b().hex()
    # fake drones on localhost: UDP echo for A and B, TCP server for B
    def udp_echo(port, stop):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", port)); s.settimeout(0.2)
        while not stop.is_set():
            try:
                d, a = s.recvfrom(100); s.sendto(b"\xAA" + d[:4], a)
            except socket.timeout:
                pass
        s.close()
    def tcp_srv(port, stop):
        s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port)); s.listen(5); s.settimeout(0.2)
        while not stop.is_set():
            try:
                c, _ = s.accept(); c.sendall(b"\x01\x02"); c.close()
            except socket.timeout:
                pass
        s.close()
    stop = threading.Event()
    ths = [threading.Thread(target=udp_echo, args=(17099, stop)), threading.Thread(target=udp_echo, args=(18080, stop)),
           threading.Thread(target=tcp_srv, args=(18888, stop))]
    for t in ths: t.start()
    time.sleep(0.2)
    log = Log("selftest")
    discover("127.0.0.1", log, tcp_ports=(18888, 17070), ping=False)
    neutral("127.0.0.1", log, 17099, 18080, 18888, secs=0.5)
    stop.set(); [t.join() for t in ths]
    txt = open(log.path).read()
    assert "[A] replies total: 0" not in txt and "[B] replies total: 0" not in txt and "tcp 18888: OPEN" in txt
    print("selftest OK ->", log.path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--discover", action="store_true"); g.add_argument("--neutral", action="store_true")
    g.add_argument("--selftest", action="store_true"); g.add_argument("--video", action="store_true")
    g.add_argument("--motortest", action="store_true")
    ap.add_argument("--ip")
    a = ap.parse_args()
    if a.selftest:
        selftest(); sys.exit()
    ip = a.ip or gateway() or "192.168.4.153"
    phase = "discover" if a.discover else "video" if a.video else "motortest" if a.motortest else "neutral"
    log = Log(phase)
    {"discover": discover, "video": video, "neutral": neutral, "motortest": motortest}[phase](ip, log)
    print("log saved:", log.path)
