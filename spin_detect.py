#!/usr/bin/env python3
"""spin_detect.py - tells whether the motors are spinning, from the Mac microphone, with no human in the loop.

Why     : review of a --gaps motor run (frames re-aligned to the probe log, frame shift / sharpness /
          mean diff plotted against each takeoff): only the FIRST spin-up shows in the front video (2.4 px jolt,
          sharpness dip); spin-ups 2-3, clearly audible, are invisible above wind sway (a gap with no packets at
          8.5-10 s moved the picture more than they did). Errors in the video approach: (1) a tied drone barely moves,
          (2) wind sway is the same size as a spin jolt, (3) 22 fps cannot see props. Sound has none of these:
          props at ~10-30 k rpm make a loud tone + broadband hiss that wind and a quiet background do not.
Method  : mono 16 kHz from the mic (ffmpeg avfoundation, device MIC). Energy per 50 ms window in the 1.5-7 kHz band
          (prop/motor band, U until measured on this drone), in dB. Baseline = first BASE_S s (motors off).
          SPIN when the band energy is >= baseline median + max(MIN_DB, 6 * MAD) for >= MIN_ON_S.
          Each takeoff then gets a verdict: did a SPIN start within REACT_S after it.
Inputs  : microphone (macOS asks once for mic access: click Allow; nothing is stored but the energy numbers).
Outputs : SpinDetector.events() -> [(t_start, t_end, peak_dB_over_base)], verdict(t_takeoff) -> bool|None.
          No audio is written to disk.
Run     : python3 spin_detect.py --selftest      (synthetic: hiss + wind + 3 prop bursts, one takeoff missed)
          python3 spin_detect.py --listen 10     (prints the live band level for 10 s; needs mic access)
"""
import subprocess, sys, threading, time
import numpy as np

SR, WIN_S, BAND, MIC = 16000, 0.05, (1500.0, 7000.0), ":0"
BASE_S, MIN_DB, MIN_ON_S, REACT_S = 1.5, 6.0, 0.15, 1.2


def band_db(x, sr=SR):
    f = np.fft.rfftfreq(len(x), 1 / sr); X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return 10 * np.log10(X[(f >= BAND[0]) & (f <= BAND[1])].sum() + 1e-12)


class SpinDetector:
    """feed(t, samples) or start() for the live mic; levels are kept as (t, dB)."""

    def __init__(self):
        self.lv, self.base, self.thr, self.p = [], None, None, None

    def feed(self, t, x):
        self.lv.append((t, band_db(x)))
        if self.base is None and self.lv[-1][0] - self.lv[0][0] >= BASE_S:
            b = np.array([d for _, d in self.lv]); med = float(np.median(b))
            self.base = med; self.thr = med + max(MIN_DB, 6 * float(np.median(np.abs(b - med))))

    def events(self):
        if self.thr is None:
            return []
        ev, on = [], None
        for t, d in self.lv:
            if d >= self.thr and on is None:
                on = [t, t, d]
            elif d >= self.thr:
                on[1], on[2] = t, max(on[2], d)
            elif on is not None:
                if on[1] - on[0] + WIN_S >= MIN_ON_S:
                    ev.append((on[0], on[1], round(on[2] - self.base, 1)))
                on = None
        if on is not None and on[1] - on[0] + WIN_S >= MIN_ON_S:
            ev.append((on[0], on[1], round(on[2] - self.base, 1)))
        return ev

    def verdict(self, t_takeoff):
        """True: a spin started within REACT_S after the takeoff; False: none; None: no audio yet / no baseline."""
        if self.thr is None or not self.lv or self.lv[-1][0] < t_takeoff + REACT_S:
            return None
        return any(t_takeoff - 0.1 <= a <= t_takeoff + REACT_S for a, _, _ in self.events())

    def start(self):
        n = int(SR * WIN_S)
        self.p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-i", MIC,
                                   "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], stdout=subprocess.PIPE)

        def run():
            while self.p and self.p.poll() is None:
                b = self.p.stdout.read(2 * n)
                if len(b) < 2 * n:
                    break
                self.feed(time.time(), np.frombuffer(b, np.int16).astype(np.float32) / 32768)
        threading.Thread(target=run, daemon=True).start()
        return self

    def stop(self):
        if self.p:
            self.p.kill(); self.p = None


def _selftest():
    rng = np.random.default_rng(1); n = int(SR * WIN_S); d = SpinDetector()
    takeoffs, spun = [2.0, 5.5, 9.0, 12.5], [True, True, False, True]
    for i in range(int(15 / WIN_S)):
        t = i * WIN_S; tt = t + np.arange(n) / SR
        x = 0.01 * rng.standard_normal(n)                                   # background hiss
        x += 0.2 * np.sin(2 * np.pi * 8 * tt) * (1 + np.sin(t))              # wind rumble (low freq, big)
        for k, s in zip(takeoffs, spun):
            if s and k + 0.2 <= t <= k + 1.2:                               # prop burst ~1 s, 200 ms delay
                x += 0.05 * np.sin(2 * np.pi * 2600 * tt) + 0.03 * rng.standard_normal(n)
        d.feed(t, x)
    got = [d.verdict(k) for k in takeoffs]
    assert got == spun, (got, d.events())
    assert len(d.events()) == 3
    print("spin_detect selftest OK:", d.events(), "verdicts", got)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    elif "--listen" in sys.argv:
        s = float(sys.argv[sys.argv.index("--listen") + 1]); d = SpinDetector().start(); t0 = time.time()
        while time.time() < t0 + s:
            time.sleep(0.5)
            if d.lv:
                print(f"{time.time() - t0:5.1f} s  band {d.lv[-1][1]:6.1f} dB  thr {d.thr and round(d.thr, 1)}")
        d.stop(); print("events:", d.events())
