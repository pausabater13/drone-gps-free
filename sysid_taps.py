#!/usr/bin/env python3
"""sysid_taps.py - stick excitation sequence for the system-identification test flight (writes a CSV only).

Purpose : short doublets on one axis at a time, for sysid_fit.py to identify gain, drag / time
          constant and delay. This script NEVER sends anything to the drone; the operator flies the test
          (low, ~30-50 cm, props on, finger ready to land).
Doublet : +A for T s, then -A for T s, then centre for 2 s. The two halves cancel the speed, so the
          drone does not run away; a small one-sided shift remains (about k*(A/500)*T^2, ~6 cm for
          a GUESSED k = 3 m/s^2, A 120, T 0.3), so successive doublets alternate the starting sign
          and the shifts cancel in pairs. Disturbance drift is not cancelled: watch the drone.
Inputs  : --axis all|pitch|roll|yaw|throttle, --amp stick units (default 120 of 500), --T s (0.3),
          -n doublets per axis (default 5: sysid_fit uses 3 to fit, 2 to validate), --out file.
Outputs : CSV t_offset_s, roll, pitch, throttle, yaw (0..1000, 500 = centre) at 50 Hz; prints the
          total duration.
Note    : sysid_fit.py needs the commands ACTUALLY sent, as t (epoch s), roll, pitch, throttle, yaw.
          Whatever plays this file must log that (t = time.time() when the row was sent).
Run     : python3 sysid_taps.py            (or: --axis pitch --amp 100 --T 0.25)
"""
import argparse, csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ("roll", "pitch", "throttle", "yaw")
ORDER = ("pitch", "roll", "yaw", "throttle")
LEAD_S, PAUSE_S, RATE_HZ, MAX_AMP = 3.0, 2.0, 50, 250


def sequence(axis="all", amp=120, T=0.3, n=5):
    """-> (rows [(t_offset_s, roll, pitch, throttle, yaw)], duration_s)."""
    blocks = [(LEAD_S, None, 0)]                              # (seconds, axis, offset)
    for ax in (ORDER if axis == "all" else (axis,)):
        for i in range(n):
            s = 1 if i % 2 == 0 else -1
            blocks += [(T, ax, s * amp), (T, ax, -s * amp), (PAUSE_S, None, 0)]
    rows, k, end = [], 0, 0.0
    for sec, ax, off in blocks:
        end += sec
        while k / RATE_HZ < end - 1e-9:
            v = dict.fromkeys(COLS, 500)
            if ax:
                v[ax] = int(500 + off)
            rows.append((round(k / RATE_HZ, 3),) + tuple(v[c] for c in COLS)); k += 1
    return rows, end


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis", choices=("all",) + ORDER, default="all")
    ap.add_argument("--amp", type=int, default=120); ap.add_argument("--T", type=float, default=0.3)
    ap.add_argument("-n", type=int, default=5); ap.add_argument("--out")
    a = ap.parse_args()
    if not (0 < a.amp <= MAX_AMP and 0 < a.T <= 1.0 and 1 <= a.n <= 20):
        ap.error(f"need 0 < amp <= {MAX_AMP}, 0 < T <= 1 s, 1 <= n <= 20")
    rows, dur = sequence(a.axis, a.amp, a.T, a.n)
    out = a.out or os.path.join(HERE, "logs", f"sysid_taps_{a.axis}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(("t_offset_s",) + COLS); w.writerows(rows)
    print(f"{out}: {len(rows)} rows, total duration {dur:.1f} s (nothing was sent)")


if __name__ == "__main__":
    main()
