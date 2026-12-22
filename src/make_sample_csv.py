"""Writes a SYNTHETIC audit CSV in the exact format the road-safety pipeline produces.

It exists only so the compliance checker can be demonstrated before you have a real pipeline
export. The numbers are invented - never treat the result as a real audit.
Run:  python -m src.make_sample_csv
"""
import csv
import os
import random

from .config import ROOT

random.seed(7)
OUT = os.path.join(ROOT, "data", "sample", "SAMPLE_synthetic_audit.csv")
HEADER = ["Timestamp (sec)", "Expected Total Lanes", "Centre Lanes Detected", "Shoulder Lanes Detected",
          "Lane Integrity Status", "Kerb Available", "Crash Barrier Available", "Radius of Curvature (m)",
          "Curvature Severity", "Tracked Lane Widths (m)", "Traffic Signs [ID|Class|Height|Dist]"]

# (first frame, last frame, id, class, height m, start distance m)
SIGNS = [(5, 18, 1, "Speed Limit 60", 2.35, 60), (30, 44, 2, "Pedestrian Crossing", 1.72, 55),
         (60, 74, 3, "Sharp Curve Ahead", 2.18, 50), (80, 90, 4, "No Overtaking", 2.05, 45)]


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for t in range(0, 96):
            curve = 55 <= t <= 78
            radius = random.uniform(330, 520) if curve else random.uniform(1500, 6000)
            narrow = 20 <= t <= 38
            base = 3.28 if narrow else 3.62
            widths = " | ".join(f"{base + random.uniform(-0.05, 0.05):.2f}" for _ in range(2))
            no_barrier = 40 <= t <= 60
            no_kerb = 10 <= t <= 14
            missing = []
            if no_barrier:
                missing.append("Crash Barrier")
            if no_kerb:
                missing.append("Kerb")
            status = "MISSING: " + ", ".join(missing) if missing else "STATUS: All Features Intact"
            signs = []
            for a, b, sid, cls, h, d0 in SIGNS:
                if a <= t <= b:
                    signs.append(f"ID:{sid}|{cls}|H:{h + random.uniform(-0.03, 0.03):.2f}m|D:{d0 - (t - a) * 3.5:.1f}m")
            w.writerow([f"{t:.1f}", 2, 1, 2, status, "NO" if no_kerb else "YES", "NO" if no_barrier else "YES",
                        f"{radius:.2f}", "DANGEROUS" if radius < 400 else "SAFE", widths,
                        " | ".join(signs) if signs else "None"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
