"""Check the dataset claims of the paper from files that cover all 136 satellites.

Uses only the pose archive and the satellite list in this repository, so no
download is needed. Prints one line per check and exits with 1 if any fails.
"""
import csv
import io
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
PAPER_FRAMES = 90846  # Fig. 4(d)
PX, PY, PZ = (f"target_spacecraft_in_camera_pos_{a}(m)" for a in "xyz")
CX, CY, CZ = (f"camera_in_world_{a}(m)" for a in "xyz")


def angle_between(a, b):
    """Angle in degrees between two vectors."""
    dot = sum(p * q for p, q in zip(a, b))
    norm = math.dist(a, (0, 0, 0)) * math.dist(b, (0, 0, 0))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / norm))))


def main():
    """Run all checks."""
    results = []

    def check(name, passed, text):
        results.append(passed)
        print(f"[release] {'ok  ' if passed else 'FAIL'} {name}: {text}")

    listing = json.loads(
        (ROOT / "SpaceSense-Toolkit/configs/satellite_descriptions.json").read_text("utf-8")
    )["satellites"]
    size = {s["name"]: s["max_diameter_meters"] for s in listing}

    frames = Counter()
    per_sat = Counter()
    starts, ends, ratios, radii, steps = [], [], [], [], []
    zero_steps = Counter()
    unusual = defaultdict(list)
    with zipfile.ZipFile(ROOT / "pose_ground_truth_fixed_136sats.zip") as archive:
        for name in archive.namelist():
            if not name.endswith("pose_ground_truth.csv"):
                continue
            sat, traj = name.split("/")[-3:-1]
            rows = list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))
            frames[traj] += len(rows)
            per_sat[sat] += len(rows)
            dist = [math.dist((float(r[PX]), float(r[PY]), float(r[PZ])), (0, 0, 0)) for r in rows]
            diameter = size.get(sat)
            if diameter is None:
                unusual["not in the json"].append(sat)
                continue
            if traj.startswith("approach"):
                starts.append(max(dist) / diameter)
                ends.append(min(dist) / diameter)
                ratios += [b / a for a, b in zip(dist, dist[1:])]
            else:
                radii += [d / diameter for d in dist]
                cams = [(float(r[CX]), float(r[CY]), float(r[CZ])) for r in rows]
                moves = [angle_between(a, b) for a, b in zip(cams, cams[1:])]
                zero_steps["repeated"] += sum(m < 0.1 for m in moves)
                steps += [m for m in moves if m >= 0.1]

    check("satellites", len(size) == len(per_sat) == 136 and set(size) == set(per_sat),
          f"{len(size)} in the json, {len(per_sat)} in the pose archive, same names: {set(size) == set(per_sat)}")
    total = sum(frames.values())
    check("frames", abs(total / PAPER_FRAMES - 1) <= 0.01, f"{total} (paper {PAPER_FRAMES})")
    approach = {k: v for k, v in frames.items() if k.startswith("approach")}
    orbit = {k: v for k, v in frames.items() if k.startswith("orbit")}
    check("trajectory types", len(approach) == 22 and len(orbit) == 5 and len(frames) == 27,
          f"{len(approach)} approach + {len(orbit)} orbit, {len(frames)} in total")
    check("frames per type",
          all(abs(v / 3000 - 1) <= 0.02 for v in approach.values())
          and all(4800 <= v <= 5100 for v in orbit.values()),
          f"approach {min(approach.values())}-{max(approach.values())} (paper ~3,000), "
          f"orbit {min(orbit.values())}-{max(orbit.values())} (paper ~4,900)")
    low, high = min(size.values()), max(size.values())
    check("size range", abs(low / 0.27 - 1) <= 0.01 and abs(high / 112.0 - 1) <= 0.01,
          f"{low:.3f} m ({min(size, key=size.get)}) to {high:.1f} m ({max(size, key=size.get)}), paper 0.27 to 112.0")
    print(f"[release]      approach start/diameter: median {median(starts):.2f}, range {min(starts):.2f}-{max(starts):.2f}")
    print(f"[release]      approach end/diameter:   median {median(ends):.2f}, range {min(ends):.2f}-{max(ends):.2f}")
    print(f"[release]      orbit radius/diameter:   median {median(radii):.2f}, range {min(radii):.2f}-{max(radii):.2f}")
    check("approach", abs(median(starts) / 10 - 1) <= 0.05 and abs(median(ratios) - 0.9) <= 0.01
          and abs(median(ends) - 1) <= 0.1,
          f"median start {median(starts):.2f}x, end {median(ends):.2f}x, step ratio {median(ratios):.4f} (paper 10x, 1x, 0.9)")
    check("orbit radius", abs(median(radii) / 2 - 1) <= 0.05, f"median {median(radii):.3f}x (paper 2x)")
    print(f"[release]      orbit step: median {median(steps):.2f} deg, {zero_steps['repeated']} repeated poses "
          "(the paper text says 1 deg)")
    for key, names in unusual.items():
        print(f"[release]      {key}: {sorted(set(names))}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
