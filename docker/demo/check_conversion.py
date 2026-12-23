"""Check converted data and sensor geometry with code that is independent of the toolkit.

Only the calibration JSON and the toolkit's satellite split functions are taken
from the repository. Everything else (colours, projection, boxes, poses) is
written again here.
"""
import argparse
import csv
import importlib
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
TOOLKIT = ROOT / "SpaceSense-Toolkit"
NAMES = ["background", "main_body", "solar_panel", "dish_antenna", "omni_antenna",
         "payload", "thruster", "adapter_ring"]
# Mask colours, four per class (two for the last), in class order from 1.
COLOURS = [
    [0x9CC617, 0x44DA74, 0x0BEC09, 0x003541], [0x923446, 0xC22707, 0xD350D0, 0xBD87BC],
    [0x7C157B, 0x5AA2F2, 0x23C4F4, 0xDCA331], [0x56FED6, 0x7D4B30, 0x559822, 0xAD451F],
    [0x25807D, 0x3A1321, 0xDA7C73, 0xCA619B], [0x85F485, 0x01DEC0, 0x4136D9, 0xD84E4B],
    [0x9E7258, 0xB5D55D],
]
CODE_TO_CLASS = {code: i for i, codes in enumerate(COLOURS, 1) for code in codes}
LOOKUP = np.full(1 << 24, 255, np.uint8)  # 255 marks a colour that has no class
LOOKUP[0] = 0
for _code, _class in CODE_TO_CLASS.items():
    LOOKUP[_code] = _class
FOCAL = 512 / math.tan(math.radians(25))


def read_mask(path):
    """Return the 24-bit colour codes and the class map of a mask."""
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.int64)
    code = rgb[..., 0] << 16 | rgb[..., 1] << 8 | rgb[..., 2]
    return code, LOOKUP[code]


def read_points(path):
    """Read an .asc cloud; a missing or empty file gives an empty array."""
    if not Path(path).exists():
        return np.zeros((0, 3))
    text = Path(path).read_text("ascii").replace(",", " ").split()
    return np.array(text, dtype=np.float64).reshape(-1, 3)


def project(points):
    """Pixel of each point in the camera frame (x forward, y right, z down) or -1."""
    x = np.where(points[:, 0] > 0, points[:, 0], np.nan)
    with np.errstate(invalid="ignore"):
        u = np.floor(FOCAL * points[:, 1] / x + 512)
        v = np.floor(FOCAL * points[:, 2] / x + 512)
        inside = (u >= 0) & (u < 1024) & (v >= 0) & (v < 1024)
    return np.where(inside, u, -1).astype(int), np.where(inside, v, -1).astype(int), inside


def boxes_of(code):
    """Boxes (class from 0, x0, y0, x1, y1) as the YOLO converter describes them."""
    boxes, small = [], 0
    for value in np.unique(code):
        cls = CODE_TO_CLASS.get(int(value))
        if cls is None:
            continue
        mask = code == value
        if cls in (5, 6):  # payload and thruster: one box per connected component
            labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
            areas = np.bincount(labels.ravel())[1:]
            for area, (rows, cols) in zip(areas, ndimage.find_objects(labels)):
                if area < 10 or rows.stop - rows.start < 3 or cols.stop - cols.start < 3:
                    small += 1
                    continue
                boxes.append((cls - 1, cols.start, rows.start, cols.stop, rows.stop))
        else:
            rows, cols = np.nonzero(mask)
            box = (cls - 1, cols.min(), rows.min(), cols.max() + 1, rows.max() + 1)
            if (box[3] - box[1]) * (box[4] - box[2]) < 10:
                small += 1
                continue
            boxes.append(box)
    return sorted(boxes), small


def rotation(w, x, y, z):
    """Rotation matrix of a Hamilton quaternion."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def depth_cloud(frame, pose):
    """Depth pixels of the target, as points in the target frame."""
    _, classes = read_mask(frame["seg"])
    classes[classes == 255] = 0
    depth = np.load(frame["depth"])["depth"] / 1000.0
    v, u = np.nonzero((classes > 0) & (depth < 9999))
    rays = np.stack([np.ones(len(u)), (u + 0.5 - 512) / FOCAL, (v + 0.5 - 512) / FOCAL], 1)
    rays *= (depth[v, u] / np.linalg.norm(rays, axis=1))[:, None]
    shift, quat = pose
    return (rays - shift) @ rotation(*quat)


def read_poses(path):
    """Pose of the target in the camera for each time stamp."""
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    key = "target_spacecraft_in_camera_"
    return {r["timestamp"].strip('"'): (np.array([float(r[f"{key}pos_{a}(m)"]) for a in "xyz"]),
                                       [float(r[f"{key}quat_{a}"]) for a in "wxyz"]) for r in rows}


def find_trajectories(raw):
    """All (satellite, trajectory folder) pairs, for either nesting depth."""
    return sorted((p.parent.parent.name, p.parent) for p in Path(raw).glob("**/pose_ground_truth.csv"))


def satellite_names():
    """All satellite names in index order; the last five are the validation set."""
    listing = json.loads((TOOLKIT / "configs/satellite_descriptions.json").read_text("utf-8"))
    return [s["name"] for s in listing["satellites"]]


def check_counts(check, out, frames):
    """Compare the number of converted frames with the number of raw frames.

    The YOLO converter leaves out the validation satellites by design.
    """
    expected = len(frames)
    reserved = sum(f["sat"] in satellite_names()[131:] for f in frames)
    n_mmseg = len(list(out.glob("mmseg/ann_dir/*/*.png")))
    n_yolo = len(list(out.glob("yolo/*/labels/*.txt")))
    n_kitti = len(list(out.glob("semantickitti/sequences/*/velodyne/*.bin")))
    check("frame count", n_mmseg == n_yolo + reserved == n_kitti == expected,
          f"in {expected} ({reserved} of validation satellites, not for YOLO), out MMSeg {n_mmseg}, YOLO {n_yolo}, Semantic-KITTI {n_kitti}")


def check_split(check):
    """Give the converters the released folder names and compare with the paper's rule."""
    names = satellite_names()
    last = set(names[131:])
    tenth = set(names[0:131:10])
    folders = [Path(n) for n in names]
    sys.path.insert(0, str(TOOLKIT / "convert"))
    train, val, test = importlib.import_module("airsim_to_mmseg").split_satellites(folders)
    ok = {f.name for f in test} == tenth and {f.name for f in val} == last
    check("split MMSeg", ok, f"train/val/test {len(train)}/{len(val)}/{len(test)} (paper 117/5/14); in train but "
          f"should not be: {sorted({f.name for f in train} & (tenth | last)) or 'none'}")
    train, val = importlib.import_module("airsim_to_yolo").split_satellites_train_val(folders)
    ok = {f.name for f in val} == tenth and len(train) == 117
    check("split YOLO", ok, f"train/test {len(train)}/{len(val)} (paper 117/14); in train but "
          f"should not be: {sorted({f.name for f in train} & (tenth | last)) or 'none'}")


def check_poses(check, frames, raw, fixed, shift):
    """Put depth clouds of two orbit frames in the target frame and compare them.

    Done with the pose files next to the data, with those of the repository's
    archive (fixed), and with those plus the LiDAR-to-camera shift.
    """
    listing = json.loads((TOOLKIT / "configs/satellite_descriptions.json").read_text("utf-8"))["satellites"]
    sizes = {s["name"]: s["max_diameter_meters"] for s in listing}
    rng = np.random.default_rng(0)
    table = []
    for sat, folder in find_trajectories(raw):
        if not folder.name.startswith("orbit"):
            continue
        group = [f for f in frames if f["folder"] == folder]
        new = read_poses(Path(fixed) / sat / folder.name / "pose_ground_truth.csv")
        old = read_poses(folder / "pose_ground_truth.csv")
        pair = [group[0], group[min(2, len(group) - 1)]]
        errors = []
        for poses, move in ((old, 0), (new, 0), (new, shift)):
            one, two = (depth_cloud(f, (poses[f["stem"]][0] + move, poses[f["stem"]][1])) for f in pair)
            query = one[rng.choice(len(one), min(len(one), 5000), replace=False)]
            errors.append(float(np.median(cKDTree(two).query(query)[0])))
        table.append((sat, folder.name, max(0.020, 0.005 * sizes[sat]), errors))
    names = ("as released next to the data", "pose archive of the repository",
             f"pose archive, target {shift[0]:.1f} m farther along x")
    for column, name in enumerate(names):
        good = sum(e[column] <= limit for _, _, limit, e in table)
        text = (f"{name}: {good} of {len(table)} orbits within the limit, median distance "
                f"{1000 * np.median([e[column] for *_, e in table]):.0f} mm")
        if column == 0:
            check("poses against depth", good == len(table), text)
        else:
            print(f"[convert]      {text}")
    for sat, traj, limit, errors in table:
        print(f"[convert]      {sat} {traj}: " + " / ".join(f"{1000 * e:.0f}" for e in errors)
              + f" mm, limit {1000 * limit:.0f} mm")


def find_one(folder, pattern):
    """The single file that matches, or None."""
    found = list(Path(folder).glob(pattern))
    return found[0] if len(found) == 1 else None


def main():
    """Run all checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw")
    parser.add_argument("converted", nargs="?",
                        help="folder with mmseg/, yolo/ and semantickitti/ (left out: check only the raw data)")
    parser.add_argument("--stats", help="write per-frame statistics to this CSV")
    parser.add_argument("--sample", type=int, default=1, help="check every n-th frame in detail")
    args = parser.parse_args()
    out = Path(args.converted) if args.converted else None
    results = []

    def check(name, passed, text):
        results.append(bool(passed))
        print(f"[convert] {'ok  ' if passed else 'FAIL'} {name}: {text}")

    matrix = np.array(json.loads((TOOLKIT / "configs/legacy_lidar_camera_calibration_v1.json")
                                 .read_text("utf-8"))["T_camera_from_lidar"])
    sequences = {}
    if out:
        with open(out / "semantickitti/sequence_mapping.csv", encoding="utf-8", newline="") as stream:
            sequences = {r["satellite_name"]: r["sequence_id"] for r in csv.DictReader(stream)}

    frames, sync_errors = [], []
    for sat, folder in find_trajectories(args.raw):
        stems = {kind: {p.stem for p in (folder / kind).iterdir()} for kind in ("image", "seg", "depth", "lidar")}
        stems["pose"] = set(read_poses(folder / "pose_ground_truth.csv"))
        if len({frozenset(s) for s in stems.values()}) != 1:
            sync_errors.append(f"{sat}/{folder.name}: " + ", ".join(f"{k} {len(s)}" for k, s in stems.items()))
        for stem in sorted(stems["image"] & stems["seg"] & stems["depth"]):
            frames.append({"sat": sat, "traj": folder.name, "stem": stem, "folder": folder,
                           "image": folder / "image" / f"{stem}.png", "seg": folder / "seg" / f"{stem}.png",
                           "depth": folder / "depth" / f"{stem}.npz", "lidar": folder / "lidar" / f"{stem}.asc"})
    check("time stamps", not sync_errors, f"{len(frames)} frames with the same names in image, seg, depth, lidar and pose"
          if not sync_errors else "; ".join(sync_errors[:5]))

    if out:
        check_counts(check, out, frames)
    kitti_counter = dict.fromkeys(sequences.values(), 0)
    unknown, bad_pixels, bad_size, missing = set(), 0, 0, []
    box_error, box_count, box_bad, small_boxes, detailed = 0.0, 0, 0, 0, 0
    points_total = points_kept = points_moved = label_bad = 0
    residuals, residuals_raw, hits, inside_total, image_bad = [], [], 0, 0, 0
    kitti_empty, rows, offsets = 0, [], []

    for index, frame in enumerate(frames):
        code, classes = read_mask(frame["seg"])
        unknown |= {f"#{c:06x}" for c in np.unique(code[classes == 255])}
        classes[classes == 255] = 0
        points = read_points(frame["lidar"])
        camera = points @ matrix[:3, :3].T + matrix[:3, 3]
        u, v, inside = project(camera)
        label = np.where(inside, classes[v, u], 0)
        keep = label > 0

        short = next((n for n in (frame["sat"], frame["sat"].split("_", 1)[-1]) if n in sequences), None)
        sequence = sequences.get(short)
        number = 0
        if keep.any() and out:
            number = kitti_counter[sequence]
            kitti_counter[sequence] += 1
        kitti_empty += not keep.any()

        distance = float(np.linalg.norm(read_poses(frame["folder"] / "pose_ground_truth.csv")[frame["stem"]][0]))
        rows.append([frame["sat"], frame["traj"], frame["stem"], f"{distance:.3f}", len(points), int(keep.sum())]
                    + np.bincount(classes.ravel(), minlength=8).tolist())
        points_total += len(points)
        points_kept += int(keep.sum())
        if index % args.sample:
            continue

        detailed += 1
        depth = np.load(frame["depth"])["depth"]
        with Image.open(frame["image"]) as image:
            bad_size += image.size != (1024, 1024) or depth.shape != (1024, 1024) or depth.dtype.kind != "i"
        good = keep.copy()
        good[keep] = depth[v[keep], u[keep]] < 9_999_000
        inside_total += len(points)
        hits += int(good.sum())
        if good.any():
            measured = depth[v[good], u[good]] / 1000.0
            residuals.append(np.linalg.norm(camera[good], axis=1) - measured)
            residuals_raw.append(np.linalg.norm(points[good], axis=1) - measured)
            offsets.append([np.median(np.abs(np.linalg.norm(points[good] + [dx, 0, 0], axis=1) - measured))
                            for dx in np.arange(0.8, 1.01, 0.01)])
        if not out:
            continue

        name = f"*{short}_{frame['traj']}_{frame['stem']}"
        mmseg = find_one(out, f"mmseg/ann_dir/*/{name}.png")
        yolo = find_one(out, f"yolo/*/labels/{name}.txt")
        if mmseg is None or (yolo is None and frame["sat"] not in satellite_names()[131:]):
            missing.append(name)
        if mmseg is not None:
            bad_pixels += int((np.asarray(Image.open(mmseg)) != classes).sum())

        mine, small = boxes_of(code)
        small_boxes += small
        if yolo is not None:
            theirs = []
            for line in yolo.read_text("ascii").splitlines():
                cls, x, y, w, h = line.split()
                x, y, w, h = (1024 * float(t) for t in (x, y, w, h))
                theirs.append((int(cls), round(x - w / 2, 2), round(y - h / 2, 2), round(x + w / 2, 2), round(y + h / 2, 2)))
            theirs.sort()
            box_count += len(theirs)
            if len(mine) != len(theirs) or any(a[0] != b[0] for a, b in zip(mine, theirs)):
                box_bad += 1
            elif mine:
                box_error = max(box_error, float(np.abs(np.array(mine) - np.array(theirs)).max()))

        if keep.any():
            folder = out / "semantickitti/sequences" / sequence
            cloud = np.fromfile(folder / "velodyne" / f"{number:06d}.bin", np.float32).reshape(-1, 4)
            labels = np.fromfile(folder / "labels" / f"{number:06d}.label", np.uint32)
            image_bad += (folder / "image_2" / f"{number:06d}.png").read_bytes() != frame["image"].read_bytes()
            if len(cloud) != keep.sum() or len(labels) != len(cloud):
                label_bad += abs(len(cloud) - int(keep.sum())) or 1
            else:
                label_bad += int((labels != label[keep]).sum())
                points_moved += int((np.abs(cloud[:, :3] - points[keep]) > 5e-4).any(1).sum())

    print(f"[convert]      {detailed} of {len(frames)} frames checked in detail")
    check("image and depth", bad_size == 0, f"{bad_size} frames not 1024x1024 or depth not integer")
    check("mask colours", not unknown, f"colours without a class: {sorted(unknown) or 'none'}")
    if out:
        check("MMSeg masks", bad_pixels == 0 and not missing,
              f"{bad_pixels} pixels differ; MMSeg or YOLO files not found: {len(missing)}")
        check("YOLO boxes", box_bad == 0 and box_error <= 1,
              f"{box_count} boxes, {box_bad} frames with other boxes, largest corner error {box_error:.3f} px, "
              f"{small_boxes} small regions left out by design")
        check("KITTI labels", label_bad <= 1e-3 * max(points_kept, 1) and points_moved == 0 and image_bad == 0,
              f"{label_bad} labels differ, {points_moved} points moved, {image_bad} images differ")
    print(f"[convert]      LiDAR points kept {points_kept} of {points_total} "
          f"({100 * points_kept / max(points_total, 1):.2f}%); frames with no labelled point: {kitti_empty}")
    joined, raw = np.abs(np.concatenate(residuals)), np.abs(np.concatenate(residuals_raw))
    best = 0.8 + 0.01 * int(np.argmin(np.median(np.array(offsets), axis=0)))
    check("LiDAR against depth", np.median(joined) <= 0.010 and hits >= 0.95 * inside_total,
          f"median {1000 * np.median(joined):.1f} mm, 95th percentile {1000 * np.percentile(joined, 95):.0f} mm, "
          f"{100 * hits / inside_total:.2f}% on the target; without the 0.9 m shift median "
          f"{1000 * np.median(raw):.0f} mm; best shift {best:.2f} m")

    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(ROOT / "pose_ground_truth_fixed_136sats.zip") as archive:
            archive.extractall(folder)
        check_poses(check, frames, args.raw, folder, matrix[:3, 3])

    check_split(check)

    pixels = np.array([r[6:] for r in rows]).sum(0)
    share = 100 * pixels[1:] / pixels[1:].sum()
    print("[convert]      foreground pixels: " + ", ".join(f"{n} {s:.2f}%" for n, s in zip(NAMES[1:], share)))
    if args.stats:
        with open(args.stats, "w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["satellite", "trajectory", "frame", "distance_m", "points", "points_labelled"] + NAMES)
            writer.writerows(rows)
    print(f"[convert] {sum(results)} of {len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
