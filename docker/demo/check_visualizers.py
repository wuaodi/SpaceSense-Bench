"""Start the three web visualisers, request the page and some data, and stop them."""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VIEW = ROOT / "SpaceSense-Toolkit" / "visualize"
BASE = "http://127.0.0.1"


def fetch(port, path):
    """Return status, content type and body of a local page."""
    with urllib.request.urlopen(f"{BASE}:{port}{path}", timeout=30) as reply:  # nosec B310
        return reply.status, reply.headers.get_content_type(), reply.read()


def probe(port, first, build_paths):
    """Wait for the server, then request the page and the data."""
    for _ in range(60):
        try:
            page = fetch(port, "/")
            break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.5)
    else:
        return False, "no answer"
    listing = json.loads(fetch(port, first)[2])
    good = page[0] == 200 and page[1] == "text/html"
    notes = [f"page {len(page[2])} bytes"]
    for path in build_paths(port, listing):
        status, kind, body = fetch(port, path)
        failed = kind == "application/json" and json.loads(body).get("success") is False
        good &= status == 200 and not failed
        notes.append(f"{path} {kind} {len(body)} bytes")
    return good, "; ".join(notes)


def raw_paths(port, listing):
    """First frame of the first satellite in the raw data."""
    sat = listing["satellites"][0]["id"]
    traj = json.loads(fetch(port, f"/api/trajectories/{sat}")[2])["trajectories"][0]
    frame = json.loads(fetch(port, f"/api/frames/{sat}/{traj}")[2])["frames"][0]
    return [f"/api/{kind}/{sat}/{traj}/{frame}" for kind in ("image", "segmentation", "depth", "pointcloud", "depth_stats")]


def kitti_paths(_port, _listing):
    """First frame of the first sequence."""
    return ["/api/frames/00", "/api/pointcloud/00/000000", "/api/image/00/000000"]


def main():
    """Check each visualiser in turn."""
    out = Path(sys.argv[2])

    def yolo_paths(_port, _listing):
        label = sorted(out.glob("yolo/*/labels/*.txt"))[0]
        split = label.parts[-3]
        return [f"/api/satellites/{split}", f"/api/image_with_boxes/{split}/{label.stem}", f"/api/annotation/{split}/{label.stem}"]

    jobs = [
        ("raw_data_web_visualizer.py", ["--raw-data", sys.argv[1]], "/api/satellites", raw_paths),
        ("semantickitti_web_visualizer.py", ["--data-root", str(out / "semantickitti")], "/api/satellites", kitti_paths),
        ("yolo_web_visualizer.py", ["--data-root", str(out / "yolo")], "/api/dataset_info", yolo_paths),
    ]
    passed = 0
    for number, (script, arguments, first, build_paths) in enumerate(jobs):
        port = 5101 + number
        with open(out / f"{script}.log", "wb") as log:
            server = subprocess.Popen([sys.executable, str(VIEW / script), *arguments, "--port", str(port)],
                                      stdout=log, stderr=log, start_new_session=True)
            try:
                good, text = probe(port, first, build_paths)
            except (urllib.error.URLError, KeyError, IndexError, ValueError) as error:
                good, text = False, repr(error)
            finally:
                os.killpg(server.pid, signal.SIGTERM)
                server.wait(timeout=20)
        passed += good
        print(f"[web] {'ok  ' if good else 'FAIL'} {script}: {text}")
    return 0 if passed == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
