#!/usr/bin/env bash
# README commands, unit tests and independent checks. Usage: run_demo.sh [raw data folder]
# OUT_DIR: output folder (default: a temporary one). SAMPLE: detailed check of every n-th frame.
# FIX_NAMES=1: run a patched copy of the toolkit. WORKERS: parallel workers.
set -uo pipefail
SOURCE="$(cd "$(dirname "$0")/../.." && pwd)"
RAW="$(realpath "${1:-$SOURCE/data_example}")"
OUT="${OUT_DIR:-$(mktemp -d)}"
REPO="$SOURCE"
if [ "${FIX_NAMES:-0}" = 1 ]; then
  REPO="$(mktemp -d)/repo"
  cp -r "$SOURCE" "$REPO"
  patch -d "$REPO" -p1 < "$SOURCE/docker/patches/satellite_names.patch" || exit 1
fi
cd "$REPO" || exit 1
TOOL=SpaceSense-Toolkit
WORKERS="${WORKERS:-2}"
failed=()
step() {
  local name="$1"
  shift
  echo "[demo] --- $name: $*"
  "$@" || { echo "[demo] $name: exit code $?"; failed+=("$name"); }
}
step tests python -m unittest discover -s tests
step release python docker/demo/check_release.py
step kitti python $TOOL/convert/airsim_to_semantickitti.py --raw-data "$RAW" --output "$OUT/semantickitti" \
  --satellite-json $TOOL/configs/satellite_descriptions.json --workers "$WORKERS"
step mmseg python $TOOL/convert/airsim_to_mmseg.py --raw-data "$RAW" --output "$OUT/mmseg" --workers "$WORKERS"
step yolo python $TOOL/convert/airsim_to_yolo.py --raw-data "$RAW" --output "$OUT/yolo" --workers "$WORKERS"
step scale python $TOOL/validate/check_dataset_scale.py --dataset_root "$RAW" --out_txt "$OUT/suspicious.txt"
step web python docker/demo/check_visualizers.py "$RAW" "$OUT"
step checks python docker/demo/check_conversion.py "$RAW" "$OUT" --stats "$OUT/stats.csv" --sample "${SAMPLE:-1}"
if [ ${#failed[@]} -eq 0 ]; then
  echo "[demo] RESULT: PASS"
else
  echo "[demo] RESULT: FAIL (${failed[*]})"
  exit 1
fi
