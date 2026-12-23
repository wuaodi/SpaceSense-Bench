"""Zero-shot Depth Anything V2 on the satellite pixels, with an affine fit per frame.

The paper does not say if the fit is made in depth or in inverse depth, so both
are given. The network output is relative inverse depth.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

PAPER = {"Small": (0.0236, 0.747, 99.77, 0.555), "Base": (0.0227, 0.746, 99.77, 0.578),
         "Large": (0.0223, 0.757, 99.77, 0.602)}
REVISIONS = {"Small": "5426e4f0f36572d16453bbda7a8389317b1bef99", "Base": "b1958afc87fb45a9e3746cb387596094de553ed8", "Large": "7581137eff8d4e94f6e796d3baea0e9fa79b22d2"}


def metrics(estimate, truth):
    """AbsRel, RMSE and the share of pixels within a factor of 1.25."""
    estimate = np.maximum(estimate, 1e-3)
    ratio = np.maximum(estimate / truth, truth / estimate)
    return (np.mean(np.abs(estimate - truth) / truth), np.sqrt(np.mean((estimate - truth) ** 2)),
            100 * np.mean(ratio < 1.25))


def fit(prediction, target):
    """Least-squares scale and shift."""
    design = np.stack([prediction, np.ones_like(prediction)], 1)
    return design @ np.linalg.lstsq(design, target, rcond=None)[0]


def main():
    """Evaluate the three model sizes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("satellites", nargs="+")
    parser.add_argument("--data", default="/data")
    parser.add_argument("--step", type=int, default=4, help="use every n-th frame")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = []
    for sat in args.satellites:
        files += [(sat, p) for p in sorted(Path(args.data, sat).glob("**/image/*.png"))[::args.step]]
    print(f"[depth] {len(files)} frames of {len(args.satellites)} satellites on {device}")
    for size, paper in PAPER.items():
        name = f"depth-anything/Depth-Anything-V2-{size}-hf"
        processor = AutoImageProcessor.from_pretrained(name, revision=REVISIONS[size])
        model = AutoModelForDepthEstimation.from_pretrained(name, revision=REVISIONS[size]).to(device).eval()
        rows, owners = [], []
        for sat, path in files:
            folder = path.parent.parent
            mask = np.asarray(Image.open(folder / "seg" / path.name).convert("RGB")).any(-1)
            truth = np.load(folder / "depth" / f"{path.stem}.npz")["depth"] / 1000.0
            mask &= truth < 9999
            if mask.sum() < 10:
                continue
            inputs = processor(images=Image.open(path).convert("RGB"), return_tensors="pt").to(device)
            with torch.no_grad():
                output = model(**inputs).predicted_depth[None]
            output = torch.nn.functional.interpolate(output, mask.shape, mode="bicubic", align_corners=False)
            predicted, truth = output[0, 0].double().cpu().numpy()[mask], truth[mask]
            inverse = 1 / np.maximum(fit(predicted, 1 / truth), 1e-6)
            rank = spearmanr(predicted, 1 / truth)[0] if np.ptp(predicted) and np.ptp(truth) else np.nan
            rows.append([*metrics(inverse, truth), *metrics(fit(predicted, truth), truth), rank,
                         *metrics(np.full_like(truth, truth.mean()), truth)])
            owners.append(sat)
        rows, owners = np.array(rows), np.array(owners)
        mean = np.nanmean(rows, axis=0)
        print(f"[depth] ViT-{size[0]}: {len(rows)} frames; fit in inverse depth: AbsRel {mean[0]:.4f}, RMSE {mean[1]:.3f} m, "
              f"<1.25 {mean[2]:.2f}%; fit in depth: AbsRel {mean[3]:.4f}, RMSE {mean[4]:.3f} m, <1.25 {mean[5]:.2f}%; "
              f"Spearman {mean[6]:.3f}")
        print(f"[depth]        paper: AbsRel {paper[0]}, RMSE {paper[1]} m, <1.25 {paper[2]}%, Spearman {paper[3]}")
        print(f"[depth]        no network, one mean depth per frame: AbsRel {mean[7]:.4f}, RMSE {mean[8]:.3f} m, <1.25 {mean[9]:.2f}%")
        for sat in args.satellites:
            part = np.nanmean(rows[owners == sat], axis=0)
            print(f"[depth]        {sat}: AbsRel {part[0]:.4f} / {part[3]:.4f}, Spearman {part[6]:.3f}")
        good = abs(mean[0] / paper[0] - 1) <= 0.3 and abs(mean[6] - paper[3]) <= 0.1
        print(f"[depth] ViT-{size[0]} RESULT: {'PASS' if good else 'FAIL'} (AbsRel within 30%, Spearman within 0.10)")


if __name__ == "__main__":
    main()
