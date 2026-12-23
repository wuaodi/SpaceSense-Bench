---
venue: IROS
year: 2026
repo: wuaodi__SpaceSense-Bench
url: https://github.com/wuaodi/SpaceSense-Bench
commit: 2f6a702
paper: "SpaceSense-Bench: A Large-Scale Multi-Modal Benchmark for Spacecraft Perception and Pose Estimation"
languages: Python, JavaScript (web page)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/Dockerfile.depth, docker/demo/*, docker/patches/satellite_names.patch
base_image: python:3.11-slim-bookworm
gpu_required: optional
data: "bundled (12 example frames, corrected poses of all 136 satellites); also 10 of the 136 archives from Hugging Face, 4.9 GB, not gated"
demo: README conversion commands, unit tests and web visualisers on the example data, then independent checks of the output, of the sensor geometry and of the dataset claims
run_command: docker build -t spacesense . && docker run --rm spacesense
result: partial
result_detail: "Dataset scale agrees (136 satellites, 90,848 frames against 90,846, 22+5 trajectories, 73.9 GB) and converted masks, boxes and point labels are exact, but the demo prints FAIL: released target positions are 0.9 m short in the camera frame, the converters put 6 of 14 test and 3 of 5 validation satellites in the training set, smallest satellite 0.28 m not 0.27; zero-shot Depth Anything V2 on 6 of 14 test satellites: AbsRel 0.025 (paper 0.022-0.024), Spearman 0.40-0.44 (paper 0.56-0.60); trained networks not testable (no weights)"
fixes: none needed to run; versions pinned; pandas added (used by check_dataset_scale.py, not in requirements.txt); libgl1 and libglib2.0-0 for OpenCV; optional patch for the satellite names (split then 117/5/14)
image_size: 956 MB (optional depth image 5.7 GB)
build_minutes: 3 (depth image 6)
work_minutes: 85
date: "2026-12-23"
---

## Summary

The repository holds the tools of a synthetic dataset of 136 satellites (RGB, depth, LiDAR, part labels, poses). All README commands work. The size of the dataset is as the paper says, and the three converters write exactly what an independent implementation gives.

The checks also found points that matter to users:

1. **The target position is 0.9 m short in the camera frame.** Depth images of one orbit agree with each other only when 0.9 m is added to the x position of the target. The LiDAR clouds agree without it. So the pose file describes the LiDAR frame, although its columns say "in camera".
2. **The converters do not give the split of the paper with the released folder names.** `extract_satellite_name()` cuts the name at the first `_`. Then 6 of the 14 test satellites and 3 of the 5 validation satellites go to training.
3. **Depth has millimetre units, not millimetre precision.** The values lie on a 16-bit float grid: about 2 mm at 3 m, 62 mm at 117 m, 125 mm at 199 m.
4. The poses in `data_example/` are the old ones, from before the correction of May 2026.

The result is partial: some criteria written before the first run fail, the networks of Table II a-c have no released weights, and the depth benchmark was run on 6 of 14 test satellites.

## Repository

Commit 2f6a702, only branch `main`. Converters to Semantic-KITTI, MMSegmentation and YOLO, three Flask visualisers, a depth/pose scale check, 8 unit tests, 12 example frames, a zip with corrected poses. The simulator, 3D models, training code and weights are not published (issue #6: no plan to publish the models). Issues read: #4 (stale poses, corrected), #6, #7, #8 (LiDAR shift, corrected in PR #9), #10, #11. No licence file; the dataset is CC-BY-NC-4.0.

## Steps

1. Read the paper (text and page images), code, issues and the Hugging Face file list. The criterion was then written, before any run:
   - A, all 136 satellites: count; frames within 1% of 90,846; 22 + 5 trajectories; 70 GB +-10%; sizes 0.27-112.0 m within 1%; approach from 10x to 1x the diameter in steps of 0.9; orbit at 2x.
   - B, tools: exit 0, tests pass, no frame lost on the example, masks identical, box corners within 1 px, 99.9% of point labels equal, split 117/5/14 with the released names, visualisers answer.
   - C, geometry: LiDAR against depth, median at most 10 mm and 95% of the points on the target; two depth clouds of one orbit agree within 20 mm or 0.5% of the diameter; same time stamps in all folders.
   - E, secondary: Depth Anything V2, AbsRel within 30% and Spearman within 0.10 of Table II d. The fit in inverse depth was fixed as the primary one before the full run.
   - The split failure was expected from reading the code, and this was written down too.
2. Built the image. No error. `requirements.txt` has only lower bounds, so versions are pinned.
3. First demo run: FAIL (size range, poses, split). The pose failure was studied before it was accepted. The example poses are stale, but the corrected ones failed too. A free fit of the camera offset on 6 satellites gave x = 0.85 to 0.90 m, with y and z near 0. The same test with LiDAR clouds gave 0.0 or -0.1 m.
4. Downloaded 10 archives (6 test, 1 validation, 3 training satellites). Four were converted with the unchanged tools (2,672 frames, 32 min on 2 CPUs), all ten went through the geometry check.
5. My checker at first counted a validation satellite as lost by the YOLO converter, which leaves it out by design. Corrected in the checker; the criterion did not change. The four-archive run below is from before this correction.
6. Ran Depth Anything V2 (public weights, no training) on the GPU: 1,002 frames, 9 min.

## Result

Demo on the example data (6 runs, the same verdict; run 3 with the names patch):

```
[release] ok   frames: 90848 (paper 90846)
[release] ok   frames per type: approach 2992-2992 (paper ~3,000), orbit 4896-5032 (paper ~4,900)
[release] FAIL size range: 0.280 m (MCubed_2) to 112.0 m (International_Space_Station), paper 0.27 to 112.0
[convert] ok   frame count: in 12, out MMSeg 12, YOLO 12, Semantic-KITTI 12
[convert] ok   MMSeg masks: 0 pixels differ
[convert] ok   YOLO boxes: 74 boxes, 0 frames with other boxes, largest corner error 0.000 px
[convert] ok   KITTI labels: 0 labels differ, 0 points moved, 0 images differ
[convert] ok   LiDAR against depth: median 1.7 mm, 99.10% on the target; without the 0.9 m shift median 892 mm
[convert] FAIL poses against depth: as released next to the data: 0 of 2 orbits within the limit, median distance 92 mm
[convert]      pose archive of the repository: 0 of 2 orbits within the limit, median distance 113 mm
[convert]      pose archive, target 0.9 m farther along x: 2 of 2 orbits within the limit, median distance 4 mm
[convert] FAIL split MMSeg: train/val/test 126/2/8 (paper 117/5/14)
[convert] FAIL split YOLO: train/test 126/8 (paper 117/14)
[demo] RESULT: FAIL (release checks)
```

### (a) The dataset

| Claim | Paper | Here | |
| --- | --- | --- | --- |
| Satellites | 136 | 136 in the list, the poses and the archives | ok |
| Frames (Fig. 4d) | 90,846 | 90,848 | ok |
| Trajectories | 22 + 5 | 22 + 5; 2,992 and 4,896-5,032 frames | ok |
| Size | about 70 GB | 73.9 GB (68.8 GiB) in total | ok; the README says 70 GB *each* |
| Dimensions | 0.27-112 m | 0.28-112.0 m | FAIL (1% limit) |
| Approach | 10x to 1x, 10% steps | median 10.4x to 1.05x, ratio 0.896 | ok; diameters are rounded to whole metres, so a 0.28 m CubeSat starts at 32x |
| Orbit | 2x, 1 degree steps | median 2.0x, 10 degree steps | radius ok; 1 degree is not the released sampling |
| Resolution | 1024x1024, mm depth | as stated, in 1,670 frames; mask colours all known | ok, but see the depth grid above |
| Every frame has LiDAR | yes | no file beyond 300 m: 110 of 668 frames of Mars Express, 44 of Cluster; from the poses about 484 of 90,848 | differs |
| Sensors at one position | yes | LiDAR 0.9 m in front of the camera (known, issue #8) | differs |
| LiDAR against depth | "strictly aligned" | median 6.3 mm over 10 satellites, 98.6% on the target. By range: 2.7 mm below 10 m, 89 mm beyond 160 m | ok; on the four converted satellites alone 13.3 mm, above the limit |
| Poses against depth | "accurate" | 22 of 50 orbits within the limit; 49 of 50 with the 0.9 m correction (median 19 mm) | FAIL |

The missing 0.9 m is 4% of the distance in the median frame and more than 10% in 22% of the frames.

Class shares (Fig. 4a) in our 10 satellites, which is a sample and no test: panel 48.1% (paper 41.3), body 35.9 (40.5), payload 9.5 (12.0), dish 5.0 (4.1), omni 1.0 (0.20), adapter 0.36 (1.2), thruster 0.11 (0.76). LiDAR points per frame: median 2,787 below 30 m (maximum 23,431) and 65 between 100 and 300 m; the paper says tens of thousands and a few hundred.

The paper says that every test satellite is absent from training. By file this holds, but `ExoMars_TGO` (test) and `Trace_Gas_Orbiter` (training) are the same spacecraft in two different 3D models.

### (b) The tools on four full archives

MMSeg wrote 2,672 of 2,672 frames, 0 different pixels. YOLO wrote 2,004, all but the 668 of WIND, which it leaves out by design; 3,331 boxes checked, all equal. Semantic-KITTI wrote 2,562: the 110 frames without LiDAR are left out without a message. 97.6% of the LiDAR points are kept; the rest projects on background and is dropped by design. In detail every 4th frame was checked.

ExoMars_TGO and Mercury_Magnetospheric_Orbiter, both test satellites, were written to `train/`. In Semantic-KITTI the same fault changes the order: 50 of the 136 names are not found in the list, and 123 of 136 sequence numbers would belong to another satellite (computed from the sorting rule, not from a full conversion). Five groups of names also become equal (for example Cassini_Huygens and Huygens, Mars_Express and Venus_Express), so the raw visualiser would show only one satellite of each group. With `docker/patches/satellite_names.patch` the split is 117/5/14. We cannot know if the paper's own training used folders with a time stamp, where the function works.

### (c) The benchmark

| Table II d, Depth Anything V2 | AbsRel paper | AbsRel here | Spearman paper | Spearman here |
| --- | --- | --- | --- | --- |
| ViT-S | 0.0236 | 0.0257 | 0.555 | 0.401 |
| ViT-B | 0.0227 | 0.0245 | 0.578 | 0.422 |
| ViT-L | 0.0223 | 0.0249 | 0.602 | 0.443 |
| one mean depth per frame, no network | - | 0.0459 | - | - |

These AbsRel values use the affine fit in depth. The primary choice, the fit in inverse depth, gives means of 6.2 to 6.5, because it diverges in some frames of Ulysses; on the other five satellites both fits agree within 0.0004. **Verdict by the criterion: FAIL** for all three sizes, also because Spearman is 0.15-0.16 lower. Only 6 of 14 test satellites and every 4th frame were used, and the paper does not define the fit or the averaging. The share within a factor of 1.25 is 99.7% here (paper 99.77%), but one mean depth per frame already gives 99.58%.

Not testable: Table II a, b, c and Fig. 5 (no weights, and we do not train). Table II e (Orient Anything) was not run for lack of time and because the error is not defined exactly. From the printed numbers: the mIoU of the 2D networks includes the background and that of PMFNet does not. Without background Mask2Former has 37.9%, not 45.6%, so it is below PMFNet (42.4%), not "comparable".

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/wuaodi__SpaceSense-Bench.git
cd wuaodi__SpaceSense-Bench
docker build -t spacesense .
docker run --rm spacesense                     # about 25 s, ends with FAIL (exit code 1), see above
docker run --rm -e FIX_NAMES=1 spacesense      # the split checks pass, size and poses still fail

# full archives: https://huggingface.co/datasets/Alvin16/SpaceSense-Bench/resolve/main/raw/<satellite>.tar.gz
mkdir -p <data>/<satellite> && tar xzf <satellite>.tar.gz -C <data>/<satellite>
docker run --rm -v <data>:/data:ro spacesense python docker/demo/check_conversion.py /data --sample 4
docker run --rm -v <data>:/data:ro -v <out>:/out -e OUT_DIR=/out -e SAMPLE=4 spacesense docker/demo/run_demo.sh /data

# Table II d (GPU)
docker build -t spacesense:depth -f docker/Dockerfile.depth .
docker run --rm --gpus all -v <data>:/data:ro -v <weights>:/weights spacesense:depth --step 4 \
  ACE Dawn ExoMars_TGO Integral Mercury_Magnetospheric_Orbiter Ulysses
```

`<out>` and `<weights>` must be writable by user 1000.

## Limitations / notes

- Containers were limited to two CPU cores and other jobs shared the machine, so times are indicative.
- 10 of 136 archives were opened. The 0.9 m finding was measured on these and on the example of ACRIMSAT; that it holds for all satellites is likely, not shown.
- One orbit (Lunar_IceCube `orbit_yz`) stays at 75 mm after the correction. Do the two views show different sides of the thin panels? Not confirmed.
- The half-float origin of the depth steps is inferred from the values: at 199 m the median distance to the 125 mm grid is 1.2 mm, where 31 mm would be expected by chance.
- `check_dataset_scale.py` marks 2 of the 12 example frames (stale poses) and none of the 2,672 archive frames. Its threshold of 10x cannot see a 0.9 m error.
- The visualisers bind to all interfaces with Flask's debug mode on, and load Plotly from a CDN. Page and data requests were tested, not the drawing in a browser.
- "Seq NN: n frames - ok" is all that the Semantic-KITTI converter prints when frames have no LiDAR file.
- `project_lidar2img.py` (needs a window) and `mmseg_output_to_jpg.py` (needs network output) were not run.

## Further checks before the pull request (2026-12-23)

- **Pose columns.** In all 90,848 rows of the corrected archive, `target_spacecraft_in_camera` follows from `camera_in_world` (largest difference 1.3 mm), and the camera is exactly 1 m in front of the service spacecraft. So no other reading of the columns gives the missing 0.9 m. A different target origin cannot explain it either: it moves all clouds in the same way.
- **Masks, without depth.** For Lunar_IceCube (orbit at 5 m) and Mercury_Magnetospheric_Orbiter (47 m), the LiDAR points of the five orbits were put in the target frame with the released poses and projected into the masks. The outline is 23 px and 6 px too large with the camera at the released position, and fits within 0.3 px with the camera 0.9 m farther back. The offset is the same at both distances, so it is no error of the field of view. RGB images and masks show the same outline.
- **Masks alone.** The size of the silhouette during the approaches of Lunar_IceCube gives a median offset of 0.75 m. This estimate is biased by the depth of the body, and for the larger satellite it gives no usable value.
- **Depth convention.** With depth read as distance along the optical axis instead of along the ray, the best offset is again 0.9 m, with larger residuals (3.4 against 2.4 mm, 27 against 22 mm).
- The released poses are therefore right for the LiDAR frame, but not for the camera frame.
- **Frames without LiDAR.** Mars_Express was unpacked again: 668 images, 558 LiDAR files. The converter reports "17 frames - ok" for one approach of 22 frames.
- **Example poses.** In `data_example/`, 8 of the 12 rows differ from the corrected archive by more than 1 cm. For example, the first ACE approach frame has the target at 7.75 m instead of 79 m.
- **Names patch.** All 136 names are kept, also with a time stamp in front (three formats tried). A small conversion with both kinds of folder names put the test satellite in the right folder.

## Reviewer note (2026-12-23)

- Result `partial` confirmed: the scale of the dataset and the three converters agree, the trained networks cannot be tested, and several criteria fail. The criterion was written at 06:47, before the first run (06:52).
- **Split confirmed with the authors' function and the 136 released archive names:** 8 of 14 test and 2 of 5 validation satellites are recognised. Lost to training: ExoMars_TGO, Lunar_Reconnaissance_Orbiter, Mercury_Magnetospheric_Orbiter, OSIRIS_REX, Proba_2, Suomi_NPP; Van_Allen_Probe, Venus_Express, XMM_newton. The function is right for folders with a time stamp in front of the name; we do not know which names the authors used for the paper.
- **The 0.9 m offset was confirmed with a separate script** on all ten orbits of two satellites (Lunar_IceCube, Mercury_Magnetospheric_Orbiter), with depth taken as distance along the ray, as documented (`DepthPerspective`). Neighbouring depth clouds agree best at 0.85 to 0.90 m: 67 to 98 mm as released, 2 to 5 mm and 21 to 23 mm with the offset.
- Possible explanation: the pose file and the dataset page both place the camera 1 m in front of the body, while the depth images fit a camera at about 0.1 m. The pose columns are consistent with each other, so the camera may have been mounted elsewhere during rendering. The 0.9 m between LiDAR and camera is already known and corrected in the toolkit (issue 8, PR 9); its effect on the poses is not mentioned there.
- The depth test (Table II d) fails by our criterion, but the paper does not define its fit, and we used 6 of 14 satellites. It says little about the paper's numbers.
