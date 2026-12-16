# Panorama stitching from a phone video (Computer Vision term project)

Our own implementation of the panorama pipeline from the lectures. It covers:

- key-point detection (Harris and SIFT);
- the SIFT descriptor;
- nearest-neighbour matching with the ratio test;
- DLT homography inside RANSAC;
- chaining to a reference frame;
- inverse and forward warping;
- α-blending.

Everything above uses only NumPy. On top of the pipeline sit eleven experiments, E1a–E9, as asked in Section 2.3 of the assignment.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10, NumPy 1.26, OpenCV 4.13 and Matplotlib 3.8.

## Data layout

```
data/videos/set1.mov          Set 1: rotation in place (60-80 deg, < 10 deg/s) — not in the repo, see LINKS.md
data/videos/set2.mov          Set 2: walking 2-3 m sideways, an object within 1 m
data/set1_frames/             frames for the panorama (extract_frames.py, ~60 % overlap) + summary.json
data/set1_every{5,15,30,60}/  frames for E7 + summary.json
data/set2_frames/             Set 2 frames + summary.json
data/checkpoints_set1.json    5 hand-marked check points per adjacent pair (E3, E7, E8)
data/checkpoints_e7.json      hand-marked points for E7 (reference frame vs. last frame, first vs. reference)
data/checkpoints_set2.json    optional, for E9
```

`set1.mov` (127 MB) is larger than GitHub's 100 MB limit, so it is not in the repository. Download it from Google Drive and put it at `data/videos/set1.mov`:

https://drive.google.com/file/d/1Zik_SXeBL644KtLwjcC7uMRcUF6hnZcf/view?usp=sharing

The same link is in `data/videos/LINKS.md`.

## How to reproduce every number

Each experiment is one flag. Statistics go to `results/<EXP>/stats.json` and `table.csv` / `table.md`; figures go to `results/<EXP>/fig_*.png`.

```bash
python run.py --prepare        # 1. extract frames (runs extract_frames.py for every frame set)
python tools/checkpoint_tool.py data/set1_frames   # 2. mark 5 check points per pair by hand
python tools/checkpoint_tool.py --e7               #    ... and the two long-range pairs for E7
python run.py --panorama       # 3. final panoramas -> results/panorama/panorama_set1.jpg, _set2.jpg
python run.py --e1a            # E1a detector: Harris (fixed scale) vs. SIFT
python run.py --e1b            # E1b SIFT improvements one at a time + ablation
python run.py --e2             # E2 ratio test off / 0.6 / 0.75 / 0.9
python run.py --e3             # E3 4-point vs. refit, with / without normalisation
python run.py --e4             # E4 RANSAC iterations 20/100/500 x tau 1/3/10, 10 runs each
python run.py --e5             # E5 forward vs. inverse warping, nearest vs. bilinear
python run.py --e6             # E6 blending band 0 / 10 / 50 / 200 px / whole overlap
python run.py --e7             # E7 frame interval 5 / 15 / 30 / 60
python run.py --e8             # E8 reference frame first vs. middle
python run.py --e9             # E9 parallax (Set 2)
python run.py --all            # panorama + all experiments (about 5-10 minutes)
python tools/crosscheck.py     # optional: compare each step with OpenCV (cross-check only)
python report/build_report.py  # report/report.html -> report/report.pdf
```

Options for `run.py`:

| Option | Default |
|---|---|
| `--data DIR` | `data` |
| `--results DIR` | `results` |
| `--seed N` | 0 |

Every random choice (RANSAC samples) comes from `--seed`, so a second run gives the same numbers. Each run is appended to `results/run_log.txt`.

## The check-point tool

The tool is `tools/checkpoint_tool.py`. It shows the two frames of a pair side by side in a local browser page; nothing leaves the computer.

| Action | How |
|---|---|
| Zoom | mouse wheel |
| Pan | drag |
| Place a point | click it in the left frame, then the same physical spot in the right frame |
| Move a point | drag it |
| Delete the selected point | `Delete` |

- Points are stored in pixels of the extracted frames, with pixel centres at integer coordinates. The format is the one in the assignment: `{"0-1": [[x, y, x', y'], ...]}`.
- The tool never looks at features or matches. For every point it shows a zoomed crop of both frames, so you can check by eye that the two clicks are the same spot.
- It also fits one homography to your five points and shows the largest residual as a hint.
  - Five points give only two more equations than the eight unknowns.
  - So a wrong click shows up only weakly, and the number cannot say which point is wrong. See `LOG.md`, 2026-12-10.

## Code map: one function per step

| Step | Function | File |
|---|---|---|
| Gaussian blur, gradients, bilinear sampling | `gaussian_blur`, `sobel_gradients`, `bilinear_sample` | `panorama/filters.py` |
| 1a Harris detector | `harris_response`, `nonmax_suppression`, `detect_harris` | `panorama/harris.py` |
| 1b SIFT detector: scale space, DoG, 26-neighbour extrema | `build_pyramid`, `find_extrema`, `refine_extrema`, `edge_mask`, `detect_sift` | `panorama/sift.py` |
| 2 Orientation and SIFT descriptor | `orientation_histograms`, `assign_orientations`, `describe`, `sift` | `panorama/sift.py` |
| 3 Matching: nearest neighbour + ratio test | `match_descriptors` | `panorama/matching.py` |
| 4 Homography: DLT (A h = 0), normalisation, RANSAC | `build_A`, `normalization_matrix`, `fit_homography`, `ransac_homography` | `panorama/homography.py` |
| 5 Chaining to the reference frame | `compose`, `chain_homographies` | `panorama/chain.py` |
| 6 Warping: inverse (+ bilinear), forward (splatting) | `canvas_layout`, `inverse_warp`, `forward_warp` | `panorama/warp.py` |
| 7 Blending (α-map across a band) | `alpha_map`, `composite` | `panorama/blend.py` |
| Whole pipeline | `stitch` (calls `detect_describe`, `match_pair`, `estimate_pair`, `chain`, `warp_all`, `blend_all`) | `panorama/pipeline.py` |

The experiments are in `experiments/e1a.py` … `experiments/e9.py`. Each has a `run(ctx)` function that `run.py` calls.

## What is our own code and what comes from a library

| Ours, in NumPy | From a library |
|---|---|
| Every step in the table above | `cv2.imread` / `cv2.imwrite` and `cv2.VideoCapture` (image and video I/O) |
| | `cv2.cvtColor` (colour conversion) |
| | `cv2.line`, `cv2.circle`, `cv2.putText` (drawing) |
| | `numpy.linalg` (`eigh`, `svd`, `inv`, `solve`, `det`, `norm`) |
| | Matplotlib (figures) |

- The provided `test_pairs.py` uses `cv2.resize` / `cv2.warpAffine` to build the E1a/E1b test copies.
- `cv2.findHomography`, `cv2.warpPerspective`, `cv2.BFMatcher`, `cv2.GaussianBlur` and `cv2.SIFT` appear only in `tools/crosscheck.py`. They compare our result with OpenCV's and are never used in the pipeline or in the experiments.

## Development data (not part of the results)

`tools/make_synthetic.py` renders a rotation video and a parallax video of a procedural scene with known camera rotations, with exact check points. We used it to test the pipeline and the experiments before the real videos existed.

```bash
python tools/make_synthetic.py --out data/synthetic
python run.py --data data/synthetic --prepare
python tools/make_synthetic.py --out data/synthetic --checkpoints
python run.py --data data/synthetic --results results_synthetic --all
```

Both folders are in `.gitignore`, because the commands above regenerate them.

## References

- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 60(2), 2004. Sections 3–6 cover the scale space, the extremum refinement, the edge test, orientation and the descriptor.
- M. Brown and D. G. Lowe, "Invariant Features from Interest Point Groups", BMVC 2002. This is the quadratic fit for sub-pixel localisation.
- R. Arandjelović and A. Zisserman, "Three things everyone should know to improve object retrieval", CVPR 2012. This is RootSIFT.
- R. Hartley, "In Defense of the Eight-Point Algorithm", PAMI 19(6), 1997. This is coordinate normalisation.
- M. A. Fischler and R. C. Bolles, "Random Sample Consensus", CACM 24(6), 1981.
- A. Vedaldi and B. Fulkerson, VLFeat SIFT documentation (orientation-histogram smoothing).
- Course lectures 5–7 (edges, feature descriptors, panorama), Prof. Pilhyeon Lee.

No code was copied from these sources. The implementations follow the descriptions in the papers and the lectures.
