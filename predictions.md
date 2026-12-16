# Predictions (written before running on our own videos)

Date: drafted by the AI assistant on 2026-12-10 and accepted by us unchanged on 2026-12-16, before any experiment was run on the real Set 1 / Set 2 videos (see `AI_USE.md`).

- Basis:
  - the lectures (Lec. 5–7);
  - a dry run of the pipeline on a synthetic rotation video, made with `tools/make_synthetic.py`. Each experiment's dry-run result is marked *Dry run*.
- What can make the real data differ from the synthetic scene:
  - lens distortion;
  - rolling shutter;
  - exposure drift;
  - motion blur;
  - moving people;
  - a sweep that is not a pure rotation about the camera centre.

## E1a Detector — Harris (fixed scale) vs. SIFT, same descriptor

**Prediction**

- Adjacent frames: both detectors work. The scale does not change between adjacent frames of a rotation, so a fixed-scale detector loses little. SIFT will still give more correct matches because it finds more distinct key-points.
- Copies downscaled by 1.5×, 2× and 3×: Harris collapses and SIFT degrades only gradually.
  - Harris corners and their fixed 16 × 16 window are tied to one image scale. After downscaling, the same window covers 1.5–3× more of the scene, so the descriptors no longer agree.
  - SIFT picks each key-point's scale from the DoG extrema, so the window follows the scene.

**Why:** Lec. 6 — Harris is rotation-invariant but not scale-invariant; SIFT searches for the characteristic scale.

**Dry run:**

| Pair | Harris correct | SIFT correct |
|---|---|---|
| Adjacent | 613 | 1801 |
| 1.5× | 28 | 1663 |
| 2× | 3 | 876 |
| 3× | 1 | 272 |

## E1b Improving our SIFT

**Prediction for the lecture descriptor**

- It will work well at 2×, where the scale change is exactly one octave.
- It will fail at 1.5× and 3×, because its 16 × 16 window is measured in pixels of the octave rather than in units of the key-point's scale.
- Rotations of 15° will be matched worse than 30° and 90°:
  - 15° is one and a half 10° orientation bins, so the peak bin is shifted by 5° relative to the content.
  - 90° maps the pixel grid onto itself.
- Expected gains, largest first:
  1. a window proportional to the scale (Lowe §6.1);
  2. a better orientation estimate: smoothing, parabolic peak, Gaussian window, several peaks;
  3. image doubling, for the 3× copy (more key-points at fine scales).
- Expected to help little: bilinear sampling, Gaussian weighting and clipping, because the scene has no saturated or strongly lit regions.

**Why:** Lowe 2004, §3–6. Each change answers one failure we expect to see.

**Dry run:**

- Lecture version: 1.5× gives 47 correct (precision 0.31); 2× gives 595 correct (0.88).
- Gains from the main changes:

  | Change | Correct matches | Precision |
  |---|---|---|
  | Scale-proportional window | +1809 | 0.71 → 0.94 |
  | Multiple orientations | +3657 | — |
  | Image doubling | +26524 | — (about 5× slower) |

- Unexpected: sub-pixel localisation *lowered* the number of correct matches (−910). It removes about 30 % of the key-points: those whose refinement moves more than half a pixel, or whose contrast falls below the threshold.

## E2 Ratio test — off / 0.6 / 0.75 / 0.9

**Prediction**

| Ratio | Matches | Inlier ratio w |
|---|---|---|
| Off (plain nearest neighbour) | most | about 0.3–0.5 (repetitive windows and foliage give many wrong nearest neighbours) |
| 0.6 | fewest | above 0.95 |
| 0.75 | — | about 0.9 |
| 0.9 | — | about 0.6–0.7 |

- The RANSAC iterations needed for 99 % confidence, N = log(0.01) / log(1 − w⁴), follow w:

  | w | N |
  |---|---|
  | 0.3 | 566 |
  | 0.5 | 71 |
  | 0.7 | 17 |
  | 0.9 | 4 |

- The final homography, after refitting on all inliers, should be about equally good for every setting, as long as RANSAC finds the right model.

**Why:** Lowe §7.1 and the RANSAC iteration formula (Lec. 7).

**Dry run:**

| Ratio | w | N99 |
|---|---|---|
| Off | 0.30 | 992 |
| 0.6 | 0.998 | 1 |
| 0.75 | 0.97 | 2.2 |
| 0.9 | 0.70 | 22 |

Check-point error was about 0.70 px for all four.

## E3 Homography — 4-point model vs. refit, with / without normalisation

**Prediction**

- Refitting on all inliers will lower the check-point error compared with the best 4-point model. Four points fit their own noise exactly and extrapolate it to the rest of the frame; a few hundred inliers average it out.
- Without normalisation, A has columns between 1 (the constant term) and about 10⁶ (the x′x terms for coordinates near 1000). So cond(A) ≈ 10⁶, and cond(AᵀA) ≈ 10¹² when h is taken as the eigenvector of AᵀA as in the lecture.
  - In double precision this should still leave a usable solution at 1280 × 720.
  - So we predict only a small difference at our resolution, and a large one if the coordinates were ten times larger.

**Why:** the hint in Sec. 2.2; Hartley 1997.

**Dry run:**

| Model | Check-point error (px) |
|---|---|
| 4-point, raw | 0.737 |
| 4-point, normalised | 0.758 |
| Refit, raw | 0.702 |
| Refit, normalised | 0.703 |

- cond(A) raw ≈ 3·10⁶ vs. ≈ 3 normalised.
- Moving the origin by 10⁴ px breaks the raw eigenvector solution (77.9 px error) but not the normalised one (0.70 px).

## E4 RANSAC — iterations 20 / 100 / 500 × τ = 1 / 3 / 10 px, 10 runs each

**Prediction**

- Iterations:
  - With the ratio test at 0.75, w ≈ 0.9, so even 20 iterations almost always contain a clean sample.
  - The mean inlier count will barely change with the number of iterations.
  - The spread over 10 runs will shrink from 20 to 500.
- τ = 1 px: fewer inliers. Real matches carry about 1 px of noise, plus lens distortion and rolling shutter, so many correct matches land just outside 1 px.
- τ = 10 px: accepts some wrong matches. Through the refit they pull H away, so the model is less precise even though it "has more inliers".
- τ = 3 px will give the best check-point error.

**Dry run:** τ = 10 px with 500 iterations gave fewer inliers *when counted at 3 px* (1384 ± 144), confirming that a loose τ produces a looser model.

## E5 Warping — forward vs. inverse, nearest vs. bilinear

**Prediction**

- Forward warping leaves holes wherever the warp enlarges the frame (local area stretch > 1). With the middle frame as reference, that means mostly the end frames, which are stretched 2–3× on average.
- Forward + nearest: holes in roughly half of the end frames' footprint.
- Bilinear splatting onto four neighbours: fewer holes, but some remain where the stretch is above about 2.
- Inverse warping: no holes, because every canvas pixel looks up its own source location.
- Bilinear will look smoother than nearest. Nearest shows jagged edges on the stretched frames.

**Why:** Lec. 7 (forward warping: "holes and overlaps"; inverse warping with interpolation).

**Dry run:**

| Warp | Holes (% of the end frames' footprint) |
|---|---|
| Forward + nearest | 51.7 |
| Forward + bilinear | 17.8 |
| Inverse | 0 |

Local stretch reached 7–11× at the far corners.

## E6 Blending — band 0 / 10 / 50 / 200 px / whole overlap

**Prediction**

- Band 0 (a hard seam): visible as a step in brightness. Even with exposure locked, vignetting makes the edge of one frame darker than the centre of the next.
- Wider bands: the step disappears, but ghosting grows wherever the alignment is off by more than about a pixel or something moved between frames (people, leaves).
- Whole overlap, as in class: smoothest brightness, most ghosting.
- Best compromise: around 50 px.

**Why:** Lec. 7 (α-blending), and the trade-off between seam visibility and ghosting.

**Dry run:** the synthetic frames have no vignetting and no moving objects, so seam visibility was the same for every band. Ghost pixels grew with the band: 0 / 98 / 445 / 1788 / 3476. The real data should separate the bands much more clearly.

## E7 Frame interval — every 5 / 15 / 30 / 60 frames

**Prediction**

- Interval 5:
  - The most pairs (about 60 for a 10 s sweep). Each pair has a large overlap and many inliers.
  - Each pair's small error compounds along the chain, so the accumulated error at the last frame will be the largest. Our guess: it grows roughly with the square root of the number of links.
- Interval 60:
  - Fewest links. At about 7°/s, 60 frames is about 14°, so the overlap is still about 75 % and inliers per pair stay high.
- So the accumulated error will *fall* from 5 to 30 or 60, as long as the overlap stays large enough.

**Dry run:** about 0.62 px for every interval. The synthetic pairs are almost noise-free, so nothing accumulated. The real video has noise and lens distortion in every pair, so we expect a clearer trend.

## E8 Reference frame — first vs. middle

**Prediction**

- First frame as reference: the panorama becomes unbounded.
  - With a horizontal field of view of about 65° and a 70° sweep, the far edge of the last frame lies 70° + 33° ≈ 103° from the reference axis.
  - That is past 90°, so it cannot be projected onto the reference plane (w ≤ 0 in the homography).
  - Even frames that stay in front are stretched by up to 1/cos³θ.
- Middle frame as reference:
  - The largest angle is about 35° + 33° ≈ 68°, so the canvas is finite.
  - The end frames will be stretched about 2–3× on average and up to about 20× at the far corners.

**Why:** projection of a rotating camera onto one plane, x = f·tan θ (Lec. 7, with the geometry worked out by us).

**Dry run:**

| Reference | Canvas | End-frame stretch |
|---|---|---|
| First | unbounded (one frame crosses the horizon) | — |
| Middle | 4247 × 1591 | 2.16 and 2.74 |

## E9 Parallax — Set 2

**Prediction**

- The homography explains a rotation about the camera centre, or a planar scene. Walking sideways with an object at 1 m in front of a distant background is neither.
- RANSAC will lock onto the dominant depth, most likely the background. The matches on the near object will become outliers, so the inlier ratio drops well below Set 1's.
- In the panorama:
  - the background lines up;
  - the near object appears twice (ghosting) or is torn at the seam.
- The disparity of the near object should be roughly (camera baseline × focal length) / depth. For a 0.3 m step at 1 m depth with f ≈ 1000 px, that is about 300 px, compared with a few pixels for a background tens of metres away.

**Dry run:**

- Set 1 inlier ratio 0.98 vs. Set 2 0.94.
- A second homography fitted to the remaining matches found 26 inliers. The synthetic near object had little texture, so it was weakly matched.
