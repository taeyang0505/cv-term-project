<!--
작업 로그(실패·변경 기록) — PDF 3장 "a dated log of what failed and what you changed".
실제 영상 작업을 하면서 생기는 일(재촬영, 경고, 이상한 결과, 설정 변경)을 날짜와 함께 계속 추가하세요.
이 주석은 보고서 PDF에 들어가지 않아요.
-->
# Log of what failed and what we changed

Each entry lists:

- **Symptom** – what we saw.
- **Cause** – what we found.
- **Change** – what we did about it.
- **Effect** – what happened afterwards.

## 2026-12-10 — Reading the assignment and the provided scripts

**`extract_frames.py` under-reports the sweep angle.**

- *Symptom:* on a synthetic video with a known 70° rotation, the script reported 63.8°.
- *Cause:*
  - It converts the measured pixel shift to degrees linearly: `shift / width × HFOV`.
  - For a rotating camera the image position is x = f·tan θ. Near the edge of the frame a degree covers more pixels than near the centre, so the linear conversion is off by several degrees.
  - The script also assumes HFOV = 70°.
- *Change:* none to the script, which is provided. We keep this in mind when we check the 60–80° rule: a reported 60–64° may really be about 66–70°.

## 2026-12-10 — Synthetic test video

**The first synthetic sweep was too fast.**

- *Symptom:* `extract_frames.py` warned that the pan speed was too high. The median was only 6.3°/s, but the fastest 10 % of the clip reached 12.7°/s, above the 10°/s limit.
- *Cause:* the speed profile of our synthetic camera path had fast segments. The rule applies to the fastest part, not the average.
- *Change:* an 11 s clip with smooth speed ramps at both ends.
- *Effect:* median 5.9°/s, p90 7.2°/s — inside the protocol. This is also the speed we aim for with the phone.

## 2026-12-10 — E1a repeatability

**Our first repeatability score measured the number of key-points, not repeatability.**

- *Symptom:* on the downscaled copies, the score fell steeply with the factor for both detectors (Harris 0.65 → 0.13, SIFT 0.33 → 0.07 from 1.5× to 3×). SIFT scored about half of Harris, although SIFT had about 60–290× more correct matches.
- *Cause:* the formula divided the repeated key-points by all of the original's key-points that land inside the copy. A copy 2–3× smaller holds far fewer key-points (SIFT: 5374 in the original vs. 1087 in the 2× copy), so the score mostly reflected that drop.
- *Change:* we switched to the standard definition (Mikolajczyk & Schmid 2005): count only key-points inside the region visible in both images, and divide the repeated count by the smaller of the two counts.
- *Effect:* both detectors now find 80–97 % of their positions again on every copy (dry run). Harris even scores higher at 1.5× and 2×. So Harris fails in E1a not because its corners are not found again, but because a descriptor at a fixed scale covers a different part of the scene in the copy.

## 2026-12-10 — E2 "iterations needed"

**Every ratio setting reported the same number of iterations.**

- *Symptom:* the iteration at which RANSAC found its best model was close to 1000 for every setting.
- *Cause:* after the first good sample, later samples with the same inlier count only replaced it on a tie-break (lower error). So the "best" iteration kept moving to the end.
- *Change:* we now record when the best inlier count improves and report three numbers:
  1. the formula N99 = log(0.01) / log(1 − w⁴);
  2. the iterations of adaptive RANSAC;
  3. the first iteration that reaches 90 % of the final inlier count.
- *Effect:* the three agree and now separate the ratio settings, e.g. 358 iterations without the ratio test vs. 3 at 0.75 (dry run).

## 2026-12-10 — E3 normalisation

**Normalising the coordinates made no difference to the check-point error.**

- *Symptom:* 0.702 px raw vs. 0.703 px normalised (dry run).
- *Cause:* in double precision, the condition number cond(A) ≈ 3·10⁶ at 1280 × 720 still leaves enough correct digits.
- *Change:*
  - We added a table of column norms and condition numbers of A.
  - We added a sweep that moves the image origin by 0, 10³, 10⁴ and 10⁵ px. This happens in practice when coordinates are expressed in a large canvas.
  - We added the SVD of A as a second solver.
- *Effect:*

  | Origin offset | Lecture eigenvector of AᵀA, raw | SVD of A, raw | Normalised |
  |---|---|---|---|
  | 0 | 0.70 px | 0.70 px | 0.70 px |
  | 10⁴ | 77.9 px | 0.70 px | 0.70 px |
  | 10⁵ | 409 px | 0.70 px | 0.70 px |

  Squaring A in AᵀA squares the condition number.

## 2026-12-10 — E8 canvas size

**The "first frame" canvas size was a meaningless number.**

- *Symptom:* with the first frame as reference, the canvas size computed from the warped frame corners did not describe what was happening.
- *Cause:* the last frame turns more than 90° away from the reference axis, so some of its corners map to w ≤ 0 (behind the reference plane). Dividing by such a w sends the point to the opposite side, so the bounding box is not the frame's real extent.
- *Change:* we detect w ≤ 0 at a frame's corners. Such a canvas is reported as unbounded (∞), together with the number of frames that cross the horizon and the size of the canvas without them.

## 2026-12-10 — E1b sub-pixel localisation

**Adding sub-pixel / sub-scale refinement lowered the number of correct matches.**

- *Symptom:* −910 correct matches when the refinement was added (dry run). In the ablation, removing it from the final version *adds* 1351.
- *Cause:* the refinement also discards key-points whose offset stays above 0.5 after five iterations, or whose refined contrast falls below the threshold. That is about 30 % of the candidates.
- *Change:* none yet. We keep it as a finding ("an improvement that did not help") and decide on the real data whether the final version keeps it.

## 2026-12-10 — Check-point tool

**Our first consistency check flagged correct clicks.**

- *Symptom:* to catch a wrong click, the tool fitted a homography to four of the five points and measured the fifth. On synthetic points with only 0.4 px of noise it reported up to 2.5 px.
- *Cause:* a homography through exactly four points has no redundancy, so it extrapolates the click noise.
  - In a simulation with 0.5 px click noise, the largest leave-one-out residual had a median of 9.8 px.
  - A real 15 px mistake was the largest residual in only 8–20 % of cases, no better than picking one of the five points at random.
- *Change:*
  - The tool now shows a zoomed crop of both frames around every point, so the user can check by eye.
  - It fits one homography to all five points and shows the largest residual only as a hint.
- *Effect:* in simulation with 1 px click noise, the hint stays below 3 px for about 96–98 % of correct sets. It goes above 3 px for about two thirds of sets with a 15 px mistake and 92–94 % with a 30 px mistake. It cannot tell which point is wrong: five points give only two equations more than the eight unknowns.

## 2026-12-10 — Cross-check against OpenCV (`tools/crosscheck.py`, dry run)

**Every step agrees with OpenCV.**

| Step | Result |
|---|---|
| Blur | difference at most 3·10⁻⁷ |
| Ratio-test matches | identical sets |
| RANSAC | same inlier count (1809 of 1852); homographies within 0.14 px at the frame corners |
| DLT on the same inliers | within 0.11 px |
| Inverse warp | within 0.008 (mean 0.0003) on a [0, 1] scale |

**OpenCV's SIFT finds 2.5–4.9× more correct matches on the downscaled copies, and 1.2–1.4× more on the rotated copies.**

- *Cause:* OpenCV doubles the input image before building the scale space (Lowe §3.3). In our E1b, the image-doubling step alone added 26524 correct matches.

## (add new entries below: capture, re-shoots, warnings from `extract_frames.py`, real-data surprises)

## 2026-12-13 — First capture (filmed 2026-12-11, shopping-mall atrium)

**Both clips failed the capture check, so we re-shoot.**

- *Phone:* iPhone 15 Pro, main 1× lens (6.7 mm), 3840 × 2160, HEVC.
- *Symptom (`extract_frames.py`):*

  | Clip | Length | Frame rate | Sweep | Pan speed (median / fastest 10 %) |
  |---|---|---|---|---|
  | IMG_7906 | 5.5 s | 60 fps | about 29° | 5.9 / 7.6°/s |
  | IMG_7907 | 5.7 s | 60 fps | about 35° | 6.6 / 9.0°/s |

  Only two frames were kept from each clip.
- *Cause:*
  - The camera was set to 4K at 60 fps instead of 30 fps.
  - The sweep was split into two short clips: IMG_7907 starts where IMG_7906 ends. Each covers only about half of the 60–80° required.
  - Neither clip is a Set 2: both are rotations, with no object within 1 m.
- *Change:* re-shoot, with these settings:
  - camera at 4K 30 fps;
  - one continuous sweep of about 70° in 10–12 s;
  - a separate Set 2 clip, walking sideways past a near object.
- *Kept:* the speed itself was fine (below 10°/s), and so was the scene: rich texture, everything far away. People moving on the floor may cause ghosting (E6).

## 2026-12-14 — Final capture (Inha University campus, night)

- *Set 1:* IMG_7973, trimmed to its first 20.0 s without re-encoding (`avconvert` passthrough). The full clip swept about 98°.
  - After the trim, the capture check reports a 71° sweep at a median 3.4°/s, with 4 frames kept.
  - The check reports "within Section 2.1".
- *Set 2:* IMG_7972, 10.6 s, walking sideways past a tree about 1 m away. 3 frames kept. The capture check reports "within Section 2.1".
- *Rejected takes:*
  - IMG_7960, 7971: the files sent through chat were 720p. 7971 also swept only about 45°.
  - IMG_7974, 7975: they swept 107° and 112°. Kept as spares.
- *Watch for:* the picnic table and front tree in Set 1 are only 2–3 m away. A hand-held rotation is not about the lens centre, so these may ghost slightly.

## 2026-12-16 — Check points: AI candidates first, then marked by hand

- *What:* `data/checkpoints_set1.json` (3 pairs × 5) and `data/checkpoints_e7.json` (pairs 240-540 and 0-240 × 5).
- *First version (morning):* the AI assistant chose each spot by eye, refined it with normalised cross-correlation of a 41 × 41 patch (`tools/checkpoint_refine.py`) and checked it on ×4 loupes. Six of the 31 candidates were rejected, mostly foliage and one wrong window.
- *Final version (evening):* the AI drew its spots on the frame pairs as a guide, and I clicked all 25 points myself in `tools/checkpoint_tool.py`. My points lie 2–31 px from the AI's. One homography through each pair's five points leaves at most 5.2 / 3.1 / 4.4 px (Set 1) and 7.5 / 8.7 px (E7).
- *Effect:* E1a, E2, E3, E4 and E7 were run again on the hand-marked points. Every check-point error in the report comes from them. The conclusions did not change.
- *Independence:* no SIFT, ratio test, RANSAC or homography was used to place the points. They do not come from the pipeline being evaluated.
- *Not done:* Set 2 check points (optional for E9).

## 2026-12-16 — Set 1 is not a pure rotation: check-point errors of 4–11 px

- *Symptom:* E3 mean check-point error by pair (hand-marked points): 11.4 px (0-1), 9.5 px (1-2), 4.0 px (2-3). Only 38–39 % of the matches in pairs 0-1 and 1-2 are RANSAC inliers, against 76 % in pair 2-3. The stitched panorama still looks aligned.
- *Check of the check points:* one homography fitted to the five points of each pair leaves residuals at most 5.2 / 3.1 / 4.4 px. The points agree with each other. The inliers lie at x = 651–1217 (10th–90th percentile), where the near tree and the picnic table are.
- *Cause (our reading):* the first half of the sweep has a tree and a table 2–3 m from the camera. A hand-held rotation is not about the lens centre, so these near objects move differently from the building. RANSAC picks the largest consistent group, which here is near the camera.
- *Kept:* we report the numbers as they are. This is a smaller version of the Set 2 failure (E9).
