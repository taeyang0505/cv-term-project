<!--
보고서 원본. python report/build_report.py 로 PDF를 만들어요.
- {{...}} 지시문은 결과 파일에서 숫자·표·그림을 자동으로 넣어요 (build_report.py 맨 위 설명 참고).
- {{todo:...}} 칸은 실제 결과를 본 뒤에 문단으로 바꿔 쓰세요. 빌드할 때 남은 칸 목록이 출력돼요.
- 이 주석들은 PDF에 들어가지 않아요. 최대 10쪽.
-->
# {{meta:title}}

<div class="sub">{{meta:course}} · {{meta:author}} · {{meta:date}}<br>Code: {{meta:github}} · Videos: {{meta:videos}}</div>

## 1. Capture

{{capture}}

The Set 1 take swept about 98°, so we kept its first 20 s (71°) to meet the 60–80° rule.

`extract_frames.py` converts pixel shift to angle linearly (`shift / width × HFOV`), which underestimates the sweep (64° for a synthetic 70° sweep). Corrected by the same ratio, 71° becomes about 78°, still within 60–80°.

## 2. Pipeline

All steps are our own NumPy code. One function per step is listed in the README.

1. **Key-points.**
    - SIFT detector: Gaussian scale space, 3 scales per octave, σ₀ = 1.6, as many octaves as the image allows. DoG, extrema among the 26 neighbours, contrast > 0.01.
    - Harris (fixed scale, E1a only): Sobel gradients, Gaussian window, R = det − 0.05·trace², non-maximum suppression.
2. **Descriptor.** Lecture version: orientation from a 36-bin histogram; a 16 × 16 window turned to that orientation; 4 × 4 cells × 8 bins = 128-D, unit length. The panorama uses the improved version from E1b (window scaled with the key-point, better orientation, soft binning, 0.2 clipping).
3. **Matching.** Nearest neighbour in Euclidean distance with Lowe's ratio test (d₁/d₂ < 0.75).
4. **Homography.**
    - DLT: each match gives two rows of A; h is the eigenvector of AᵀA with the smallest eigenvalue, as in the lecture.
    - Coordinates are normalised first: zero mean, mean distance √2.
    - RANSAC: 2000 samples of 4 matches; near-collinear samples skipped; τ = 3 px.
    - Refit on all inliers, twice.
5. **Chaining.**
    - Pairwise H<sub>i+1←i</sub> are composed to every frame from the middle frame (E8).
    - Frames before the reference (j < ref): H<sub>ref←j</sub> = H<sub>ref←ref−1</sub> ⋯ H<sub>j+1←j</sub>. Frames after it (j > ref) need inverses: H<sub>ref←j</sub> = H<sub>ref+1←ref</sub>⁻¹ ⋯ H<sub>j←j−1</sub>⁻¹.
6. **Warping.**
    - Canvas = bounding box of all warped corners.
    - Inverse warping: every canvas pixel is mapped back by H⁻¹ and sampled bilinearly.
7. **Blending.** Frames are added in sweep order. In each overlap, α falls linearly from 1 to 0 across a 50 px band centred at the middle of the overlap (chosen in E6), row by row; the result is α·I₁ + (1 − α)·I₂.

{{fig:panorama/panorama_set1.jpg|Final Set 1 panorama: {{num:panorama/stats.json|set1.canvas.0|d}} × {{num:panorama/stats.json|set1.canvas.1|d}} px canvas, reference = frame {{num:panorama/stats.json|set1.reference|d}}, inverse warping with bilinear sampling, 50 px blend band.|100}}

## 3. Experiments

Every number in the tables below is copied from the output of `python run.py --eN`, saved in `results/EN/`.

### E1a Detector: Harris (fixed scale) vs. SIFT, same descriptor

<div class="pred"><b>Prediction:</b> On adjacent frames the size barely changes, so we expect both Harris and SIFT to match well. On the copies shrunk by 1.5×, 2× and 3× we expect Harris to get much worse: it always uses the same 16 × 16 window, which covers a different part of the scene once the image is shrunk. SIFT finds a size for every point, so we expect it to get worse only slowly.</div>

**Setup.**

- Both detectors use the same descriptor and a ratio of 0.75.
- Harris keeps as many corners as SIFT finds key-point locations.
- Copies: the exact transform comes from `test_pairs.py`.
- Adjacent frames: a reference homography is fitted to the union of both detectors' matches (τ = 1.5 px, refit). Its error on our hand-marked points is {{num:E1a/stats.json|rows.0.H_ref_checkpoint_err_px|.2f}} px.
- A match is correct within 2 px.

{{fig:E1a/fig_e1a_bars.png|E1a: correct matches and precision per test pair.|88}}

{{table:E1a/table.csv|test,detector,kp_a,kp_b,repeatability,matches,correct,precision|Pair,Detector,Key-pts A,Key-pts B,Repeatability,Matches,Correct,Precision|E1a: repeatability = key-points found again within 2 px, divided by the smaller count inside the common region.}}

**Result.** On the downscaled copies the prediction held: SIFT keeps 774 / 494 / 234 correct matches at 1.5× / 2× / 3×, Harris only 70 / 19 / 5, with precision falling from 0.77 to 0.08. The cause is not detection: both detectors re-find 74–85 % of their key-points on the copies. Harris describes every corner with the same 16 × 16 window, which after downscaling covers 1.5–3× more of the scene, so the descriptors no longer agree; SIFT describes each key-point at the scale it was found, which follows the content. On adjacent frames the two are close (Harris 86 / 41 / 461, SIFT 66 / 103 / 446 correct), as predicted, but repeatability is only 0.14–0.50 there: adjacent frames are about 25° apart, it is night, and the near tree and tables move differently from the background (Sec. E9), so the reference homography itself is off by 7–12 px on our check points.

### E1b Improving our SIFT

<div class="pred"><b>Prediction:</b> We expect the descriptor built as in the lecture to work at 2× (exactly half size) but to lose many matches at 1.5× and 3×, because its 16 × 16 window does not follow the key-point size. We expect 15° rotations to match worse than 30° and 90°, because 15° is 1.5 orientation bins (10° each), so the orientation falls between two bins. We expect the biggest gains from a window that follows the key-point size, a more accurate orientation, and doubling the image.</div>

**Setup.**

- Middle frame vs. its copies: 1.5×, 2×, 3× and 15°, 30°, 90°.
- One change is added per row (Lowe 2004 unless noted), with the same matcher for every row.
- Then each change is removed from the final version (ablation).

{{fig:E1b/fig_e1b.png|E1b: top: correct matches (log) and precision after each added change; bottom: ablation of the final descriptor.|96}}

{{table:E1b/table_steps.csv|step,change,what limited the previous version,source,total correct,delta correct,precision,delta precision|#,Change added,What limited the previous version,Source,Correct (6 pairs),Δ,Precision,Δ|E1b: forward run, one change per row, cumulative. Per-pair numbers and run times: results/E1b/table_forward.csv.}}

**Result.** The lecture descriptor fails where predicted: 94 / 45 correct at 1.5× / 3× against 538 at 2×, and 466 at 15° against 1354 at 90°. The scale-proportional window fixed most of the scale failure (+1016, 1.5×: 94 → 637). Better orientation (parabolic peak, smoothed histogram, Gaussian circular window) fixed most of the 15° failure (466 → 1308 in the final version). Multiple orientations added the most of the later steps (+995; removing it costs −905). Three changes raised precision but lowered the count of correct matches: sub-pixel localisation (−643) and edge rejection (−937) remove or move key-points, so fewer pairs are counted, while precision rises 0.85 → 0.94. Image doubling gave by far the largest count (+14 956, mostly on the 3× copy) but quadruples the cost. Bilinear sampling, Gaussian weighting and 0.2 clipping changed almost nothing (|Δ| ≤ 27). **Final version:** all changes up to clipping (5134 correct, precision 0.95), without RootSIFT and doubling, which we report but did not adopt because of cost.

### E2 Ratio test

<div class="pred"><b>Prediction:</b> Without the ratio test we expect many matches but only 0.3–0.5 of them correct (w), so RANSAC would need hundreds of draws (N = log 0.01 / log(1 − w⁴): 566 at w = 0.3, 4 at w = 0.9). We expect 0.6 to give the fewest matches but also the fewest wrong ones. Once RANSAC finds the right H, we expect the final homography to be about the same for every setting.</div>

{{fig:E2/fig_e2.png|E2: matches, inlier ratio and iterations needed per ratio setting.|88}}

{{table:E2/table.csv|ratio,matches (mean/pair),inlier ratio (mean),N needed&#44; p=0.99 (worst pair),adaptive iters (mean),iters to 90% of inliers (mean),check-point err px|Ratio,Matches/pair,Inlier ratio,N₉₉ (worst pair),Adaptive iters,Iters to 90 % inliers,Check-pt err px|E2: mean over adjacent pairs; iterations measured over 10 seeds.}}

**Result.** Without the ratio test only 14.5 % of the 1985 matches per pair are inliers, worse than our predicted 30–50 %: night noise and repeated texture (windows, foliage) give many ambiguous nearest neighbours. The worst pair would need 9·10⁸ iterations for 99 % confidence, and with 2000 the check-point error is 31 px. 0.6 gives the cleanest set (inlier ratio 0.54, N₉₉ = 181); 0.75 is almost as clean (0.51, 223) with 25 % more matches; 0.9 needs 4730. Unlike our prediction the final homography is not equally good: 8.2 / 6.6 / 4.8 px at 0.6 / 0.75 / 0.9. Looser ratios keep more background matches, and because this scene has depth (E9), more background matches pull H towards the far check points. We keep 0.75 as the balance between cost and accuracy.

### E3 Homography: 4-point model vs. refit, with / without normalisation

<div class="pred"><b>Prediction:</b> We expect refitting on all inliers to lower the check-point error, because an H from four points also fits those points' own errors exactly. Without normalisation we expect the columns of A to range from about 1 to 10⁶, so cond(AᵀA) ≈ 10¹². In double precision we expect only a small effect at 1280 × 720, and a larger one for larger coordinates.</div>

{{fig:E3/fig_e3.png|E3: check-point error of the four variants (10 RANSAC seeds), conditioning of A, and an origin-offset sweep.|90}}

<div class="cols" markdown="1"><div markdown="1">

{{table:E3/table.csv|model,mean_err_px (all pairs),std over seeds px (mean),worst pair err px|Model,Mean err px,Std (seeds),Worst pair px|E3: error on the hand-marked check points.}}

</div><div markdown="1">

{{table:E3/table_offset_sweep.csv|origin offset px,DLT,check-point err px|Origin offset px,DLT solver,Check-pt err px|E3: moving the pixel origin (as when coordinates are taken in a large canvas).}}

</div></div>

**Result.** Refitting on all inliers lowers the error only slightly (6.24 → 6.15 px) and the spread over seeds more (1.42 → 1.27 px). The residual error is not noise that more points average out: the pairs contain points at different depths, so no single homography fits them all (pair 2-3, with less depth variation, reaches 2.2 px). Normalisation makes no difference at our resolution (6.22 vs. 6.24 px) although cond(A) drops from 2–3·10⁶ to about 3: AᵀA squares that (cond ≈ 10¹³), which double precision (10¹⁶) still survives. The origin-offset sweep shows where it breaks: at an offset of 10⁴ px (cond(A) ≈ 2·10¹⁰, squared beyond 10¹⁶) the raw eigenvector solution jumps to 36 px and to 216 px at 10⁵, while the normalised one stays at 6.56 px and SVD on A (no squaring) stays at 6.6 px. Normalisation matters once coordinates are large, as in a big canvas.

### E4 RANSAC: iterations × threshold

<div class="pred"><b>Prediction:</b> With about 90 % correct matches, even 20 draws find four correct ones, so we expect the mean inlier count to stay about the same and only the run-to-run spread to shrink. We expect τ = 1 px to throw away correct matches (noise, lens distortion, rolling shutter) and τ = 10 px to accept wrong ones and give a less accurate H. We expect τ = 3 px to be best.</div>

{{fig:E4/fig_e4.png|E4: inliers and their variance over 10 runs; check-point error of the refitted model.|88}}

{{table:E4/table.csv|iters,tau,inliers (own tau),variance over runs,inliers @3px,cp err refit px|Iterations,τ px,Inliers (own τ),Variance (10 runs),Inliers at 3 px,Check-pt err px|E4: mean over adjacent pairs.}}

**Result.** Our prediction assumed an inlier ratio of 0.9; on the night pairs it is about 0.4–0.5, so 20 iterations are not enough. At τ = 3 the mean inlier count rises 230 → 267 → 284 from 20 to 500 iterations, and the variance over 10 runs falls 727 → 211 → 85. τ = 1 px keeps only 78–105 inliers and gives the worst check-point error (8.3–9.3 px): correct matches are rejected for small misfits from rolling shutter and depth. Unexpectedly, τ = 10 px gives the lowest error (4.8 px at 500 iterations) and almost no variance (11.5). With a 3 px band RANSAC locks onto one depth layer; a 10 px band takes several layers, and the refit averages them, which suits the hand-marked points spread over all depths.

### E5 Warping: forward vs. inverse, nearest vs. bilinear

<div class="pred"><b>Prediction:</b> We expect forward warping to leave holes wherever a frame is stretched. With the middle frame as reference the end frames are stretched 2–3×, so we expect holes mainly there: about half of their area with nearest, fewer with bilinear splatting. We expect inverse warping to leave no holes.</div>

{{fig:E5/fig_e5.png|E5: holes per method and local stretch of each frame.|88}}

{{table:E5/table.csv|method,holes (all frames),holes % of footprint,time s (all frames)|Method,Holes,% of footprint,Time s|E5: a hole is a pixel inside a frame's footprint that received no value.}}

**Result.** As predicted, forward warping leaves holes and inverse warping none. Forward with nearest misses 53 % of the warped footprint (2.5 M pixels in the most stretched frame alone), forward with bilinear splatting still 19.7 %. A forward-mapped pixel lands on one canvas point, and where the frame is enlarged (end frames, stretched up to 3.7×, see E8) the gaps between them stay empty. Inverse warping asks, for every canvas pixel, where it comes from, so every pixel gets a value. Inverse with nearest was also the fastest (0.47 s); inverse bilinear costs 1.75 s but avoids the blocky look of nearest.

### E6 Blending: band width

<div class="pred"><b>Prediction:</b> We expect a hard cut (0 px) to show a brightness step at the seam (vignetting, small exposure changes). We expect wider bands to hide it but to show double images (ghosts) where the alignment is slightly off or something moved. We expect blending the whole overlap to be smoothest but to ghost most, and about 50 px to be the best balance.</div>

{{fig:E6/fig_e6.png|E6: the same seam blended with each band width, with seam visibility and ghosting.|96}}

{{table:E6/table.csv|band,seam visibility (1 = none),step at seam (/255),ghost % of overlap,ghost energy (/255)|Band,Seam visibility (1 = none),Step at seam /255,Ghost % of overlap,Ghost energy /255|E6: measured at every seam of the Set 1 panorama.}}

**Result.** The hard seam (0 px) is visible: seam visibility 1.65 and a brightness step of 3.7/255, from vignetting and small exposure changes at night. A 10 px band already removes most of it (1.01), and 50 px makes it invisible (0.77). Wider bands do not help the seam further (0.76 at 200 px and for the whole overlap) but ghosting grows: 0.17 % of the overlap at 10 px, 0.88 % at 50 px, 3.4 % at 200 px and 13.3 % for the whole overlap, because more pixels are mixed from two frames that are not perfectly aligned (near objects, a walking person). 50 px is the compromise, as predicted.

### E7 Frame interval

<div class="pred"><b>Prediction:</b> We expect every 5 frames to give the most links, so small errors add up and the last frame has the largest error. Even every 60 frames, neighbouring frames overlap by about 75 % at about 7° per second, so we expect it to have the fewest links and the smallest added-up error.</div>

{{fig:E7/fig_e7.png|E7: inliers per pair and accumulated error at the last frame against the interval.|80}}

{{table:E7/table.csv|every,frames used,links m->e,inliers/pair mean,inliers/pair min,drift vs direct m->e px,acc. error at last frame px|Every N,Frames,Links ref→last,Inliers/pair,Min inliers,Drift vs direct px,Error at last frame px|E7: error on hand-marked points between the reference frame and the last frame (video frame numbers in results/E7).}}

**Result.** Inliers per pair fall as the interval grows (1397 at every 5 frames, 803 at every 60, minimum 500), since overlap shrinks. The accumulated error at the last frame, however, is almost the same for every interval (4.95–5.10 px), and the drift against a direct m→e homography is about 9 px for all. Our prediction that 60 short links would compound their errors was wrong here: with 5 frames between them the pairs are nearly identical, their homographies are very precise, and the remaining 5 px is the floor set by depth in the scene, which every chain shares. Only on the long first half (frame 0 → m) does fewer links help: 12.0 px at every 5 frames, 8.8 px at every 60.

### E8 Reference frame: first vs. middle

<div class="pred"><b>Prediction:</b> With the first frame as reference, the far edge of the last frame is about 103° (70° + 33°) away, past 90°, so we expect it cannot be drawn on the reference plane and the canvas grows without limit. With the middle frame as reference the farthest edge is about 68°, so we expect a normal-sized canvas with only the end frames stretched 2–3×.</div>

{{fig:E8/fig_e8.png|E8: panoramas with the first and the middle frame as reference.|80}}

{{table:E8/table.csv|reference,canvas W,canvas H,frames crossing the horizon (w<=0),canvas without those frames,stretch first frame,stretch last frame|Reference,Canvas W,Canvas H,Frames behind the plane,Canvas without them,Stretch first,Stretch last|E8: stretch = area of the warped frame / its own area.}}

**Result.** As predicted, with the first frame as reference the last frame crosses the plane at infinity (w ≤ 0): the canvas is unbounded, and even without that frame it is 9744 × 5626 px with a frame stretched 29×. With the middle frame as reference the canvas is 4721 × 1839 px (8.7 Mpx) and the end frames are stretched 1.9× and 3.7×. A planar panorama can only show directions within ±90° of the reference, and the stretch grows like 1/cos³ of the angle, so the reference must be in the middle of the sweep.

### E9 Parallax (Set 2)

<div class="pred"><b>Prediction:</b> A homography holds only when the camera turns in place or the scene is flat; walking sideways past an object 1 m away is neither. So we expect RANSAC to fit H to the far background, and the near object to become outliers, appearing twice or torn at the seam. We expect the offset to be about (distance walked × focal length ÷ distance to the object), e.g. 0.3 m × 1000 px ÷ 1 m ≈ 300 px.</div>

{{figs:E9/fig_e9.png,E9/panorama_set2.jpg|E9: left: horizontal displacement and residuals of the matches under the dominant homography; right: the Set 2 panorama.|62,36}}

{{table:E9/table.csv|set,pair,matches,H1 inliers,H1 inlier ratio,H2 inliers (on H1 outliers),% matches with residual > 10 px|Set,Pair,Matches,H₁ inliers,H₁ inlier ratio,H₂ inliers,% residual > 10 px|E9: H₂ = a second homography fitted to H₁'s outliers (a second depth layer).}}

**Result.** Set 2 breaks at the near tree. In pair 0-1 the horizontal displacement of the matches spreads over 466 px (p90 − p10) against 43–49 px in Set 1, and 45 % of the matches miss the dominant homography by more than 10 px. In pair 1-2 the median residual is 20 px and 55 % are above 10 px; a second homography explains 55 more matches, i.e. a second depth layer. RANSAC fits the background; the tree trunk appears twice, semi-transparent, in the blended overlap (right image). The assumption violated is that all points share one homography: a homography links two views only for a camera that rotates about its centre, or for a planar scene. Walking moves the centre, and the image shift of a point then depends on its depth (≈ baseline · f / depth). Set 1 shows a milder form of the same effect: its pairs 0-1 and 1-2 have only 38–39 % inliers and 11–35 % of matches above 10 px, because the hand-held sweep does not rotate exactly about the lens and a tree and tables are 2–3 m away.

## 4. Discussion

**Which choice worked best at each step, and why?**

- *Detector:* SIFT — it describes each point at its own scale (E1a: 234 vs. 5 correct at 3×).
- *Descriptor:* the improved SIFT (E1b) — scale-proportional window and orientation fixes remove the lecture version's 1.5×/3× and 15° failures.
- *Ratio:* 0.75 — near the cleanest inlier ratio of 0.6 with 25 % more matches; no ratio test is unusable (E2).
- *Homography:* refit on inliers with normalisation — small gain at 1280 px, essential for large coordinates (E3).
- *RANSAC:* 2000 iterations, τ = 3 px — the inlier ratio is low at night, so many iterations; τ = 10 px was better on our depth-rich scene (E4).
- *Warping:* inverse + bilinear — no holes (E5).
- *Blending:* 50 px band — seam gone, ghosting below 1 % (E6).
- *Interval:* every 60 frames was as accurate as every 5, with 11× fewer frames (E7).
- *Reference:* the middle frame — the only finite canvas (E8).

**Where did the results disagree with the lectures, and why?** The lecture descriptor works only at exact octave scales and orientation-bin centres (E1b). The eigenvector of AᵀA is fine at our resolution but squares the condition number and fails at large coordinates, where SVD on A does not (E3). The lectures treat a rotating camera as exact; our hand-held sweep at night is not, so check-point errors stay at 2–10 px whatever we choose, a wide τ beats a narrow one (E4), and more frames do not add drift (E7).

**What else did we need beyond class (not counting E1b)?** Coordinate normalisation (E3: without it the error at a 10⁴ px offset is 36 px instead of 6.6). Refitting twice on the inliers (E3). Skipping near-collinear samples in RANSAC. Detecting frames with w ≤ 0 (E8: otherwise the canvas size is meaningless). Putting the reference in the middle (E8). Normalisation and the degenerate-sample check follow Hartley & Zisserman.

**Why does Set 2 fail, and which assumption does it violate?** A single homography holds only for a pure rotation or a planar scene. Walking 2–3 m sideways moves the camera centre, so image motion depends on depth: the tree 1 m away moves several times more than the building (E9: 466 px spread of displacement). RANSAC fits the background and the tree is doubled.

**Is a planar panorama satisfactory? What does the phone do differently, and what next?** For our 71° sweep it is acceptable but stretched 3.7× at the ends, and it cannot exceed ±90°. The phone's panorama mode projects onto a cylinder or sphere, uses the gyroscope for rotation, compensates exposure and finds seams that avoid moving objects. Next steps: cylindrical warping, bundle adjustment over all frames instead of chaining, exposure compensation and multi-band blending.

## 5. Log of what failed and what we changed

<div class="small" markdown="1">

| Date | What failed (symptom) | What we changed | Effect |
|---|---|---|---|
| 12-10 | `extract_frames.py` reported 64° for a known 70° sweep | nothing (provided script); its estimate treated as a lower bound | 60–80° rule checked with a margin |
| 12-10 | E1a: repeatability fell with the copy's size for both detectors (it counted key-points, not repeats) | standard repeatability (common region, divided by the smaller count) | both re-detect 80–97 %: Harris fails in description, not detection |
| 12-10 | E2: "iterations needed" ≈ 1000 for every ratio (tie-break in RANSAC) | record when the best count improves; formula, adaptive and 90 % iterations | settings separated (358 vs. 3) |
| 12-10 | E3: normalisation made no difference | conditioning table, origin-offset sweep, SVD solver | raw eig fails at offset 10⁴ (78 px); normalised stays at 0.7 px |
| 12-10 | E8: canvas size meaningless with the first frame as reference | detect corners with w ≤ 0; report unbounded | unbounded canvas reported with the frames behind the plane |
| 12-10 | E1b: sub-pixel refinement lowered correct matches | kept as a finding; decided on real data | see E1b |
| 12-10 | Check-point test (fit 4, test 1) flagged correct clicks | zoomed crops for checking by eye; one-H fit only as a hint | wrong clicks visible by eye |
| 12-13 | First takes did not meet the protocol: 60 fps, sweep split into two clips (29°, 35°) so no single 60–80° sweep, no Set 2 | re-shot at 30 fps, one continuous sweep | — |
| 12-14 | Takes sent through a chat app arrived as 720p | sent the originals by AirDrop (4K) | 3840 × 2160 |
| 12-14 | New Set 1 take swept about 98° | used its first 20.0 s (lossless cut) | 71°, within 60–80° |
| 12-16 | Check-point error 10 / 6 / 2 px per pair; only 38 % inliers in pairs 0-1, 1-2 | checked the points (one H through each five: ≤ 6.7 / 1.5 / 0.4 px) | cause: depth in the scene, not the points (E9) |

</div>

## 6. Use of generative AI

<div class="small" markdown="1">

- **Tool and requests.** We used Claude Code (Claude Opus 5.5, Anthropic) from 2026-12-10. We asked it to:
    - summarise the assignment;
    - write a shooting checklist;
    - implement the pipeline and the experiments, a check-point marking tool, a cross-check against OpenCV, and this report's builder.
- **Kept or changed, and why.** We kept code only after it passed a check:
    - OpenCV agrees with our steps: blur ≤ 3·10⁻⁷; identical ratio-test matches; RANSAC with the same inliers; inverse warp ≤ 0.008.
    - A synthetic video with known rotations gives check-point errors of about 0.7 px.
    - The predictions were drafted by the AI and accepted by us unchanged before running on our videos. The check points were picked by the AI by eye and refined by local patch correlation (no step of the pipeline), and checked on ×4 zoomed crops. The interpretations were drafted by the AI from the result tables.
- **Errors found in the AI's output.**
    1. A repeatability formula that measured the drop in key-point count rather than repeats (E1a).
    2. An "iterations needed" metric that was the same for every setting (E2).
    3. A check-point test that flagged correct clicks (we showed by simulation that 5 points cannot locate a wrong one).
    4. A first draft of our log that described a formula and a symptom that did not match the code, and claimed an effect that the result table contradicts. We found these by comparing the draft with the code, the tables and the session history.

</div>

**What we did ourselves.**

<div class="small" markdown="1">

1. Checked the protocol (one 60–80° sweep; walking sideways past an object within 1 m) and re-shot to meet it.
2. Found that videos sent by messenger had been reduced to 720p and replaced them with the originals (3840 × 2160).
3. Chose Set 1 (first 20 s, 71°) and Set 2 from eight takes.
4. Judged before running that Set 1 would succeed and Set 2 would fail from parallax (a homography holds only for pure rotation or a plane).

</div>

{{todo:Add what you read yourself and any error you found.}}

<div class="small" markdown="1">

**References.** Lowe, *IJCV* 2004 · Brown & Lowe, *BMVC* 2002 · Arandjelović & Zisserman, *CVPR* 2012 · Hartley, *PAMI* 1997 · Fischler & Bolles, *CACM* 1981 · Mikolajczyk & Schmid, *IJCV* 2005 (repeatability) · VLFeat SIFT documentation · course lectures 5–7.

</div>
