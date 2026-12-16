# Record of AI use

**Tool:** Claude Code (model Claude Opus 5.5, Anthropic), used in the Claude desktop app, from 2026-12-10.

## 1. What we asked

1. Read the assignment PDF to the end and summarise the requirements in Korean.
2. Do we need to film our own videos? If yes, give a shooting checklist for each set: resolution, fps, orientation, rotation speed and angle, where to shoot.
3. Implement the pipeline and the experiments, and prepare the report, in this repository.
4. Follow-up requests during the work: a tool to mark the check points by hand; a cross-check against OpenCV; a report builder.

## 2. What the AI produced

| Part | Produced by the AI | Checked by |
|---|---|---|
| `panorama/` (all pipeline steps) | first version of every function | unit checks against OpenCV (`tools/crosscheck.py`); synthetic video with known rotations (`tools/make_synthetic.py`) |
| `experiments/e1a.py` … `e9.py`, `run.py` | first version | a full dry run on the synthetic video; every number traced to `stats.json` |
| `tools/checkpoint_tool.py` | complete | tested in a browser with known points: saved coordinates within 0.06 px of the truth |
| `data/checkpoints_set1.json`, `data/checkpoints_e7.json` | candidate spots, drawn on the frame pairs as a guide; see LOG.md 2026-12-16 | we clicked all 25 points ourselves in `tools/checkpoint_tool.py`; the experiments were run again on them |
| `predictions.md` | written by the AI from the lectures and a synthetic dry run | we read them and accepted them unchanged on 2026-12-16, before running on our own videos |
| `LOG.md` | drafts of each entry | checked against the code, the result tables and the session history; wrong statements corrected (see 3.4) |
| Report text | drafts from my instructions | edited by me; every number checked against `results/` |
| Shooting checklist | complete | used for the re-shoot |

## 3. Errors in the AI's output that were found and fixed

Each of these was produced by the AI and caught by a check, not by trust:

1. **A repeatability formula that measured key-point counts (E1a).**
   - The first version divided by all of the original's key-points that land in the copy, so the score dropped with the copy's size for both detectors.
   - Caught because SIFT scored half of Harris while having about 60–290× more correct matches.
   - Replaced by the standard definition. See `LOG.md`.
2. **A meaningless "iterations needed" (E2).**
   - The reported iteration came out near 1000 for every ratio, because of a tie-break inside RANSAC.
   - Caught because a ratio of 0.6 (w ≈ 1) cannot need 1000 iterations.
3. **A check-point consistency test that flagged correct clicks.**
   - The AI proposed a leave-one-out test: fit four points, test the fifth.
   - Our simulation showed that it reports about 10 px on correct clicks and cannot locate a real mistake.
   - Replaced by zoomed crops for checking by eye.
4. **Invented or wrong statements in the log.**
   - The first draft of `LOG.md` described the repeatability bug with a denominator that was not the one in the code, and an E8 symptom that had not been observed.
   - It also claimed that the fixed formula made the repeatability ranking "agree with the correct matches". The table shows that it does not: Harris still scores higher at 1.5× and 2×.
   - Caught by comparing the draft with the code, the result tables and the session history, then corrected.
   - Lesson: AI-written accounts of "what happened" must be checked against the record.
5. **A crash in the first `tools/crosscheck.py`.** It used the return value of `chain()` as a list of homographies instead of a (list, reference) pair.

## 4. What we did ourselves

1. Checked the protocol (one 60–80° sweep; walking sideways past an object within 1 m) and re-shot to meet it.
2. Found that videos sent by messenger had been reduced to 720p and replaced them with the originals (3840 × 2160).
3. Chose Set 1 (first 20 s, 71°) and Set 2 from eight takes.
4. Judged before running that Set 1 would succeed and Set 2 would fail from parallax (a homography holds only for pure rotation or a plane).
5. Marked all 25 check points by hand in `tools/checkpoint_tool.py` (Set 1: 3 pairs × 5, E7: 2 pairs × 5).
