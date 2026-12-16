<!--
AI 사용 기록 — PDF 4장: "무엇을 물었는지, 무엇을 그대로 두고 무엇을 바꿨는지와 그 이유, AI 출력에서 찾은 오류 최소 1개".
아래 1–3은 사실대로 채워 둔 초안이에요. 4번(본인이 직접 검토하며 찾은 것)은 꼭 본인이 써야 해요.
"이 프로젝트는 코드를 친 사람이 아니라 결과를 이해한 사람을 평가한다"(PDF) — 제출 전에 코드 각 단계를 설명할 수 있어야 해요.
이 주석은 보고서 PDF에 들어가지 않아요.
-->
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
| `data/checkpoints_set1.json`, `data/checkpoints_e7.json` | the AI picked the spots by eye and refined them with local patch correlation (no pipeline step); see LOG.md 2026-12-16 | accepted; we did not click them ourselves |
| `predictions.md` | written by the AI from the lectures and a synthetic dry run | we read them and accepted them unchanged on 2026-12-16, before running on our own videos |
| `LOG.md`, report text | drafts | **to be rewritten in our own words** before submission |
| `촬영_체크리스트.md` (shooting checklist) | complete | — |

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

## 4. What we did and decided ourselves

The AI wrote code and drafts; the data and the decisions were ours.

1. **We questioned the task first (12-13).** After our first take (IMG_7906/7907) we asked why 60–80° is needed and what "walking sideways past an object within 1 m" tests. We had a Set 1 example built from our own take before filming again.
2. **We chose the place.** When we changed location we picked the Inha campus garden: a building far away, a tree and tables close by.
3. **We found and fixed a quality problem.** Videos sent by messenger (IMG_7960, 7971, 7972) arrived at 720p; we checked the camera format screen and re-sent the originals by AirDrop to keep 3840 × 2160.
4. **We filmed more than ten takes over two days and chose among them.** On the night of 12-14 we filmed three Set 1 candidates (IMG_7973–7975), chose 7973 and decided to keep its first 20 s (98° → 71°); 7974 and 7975 (107°, 112°) were kept as spares.
5. **We understood what Set 2 is for.** We asked whether it may break, confirmed that it is meant to show the homography assumption failing, and chose IMG_7972.
6. **Our view on the predictions.** We judged that Set 1 would succeed and Set 2 would fail, and that the rest follows from the lectures (the homography assumption, the RANSAC iteration formula). On that basis we let the AI draft the sentences and accepted them unchanged before running.
7. **We recorded the capture settings truthfully.** We did not remember locking exposure or focus, so we wrote "not locked".
8. **We checked the results ourselves.** We opened the check-point tool to see where the points go (the final points were marked by the AI) and inspected the final Set 1 panorama (4721 × 1839).
9. **We chose the deliverables.** A report in English and in Korean, and code and data in a public GitHub repository.

## 5. Our own review (to be completed by us)

<!-- 직접 검토하면서 찾은 것을 적으세요. 예: 강의 슬라이드와 다른 설명, 틀린 수치, 내 영상에서 안 맞는 가정 등. -->

- What we read line by line, and what we changed after reading it.
- At least one error we found ourselves in the AI's output, with how we found it.
- What we kept unchanged, and why we trust it (for example: "the cross-check shows our DLT agrees with OpenCV within 0.1 px").
