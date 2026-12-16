"""E1a - detector: our Harris (fixed scale) vs our SIFT detector, both with our SIFT descriptor.

Pairs: (1) every adjacent pair of Set 1, (2) the middle frame vs. its copies downscaled by
1.5x, 2x and 3x (test_pairs.py knows the exact transform). For the adjacent pairs the true
transform is unknown, so a reference homography H_ref is estimated from the union of both
detectors' matches (RANSAC with tau = 1.5 px, then refit on all inliers); a match is correct
when ||H_ref p - p'|| < 2 px, the same tolerance as test_pairs.correct_matches. The check points
(hand-marked, independent of any detector) measure how good H_ref itself is.
To keep the comparison fair, Harris keeps as many corners per image as SIFT finds key-point
locations on that image.
"""
import numpy as np

from panorama.pipeline import PipelineConfig, FINAL_SIFT, detect_describe
from panorama.matching import match_descriptors
from panorama.homography import ransac_homography, transfer_error, apply_homography
from test_pairs import downscaled_copy, correct_matches, FACTORS
from .common import save_json, save_table, plt, COLORS, draw_matches, clean

TOL = 2.0
RATIO = 0.75


def _u8(g):
    return np.clip(g * 255 + 0.5, 0, 255).astype(np.uint8)


def _n_locations(kp):
    return len(np.unique(np.round(np.c_[kp["x"], kp["y"], kp["sigma"]], 2), axis=0))


def feats_pair(gray_a, gray_b):
    """SIFT on both, then Harris with the same per-image budget."""
    s_cfg = PipelineConfig(detector="sift", sift=FINAL_SIFT, max_kp=0)
    sa, sb = detect_describe(gray_a, s_cfg), detect_describe(gray_b, s_cfg)
    ha = detect_describe(gray_a, PipelineConfig(detector="harris", sift=FINAL_SIFT, max_kp=_n_locations(sa[0])))
    hb = detect_describe(gray_b, PipelineConfig(detector="harris", sift=FINAL_SIFT, max_kp=_n_locations(sb[0])))
    return {"Harris": (ha, hb), "SIFT": (sa, sb)}


def xy(kp):
    return np.c_[kp["x"], kp["y"]].astype(np.float64)


def repeatability(kpa, kpb, T, shape_a, shape_b, tol=TOL):
    """Detector repeatability (Mikolajczyk & Schmid style, position only): key-points of A and B
    inside the common region that have a partner within tol after mapping A by T, divided by
    min(#A in common region, #B in common region)."""
    pa = apply_homography(T, np.unique(np.round(xy(kpa), 1), axis=0))
    pb = np.unique(np.round(xy(kpb), 1), axis=0)
    h, w = shape_b
    pa = pa[(pa[:, 0] >= 0) & (pa[:, 0] <= w - 1) & (pa[:, 1] >= 0) & (pa[:, 1] <= h - 1)]
    back = apply_homography(np.linalg.inv(T), pb)
    ha, wa = shape_a
    pb = pb[(back[:, 0] >= 0) & (back[:, 0] <= wa - 1) & (back[:, 1] >= 0) & (back[:, 1] <= ha - 1)]
    if len(pa) == 0 or len(pb) == 0:
        return 0.0
    hit_a = np.zeros(len(pa), bool)
    hit_b = np.zeros(len(pb), bool)
    for i in range(0, len(pa), 2000):
        d = np.linalg.norm(pa[i:i + 2000, None] - pb[None], axis=2) < tol
        hit_a[i:i + 2000] = d.any(axis=1)
        hit_b |= d.any(axis=0)
    return min(hit_a.sum(), hit_b.sum()) / min(len(pa), len(pb))


def run(ctx, log=print):
    rgb, gray, files, src = ctx.frames("set1_frames")
    cps = ctx.checkpoints("checkpoints_set1.json")
    rows, examples = [], {}
    # ---------------- adjacent pairs ----------------
    for i in range(len(gray) - 1):
        F = feats_pair(gray[i], gray[i + 1])
        allm = {}
        for name, (fa, fb) in F.items():
            m, _ = match_descriptors(fa[1], fb[1], ratio=RATIO)
            allm[name] = (m, xy(fa[0])[m[:, 0]], xy(fb[0])[m[:, 1]])
        P = np.concatenate([v[1] for v in allm.values()])
        Q = np.concatenate([v[2] for v in allm.values()])
        ref = ransac_homography(P, Q, n_iter=5000, tau=1.5, seed=ctx.seed)
        Href = ref["H"]
        cp_err = None
        if (i, i + 1) in cps:
            cp_err = float(transfer_error(Href, cps[(i, i + 1)][:, :2], cps[(i, i + 1)][:, 2:]).mean())
        for name, (fa, fb) in F.items():
            m, pa, pb = allm[name]
            ok = transfer_error(Href, pa, pb) < TOL
            rows.append({"test": f"adjacent {i}-{i + 1}", "detector": name, "kp_a": len(fa[1]), "kp_b": len(fb[1]),
                         "repeatability": repeatability(fa[0], fb[0], Href, gray[i].shape, gray[i + 1].shape),
                         "matches": len(m), "correct": int(ok.sum()), "precision": float(ok.mean()) if len(ok) else 0.0,
                         "H_ref_checkpoint_err_px": cp_err})
        log(f"  E1a adjacent {i}-{i + 1}: " + ", ".join(f"{r['detector']} {r['correct']}/{r['matches']}" for r in rows[-2:]))
    # ---------------- downscaled copies ----------------
    mid = len(gray) // 2
    g8 = _u8(gray[mid])
    for f in FACTORS:
        small, T = downscaled_copy(g8, f)
        F = feats_pair(gray[mid], small.astype(np.float32) / 255.0)
        for name, (fa, fb) in F.items():
            m, _ = match_descriptors(fa[1], fb[1], ratio=RATIO)
            ok = correct_matches(xy(fa[0]), xy(fb[0]), m, T)
            rows.append({"test": f"downscaled {f}x", "detector": name, "kp_a": len(fa[1]), "kp_b": len(fb[1]),
                         "repeatability": repeatability(fa[0], fb[0], T, gray[mid].shape, small.shape),
                         "matches": len(m), "correct": int(ok.sum()), "precision": float(ok.mean()) if len(ok) else 0.0,
                         "H_ref_checkpoint_err_px": None})
            if f == 2.0:
                examples[name] = (gray[mid], small.astype(np.float32) / 255, xy(fa[0])[m[:, 0]], xy(fb[0])[m[:, 1]], ok)
        log(f"  E1a downscaled {f}x: " + ", ".join(f"{r['detector']} {r['correct']}/{r['matches']}" for r in rows[-2:]))
    cols = ["test", "detector", "kp_a", "kp_b", "repeatability", "matches", "correct", "precision", "H_ref_checkpoint_err_px"]
    md = save_table(ctx.out("E1a", "table.csv"), rows, cols)
    save_json(ctx.out("E1a", "stats.json"), clean({"rows": rows, "tolerance_px": TOL, "ratio": RATIO,
                                                    "middle_frame": mid, "descriptor": FINAL_SIFT.as_dict()}))
    _figure(ctx, rows, examples)
    return md


def _figure(ctx, rows, examples):
    p = plt()
    tests = []
    for r in rows:
        t = "adjacent (mean)" if r["test"].startswith("adjacent") else r["test"]
        if t not in tests:
            tests.append(t)

    def agg(det, key):
        out = []
        for t in tests:
            v = [r[key] for r in rows if r["detector"] == det and
                 (r["test"].startswith("adjacent") if t == "adjacent (mean)" else r["test"] == t)]
            out.append(np.mean(v) if v else 0)
        return np.array(out)

    fig, ax = p.subplots(1, 3, figsize=(10, 2.8))
    x = np.arange(len(tests))
    for k, (key, title) in enumerate([("correct", "correct matches"), ("precision", "precision"),
                                      ("repeatability", "repeatability (detector only)")]):
        for j, det in enumerate(["Harris", "SIFT"]):
            ax[k].bar(x + (j - 0.5) * 0.38, agg(det, key), 0.38, label=det, color=COLORS["ab"[j]])
        ax[k].set_xticks(x)
        ax[k].set_xticklabels(tests, rotation=20, ha="right")
        ax[k].set_title(title)
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ctx.out("E1a", "fig_e1a_bars.png"))
    p.close(fig)
    if examples:
        import cv2
        ims = []
        for det in ("Harris", "SIFT"):
            if det in examples:
                a, b, pa, pb, ok = examples[det]
                im = draw_matches(a, b, pa, pb, ok, max_lines=120)
                cv2.putText(im, f"{det}: {int(ok.sum())} correct / {len(ok)} matches (2x downscaled)", (15, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 0), 2, cv2.LINE_AA)
                ims.append(im)
        cv2.imwrite(ctx.out("E1a", "fig_e1a_matches_2x.jpg"),
                    cv2.cvtColor(np.concatenate(ims, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
