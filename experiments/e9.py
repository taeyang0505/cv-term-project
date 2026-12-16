"""E9 - parallax: the same pipeline on Set 2 (walking sideways past a near object).

A homography maps one image onto another exactly only for a plane, or for any scene when the
camera only rotates about its centre. Set 2 translates the camera, so points at different depths
move by different amounts (disparity ~ baseline x focal / depth) and no single H fits them all.
Reported for every adjacent pair of Set 2 (and Set 1 for comparison):
  - matches, inliers of the dominant homography H1 (tau = 3 px), inlier ratio
  - a second homography H2 fitted by RANSAC on H1's outliers (a second plane / depth layer)
  - residuals of all matches under H1, and the horizontal displacement of the matches
  - the stitched Set 2 panorama (where it breaks)
"""
import numpy as np

from panorama.pipeline import PipelineConfig, stitch, match_pair, matched_points
from panorama.homography import ransac_homography, transfer_error
from panorama.io_utils import save_rgb
from .common import save_json, save_table, plt, COLORS, clean, draw_matches


def analyse_pair(fa, fb, cfg, seed):
    m = match_pair(fa, fb, cfg)
    pa, pb = matched_points(fa, fb, m)
    r1 = ransac_homography(pa, pb, n_iter=2000, tau=3.0, seed=seed)
    res1 = transfer_error(r1["H"], pa, pb)
    out = ~r1["inliers"]
    r2 = ransac_homography(pa[out], pb[out], n_iter=2000, tau=3.0, seed=seed + 1) if out.sum() >= 8 else None
    in2 = np.zeros(len(pa), bool)
    if r2 is not None and r2["H"] is not None and r2["n_inliers"] >= 15:
        in2[np.nonzero(out)[0][r2["inliers"]]] = True
    return {"pa": pa, "pb": pb, "in1": r1["inliers"], "in2": in2, "res1": res1, "H1": r1["H"],
            "H2": None if r2 is None else r2["H"]}


def run(ctx, log=print):
    cfg = PipelineConfig()
    rows, pairs = [], {}
    for set_name in ("set1_frames", "set2_frames"):
        rgb, gray, files, src = ctx.frames(set_name)
        feats = [ctx.features(f"{set_name}:{i}", g, cfg) for i, g in enumerate(gray)]
        for i in range(len(gray) - 1):
            a = analyse_pair(feats[i], feats[i + 1], cfg, ctx.seed)
            dx = a["pb"][:, 0] - a["pa"][:, 0]
            pairs[(set_name, i)] = (a, dx, rgb[i], rgb[i + 1])
            rows.append({"set": set_name.split("_")[0], "pair": f"{i}-{i + 1}", "matches": len(a["pa"]),
                         "H1 inliers": int(a["in1"].sum()), "H1 inlier ratio": float(a["in1"].mean()),
                         "H2 inliers (on H1 outliers)": int(a["in2"].sum()),
                         "median residual under H1 px": float(np.median(a["res1"])),
                         "% matches with residual > 10 px": 100.0 * float(np.mean(a["res1"] > 10)),
                         "dx spread (p90 - p10) px": float(np.percentile(dx, 90) - np.percentile(dx, 10))})
            log(f"  E9 {set_name} {i}-{i + 1}: {rows[-1]['matches']} matches, H1 ratio {rows[-1]['H1 inlier ratio']:.2f}, "
                f"H2 {rows[-1]['H2 inliers (on H1 outliers)']}")
    cps = ctx.checkpoints("checkpoints_set2.json")
    cp_rows = []
    for (a_, b_), c in cps.items():
        a = pairs[("set2_frames", a_)][0]
        e = transfer_error(a["H1"], c[:, :2], c[:, 2:])
        for k, v in enumerate(e):
            cp_rows.append({"pair": f"{a_}-{b_}", "point": k, "error_px": float(v)})
    # the Set 2 panorama with the normal pipeline
    rgb2, gray2, _, _ = ctx.frames("set2_frames")
    feats2 = [ctx.features(f"set2_frames:{i}", g, cfg) for i, g in enumerate(gray2)]
    res = stitch(rgb2, cfg, feats=feats2, log=lambda *a: None)
    save_rgb(ctx.out("E9", "panorama_set2.jpg"), res["panorama"])
    md = save_table(ctx.out("E9", "table.csv"), rows)
    if cp_rows:
        save_table(ctx.out("E9", "table_checkpoints_set2.csv"), cp_rows)
    save_json(ctx.out("E9", "stats.json"), clean({"pairs": rows, "checkpoints_set2": cp_rows}))
    _figure(ctx, pairs, res)
    return md


def _figure(ctx, pairs, res):
    import cv2
    p = plt()
    key2 = min(k for k in pairs if k[0] == "set2_frames")
    a, dx2, A, B = pairs[key2]
    col = np.where(a["in1"], 0, np.where(a["in2"], 1, 2))
    canvas = draw_matches(A, B, a["pa"][:0], a["pb"][:0])
    W = A.shape[1]
    rng = np.random.default_rng(0)
    sel = rng.choice(len(col), min(250, len(col)), replace=False)
    colours = [(40, 200, 60), (255, 150, 0), (230, 40, 40)]
    for i in sel:
        pa, pb = a["pa"][i], a["pb"][i]
        c = colours[col[i]]
        cv2.line(canvas, (int(pa[0]), int(pa[1])), (int(pb[0]) + W, int(pb[1])), c, 1, cv2.LINE_AA)
        cv2.circle(canvas, (int(pa[0]), int(pa[1])), 3, c, -1)
    cv2.imwrite(ctx.out("E9", "fig_e9_matches.jpg"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    fig, ax = p.subplots(1, 2, figsize=(9.5, 2.8))
    key1 = min(k for k in pairs if k[0] == "set1_frames")
    for k, lab, c in ((key1, "Set 1 (rotation)", COLORS["a"]), (key2, "Set 2 (walking)", COLORS["f"])):
        dx = pairs[k][1]
        ax[0].hist(dx - np.median(dx), bins=80, range=(-250, 250), alpha=0.6, color=c, label=lab)
    ax[0].set_xlabel("horizontal displacement of matches minus median (px)")
    ax[0].set_title("one shift (rotation) vs. many shifts (depth)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].scatter(a["pa"][:, 0], a["pa"][:, 1], c=np.clip(a["res1"], 0, 40), s=4, cmap="inferno_r")
    ax[1].invert_yaxis()
    ax[1].set_aspect("equal")
    ax[1].set_title("Set 2: residual under the dominant H (px, clipped at 40)")
    fig.tight_layout()
    fig.savefig(ctx.out("E9", "fig_e9.png"))
    p.close(fig)
