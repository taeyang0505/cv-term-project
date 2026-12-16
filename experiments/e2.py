"""E2 - ratio test: off / 0.6 / 0.75 / 0.9 on every adjacent pair of Set 1.

For each setting: number of matches, inliers of a long RANSAC run (2000 iterations, tau = 3 px,
refit), inlier ratio w = inliers / matches, and the RANSAC iterations needed,
N = log(1 - 0.99) / log(1 - w^4). The empirical counterpart is measured over 10 seeds: the
first iteration whose sample already explained 90 % of the final inliers, and the number of
iterations an adaptive RANSAC (stop when N(w_best) is reached) actually ran.
"""
import numpy as np

from panorama.pipeline import PipelineConfig, matched_points
from panorama.matching import match_descriptors
from panorama.homography import ransac_homography, iterations_needed, transfer_error, first_iteration_reaching
from .common import save_json, save_table, plt, COLORS, clean

RATIOS = [None, 0.6, 0.75, 0.9]
SEEDS = range(10)


def run(ctx, log=print):
    rgb, gray, files, src = ctx.frames("set1_frames")
    cps = ctx.checkpoints("checkpoints_set1.json")
    cfg = PipelineConfig()
    feats = [ctx.features(f"set1:{i}", g, cfg) for i, g in enumerate(gray)]
    rows = []
    for r in RATIOS:
        for i in range(len(gray) - 1):
            fa, fb = feats[i], feats[i + 1]
            m, _ = match_descriptors(fa[1], fb[1], ratio=r)
            pa, pb = matched_points(fa, fb, m)
            long = ransac_homography(pa, pb, n_iter=2000, tau=3.0, seed=ctx.seed)
            w = long["n_inliers"] / max(1, len(m))
            best_iters, adapt = [], []
            for s in SEEDS:
                rr = ransac_homography(pa, pb, n_iter=2000, tau=3.0, seed=100 + s, refit=False)
                # first iteration whose sample already explained 90 % of the inliers of the long run
                fi = first_iteration_reaching(rr["history"], 0.9 * long["n_inliers"])
                best_iters.append(fi if fi is not None else 2000)
                ra = ransac_homography(pa, pb, n_iter=100000, tau=3.0, seed=100 + s, refit=False, adaptive=True)
                adapt.append(ra["iters_run"])
            cp = None
            if (i, i + 1) in cps and long["H"] is not None:
                cp = float(transfer_error(long["H"], cps[(i, i + 1)][:, :2], cps[(i, i + 1)][:, 2:]).mean())
            rows.append({"ratio": "off" if r is None else r, "pair": f"{i}-{i + 1}", "matches": len(m),
                         "inliers": long["n_inliers"], "inlier_ratio": w,
                         "N_needed_99": iterations_needed(w), "iter_to_90pct_mean": float(np.mean(best_iters)),
                         "iter_to_90pct_max": int(np.max(best_iters)), "adaptive_iters_mean": float(np.mean(adapt)),
                         "checkpoint_err_px": cp})
            log(f"  E2 ratio {rows[-1]['ratio']} pair {i}-{i + 1}: {len(m)} matches, w={w:.3f}, "
                f"N99={rows[-1]['N_needed_99']:.1f}, adaptive {np.mean(adapt):.1f}")
    summary = []
    for r in RATIOS:
        rr = [x for x in rows if x["ratio"] == ("off" if r is None else r)]
        summary.append({"ratio": "off" if r is None else r,
                        "matches (mean/pair)": np.mean([x["matches"] for x in rr]),
                        "inliers (mean/pair)": np.mean([x["inliers"] for x in rr]),
                        "inlier ratio (mean)": np.mean([x["inlier_ratio"] for x in rr]),
                        "N needed, p=0.99 (worst pair)": max(x["N_needed_99"] for x in rr),
                        "adaptive iters (mean)": np.mean([x["adaptive_iters_mean"] for x in rr]),
                        "iters to 90% of inliers (mean)": np.mean([x["iter_to_90pct_mean"] for x in rr]),
                        "iters to 90% (worst run)": max(x["iter_to_90pct_max"] for x in rr),
                        "check-point err px": (np.mean([x["checkpoint_err_px"] for x in rr if x["checkpoint_err_px"] is not None])
                                               if any(x["checkpoint_err_px"] is not None for x in rr) else None)})
    md = save_table(ctx.out("E2", "table.csv"), summary)
    save_table(ctx.out("E2", "table_per_pair.csv"), rows)
    save_json(ctx.out("E2", "stats.json"), clean({"per_pair": rows, "summary": summary, "tau": 3.0}))
    _figure(ctx, summary)
    return md


def _figure(ctx, summary):
    p = plt()
    labels = [str(s["ratio"]) for s in summary]
    x = np.arange(len(labels))
    fig, ax = p.subplots(1, 3, figsize=(10, 2.7))
    ax[0].bar(x - 0.2, [s["matches (mean/pair)"] for s in summary], 0.4, label="matches", color=COLORS["e"])
    ax[0].bar(x + 0.2, [s["inliers (mean/pair)"] for s in summary], 0.4, label="inliers", color=COLORS["a"])
    ax[0].set_title("matches and inliers per pair")
    ax[0].legend(frameon=False)
    ax[1].plot(x, [s["inlier ratio (mean)"] for s in summary], "-o", color=COLORS["a"])
    ax[1].set_ylim(0, 1.05)
    ax[1].set_title("inlier ratio w")
    ax[2].semilogy(x, [s["N needed, p=0.99 (worst pair)"] for s in summary], "-o", color=COLORS["f"], label="N(w), p = 0.99")
    ax[2].semilogy(x, [s["adaptive iters (mean)"] for s in summary], "-s", color=COLORS["b"], label="adaptive RANSAC")
    ax[2].semilogy(x, [max(1, s["iters to 90% of inliers (mean)"]) for s in summary], "-^", color=COLORS["c"], label="iters to 90 % of inliers")
    ax[2].set_title("RANSAC iterations")
    ax[2].legend(frameon=False, fontsize=7)
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(labels)
        a.set_xlabel("ratio threshold")
    fig.tight_layout()
    fig.savefig(ctx.out("E2", "fig_e2.png"))
    p.close(fig)
