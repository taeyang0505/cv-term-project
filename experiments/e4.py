"""E4 - RANSAC: 20 / 100 / 500 iterations x tau = 1 / 3 / 10 px, 10 runs each (seeds 0-9).

Reported per setting and pair: inliers of the best 4-point sample at its own tau (what RANSAC
maximises), the same model's inliers counted at a common 3 px (comparable across tau), their
mean and variance over the 10 runs, and the check-point error of the refitted homography.
"""
import numpy as np

from panorama.pipeline import PipelineConfig, matched_points
from panorama.matching import match_descriptors
from panorama.homography import ransac_homography, transfer_error
from .common import save_json, save_table, plt, COLORS, clean

ITERS = [20, 100, 500]
TAUS = [1.0, 3.0, 10.0]
RUNS = 10


def run(ctx, log=print):
    rgb, gray, files, src = ctx.frames("set1_frames")
    cps = ctx.checkpoints("checkpoints_set1.json")
    cfg = PipelineConfig()
    feats = [ctx.features(f"set1:{i}", g, cfg) for i, g in enumerate(gray)]
    rows = []
    for i in range(len(gray) - 1):
        m, _ = match_descriptors(feats[i][1], feats[i + 1][1], ratio=cfg.ratio)
        pa, pb = matched_points(feats[i], feats[i + 1], m)
        c = cps.get((i, i + 1))
        for it in ITERS:
            for tau in TAUS:
                own, at3, cp, cp4, fails = [], [], [], [], 0
                for s in range(RUNS):
                    r = ransac_homography(pa, pb, n_iter=it, tau=tau, seed=ctx.seed + 1000 * s + 7, refit=True)
                    if r["H4"] is None:
                        fails += 1
                        continue
                    own.append(int(r["inliers4"].sum()))
                    at3.append(int((transfer_error(r["H4"], pa, pb) < 3.0).sum()))
                    if c is not None:
                        cp.append(float(transfer_error(r["H"], c[:, :2], c[:, 2:]).mean()))
                        cp4.append(float(transfer_error(r["H4"], c[:, :2], c[:, 2:]).mean()))
                rows.append({"pair": f"{i}-{i + 1}", "iters": it, "tau": tau, "matches": len(m),
                             "inliers_mean": np.mean(own), "inliers_var": np.var(own), "inliers_std": np.std(own),
                             "inliers_at3px_mean": np.mean(at3), "inliers_at3px_std": np.std(at3),
                             "cp_err_refit_mean": np.mean(cp) if cp else None, "cp_err_refit_std": np.std(cp) if cp else None,
                             "cp_err_4pt_mean": np.mean(cp4) if cp4 else None, "cp_err_4pt_std": np.std(cp4) if cp4 else None,
                             "failed_runs": fails})
        log(f"  E4 pair {i}-{i + 1} done ({len(m)} matches)")
    summary = []
    for it in ITERS:
        for tau in TAUS:
            rr = [r for r in rows if r["iters"] == it and r["tau"] == tau]
            has_cp = [r for r in rr if r["cp_err_refit_mean"] is not None]
            summary.append({"iters": it, "tau": tau,
                            "inliers (own tau)": np.mean([r["inliers_mean"] for r in rr]),
                            "variance over runs": np.mean([r["inliers_var"] for r in rr]),
                            "std over runs": np.mean([r["inliers_std"] for r in rr]),
                            "inliers @3px": np.mean([r["inliers_at3px_mean"] for r in rr]),
                            "std @3px": np.mean([r["inliers_at3px_std"] for r in rr]),
                            "cp err refit px": np.mean([r["cp_err_refit_mean"] for r in has_cp]) if has_cp else None,
                            "cp err refit std": np.mean([r["cp_err_refit_std"] for r in has_cp]) if has_cp else None,
                            "cp err 4pt px": np.mean([r["cp_err_4pt_mean"] for r in has_cp]) if has_cp else None})
    md = save_table(ctx.out("E4", "table.csv"), summary)
    save_table(ctx.out("E4", "table_per_pair.csv"), rows)
    save_json(ctx.out("E4", "stats.json"), clean({"per_pair": rows, "summary": summary, "runs": RUNS}))
    _figure(ctx, summary)
    return md


def _figure(ctx, summary):
    p = plt()
    fig, ax = p.subplots(1, 3, figsize=(10.5, 2.8))
    for k, (key, sd, title) in enumerate([("inliers (own tau)", "std over runs", "inliers at own tau"),
                                          ("inliers @3px", "std @3px", "same models, inliers at 3 px"),
                                          ("cp err refit px", "cp err refit std", "check-point error after refit (px)")]):
        for j, tau in enumerate(TAUS):
            rr = [s for s in summary if s["tau"] == tau]
            y = [s[key] if s[key] is not None else np.nan for s in rr]
            e = [s[sd] if s[sd] is not None else 0 for s in rr]
            ax[k].errorbar(np.arange(len(ITERS)) + (j - 1) * 0.08, y, yerr=e, fmt="-o", ms=3, capsize=2,
                           color=[COLORS["a"], COLORS["b"], COLORS["f"]][j], label=f"tau = {tau:g} px")
        ax[k].set_xticks(np.arange(len(ITERS)))
        ax[k].set_xticklabels([str(i) for i in ITERS])
        ax[k].set_xlabel("iterations")
        ax[k].set_title(title)
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(ctx.out("E4", "fig_e4.png"))
    p.close(fig)
