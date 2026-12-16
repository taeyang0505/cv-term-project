"""E3 - homography: the 4-point RANSAC model vs. refitting on all inliers, with and without
coordinate normalisation. Score: mean reprojection error of the five hand-marked check points
of every adjacent pair (checkpoints_set1.json), over 10 RANSAC seeds.

Without normalisation RANSAC itself also runs on raw pixel coordinates (its 4-point fits use
the same DLT), so "no normalisation" changes both the sample fits and the refit.
"""
import numpy as np

from panorama.pipeline import PipelineConfig, matched_points
from panorama.matching import match_descriptors
from panorama.homography import (ransac_homography, transfer_error, build_A, normalization_matrix,
                                 apply_homography, fit_homography)
from .common import save_json, save_table, plt, COLORS, clean

SEEDS = range(10)
OFFSETS = [0, 1e3, 1e4, 1e5]          # shift of the pixel origin for the conditioning sweep
CONFIGS = [("4-point, raw", False, "H4"), ("4-point, normalised", True, "H4"),
           ("refit, raw", False, "H"), ("refit, normalised", True, "H")]


def column_scales(p, q):
    """Norms of the 9 columns of A: what pixel coordinates in the hundreds do to A."""
    return np.linalg.norm(build_A(p, q), axis=0)


def run(ctx, log=print):
    rgb, gray, files, src = ctx.frames("set1_frames")
    cps = ctx.checkpoints("checkpoints_set1.json")
    if not cps:
        raise SystemExit("E3 needs data/checkpoints_set1.json (python tools/checkpoint_tool.py data/set1_frames)")
    cfg = PipelineConfig()
    feats = [ctx.features(f"set1:{i}", g, cfg) for i, g in enumerate(gray)]
    rows, per_point, cond, sweep = [], [], [], []
    for i in range(len(gray) - 1):
        if (i, i + 1) not in cps:
            continue
        c = cps[(i, i + 1)]
        m, _ = match_descriptors(feats[i][1], feats[i + 1][1], ratio=cfg.ratio)
        pa, pb = matched_points(feats[i], feats[i + 1], m)
        A_raw = build_A(pa, pb)
        T1, T2 = normalization_matrix(pa), normalization_matrix(pb)
        A_n = build_A(apply_homography(T1, pa), apply_homography(T2, pb))
        sv_raw = np.linalg.svd(A_raw, compute_uv=False)
        sv_n = np.linalg.svd(A_n, compute_uv=False)
        cond.append({"pair": f"{i}-{i + 1}", "matches": len(m),
                     "col_norm_min_raw": float(column_scales(pa, pb).min()),
                     "col_norm_max_raw": float(column_scales(pa, pb).max()),
                     "cond_A_raw": float(sv_raw[0] / sv_raw[-2]), "cond_A_normalised": float(sv_n[0] / sv_n[-2]),
                     "cond_AtA_raw": float((sv_raw[0] / sv_raw[-2]) ** 2)})
        # conditioning sweep: the same inliers, coordinates shifted by D (a far-away origin makes the
        # columns of A even more unequal); fit raw / normalised, shift back, score on the check points
        ref = ransac_homography(pa, pb, n_iter=2000, tau=3.0, seed=ctx.seed, normalize=True, refit=True)
        P, Q = pa[ref["inliers"]], pb[ref["inliers"]]
        for D in OFFSETS:
            Sh = np.array([[1, 0, D], [0, 1, D], [0, 0, 1.0]])
            for norm, solver in ((False, "eig"), (False, "svd"), (True, "eig")):
                Hs = fit_homography(P + D, Q + D, normalize=norm, solver=solver)
                if Hs is None:
                    err = float("inf")
                else:
                    H = np.linalg.inv(Sh) @ Hs @ Sh
                    err = float(transfer_error(H, c[:, :2], c[:, 2:]).mean())
                sv = np.linalg.svd(build_A(P + D, Q + D), compute_uv=False)
                sweep.append({"pair": f"{i}-{i + 1}", "offset_px": D, "normalised": norm, "solver": solver,
                              "checkpoint_err_px": err, "cond_A_raw": float(sv[0] / sv[-2])})
        for name, norm, which in CONFIGS:
            errs, inl = [], []
            for s in SEEDS:
                r = ransac_homography(pa, pb, n_iter=2000, tau=3.0, seed=ctx.seed + s, normalize=norm, refit=True)
                H = r[which]
                e = transfer_error(H, c[:, :2], c[:, 2:])
                errs.append(e)
                inl.append(r["n_inliers"] if which == "H" else int(r["inliers4"].sum()))
            errs = np.array(errs)                          # (seeds, 5)
            rows.append({"pair": f"{i}-{i + 1}", "model": name, "mean_err_px": float(errs.mean()),
                         "std_over_seeds_px": float(errs.mean(axis=1).std()), "max_err_px": float(errs.max()),
                         "inliers_mean": float(np.mean(inl))})
            per_point.append({"pair": f"{i}-{i + 1}", "model": name, "err_per_point_mean_over_seeds": errs.mean(axis=0)})
        log(f"  E3 pair {i}-{i + 1}: " + ", ".join(f"{r['model']} {r['mean_err_px']:.2f}" for r in rows[-4:]))
    summary = []
    for name, _, _ in CONFIGS:
        rr = [r for r in rows if r["model"] == name]
        summary.append({"model": name, "mean_err_px (all pairs)": np.mean([r["mean_err_px"] for r in rr]),
                        "std over seeds px (mean)": np.mean([r["std_over_seeds_px"] for r in rr]),
                        "worst pair err px": max(r["mean_err_px"] for r in rr)})
    md = save_table(ctx.out("E3", "table.csv"), summary)
    save_table(ctx.out("E3", "table_per_pair.csv"), rows)
    save_table(ctx.out("E3", "table_conditioning.csv"), cond)
    sweep_summary = []
    for D in OFFSETS:
        for norm, solver in ((False, "eig"), (False, "svd"), (True, "eig")):
            rr = [r for r in sweep if r["offset_px"] == D and r["normalised"] == norm and r["solver"] == solver]
            sweep_summary.append({"origin offset px": D, "DLT": ("normalised" if norm else "raw") + f" ({solver})",
                                  "check-point err px": np.mean([r["checkpoint_err_px"] for r in rr]),
                                  "cond(A) raw": np.mean([r["cond_A_raw"] for r in rr])})
    md_sweep = save_table(ctx.out("E3", "table_offset_sweep.csv"), sweep_summary)
    save_json(ctx.out("E3", "stats.json"), clean({"per_pair": rows, "summary": summary, "conditioning": cond,
                                                   "per_point": per_point, "seeds": list(SEEDS),
                                                   "offset_sweep": sweep, "offset_sweep_summary": sweep_summary}))
    _figure(ctx, rows, summary, sweep_summary)
    return md + "\n" + md_sweep


def _figure(ctx, rows, summary, sweep_summary):
    p = plt()
    pairs = sorted(set(r["pair"] for r in rows), key=lambda s: int(s.split("-")[0]))
    fig, ax = p.subplots(1, 3, figsize=(12, 2.8), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    x = np.arange(len(pairs))
    cols = [COLORS["e"], COLORS["b"], COLORS["a"], COLORS["c"]]
    for j, (name, _, _) in enumerate(CONFIGS):
        v = [next(r for r in rows if r["pair"] == pp and r["model"] == name) for pp in pairs]
        ax[0].bar(x + (j - 1.5) * 0.2, [r["mean_err_px"] for r in v], 0.2,
                  yerr=[r["std_over_seeds_px"] for r in v], capsize=2, color=cols[j], label=name)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(pairs)
    ax[0].set_xlabel("frame pair")
    ax[0].set_ylabel("check-point error (px)")
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("per pair (mean +- std over 10 seeds)")
    ax[1].bar(np.arange(4), [s["mean_err_px (all pairs)"] for s in summary], color=cols)
    ax[1].set_xticks(np.arange(4))
    ax[1].set_xticklabels([s["model"].replace(", ", "\n") for s in summary], fontsize=8)
    ax[1].set_title("all pairs")
    for lab, col in (("raw (eig)", COLORS["f"]), ("raw (svd)", COLORS["b"]), ("normalised (eig)", COLORS["c"])):
        rr = [r for r in sweep_summary if r["DLT"] == lab]
        ax[2].loglog([max(r["origin offset px"], 10) for r in rr], [max(r["check-point err px"], 1e-2) if np.isfinite(r["check-point err px"]) else 1e4 for r in rr],
                     "-o", ms=3, color=col, label=lab)
    ax[2].set_xlabel("origin offset D (px), 10 = none")
    ax[2].set_ylabel("check-point error (px)")
    ax[2].set_title("refit with coordinates + D")
    ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(ctx.out("E3", "fig_e3.png"))
    p.close(fig)
