"""E7 - frame interval: one frame every 5 / 15 / 30 / 60 video frames (extract_frames.py --every N).

All four chains use the same first frame (video frame 0), the same reference m and the same last
frame e: e is the last multiple of 60 in the video and m the multiple of 60 nearest to e / 2,
so every chain contains both (60 is a multiple of 5, 15 and 30). Between m and e a chain has
(e - m) / N links.
  inliers per pair         : RANSAC (tau = 3 px, 2000 iterations, refit) on every adjacent pair
  accumulated error at e   : the chained H_{e <- m} = pair_H[...] ... pair_H[...] applied to five
                             check points marked by hand between frames m and e
                             (data/checkpoints_e7.json, key "m-e" in video frame numbers)
  (the same at frame 0, key "0-m", when those points exist)
  drift vs. direct         : mean distance, over the part of frame m that frame e sees, between the
                             chained H_{e <- m} and a homography estimated directly from m to e
"""
import os

import numpy as np

from panorama.pipeline import PipelineConfig, match_pair, estimate_pair
from panorama.chain import compose
from panorama.homography import transfer_error, apply_homography
from panorama.io_utils import load_checkpoints
from .common import save_json, save_table, plt, COLORS, clean

INTERVALS = [5, 15, 30, 60]


def endpoints(srcs):
    """Common last frame e (multiple of 60) and reference m (multiple of 60 nearest e / 2)."""
    e = max(s for s in srcs if s % 60 == 0)
    m = 60 * int(round(e / 120.0))
    return m, e


def overlap_grid(H, w, h, step=20):
    xs, ys = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
    p = np.c_[xs.ravel(), ys.ravel()].astype(np.float64)
    q = apply_homography(H, p)
    ok = np.isfinite(q).all(1) & (q[:, 0] >= 0) & (q[:, 0] <= w - 1) & (q[:, 1] >= 0) & (q[:, 1] <= h - 1)
    return p[ok]


def run(ctx, log=print):
    missing = [n for n in INTERVALS if not ctx.has(f"set1_every{n}")]
    if missing:
        raise SystemExit(f"E7 needs data/set1_every{missing[0]} (python run.py --prepare)")
    cps = load_checkpoints(ctx.path("checkpoints_e7.json"))
    cfg = PipelineConfig()
    srcs60 = ctx.frames("set1_every60")[3]
    m, e = endpoints(srcs60)
    log(f"  E7 reference = video frame {m}, last frame = video frame {e}")
    rows, per_pair = [], []
    direct = None
    for n in INTERVALS:
        rgb, gray, files, src = ctx.frames(f"set1_every{n}")
        keep = [i for i, s in enumerate(src) if s <= e]
        idx = {src[i]: k for k, i in enumerate(keep)}
        feats = [ctx.features(f"frame:{src[i]}", gray[i], cfg) for i in keep]
        pair_H, inl = [], []
        for k in range(len(keep) - 1):
            mm = match_pair(feats[k], feats[k + 1], cfg)
            r = estimate_pair(feats[k], feats[k + 1], mm, cfg)
            pair_H.append(r["H"])
            inl.append(r["n_inliers"])
            per_pair.append({"every": n, "pair": f"{src[keep[k]]}-{src[keep[k + 1]]}", "matches": len(mm),
                             "inliers": r["n_inliers"]})
        im, ie = idx[m], idx[e]
        H_em = compose(pair_H, im, ie)               # frame m -> frame e through (ie - im) links
        H_m0 = compose(pair_H, 0, im)                # frame 0 -> frame m
        if direct is None:
            mm = match_pair(feats[im], feats[ie], cfg)
            rd = estimate_pair(feats[im], feats[ie], mm, cfg)
            direct = {"H": rd["H"], "matches": len(mm), "inliers": rd["n_inliers"]}
            h, w = gray[keep[im]].shape
            grid = overlap_grid(direct["H"], w, h)
        drift = float(np.mean(np.linalg.norm(apply_homography(H_em, grid) - apply_homography(direct["H"], grid), axis=1)))
        row = {"every": n, "frames used": len(keep), "links m->e": ie - im, "links 0->m": im,
               "inliers/pair mean": float(np.mean(inl)), "inliers/pair min": int(np.min(inl)),
               "drift vs direct m->e px": drift}
        if (m, e) in cps:
            c = cps[(m, e)]
            row["acc. error at last frame px"] = float(transfer_error(H_em, c[:, :2], c[:, 2:]).mean())
        if (0, m) in cps:
            c = cps[(0, m)]
            row["acc. error at first frame px"] = float(transfer_error(H_m0, c[:, :2], c[:, 2:]).mean())
        rows.append(row)
        log(f"  E7 every {n}: {len(keep)} frames, inliers/pair {np.mean(inl):.0f} (min {np.min(inl)}), "
            f"drift {drift:.2f} px" + (f", check-point error {row['acc. error at last frame px']:.2f} px"
                                       if "acc. error at last frame px" in row else ""))
    if (m, e) in cps:
        c = cps[(m, e)]
        direct["checkpoint_err_px"] = float(transfer_error(direct["H"], c[:, :2], c[:, 2:]).mean())
    md = save_table(ctx.out("E7", "table.csv"), rows)
    save_table(ctx.out("E7", "table_per_pair.csv"), per_pair)
    save_json(ctx.out("E7", "stats.json"), clean({"summary": rows, "per_pair": per_pair, "reference_src": m,
                                                   "last_src": e, "direct_m_to_e": {k: v for k, v in direct.items() if k != "H"},
                                                   "checkpoint_keys_needed": [f"{m}-{e}", f"0-{m}"]}))
    _figure(ctx, rows, per_pair, direct)
    return md


def _figure(ctx, rows, per_pair, direct):
    p = plt()
    fig, ax = p.subplots(1, 2, figsize=(8.5, 2.8))
    ns = [r["every"] for r in rows]
    data = [[q["inliers"] for q in per_pair if q["every"] == n] for n in ns]
    ax[0].boxplot(data, labels=[str(n) for n in ns], showfliers=False)
    ax[0].set_xlabel("every N frames")
    ax[0].set_title("inliers per pair")
    x = np.arange(len(ns))
    ax[1].plot(x, [r["drift vs direct m->e px"] for r in rows], "-o", color=COLORS["b"], label="chained vs direct H (px)")
    if all("acc. error at last frame px" in r for r in rows):
        ax[1].plot(x, [r["acc. error at last frame px"] for r in rows], "-s", color=COLORS["f"], label="check points at last frame (px)")
        if "checkpoint_err_px" in direct:
            ax[1].axhline(direct["checkpoint_err_px"], ls="--", color=COLORS["e"], lw=0.8, label="direct H, check points")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([f"{n}\n({r['links m->e']} links)" for n, r in zip(ns, rows)])
    ax[1].set_xlabel("every N frames (links from reference to last frame)")
    ax[1].set_title("accumulated error at the last frame")
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(ctx.out("E7", "fig_e7.png"))
    p.close(fig)
