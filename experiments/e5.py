"""E5 - warping: forward vs. inverse, nearest vs. bilinear. Score: number of holes.

All frames of Set 1 are warped with the final homographies (middle reference). A hole is a canvas
pixel inside a frame's footprint (its pre-image lies inside the frame) that received no value.
For each frame the local area stretch |det J| of the homography at the frame centre is also given:
forward warping leaves holes where one source pixel has to cover more than one canvas pixel.
"""
import numpy as np

from panorama.pipeline import PipelineConfig, stitch
from panorama.warp import canvas_layout, forward_warp, inverse_warp
from .common import save_json, save_table, plt, COLORS, clean, Timer

METHODS = [("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear")]


def local_stretch(H, x, y):
    """|det| of the Jacobian of the homography at (x, y): area of one source pixel on the canvas."""
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    u = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w
    v = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    J = np.array([[(H[0, 0] - u * H[2, 0]) / w, (H[0, 1] - u * H[2, 1]) / w],
                  [(H[1, 0] - v * H[2, 0]) / w, (H[1, 1] - v * H[2, 1]) / w]])
    return abs(np.linalg.det(J))


def run(ctx, log=print):
    rgb, gray, files, src = ctx.frames("set1_frames")
    cfg = PipelineConfig()
    feats = [ctx.features(f"set1:{i}", g, cfg) for i, g in enumerate(gray)]
    res = stitch(rgb, cfg, feats=feats, log=lambda *a: None)
    lay = canvas_layout(res["Hs"], [(f.shape[1], f.shape[0]) for f in rgb])
    T, W, Hh = lay["T"], lay["width"], lay["height"]
    rows, crops = [], {}
    worst = int(np.argmax([local_stretch(T @ H, f.shape[1] - 1, f.shape[0] / 2) if j > res["ref"] else
                           local_stretch(T @ H, 0, f.shape[0] / 2) for j, (H, f) in enumerate(zip(res["Hs"], rgb))]))
    for j, (f, H) in enumerate(zip(rgb, res["Hs"])):
        h, w = f.shape[:2]
        HH = T @ H
        st_c = local_stretch(HH, w / 2, h / 2)
        st_max = max(local_stretch(HH, x, y) for x in (0, w - 1) for y in (0, h - 1))
        for meth, interp in METHODS:
            with Timer() as t:
                if meth == "forward":
                    patch, filled, inside, x0, y0 = forward_warp(f, HH, W, Hh, interp)
                    holes = int((inside & ~filled).sum())
                else:
                    patch, inside, x0, y0 = inverse_warp(f, HH, W, Hh, interp)
                    filled = inside
                    holes = 0
            rows.append({"frame": j, "method": f"{meth} {interp}", "footprint_px": int(inside.sum()),
                         "holes": holes, "holes_pct": 100.0 * holes / max(1, int(inside.sum())),
                         "stretch_centre": st_c, "stretch_max_corner": st_max, "time_s": t.dt})
            if j == worst:
                crops[f"{meth} {interp}"] = (patch, filled, x0, y0)
        log(f"  E5 frame {j}: stretch {st_c:.2f}-{st_max:.2f}, holes " +
            ", ".join(f"{r['method']} {r['holes']}" for r in rows[-4:]))
    summary = []
    for meth, interp in METHODS:
        rr = [r for r in rows if r["method"] == f"{meth} {interp}"]
        summary.append({"method": f"{meth} {interp}", "holes (all frames)": sum(r["holes"] for r in rr),
                        "holes % of footprint": 100.0 * sum(r["holes"] for r in rr) / sum(r["footprint_px"] for r in rr),
                        f"holes in most stretched frame ({worst})": next(r["holes"] for r in rr if r["frame"] == worst),
                        "time s (all frames)": sum(r["time_s"] for r in rr)})
    md = save_table(ctx.out("E5", "table.csv"), summary)
    save_table(ctx.out("E5", "table_per_frame.csv"), rows)
    save_json(ctx.out("E5", "stats.json"), clean({"per_frame": rows, "summary": summary, "reference": res["ref"],
                                                   "most_stretched_frame": worst, "canvas": [W, Hh]}))
    _figure(ctx, crops, worst, res["ref"])
    return md


def _figure(ctx, crops, worst, ref):
    p = plt()
    names = [f"{m} {i}" for m, i in METHODS]
    patch0, filled0, _, _ = crops[names[0]]
    h, w = filled0.shape
    # zoom on the far side of the most stretched frame (away from the reference)
    cx = int(w * 0.85) if worst > ref else int(w * 0.15)
    cy = h // 2
    s = 70
    fig, ax = p.subplots(1, 4, figsize=(10, 2.8))
    for k, n in enumerate(names):
        patch, filled, _, _ = crops[n]
        crop = patch[cy - s:cy + s, cx - s:cx + s].copy()
        holes = ~filled[cy - s:cy + s, cx - s:cx + s]
        crop[holes] = [1.0, 0.0, 1.0]                   # holes in magenta
        ax[k].imshow(np.clip(crop, 0, 1), interpolation="nearest")
        ax[k].set_title(f"{n}\n{int(holes.sum())} holes in crop", fontsize=8)
        ax[k].axis("off")
    fig.suptitle(f"frame {worst} (most stretched), 140x140 canvas crop; magenta = hole", fontsize=9)
    fig.tight_layout()
    fig.savefig(ctx.out("E5", "fig_e5.png"))
    p.close(fig)
