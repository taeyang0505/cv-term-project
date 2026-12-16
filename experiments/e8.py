"""E8 - reference frame: the first frame vs. the middle frame.

Same pairwise homographies, two chains. Reported: canvas size, whether every frame stays in
front of the projection plane (all mapped corners with w > 0), and the area stretch of every
frame = (area of its warped quadrilateral) / (its own area).
"""
import numpy as np

from panorama.pipeline import PipelineConfig, stitch, warp_all, blend_all
from panorama.chain import chain_homographies, middle_reference
from panorama.warp import canvas_layout, corners_w
from panorama.io_utils import save_rgb
from .common import save_json, save_table, plt, COLORS, clean


def run(ctx, log=print):
    rgb, gray, files, src = ctx.frames("set1_frames")
    cfg = PipelineConfig()
    feats = [ctx.features(f"set1:{i}", g, cfg) for i, g in enumerate(gray)]
    base = stitch(rgb, cfg, feats=feats, log=lambda *a: None)
    sizes = [(f.shape[1], f.shape[0]) for f in rgb]
    rows, frames_rows, renders = [], [], {}
    for name, ref in (("first", 0), ("middle", middle_reference(len(rgb)))):
        Hs = chain_homographies(base["pair_H"], ref)
        lay = canvas_layout(Hs, sizes)
        stretch = [a / (w * h) for a, (w, h) in zip(lay["areas"], sizes)]
        for j, s in enumerate(stretch):
            frames_rows.append({"reference": name, "frame": j, "area_stretch": s, "in_front": lay["frame_ok"][j],
                                "min_corner_w": float(corners_w(Hs[j], *sizes[j]).min())})
        n_out = sum(not ok for ok in lay["frame_ok"])
        rows.append({"reference": f"{name} (frame {ref})",
                     "canvas W": lay["width"] if lay["bounded"] else float("inf"),
                     "canvas H": lay["height"] if lay["bounded"] else float("inf"),
                     "canvas Mpx": lay["width"] * lay["height"] / 1e6 if lay["bounded"] else float("inf"),
                     "frames crossing the horizon (w<=0)": n_out,
                     "canvas without those frames": f"{lay['width']}x{lay['height']}",
                     "stretch first frame": stretch[0], "stretch last frame": stretch[-1],
                     "max finite stretch": max(s for s in stretch if np.isfinite(s))})
        lay2, warped = warp_all(rgb, Hs, cfg, max_side=6000)
        pano, mask, _ = blend_all(warped, lay2, cfg)
        save_rgb(ctx.out("E8", f"panorama_ref_{name}.jpg"), pano)
        renders[name] = (pano, lay2)
        log(f"  E8 reference {name}: canvas {lay['width']}x{lay['height']}, stretch first {stretch[0]:.2f}, "
            f"last {stretch[-1]:.2f}, bounded {lay['bounded']}")
    md = save_table(ctx.out("E8", "table.csv"), rows)
    save_table(ctx.out("E8", "table_per_frame.csv"), frames_rows)
    save_json(ctx.out("E8", "stats.json"), clean({"summary": rows, "per_frame": frames_rows}))
    _figure(ctx, renders, rows)
    return md


def _figure(ctx, renders, rows):
    p = plt()
    fig, ax = p.subplots(2, 1, figsize=(9, 5.2))
    for k, name in enumerate(("first", "middle")):
        pano, lay = renders[name]
        ax[k].imshow(np.clip(pano, 0, 1))
        r = rows[k]
        sc = lay["render_scale"]
        size = (f"canvas {r['canvas W']} x {r['canvas H']} px" if np.isfinite(r["canvas W"]) else
                f"canvas unbounded ({r['frames crossing the horizon (w<=0)']} frame(s) cross the horizon and are left out)")
        ax[k].set_title(f"reference = {r['reference']}: {size}" + (f", shown at {sc:.2f}x" if sc < 1 else "")
                        + ("; last frame behind the plane" if not np.isfinite(r["stretch last frame"])
                           else f"; last-frame stretch {r['stretch last frame']:.2f}x"), fontsize=9)
        ax[k].axis("off")
    fig.tight_layout()
    fig.savefig(ctx.out("E8", "fig_e8.png"))
    p.close(fig)
