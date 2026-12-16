"""E6 - blending: alpha falls linearly from 1 to 0 across a band centred at the middle of the
overlap. Band widths 0 (hard seam), 10, 50, 200 px, and the whole overlap (as in the lecture).

Measured at every seam of the Set 1 panorama, on luminance:
  seam visibility : mean |horizontal gradient| of the result within +-3 px of the band centre,
                    divided by the same quantity of the two inputs there (1 = no extra edge)
  step at seam    : mean |L(c+4) - L(c-4)| of the low-passed result minus that of the inputs
                    (an exposure/colour jump spread over the band)
  ghosting        : share of overlap pixels where both frames contribute (0.1 < alpha < 0.9) and
                    their details disagree (|highpass(L1) - highpass(L2)| > 0.04), and the
                    alpha-weighted energy mean(4 alpha (1 - alpha) |HP(L1) - HP(L2)|)
"""
import numpy as np

from panorama.pipeline import PipelineConfig, stitch, blend_all, warp_all
from panorama.filters import gaussian_blur
from panorama.io_utils import save_rgb
from .common import save_json, save_table, plt, COLORS, clean

BANDS = [0, 10, 50, 200, "overlap"]


def lum(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def seam_metrics(step):
    I1, I2, a, O, c = step["I1"], step["I2"], step["alpha"], step["overlap"], step["centre"]
    a3 = a[..., None]
    B = np.where(O[..., None], a3 * I1 + (1 - a3) * I2, I1)
    L1, L2, LB = lum(I1), lum(I2), lum(B)
    gx = lambda L: np.abs(np.diff(L, axis=1, prepend=L[:, :1]))
    G1, G2, GB = gx(L1), gx(L2), gx(LB)
    lp = lambda L: gaussian_blur(L, 3.0)
    P1, P2, PB = lp(L1), lp(L2), lp(LB)
    rows = np.nonzero(np.isfinite(c))[0]
    num = den = 0.0
    steps_b, steps_in = [], []
    w = O.shape[1]
    for y in rows:
        cc = int(round(c[y]))
        x0, x1 = max(cc - 3, 0), min(cc + 4, w)
        if not O[y, x0:x1].all():
            continue
        num += GB[y, x0:x1].mean()
        den += 0.5 * (G1[y, x0:x1].mean() + G2[y, x0:x1].mean())
        if cc - 4 >= 0 and cc + 4 < w and O[y, cc - 4] and O[y, cc + 4]:
            steps_b.append(abs(PB[y, cc + 4] - PB[y, cc - 4]))
            steps_in.append(0.5 * (abs(P1[y, cc + 4] - P1[y, cc - 4]) + abs(P2[y, cc + 4] - P2[y, cc - 4])))
    hp1, hp2 = L1 - gaussian_blur(L1, 2.0), L2 - gaussian_blur(L2, 2.0)
    d = np.abs(hp1 - hp2)
    mixed = O & (a > 0.1) & (a < 0.9)
    ghost = mixed & (d > 0.04)
    energy = (4 * a * (1 - a) * d)[O].mean() if O.any() else 0.0
    return {"seam_visibility": num / max(den, 1e-9),
            "step_at_seam_x255": 255 * (np.mean(steps_b) - np.mean(steps_in)) if steps_b else None,
            "ghost_pixels": int(ghost.sum()), "ghost_pct_of_overlap": 100.0 * ghost.sum() / max(1, O.sum()),
            "ghost_energy_x255": 255 * float(energy), "mixed_pixels": int(mixed.sum()), "overlap_px": int(O.sum()),
            "photometric_diff_x255": 255 * float(np.abs(lp(L1) - lp(L2))[O].mean())}


def run(ctx, log=print):
    rgb, gray, files, src = ctx.frames("set1_frames")
    cfg = PipelineConfig()
    feats = [ctx.features(f"set1:{i}", g, cfg) for i, g in enumerate(gray)]
    res = stitch(rgb, cfg, feats=feats, log=lambda *a: None)
    lay, warped = warp_all(rgb, res["Hs"], cfg)
    rows, panos = [], {}
    for band in BANDS:
        pano, mask, steps = blend_all(warped, lay, cfg.changed(band=band), keep_steps=True)
        panos[band] = (pano, steps)
        for k, st in enumerate(steps):
            mtr = seam_metrics(st)
            rows.append({"band": band, "seam": k, "frame": st["frame"], **mtr})
        save_rgb(ctx.out("E6", f"panorama_band_{band}.jpg"), pano)
        rr = [r for r in rows if r["band"] == band]
        log(f"  E6 band {band}: seam visibility {np.mean([r['seam_visibility'] for r in rr]):.2f}, "
            f"ghost px {sum(r['ghost_pixels'] for r in rr)}")
    summary = []
    for band in BANDS:
        rr = [r for r in rows if r["band"] == band]
        summary.append({"band": band, "seam visibility (1 = none)": np.mean([r["seam_visibility"] for r in rr]),
                        "step at seam (/255)": np.mean([r["step_at_seam_x255"] for r in rr if r["step_at_seam_x255"] is not None]),
                        "ghost pixels": sum(r["ghost_pixels"] for r in rr),
                        "ghost % of overlap": np.mean([r["ghost_pct_of_overlap"] for r in rr]),
                        "ghost energy (/255)": np.mean([r["ghost_energy_x255"] for r in rr]),
                        "pixels mixed": sum(r["mixed_pixels"] for r in rr)})
    md = save_table(ctx.out("E6", "table.csv"), summary)
    save_table(ctx.out("E6", "table_per_seam.csv"), rows)
    save_json(ctx.out("E6", "stats.json"), clean({"per_seam": rows, "summary": summary}))
    _figure(ctx, panos)
    return md


def _figure(ctx, panos):
    """Crops at the seam position where the two frames disagree most, for every band."""
    p = plt()
    pano0, steps0 = panos[BANDS[0]]
    best = None
    for k, st in enumerate(steps0):
        O = st["overlap"]
        if not O.any():
            continue
        d = np.abs(gaussian_blur(lum(st["I1"]), 1.0) - gaussian_blur(lum(st["I2"]), 1.0)) * O
        cy_rows = np.nonzero(np.isfinite(st["centre"]))[0]
        score = np.zeros(len(cy_rows))
        for t, y in enumerate(cy_rows):
            cx = int(round(st["centre"][y]))
            score[t] = d[max(0, y - 30):y + 30, max(0, cx - 30):cx + 30].mean()
        t = int(np.argmax(score))
        if best is None or score[t] > best[0]:
            best = (score[t], k, cy_rows[t], int(round(st["centre"][cy_rows[t]])))
    _, k, y, x = best
    st = steps0[k]
    X, Y = st["x0"] + x, st["y0"] + y
    s = 110
    fig, ax = p.subplots(1, len(BANDS), figsize=(11, 2.7))
    for j, band in enumerate(BANDS):
        pano, _ = panos[band]
        crop = pano[max(0, Y - s):Y + s, max(0, X - s):X + s]
        ax[j].imshow(np.clip(crop, 0, 1))
        ax[j].set_title(f"band = {band}" + (" px" if band != "overlap" else ""), fontsize=9)
        ax[j].axis("off")
    fig.suptitle(f"seam {k} at canvas ({X}, {Y}), where the frames differ most", fontsize=9)
    fig.tight_layout()
    fig.savefig(ctx.out("E6", "fig_e6.png"))
    p.close(fig)
