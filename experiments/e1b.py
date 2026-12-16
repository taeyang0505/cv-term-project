"""E1b - improving our SIFT, one change at a time, then an ablation of the final version.

Test pairs: the middle frame of Set 1 against its copies downscaled by 1.5x, 2x, 3x and rotated
by 15, 30, 90 degrees (test_pairs.py). Same frame, same copies and the same matcher (ratio 0.75)
for every row, so that only the SIFT configuration changes between rows.
"""
import numpy as np

from panorama.sift import LECTURE, sift
from panorama.pipeline import FINAL_SIFT
from panorama.matching import match_descriptors
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES
from .common import save_json, save_table, plt, COLORS, clean, Timer

RATIO = 0.75

# (switch, value, short name, the failure that motivated it, source)
STEPS = [
    ("desc_scale", True, "scale-proportional window",
     "2x works but 1.5x and 3x collapse: a 16 px window in octave pixels covers a different part of the scene when the scale ratio is not a power of two",
     "Lowe 2004, Sec. 6.1 (window measured in units of the key-point scale)"),
    ("desc_bilinear", True, "bilinear sampling",
     "with a scaled, turned grid the samples fall between pixels; rounding to the nearest pixel jitters them",
     "Lecture 7 (bilinear interpolation), applied to the descriptor grid"),
    ("subpixel", True, "sub-pixel/scale localisation",
     "key-points at octave o sit on a 2^o px grid, so after 3x downscaling many true matches miss the 2 px tolerance",
     "Lowe 2004, Sec. 4 (Brown & Lowe 2002 quadratic fit)"),
    ("ori_interp", True, "parabolic orientation peak",
     "15 deg is worse than 30 and 90 deg: 15 is half a 10-deg bin, so the peak bin of the copy is off by up to 5 deg",
     "Lowe 2004, Sec. 5"),
    ("ori_smooth", True, "smoothed orientation histogram",
     "noisy histograms make the peak jump between bins under interpolation noise",
     "VLFeat SIFT (Vedaldi & Fulkerson); OpenCV SIFT"),
    ("ori_gauss", True, "Gaussian circular orientation window",
     "the square 16x16 window sees different corners after rotation, so the histogram changes",
     "Lowe 2004, Sec. 5 (sigma = 1.5 x scale)"),
    ("desc_gauss", True, "Gaussian descriptor weighting",
     "gradients at the window edge move in and out of the window with small errors in position",
     "Lowe 2004, Sec. 6.1 (sigma = half the window)"),
    ("desc_trilinear", True, "trilinear soft binning",
     "a gradient near a cell or 45-deg boundary falls into one bin or the other: abrupt changes",
     "Lowe 2004, Sec. 6.1"),
    ("multi_ori", True, "multiple orientations",
     "key-points with two similar histogram peaks pick different peaks in the two images",
     "Lowe 2004, Sec. 5 (80 % rule)"),
    ("edge_ratio", 10.0, "edge-response rejection",
     "DoG responds along edges, where the position along the edge is poorly defined",
     "Lowe 2004, Sec. 4.1 (r = 10)"),
    ("desc_clip", 0.2, "clipping at 0.2",
     "a few large gradients (strong edges) dominate the unit vector",
     "Lowe 2004, Sec. 6.1"),
    ("rootsift", True, "RootSIFT",
     "Euclidean distance is dominated by the largest bins",
     "Arandjelovic & Zisserman, CVPR 2012"),
    ("double_image", True, "doubling the input image",
     "the 3x copy has few key-points (small image, the finest octave is lost)",
     "Lowe 2004, Sec. 3.3"),
]


# short form of the motivation and the source, for the report table (one line each)
SHORT = {'desc_scale': ('1.5x / 3x fail: window in octave pixels, not in units of the key-point scale', 'Lowe 2004 §6.1'),
         'desc_bilinear': ('turned, scaled grid samples fall between pixels', 'Lec. 7 (bilinear)'),
         'subpixel': ('positions on a 2^o-pixel grid miss the 2 px tolerance', 'Lowe §4; Brown & Lowe 2002'),
         'ori_interp': ('15 deg worse than 30/90 deg: orientation quantised to 10-deg bins', 'Lowe §5'),
         'ori_smooth': ('noisy histograms: the peak jumps between bins', 'VLFeat; OpenCV SIFT'),
         'ori_gauss': ('square window sees other content after rotation', 'Lowe §5'),
         'desc_gauss': ('gradients at the window edge move in and out', 'Lowe §6.1'),
         'desc_trilinear': ('gradients near a cell / bin border flip bins', 'Lowe §6.1'),
         'multi_ori': ('two similar peaks: each image picks another', 'Lowe §5 (80 % rule)'),
         'edge_ratio': ('DoG fires on edges, position along the edge undefined', 'Lowe §4.1'),
         'desc_clip': ('a few strong gradients dominate the vector', 'Lowe §6.1'),
         'rootsift': ('Euclidean distance dominated by the largest bins', 'Arandjelović & Zisserman 2012'),
         'double_image': ('3x copy: few key-points, the finest scales are lost', 'Lowe §3.3')}


def steps_table(ctx, seq):
    """One row per change: what limited the previous version, the source, and its effect."""
    rows = [{"step": "0", "change": "lecture descriptor", "what limited the previous version": "",
             "source": "Lec. 6", "total correct": seq[0]["total_correct"], "delta correct": "",
             "precision": seq[0]["mean_precision"], "delta precision": ""}]
    for k, ((sw, val, short_name, why, cite), r) in enumerate(zip(STEPS, seq[1:]), 1):
        sym, src = SHORT[sw]
        rows.append({"step": str(k), "change": short_name, "what limited the previous version": sym, "source": src,
                     "total correct": r["total_correct"], "delta correct": r["delta_correct"],
                     "precision": r["mean_precision"], "delta precision": r["delta_precision"]})
    return save_table(ctx.out("E1b", "table_steps.csv"), rows,
                      ["step", "change", "what limited the previous version", "source", "total correct",
                       "delta correct", "precision", "delta precision"])


def _u8(g):
    return np.clip(g * 255 + 0.5, 0, 255).astype(np.uint8)


def make_tests(gray):
    g8 = _u8(gray)
    tests = []
    for f in FACTORS:
        im, T = downscaled_copy(g8, f)
        tests.append((f"scale {f}x", im.astype(np.float32) / 255.0, T))
    for a in ANGLES:
        im, T = rotated_copy(g8, a)
        tests.append((f"rot {a}", im.astype(np.float32) / 255.0, T))
    return tests


def evaluate(gray, tests, cfg):
    with Timer() as t:
        ka, da = sift(gray, cfg)
        xa = np.c_[ka["x"], ka["y"]]
        res = {}
        for name, im, T in tests:
            kb, db = sift(im, cfg)
            m, _ = match_descriptors(da, db, ratio=RATIO)
            ok = correct_matches(xa, np.c_[kb["x"], kb["y"]], m, T)
            res[name] = {"kp": len(db), "matches": len(m), "correct": int(ok.sum()),
                         "precision": float(ok.mean()) if len(ok) else 0.0}
    res["_kp_orig"] = len(da)
    res["_time_s"] = t.dt
    return res


def summarise(name, res, tests):
    row = {"version": name, "kp": res["_kp_orig"],
           "total_correct": sum(res[t[0]]["correct"] for t in tests),
           "mean_precision": float(np.mean([res[t[0]]["precision"] for t in tests])),
           "time_s": res["_time_s"]}
    for t in tests:
        row[f"{t[0]} correct"] = res[t[0]]["correct"]
        row[f"{t[0]} prec"] = res[t[0]]["precision"]
    return row


def run(ctx, log=print):
    rgb, gray, files, src = ctx.frames("set1_frames")
    mid = len(gray) // 2
    tests = make_tests(gray[mid])
    # ---- forward: add one improvement at a time ----
    seq, cfg = [], LECTURE
    res = evaluate(gray[mid], tests, cfg)
    seq.append(summarise("0 lecture", res, tests))
    log(f"  E1b 0 lecture: {seq[-1]['total_correct']} correct, prec {seq[-1]['mean_precision']:.3f}")
    for k, (sw, val, short, why, cite) in enumerate(STEPS, 1):
        cfg = cfg.changed(**{sw: val})
        res = evaluate(gray[mid], tests, cfg)
        row = summarise(f"{k} +{short}", res, tests)
        row["delta_correct"] = row["total_correct"] - seq[-1]["total_correct"]
        row["delta_precision"] = row["mean_precision"] - seq[-1]["mean_precision"]
        row["motivation"], row["source"] = why, cite
        seq.append(row)
        log(f"  E1b {k} +{short}: {row['total_correct']} correct ({row['delta_correct']:+d}), "
            f"prec {row['mean_precision']:.3f} ({row['delta_precision']:+.3f})")
    # ---- ablation: remove each improvement from the final version ----
    final = FINAL_SIFT
    base = evaluate(gray[mid], tests, final)
    abl = [summarise("final", base, tests)]
    off_value = {k: getattr(LECTURE, k) for k, *_ in STEPS}
    for sw, val, short, why, cite in STEPS:
        if getattr(final, sw) == off_value[sw]:
            continue                       # not part of the final version
        res = evaluate(gray[mid], tests, final.changed(**{sw: off_value[sw]}))
        row = summarise(f"final - {short}", res, tests)
        row["delta_correct"] = row["total_correct"] - abl[0]["total_correct"]
        row["delta_precision"] = row["mean_precision"] - abl[0]["mean_precision"]
        abl.append(row)
        log(f"  E1b ablation -{short}: {row['delta_correct']:+d} correct, {row['delta_precision']:+.3f} precision")
    tnames = [t[0] for t in tests]
    cols = ["version", "kp", "total_correct", "delta_correct", "mean_precision", "delta_precision"] + \
           [f"{t} correct" for t in tnames] + [f"{t} prec" for t in tnames] + ["time_s"]
    md = save_table(ctx.out("E1b", "table_forward.csv"), seq, cols)
    md2 = save_table(ctx.out("E1b", "table_ablation.csv"), abl, cols)
    save_json(ctx.out("E1b", "stats.json"), clean({"forward": seq, "ablation": abl, "tests": tnames,
                                                    "frame": files[mid], "ratio": RATIO,
                                                    "final": FINAL_SIFT.as_dict(), "lecture": LECTURE.as_dict()}))
    _figure(ctx, seq, abl, tnames)
    steps_table(ctx, seq)
    return md + "\n" + md2


def _figure(ctx, seq, abl, tnames):
    p = plt()
    fig = p.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.55, wspace=0.18)
    ax0, ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    x = np.arange(len(seq))
    cmap = p.get_cmap("tab10")
    for j, t in enumerate(tnames):
        ax0.plot(x, [max(r[f"{t} correct"], 1) for r in seq], "-o", ms=3, color=cmap(j), label=t)
        ax1.plot(x, [r[f"{t} prec"] for r in seq], "-o", ms=3, color=cmap(j), label=t)
    ax0.set_yscale("log")
    for a, tt in ((ax0, "correct matches per test pair (log scale)"), (ax1, "precision (correct / matches)")):
        a.set_xticks(x)
        a.set_xticklabels([r["version"].split(" ", 1)[0] for r in seq], fontsize=8)
        a.set_xlabel("version: 0 = lecture descriptor, k = + improvement k (table)", fontsize=8)
        a.set_title(tt, fontsize=10)
        a.grid(alpha=0.25)
    ax1.set_ylim(0, 1.02)
    ax0.legend(frameon=False, fontsize=7, ncol=3, loc="lower right")
    rows = sorted(abl[1:], key=lambda r: r["delta_correct"])
    names = [r["version"].replace("final - ", "without ") for r in rows]
    d = [r["delta_correct"] for r in rows]
    y = np.arange(len(d))
    ax2.barh(y, d, color=[COLORS["f"] if v < 0 else COLORS["c"] for v in d], height=0.65)
    for yi, v, r in zip(y, d, rows):
        ax2.text(v + (30 if v >= 0 else -30), yi, f"{v:+d}  (prec {r['delta_precision']:+.3f})",
                 va="center", ha="left" if v >= 0 else "right", fontsize=7)
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=8)
    ax2.invert_yaxis()
    ax2.axvline(0, color="k", lw=0.6)
    lo, hi = min(d + [0]), max(d + [0])
    pad = 0.35 * (hi - lo + 1)
    ax2.set_xlim(lo - pad, hi + pad)
    ax2.set_xlabel("change in total correct matches when ONE change is removed from the final version "
                   "(red: removing it hurts, so the change helps; green: the change hurts)", fontsize=8)
    ax2.set_title("ablation of the final descriptor", fontsize=10)
    fig.savefig(ctx.out("E1b", "fig_e1b.png"), bbox_inches="tight")
    p.close(fig)


def redraw(ctx):
    """Re-make the figure from stats.json without recomputing anything."""
    import json
    with open(ctx.out("E1b", "stats.json")) as f:
        st = json.load(f)
    _figure(ctx, st["forward"], st["ablation"], st["tests"])
    steps_table(ctx, st["forward"])
