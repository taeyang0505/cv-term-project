#!/usr/bin/env python3
"""Run the pipeline and the experiments. Every experiment is one flag:

    python run.py --prepare      extract frames from data/videos/set1.* and set2.* (extract_frames.py)
    python run.py --panorama     final Set 1 panorama (+ Set 2) -> results/panorama/
    python run.py --e1a          E1a detector: Harris vs SIFT
    python run.py --e1b          E1b SIFT improvements + ablation
    python run.py --e2 ... --e9  E2 ratio test, E3 homography, E4 RANSAC, E5 warping, E6 blending,
                                 E7 frame interval, E8 reference frame, E9 parallax (Set 2)
    python run.py --all          everything above except --prepare

Options: --data DIR (default data), --results DIR (default results), --seed N (default 0).
Statistics go to results/<EXP>/stats.json and table.csv, figures to results/<EXP>/fig_*.png.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXPS = ["e1a", "e1b", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9"]


def find_video(data, name):
    vids = [v for v in glob.glob(os.path.join(data, "videos", name + ".*"))
            if not v.lower().endswith("_h264.mp4")]
    return vids[0] if vids else None


def prepare(data):
    """extract_frames.py for Set 1 (default overlap and every 5/15/30/60) and Set 2."""
    import cv2
    v1, v2 = find_video(data, "set1"), find_video(data, "set2")
    if not v1:
        sys.exit(f"put the Set 1 video at {data}/videos/set1.mp4 (or .mov)")
    jobs = [(v1, ["-o", os.path.join(data, "set1_frames")])]
    jobs += [(v1, ["--every", str(n), "-o", os.path.join(data, f"set1_every{n}")]) for n in (5, 15, 30, 60)]
    if v2:
        jobs.append((v2, ["--set", "2", "-o", os.path.join(data, "set2_frames")]))
    for video, args in jobs:
        cap = cv2.VideoCapture(video)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        extra = [] if ok else ["--ffmpeg"]
        cmd = [sys.executable, os.path.join(HERE, "extract_frames.py"), video] + args + extra
        print("$", " ".join(cmd))
        subprocess.run(cmd, check=True)


def panorama(ctx, log=print):
    from panorama.pipeline import PipelineConfig, stitch
    from panorama.io_utils import save_rgb
    from experiments.common import save_json, clean
    cfg = PipelineConfig()
    out = {}
    for name in ("set1_frames", "set2_frames"):
        if not ctx.has(name):
            continue
        rgb, gray, files, src = ctx.frames(name)
        feats = [ctx.features(f"{name}:{i}", g, cfg) for i, g in enumerate(gray)]
        log(f"[panorama] {name}: {len(rgb)} frames")
        res = stitch(rgb, cfg, feats=feats, log=log)
        tag = name.split("_")[0]
        save_rgb(ctx.out("panorama", f"panorama_{tag}.jpg"), res["panorama"])
        out[tag] = {"frames": [os.path.basename(f) for f in files], "src_frames": src, "reference": res["ref"],
                    "canvas": [res["layout"]["width"], res["layout"]["height"]], "pairs": res["pairs"],
                    "pair_H": [H.tolist() for H in res["pair_H"]], "time_s": res["time"],
                    "config": repr(cfg)}
    save_json(ctx.out("panorama", "stats.json"), clean(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--panorama", action="store_true")
    ap.add_argument("--all", action="store_true")
    for e in EXPS:
        ap.add_argument(f"--{e}", action="store_true")
    a = ap.parse_args()
    from experiments.common import Ctx
    ctx = Ctx(a.data, a.results, a.seed)
    if a.prepare:
        prepare(ctx.data)
    todo = (["panorama"] + EXPS) if a.all else ([x for x in ["panorama"] + EXPS if getattr(a, x)])
    if not todo and not a.prepare:
        ap.print_help()
        return
    log_path = os.path.join(ctx.results, "run_log.txt")
    os.makedirs(ctx.results, exist_ok=True)
    for name in todo:
        t = time.time()
        print(f"=== {name.upper()} ===", flush=True)
        status = ""
        try:
            if name == "panorama":
                panorama(ctx)
            else:
                mod = __import__(f"experiments.{name}", fromlist=["run"])
                md = mod.run(ctx)
                if md:
                    print(md)
        except SystemExit as e:          # an experiment that lacks its input (e.g. check points)
            if not a.all:
                raise
            status = f"  SKIPPED: {e}"
            print(status.strip(), flush=True)
        msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {name}  {time.time() - t:.1f}s  data={ctx.data}{status}"
        with open(log_path, "a") as f:
            f.write(msg + "\n")
        print(msg, flush=True)


if __name__ == "__main__":
    main()
