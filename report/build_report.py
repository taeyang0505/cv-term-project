#!/usr/bin/env python3
"""Build the final report (HTML -> PDF) from report/report_src.md and the experiment results.

    python report/build_report.py                                   # real data -> report/report.pdf
    python report/build_report.py --data data/synthetic --results results_synthetic --dry-run

Every number in the report comes from a results file at build time, so the report always agrees
with the statistics that are submitted with it. Directives in report_src.md:

    {{meta:key}}                          value from report/meta.json
    {{capture}}                           capture-settings table (meta.json + summary.json files)
    {{fig:E2/fig_e2.png|caption|80}}      figure from the results folder, width in % of the text
    {{figs:a.png,b.png|caption|48}}       several figures side by side
    {{table:E2/table.csv|col,col|Label,Label|caption}}   columns of a results table (all if empty)
    {{num:E3/stats.json|key.0.key|fmt}}   one number from a stats file (fmt: .2f, .0f, d, %, ...)
    {{todo:text}}                         a slot still to be written (red; listed after the build)

HTML comments <!-- ... --> are removed, so notes to ourselves never reach the PDF.
"""
import argparse
import csv
import html
import json
import os
import re
import shutil
import subprocess
import sys

import cv2
import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 12mm 13mm 13mm 13mm; }
html { font-size: 9.2pt; }
body { font-family: "Helvetica Neue", Helvetica, Arial, "Apple SD Gothic Neo", sans-serif; color: #111;
       line-height: 1.33; margin: 0; }
h1 { font-size: 15pt; margin: 0 0 2px; }
h2 { font-size: 11.5pt; margin: 10px 0 4px; border-bottom: 1px solid #999; padding-bottom: 1px; }
h3 { font-size: 10pt; margin: 8px 0 3px; }
h2, h3 { break-after: avoid; }
p { margin: 3px 0 4px; text-align: justify; }
ul, ol { margin: 2px 0 4px; padding-left: 16px; }
li { margin: 1px 0; }
.sub { color: #444; margin-bottom: 6px; font-size: 8.8pt; }
figure { margin: 4px 0 6px; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figure .row { display: flex; gap: 6px; justify-content: center; align-items: flex-end; }
figcaption { font-size: 8pt; color: #333; margin-top: 2px; text-align: center; }
table { border-collapse: collapse; margin: 3px auto 6px; font-size: 7.6pt; break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 1px 5px; text-align: left; vertical-align: top; }
th { background: #eee; font-weight: 600; }
table.num td { text-align: right; }
table.num td.t { text-align: left; }
td:first-child { white-space: nowrap; }
caption { caption-side: bottom; font-size: 8pt; color: #333; padding-top: 2px; }
.pred { background: #f4f6fa; border-left: 3px solid #5b7db8; padding: 2px 6px; margin: 3px 0; font-size: 8.8pt; }
.todo { color: #c0392b; background: #fdecea; border: 1px dashed #c0392b; padding: 2px 6px; margin: 3px 0; }
.dry { color: #c0392b; font-weight: 700; border: 2px solid #c0392b; padding: 3px 6px; margin-bottom: 6px; }
.small { font-size: 8.4pt; }
code { font-family: Menlo, Consolas, monospace; font-size: 8pt; background: #f3f3f3; padding: 0 2px; }
.pb { break-before: page; }
.cols { display: flex; gap: 10px; align-items: flex-start; }
.cols > div { flex: 1; min-width: 0; }
"""


class Builder:
    cell_map = {}
    def __init__(self, data, results, assets, dry_run):
        self.data, self.results, self.assets, self.dry = data, results, assets, dry_run
        self.todo, self.missing = [], []
        with open(os.path.join(HERE, "meta.json"), encoding="utf-8") as f:
            self.meta = json.load(f)

    # ---------- helpers ----------
    def res(self, rel):
        return os.path.join(self.results, rel)

    def asset(self, rel, max_w=1800):
        """Copy a results image into report/assets (downscaled), return its path relative to the HTML."""
        src = self.res(rel)
        if not os.path.exists(src):
            self.missing.append(rel)
            return None
        os.makedirs(self.assets, exist_ok=True)
        name = rel.replace("/", "_")
        dst = os.path.join(self.assets, name)
        im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
        if im is not None and im.shape[1] > max_w:
            s = max_w / im.shape[1]
            im = cv2.resize(im, (max_w, int(round(im.shape[0] * s))), interpolation=cv2.INTER_AREA)
            if dst.lower().endswith(".jpg"):
                cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, 85])
            else:
                cv2.imwrite(dst, im)
        else:
            shutil.copyfile(src, dst)
        return os.path.relpath(dst, HERE)

    @staticmethod
    def fmt(v, spec=None):
        if v is None:
            return "–"
        if isinstance(v, str):
            try:
                v = float(v)
            except ValueError:
                return v
        if isinstance(v, bool):
            return str(v)
        if v != v:
            return "–"
        if v in (float("inf"), float("-inf")):
            return "∞" if v > 0 else "−∞"
        if spec:
            if spec == "%":
                return f"{100 * v:.1f} %"
            if spec == "d":
                return f"{int(round(v)):,}"
            return format(v, spec)
        if float(v).is_integer():
            return f"{int(v):,}" if abs(v) >= 10000 else str(int(v))
        a = abs(v)
        if a >= 1e6 or a < 5e-5:
            return f"{v:.2e}"
        if a < 1e-3:
            return f"{v:.4f}"
        if a >= 100:
            return f"{v:,.0f}" if a >= 10000 else f"{v:.1f}"
        if a >= 10:
            return f"{v:.2f}"
        return f"{v:.3f}"

    # ---------- directives ----------
    def d_meta(self, key):
        v = self.meta.get(key, "")
        if not v or str(v).startswith("TODO"):
            self.todo.append(f"meta.json: {key}")
            return f'<span class="todo">{html.escape(str(v) or key)}</span>'
        return html.escape(str(v))

    def d_fig(self, arg):
        parts = arg.split("|")
        files, cap = parts[0].split(","), (parts[1] if len(parts) > 1 else "")
        ws = parts[2].split(",") if len(parts) > 2 and parts[2].strip() else []
        widths = [float(w) for w in ws] if ws else [100 if len(files) == 1 else 100 / len(files) - 1]
        widths = (widths * len(files))[:len(files)] if len(widths) == 1 else widths
        imgs = []
        for f, width in zip(files, widths):
            p = self.asset(f.strip())
            if p is None:
                imgs.append(f'<span class="todo">missing figure: {html.escape(f)}</span>')
            else:
                imgs.append(f'<img src="{html.escape(p)}" style="width:{width}%">')
        body = imgs[0] if len(imgs) == 1 else '<div class="row">' + "".join(imgs) + "</div>"
        return f'<figure>{body}<figcaption>{self.inline(cap)}</figcaption></figure>'

    def d_table(self, arg):
        parts = arg.split("|")
        rel = parts[0].strip()
        def split(t):                       # comma-separated; a literal comma is written &#44;
            return [c.strip().replace("&#44;", ",") for c in t.split(",")]
        cols = split(parts[1]) if len(parts) > 1 and parts[1].strip() else None
        labels = split(parts[2]) if len(parts) > 2 and parts[2].strip() else None
        cap = parts[3] if len(parts) > 3 else ""
        path = self.res(rel)
        if not os.path.exists(path):
            self.missing.append(rel)
            return f'<p class="todo">missing table: {html.escape(rel)}</p>'
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cols = cols or list(rows[0].keys())
        for c in cols:
            if rows and c not in rows[0]:
                self.missing.append(f"{rel}: column '{c}'")
        labels = labels or cols
        h = '<table class="num">' + (f"<caption>{self.inline(cap)}</caption>" if cap else "")
        h += "<tr>" + "".join(f"<th>{html.escape(l)}</th>" for l in labels) + "</tr>"

        def cell(v):
            t = self.fmt(v)
            t = self.cell_map.get(t, t)         # Korean labels for the Korean report
            num = re.fullmatch(r"[−\-+]?[\d,]*\.?\d+(e[+\-]\d+)?( %)?|∞|−∞|–", t) is not None
            return f'<td{"" if num else " class=t"}>{html.escape(t)}</td>'
        for r in rows:
            h += "<tr>" + "".join(cell(r.get(c)) for c in cols) + "</tr>"
        return h + "</table>"

    def d_num(self, arg):
        parts = arg.split("|")
        rel, key = parts[0].strip(), parts[1].strip()
        spec = parts[2].strip() if len(parts) > 2 else None
        path = self.res(rel)
        try:
            with open(path, encoding="utf-8") as f:
                v = json.load(f)
            for k in key.split("."):
                v = v[int(k)] if isinstance(v, list) else v[k]
        except Exception as e:                                      # noqa: BLE001
            self.missing.append(f"{rel}: {key} ({type(e).__name__})")
            return f'<span class="todo">?{html.escape(key)}</span>'
        return html.escape(self.fmt(v, spec))

    def d_todo(self, text):
        self.todo.append(text[:70])
        return f'<p class="todo">✎ {self.inline(text)}</p>'

    def d_capture(self, _):
        m = self.meta
        rows = [("Phone", self.d_meta("phone")), ("Camera app / mode", self.d_meta("camera_app")),
                ("Lens", self.d_meta("lens")), ("Resolution, frame rate", self.d_meta("resolution_fps")),
                ("Video stabilisation", self.d_meta("stabilization")), ("Exposure / focus", self.d_meta("exposure_focus")),
                ("HDR video", self.d_meta("hdr"))]
        for tag, label in (("set1_frames", "Set 1 (rotation)"), ("set2_frames", "Set 2 (walking)")):
            p = os.path.join(self.data, tag, "summary.json")
            if not os.path.exists(p):
                self.missing.append(f"{tag}/summary.json")
                rows.append((label, '<span class="todo">no summary.json</span>'))
                continue
            with open(p, encoding="utf-8") as f:
                s = json.load(f)
            sp = s.get("pan_speed_deg_per_s") or {}
            txt = (f"{s['resolution'][0]}×{s['resolution'][1]}, {s['fps']:g} fps, {s['frames']} frames "
                   f"({s['frames'] / s['fps']:.1f} s); ")
            if s.get("sweep_deg_estimate") is not None:
                txt += (f"sweep ≈ {s['sweep_deg_estimate']:.0f}° (script estimate, HFOV "
                        f"{s.get('hfov_deg_assumed', 70):g}° assumed); ")
            if sp.get("median") is not None:
                txt += f"pan speed median {sp['median']:.1f}°/s, fastest 10 % {sp['p90']:.1f}°/s; "
            txt += (f"{len(s.get('saved', []))} frames kept ({s['selection']['mode']}), long side "
                    f"{s.get('long_side')} px")
            if s.get("warnings"):
                txt += "; warnings: " + " / ".join(s["warnings"])
            place = self.d_meta("set1_place" if tag.startswith("set1") else "set2_place")
            rows.append((label, html.escape(txt) + "<br>" + place))
        h = "<table style='width:100%'>" + "".join(
            f"<tr><th style='text-align:left;width:22%'>{a}</th><td style='text-align:left'>{b}</td></tr>" for a, b in rows)
        return h + "</table>"

    # ---------- expansion ----------
    def inline(self, text):
        """Markdown for short inline text (captions, todo slots)."""
        out = markdown.markdown(text.strip())
        return re.sub(r"^<p>(.*)</p>$", r"\1", out, flags=re.S)

    def expand(self, src):
        src = re.sub(r"<!--.*?-->", "", src, flags=re.S)
        table = {"meta": self.d_meta, "fig": self.d_fig, "figs": self.d_fig, "table": self.d_table,
                 "num": self.d_num, "todo": self.d_todo, "capture": self.d_capture}

        def sub(m):
            kind, _, arg = m.group(1).partition(":")
            return table[kind.strip()](arg) if kind.strip() in table else m.group(0)
        # 1) inline values first, so that they can sit inside captions of block directives
        src = re.sub(r"\{\{((?:num|meta):[^{}]*)\}\}", sub, src)
        # 2) block directives stand on their own line; keep them out of <p> by blank lines around them
        src = re.sub(r"^\{\{((?:fig|figs|table|capture|todo)[^{}]*)\}\}\s*$",
                     lambda m: "\n" + sub(m) + "\n", src, flags=re.M)
        return re.sub(r"\{\{([^{}]*)\}\}", sub, src)

    def build(self, src_path, out_html):
        with open(src_path, encoding="utf-8") as f:
            src = f.read()
        body = markdown.markdown(self.expand(src), extensions=["tables", "md_in_html", "attr_list"])
        if self.dry:
            body = ('<div class="dry">DRY RUN on the synthetic video (results_synthetic): layout check only, '
                    'not results of this project.</div>') + body
        page = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(self.meta.get('title', 'Report'))}"
                f"</title><style>{CSS}</style></head><body>{body}</body></html>")
        with open(out_html, "w", encoding="utf-8") as f:
            f.write(page)


def to_pdf(html_path, pdf_path):
    if not os.path.exists(CHROME):
        print("Google Chrome not found: open the HTML in a browser and print it to PDF (A4, no headers).")
        return False
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
           "--allow-file-access-from-files", f"--print-to-pdf={pdf_path}", "file://" + os.path.abspath(html_path)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    return os.path.exists(pdf_path)


def page_count(pdf_path):
    try:
        import fitz                                                  # PyMuPDF, optional
        with fitz.open(pdf_path) as d:
            return d.page_count
    except ImportError:
        with open(pdf_path, "rb") as f:
            return len(re.findall(rb"/Type\s*/Page[^s]", f.read()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--src", default=os.path.join(HERE, "report_src.md"))
    ap.add_argument("--out", default=None, help="PDF path (default report/report.pdf, or report/dryrun.pdf)")
    ap.add_argument("--dry-run", action="store_true", help="mark the report as a layout check on synthetic data")
    a = ap.parse_args()
    out_pdf = a.out or os.path.join(HERE, "dryrun.pdf" if a.dry_run else "report.pdf")
    out_html = os.path.splitext(out_pdf)[0] + ".html"
    assets = os.path.join(HERE, "assets_dryrun" if a.dry_run else "assets")
    b = Builder(os.path.abspath(a.data), os.path.abspath(a.results), assets, a.dry_run)
    ko_map = os.path.join(HERE, "cell_labels_ko.json")
    if "_ko" in os.path.basename(a.src) and os.path.exists(ko_map):
        with open(ko_map, encoding="utf-8") as f:
            b.cell_map = json.load(f)
    b.build(a.src, out_html)
    print(f"HTML: {out_html}")
    if to_pdf(out_html, out_pdf):
        n = page_count(out_pdf)
        print(f"PDF:  {out_pdf}  ({n} pages{' — OVER the 10-page limit' if n > 10 else ''})")
    if b.missing:
        print("\nMissing results (run the experiments first):")
        for m in dict.fromkeys(b.missing):
            print("  -", m)
    if b.todo:
        print(f"\nStill to write ({len(b.todo)}):")
        for t in b.todo:
            print("  -", t)


if __name__ == "__main__":
    main()
