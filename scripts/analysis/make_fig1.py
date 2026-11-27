"""Figure 1 of the paper from data/.

    python analysis/make_fig1.py [--lang ko|en]      # writes results/figures/fig1.{pdf,png}

(a) Linear-probe R^2 of the object shift per language-model layer (thick: seed mean, thin: individual seeds;
    the three frozen policies share one VLM, so Frozen has a single line).
(b) Standard Object success rate vs position-tracking ratio tau (seed means; bars = min and max over seeds).
"""
import argparse
import collections
import csv
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data", ROOT / "results" / "figures"
SEEDS = (42, 43, 44)
LAYERS = [4, 8, 12, 16, 20, 24, 28]
CONDS = ["frozen", "first7", "middle7", "last7", "all_r2", "all_r16"]
COL = {"frozen": "#666666", "first7": "#2a9d3a", "middle7": "#7b2d8e", "last7": "#f08a24", "all_r2": "#3fa0e0", "all_r16": "#1f3fbf"}
TXT = {
    "ko": dict(frozen="동결", first7="전반 7층", middle7="중간 7층", last7="후반 7층", all_r2="전체 층 r2", all_r16="전체 층 r16",
               ta="(a) 층별 위치 정보 판독", tb="(b) Object 성공률과 위치 추종률", xa="언어 모델 층", ya="위치 판독 $R^2$",
               xb="표준 Object 성공률 (%)", yb="위치 추종률 τ"),
    "en": dict(frozen="Frozen", first7="First-7", middle7="Middle-7", last7="Last-7", all_r2="All layers r2", all_r16="All layers r16",
               ta="(a) Position probe per layer", tb="(b) Object success vs tracking ratio", xa="Language-model layer",
               ya="Probe $R^2$", xb="Standard Object success (%)", yb="Tracking ratio τ"),
}


def read(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["ko", "en"], default="ko")
    lang = ap.parse_args().lang
    if lang == "ko":
        names = {f.name for f in font_manager.fontManager.ttflist}
        # Noto CJK .ttc files are often registered under their first face (e.g. "Noto Sans CJK JP"), which also has Hangul
        fam = sorted(n for n in names if "Nanum" in n or "Sans CJK" in n or "Malgun" in n)
        fam.sort(key=lambda n: ("KR" not in n and "Nanum" not in n))
        if not fam:
            print("No Korean font found (e.g. Noto Sans CJK KR); falling back to --lang en")
            lang = "en"
        else:
            plt.rcParams["font.family"] = fam[0]
    T = TXT[lang]
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "axes.unicode_minus": False, "pdf.fonttype": 42})

    r2 = collections.defaultdict(dict)
    for r in read("position_probe.csv"):
        r2[r["model"]][int(r["layer"])] = float(r["r2"])
    std = collections.defaultdict(list)
    for r in read("standard_eval.csv"):
        if r["suite"] == "object":
            std[r["policy"]].append(int(r["success"]))
    taus = collections.defaultdict(list)
    for r in read("object_shift.csv"):
        if r["along_cm"] != "":
            taus[r["policy"]].append(float(r["along_cm"]) / float(r["shift_cm"]))

    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 5.6), gridspec_kw=dict(hspace=0.55))
    a.axvspan(10.5, 17.5, color="#fde3c8", alpha=0.6, lw=0)
    a.axvspan(21.5, 28.5, color="#fcd9e3", alpha=0.6, lw=0)
    for c in CONDS:
        pols = [f"{c}_s42"] if c == "frozen" else [f"{c}_s{s}" for s in SEEDS]
        ys = np.array([[r2[p][l] for l in LAYERS] for p in pols])
        if len(pols) > 1:
            for y in ys:
                a.plot(LAYERS, y, color=COL[c], lw=0.5, alpha=0.35)
        a.plot(LAYERS, ys.mean(0), color=COL[c], lw=1.4, marker="o", ms=2.5, label=T[c])
    a.set_xticks(LAYERS)
    a.set_xlim(2.5, 29)
    a.set_ylim(0.6, 0.9)
    a.set_xlabel(T["xa"])
    a.set_ylabel(T["ya"])
    a.set_title(T["ta"], fontsize=8)

    b.axvspan(69, 74.5, color="#dddddd", alpha=0.7, lw=0)
    for c in CONDS:
        pols = [f"{c}_s{s}" for s in SEEDS]
        x = np.mean([100 * np.mean(std[p]) for p in pols])
        t = [float(np.median(taus[p])) for p in pols]
        m = float(np.mean(t))
        b.errorbar(x, m, yerr=[[m - min(t)], [max(t) - m]], fmt="o", color=COL[c], ms=3.5, capsize=2, lw=0.9)
    b.set_xlim(50, 93)
    b.set_ylim(0.2, 0.7)
    b.set_xlabel(T["xb"])
    b.set_ylabel(T["yb"])
    b.set_title(T["tb"], fontsize=8)
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=7)
    fig.subplots_adjust(bottom=0.15)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / "fig1.pdf")


if __name__ == "__main__":
    main()
