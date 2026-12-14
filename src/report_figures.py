"""
Figure aggiuntive della relazione costruite solo dai risultati salvati.

Legge results/results.json e report/tables/dataset_ton.tex (prodotti da
src/experiments.py) e crea, senza bisogno dei dataset:
  - report/figures/protocol_mix.pdf      composizione per protocollo di ogni tipo di traffico (ToN_IoT)
  - report/figures/detection_map.pdf     quota di blocchi segnalati per tipo/categoria e classificatore
  - report/tables/feature_quality.tex    statistiche di classe, soglie apprese e AUC per protocollo
  - report/tables/stress.tex             F1/FPR di ogni regola nei quattro scenari di valutazione

Uso (dalla radice della repo):
    python src/report_figures.py
"""
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG_DIR = os.path.join(ROOT, "report", "figures")
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.bbox": "tight", "font.family": "serif",
})
COL_W = 3.45
CLF = [("TCP", "TCP"), ("UDP", "UDP"), ("ICMP", "ICMP"), ("Multi-OR", "OR"), ("Multi-AND", "AND"),
       ("Multi-MAJ", "2-of-3"), ("TCP-AND-UDP", "TCP∧UDP"), ("Band-TCP", "Band TCP"), ("Band-Multi", "Band multi")]


def protocol_mix():
    rows = []
    with open(os.path.join(ROOT, "report", "tables", "dataset_ton.tex")) as fh:
        for line in fh:
            if "&" not in line or "all" in line:
                continue
            cells = [c.strip() for c in line.replace("\\\\", "").split("&")]
            rows.append((cells[0], int(re.sub(r"\D", "", cells[1])), *map(float, cells[2:5])))
    rows.sort(key=lambda r: (r[0] != "normal", r[2]))
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for i, (name, col) in enumerate((("TCP", "#3b6ea8"), ("UDP", "#e0a030"), ("ICMP", "#8a5aa8"))):
        v = np.array([r[2 + i] for r in rows])
        ax.barh(y, v, left=left, color=col, label=name, height=0.7, edgecolor="white", lw=0.4)
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r[0]}  ({r[1]:,})" for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of records (%)")
    ax.axhline(y[0] - 0.5, color="black", lw=0.6)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(os.path.join(FIG_DIR, "protocol_mix.pdf"))


def detection_map(res):
    panels = [("(a) ToN_IoT", res["per_category_ton_B100"], "normal"),
              ("(b) UNSW-NB15", res["per_category_unsw_B100"], "Normal")]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"wspace": 0.55})
    for ax, (title, d, normal) in zip(axes, panels):
        cats = [normal] + sorted((c for c in d if c != normal and d[c]["blocks"] > 0),
                                 key=lambda c: -d[c]["tcp_mean"])
        m = np.array([[d[c][k] for k, _ in CLF] for c in cats])
        ax.imshow(m, cmap="Greys", vmin=0, vmax=2.4, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                bad = (i == 0 and m[i, j] > 0.02) or (i > 0 and m[i, j] < 0.5)
                ax.text(j, i, f"{m[i, j]:.2f}".replace("0.", ".").replace("1.00", "1"), ha="center",
                        va="center", fontsize=5.8, color="#b00000" if bad else "black",
                        fontweight="bold" if bad else "normal")
        ax.set_xticks(range(len(CLF)))
        ax.set_xticklabels([n for _, n in CLF], rotation=45, ha="right")
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels([f"{c} (FPR)" if c == normal else f"{c} [{d[c]['tcp_mean']:.2f}]" for c in cats])
        ax.axhline(0.5, color="black", lw=0.8)
        ax.set_title(title)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(os.path.join(FIG_DIR, "detection_map.pdf"))


TEX = {"TCP": "TCP only", "UDP": "UDP only", "ICMP": "ICMP only", "Multi-OR": "Multi (OR)",
       "Multi-AND": "Multi (AND)", "Multi-MAJ": "Multi (2-of-3)", "TCP-AND-UDP": r"TCP $\wedge$ UDP",
       "Band-TCP": r"Band TCP", "Band-Multi": r"Band multi"}


def write_tex(name, text):
    with open(os.path.join(ROOT, "report", "tables", name + ".tex"), "w") as fh:
        fh.write(text)


def feature_quality(res):
    th, auc = res["thresholds_seed42"], res["roc_auc"]
    rows = []
    for p in ("tcp", "udp", "icmp"):
        z = th["zscore"][p]
        sep = abs(z["mu_m"] - z["mu_b"]) / z["sig_b"]
        rows.append(f"{p.upper()} & {z['mu_b']:.3f}$\\pm${z['sig_b']:.3f} & {z['mu_m']:.3f}$\\pm${z['sig_m']:.3f} & "
                    f"{sep:.1f} & ${'>' if z['dir'] == 'greater' else '<'}$ & {z['thr']:.3f} & "
                    f"{th['gauss'][p]['thr']:.3f} & {th['youden'][p]['thr']:.3f} & "
                    f"{auc['25'][p]:.2f} & {auc['5'][p]:.2f} \\\\")
    write_tex("feature_quality", "\n".join(rows) + "\n")


def stress(res):
    pure = res["main_pure_B500"]["zscore"]
    chrono = res["mixed"]["file_order"]["metrics"]
    temporal = res["mixed"]["chrono_split"]["metrics"]
    within, cross = res["unsw"]["within"], res["unsw"]["cross_from_ton"]
    rows = []
    for k in TEX:
        cells = [pure[k]["F1"][0], pure[k]["FPR"][0], chrono[k]["F1"][0], chrono[k]["FPR"][0],
                 temporal[k]["F1"], temporal[k]["FPR"], within[k]["F1"][0], cross[k]["F1"][0]]
        rows.append(TEX[k] + " & " + " & ".join(f"{c:.2f}" for c in cells) + " \\\\")
    write_tex("stress", "\n".join(rows) + "\n")


if __name__ == "__main__":
    with open(os.path.join(ROOT, "results", "results.json")) as fh:
        results = json.load(fh)
    protocol_mix()
    detection_map(results)
    feature_quality(results)
    stress(results)
