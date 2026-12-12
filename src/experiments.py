"""
Esperimenti completi per la relazione.

Esegue tutte le analisi sul dataset ToN_IoT (e UNSW-NB15 per la generalizzazione),
salva le figure in report/figures/ (PDF), le tabelle LaTeX in report/tables/ e
i risultati numerici in results/results.json.

Uso (dalla radice della repo):
    python src/experiments.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
from classifiers import classify_band, classify_multi, classify_tcp_and_udp, evaluate_rule  # noqa: E402
from metrics import calculate_metrics  # noqa: E402
from optimizer import find_best_threshold  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG_DIR = os.path.join(ROOT, "report", "figures")
TAB_DIR = os.path.join(ROOT, "report", "tables")
RES_DIR = os.path.join(ROOT, "results")
for d in (FIG_DIR, TAB_DIR, RES_DIR):
    os.makedirs(d, exist_ok=True)

PROTOS = ("tcp", "udp", "icmp")
SEEDS = list(range(10))
MAIN_B = 500
COL_W = 3.45  # larghezza colonna IEEE in pollici

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.3, "font.family": "serif",
})
C_BEN, C_MAL = "#1f77b4", "#d62728"

# Classificatori confrontati: nome -> funzione(features, rules) -> etichetta
CLASSIFIERS = {
    "TCP": lambda f, r: "Malevolent" if evaluate_rule(f["tcp"], r["tcp"]) else "Benevolent",
    "UDP": lambda f, r: "Malevolent" if evaluate_rule(f["udp"], r["udp"]) else "Benevolent",
    "ICMP": lambda f, r: "Malevolent" if evaluate_rule(f["icmp"], r["icmp"]) else "Benevolent",
    "Multi-OR": lambda f, r: classify_multi(f, r, logic="or"),
    "Multi-AND": lambda f, r: classify_multi(f, r, logic="and"),
    "Multi-MAJ": lambda f, r: classify_multi(f, r, logic="majority"),
    "TCP-AND-UDP": lambda f, r: classify_tcp_and_udp(f, r),
    "Band-TCP": lambda f, r: classify_band(f, r, ("tcp",), k=3.0),
    "Band-Multi": lambda f, r: classify_band(f, r, ("tcp", "udp", "icmp"), k=3.0),
}
TEX_NAME = {
    "TCP": "TCP only", "UDP": "UDP only", "ICMP": "ICMP only", "Multi-OR": "Multi (OR)",
    "Multi-AND": "Multi (AND)", "Multi-MAJ": "Multi (2-of-3)", "TCP-AND-UDP": r"TCP $\wedge$ UDP",
    "Band-TCP": r"Band TCP ($3\sigma$)", "Band-Multi": r"Band multi ($3\sigma$)",
}
RESULTS = {}


# ----------------------------------------------------------------------------------------
# Caricamento dati
# ----------------------------------------------------------------------------------------
def load_ton():
    df = pd.read_csv(config.TON_IOT_CONFIG["file_path"], low_memory=False)
    df["proto"] = df["proto"].astype(str).str.lower().str.strip()
    df = df[df["proto"].isin(PROTOS)].copy()
    df["original_type"] = df["type"].astype(str).str.strip()
    df["label"] = np.where(df["original_type"] == "normal", "Benevolent", "Malevolent")
    return df[["ts", "proto", "original_type", "label"]].reset_index(drop=True)


def load_unsw():
    frames = []
    for name in ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"):
        frames.append(pd.read_csv(os.path.join(config.DATA_DIR, name), low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    df["proto"] = df["proto"].astype(str).str.lower().str.strip()
    df = df[df["proto"].isin(PROTOS)].copy()
    df["original_type"] = df["attack_cat"].fillna("Normal").astype(str).str.strip()
    df["label"] = np.where(df["label"] == 0, "Benevolent", "Malevolent")
    return df[["proto", "original_type", "label"]].reset_index(drop=True)


# ----------------------------------------------------------------------------------------
# Blocchi e feature (versione vettoriale di features.extract_protocol_percentages)
# ----------------------------------------------------------------------------------------
def block_features(df, B):
    """Divide df (nell'ordine dato) in blocchi da B record e calcola % TCP/UDP/ICMP ed etichette."""
    n = len(df) // B
    if n == 0:
        return []
    proto = df["proto"].to_numpy()[: n * B].reshape(n, B)
    mal = (df["label"].to_numpy()[: n * B] == "Malevolent").reshape(n, B)
    orig = df["original_type"].to_numpy()[: n * B].reshape(n, B)
    fr = {p: (proto == p).mean(axis=1) for p in PROTOS}
    mal_frac = mal.mean(axis=1)
    feats = []
    for i in range(n):
        vals, cnt = np.unique(orig[i], return_counts=True)
        feats.append({
            "tcp": float(fr["tcp"][i]), "udp": float(fr["udp"][i]), "icmp": float(fr["icmp"][i]),
            "true_label": "Malevolent" if mal_frac[i] > 0.5 else "Benevolent",
            "original_type": vals[np.argmax(cnt)], "mal_frac": float(mal_frac[i]),
        })
    return feats


def pure_blocks(df, B, seed):
    """Shuffle globale + blocchi a classe singola (protocollo del laboratorio)."""
    d = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return block_features(d[d["label"] == "Benevolent"], B) + block_features(d[d["label"] == "Malevolent"], B)


def split(feats, seed, test_size=0.3):
    """Split stratificato dei blocchi (stessa logica di data_loader.train_test_split_subsets)."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for lab in ("Benevolent", "Malevolent"):
        g = [f for f in feats if f["true_label"] == lab]
        idx = rng.permutation(len(g))
        k = int(round(len(g) * test_size))
        test += [g[i] for i in idx[:k]]
        train += [g[i] for i in idx[k:]]
    return train, test


def split_records(df, seed, test_size=0.3):
    """Split stratificato per categoria a livello di record."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for _, g in df.groupby("original_type"):
        idx = rng.permutation(g.index.to_numpy())
        test_idx.append(idx[: int(round(len(idx) * test_size))])
    test_idx = np.concatenate(test_idx)
    mask = df.index.isin(test_idx)
    return df[~mask], df[mask]


def learn_rules(train, method="zscore"):
    labels = [f["true_label"] for f in train]
    return {p: find_best_threshold(train, labels, protocol=p, method=method, verbose=False) for p in PROTOS}


def evaluate(rules, test, names=None):
    names = names or list(CLASSIFIERS)
    labels = [f["true_label"] for f in test]
    return {n: calculate_metrics(labels, [CLASSIFIERS[n](f, rules) for f in test]) for n in names}


def detection_rate(rules, feats, name):
    if not feats:
        return float("nan")
    return float(np.mean([CLASSIFIERS[name](f, rules) == "Malevolent" for f in feats]))


def agg(runs, keys=("Precision", "Recall", "FPR", "F1", "Accuracy")):
    """Media e deviazione standard delle metriche su piu' seed."""
    out = {}
    for name in runs[0]:
        out[name] = {k: (float(np.mean([r[name][k] for r in runs])), float(np.std([r[name][k] for r in runs])))
                     for k in keys}
    return out


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)


def write_tex(name, text):
    with open(os.path.join(TAB_DIR, name + ".tex"), "w") as fh:
        fh.write(text)


def fmt(m, s=None, d=3):
    return f"{m:.{d}f}" if s is None else f"{m:.{d}f}$\\pm${s:.{d}f}"


# ----------------------------------------------------------------------------------------
# E0 - Statistiche del dataset
# ----------------------------------------------------------------------------------------
def e0_dataset(ton, unsw):
    tab = pd.crosstab(ton["original_type"], ton["proto"]).reindex(columns=list(PROTOS), fill_value=0)
    tab["total"] = tab.sum(axis=1)
    order = ["normal"] + sorted(c for c in tab.index if c != "normal")
    tab = tab.loc[order]
    rows = []
    for cat, r in tab.iterrows():
        sh = r[list(PROTOS)] / r["total"] * 100
        rows.append(f"{cat} & {r['total']:,} & {sh['tcp']:.1f} & {sh['udp']:.1f} & {sh['icmp']:.2f} \\\\")
    tot = tab[list(PROTOS)].sum()
    n_tot = int(tot.sum())
    rows.append("\\midrule")
    rows.append(f"\\textbf{{all}} & {n_tot:,} & {tot['tcp'] / n_tot * 100:.1f} & {tot['udp'] / n_tot * 100:.1f} & "
                f"{tot['icmp'] / n_tot * 100:.2f} \\\\")
    write_tex("dataset_ton", "\n".join(rows).replace(",", "{,}") + "\n")
    RESULTS["dataset"] = {
        "ton_records": n_tot,
        "ton_normal": int(tab.loc["normal", "total"]),
        "ton_attack": int(n_tot - tab.loc["normal", "total"]),
        "unsw_records": int(len(unsw)),
        "unsw_normal": int((unsw["label"] == "Benevolent").sum()),
        "unsw_attack": int((unsw["label"] == "Malevolent").sum()),
        "unsw_icmp": int((unsw["proto"] == "icmp").sum()),
    }
    # ripartizione per classe binaria
    for lab in ("Benevolent", "Malevolent"):
        s = ton[ton["label"] == lab]["proto"].value_counts(normalize=True)
        RESULTS["dataset"][f"ton_{lab}_share"] = {p: float(s.get(p, 0)) for p in PROTOS}


# ----------------------------------------------------------------------------------------
# E1 - Effetto dello shuffling (come nel laboratorio, blocchi da 1000)
# ----------------------------------------------------------------------------------------
def e1_shuffling(ton):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.0), sharey=True)
    for ax, (title, d) in zip(axes, [("(a) original file order", ton),
                                     ("(b) after global shuffling", ton.sample(frac=1, random_state=42))]):
        for lab, c, mk in (("Benevolent", C_BEN, "o"), ("Malevolent", C_MAL, "x")):
            f = block_features(d[d["label"] == lab], 1000)
            ax.plot(range(len(f)), [x["tcp"] for x in f], mk, ms=2, color=c, label=lab, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("block index (1000 records per block)")
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("TCP fraction")
    axes[0].legend(loc="lower right", markerscale=3)
    save(fig, "shuffling")


# ----------------------------------------------------------------------------------------
# E2 - Distribuzioni delle feature e soglie
# ----------------------------------------------------------------------------------------
def e2_distributions(ton):
    feats = pure_blocks(ton, MAIN_B, 42)
    train, _ = split(feats, 42)
    rules_z = learn_rules(train, "zscore")
    rules_g = learn_rules(train, "gauss")
    rules_y = learn_rules(train, "youden")
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 2, 1.9))
    for ax, p in zip(axes, PROTOS):
        b = np.array([f[p] for f in train if f["true_label"] == "Benevolent"])
        m = np.array([f[p] for f in train if f["true_label"] == "Malevolent"])
        lo, hi = min(b.min(), m.min()), max(b.max(), m.max())
        pad = (hi - lo) * 0.08 + 1e-3
        bins = np.linspace(lo - pad, hi + pad, 60)
        ax.hist(b, bins=bins, density=True, alpha=0.45, color=C_BEN, label="Benevolent")
        ax.hist(m, bins=bins, density=True, alpha=0.45, color=C_MAL, label="Malevolent")
        x = np.linspace(lo - pad, hi + pad, 400)
        r = rules_z[p]
        for mu, sg, c in ((r["mu_b"], r["sig_b"], C_BEN), (r["mu_m"], r["sig_m"], C_MAL)):
            ax.plot(x, np.exp(-((x - mu) ** 2) / (2 * sg ** 2)) / (sg * np.sqrt(2 * np.pi)), color=c, lw=1)
        ax.axvline(rules_z[p]["threshold"], color="green", ls="--", lw=1, label="z-score thr.")
        ax.axvline(rules_g[p]["threshold"], color="purple", ls=":", lw=1.2, label="Gaussian int.")
        ax.set_title(f"{p.upper()} fraction")
        ax.set_yticks([])
    axes[0].legend(loc="upper center", fontsize=5.5)
    save(fig, "distributions")
    RESULTS["thresholds_seed42"] = {
        m: {p: {"thr": float(r[p]["threshold"]), "dir": r[p]["direction"], "mu_b": float(r[p]["mu_b"]),
                "sig_b": float(r[p]["sig_b"]), "mu_m": float(r[p]["mu_m"]), "sig_m": float(r[p]["sig_m"])}
            for p in PROTOS}
        for m, r in (("zscore", rules_z), ("gauss", rules_g), ("youden", rules_y))
    }
    rows = []
    for p in PROTOS:
        r = rules_z[p]
        rows.append(f"{p.upper()} & {r['mu_b']:.3f} & {r['sig_b']:.3f} & {r['mu_m']:.3f} & {r['sig_m']:.3f} & "
                    f"{'$>$' if r['direction'] == 'greater' else '$<$'} & {rules_z[p]['threshold']:.3f} & "
                    f"{rules_g[p]['threshold']:.3f} & {rules_y[p]['threshold']:.3f} \\\\")
    write_tex("thresholds", "\n".join(rows) + "\n")


# ----------------------------------------------------------------------------------------
# E3 + E4 - Confronto classificatori e metodi di soglia (10 seed)
# ----------------------------------------------------------------------------------------
def e3_e4_main(ton):
    runs = {m: [] for m in ("zscore", "gauss", "youden")}
    for s in SEEDS:
        train, test = split(pure_blocks(ton, MAIN_B, s), s)
        for m in runs:
            runs[m].append(evaluate(learn_rules(train, m), test))
    res = {m: agg(r) for m, r in runs.items()}
    RESULTS["main_pure_B500"] = res
    RESULTS["main_counts"] = {"blocks": len(train) + len(test), "train": len(train), "test": len(test)}

    rows = []
    for n in CLASSIFIERS:
        r = res["zscore"][n]
        rows.append(f"{TEX_NAME[n]} & " + " & ".join(fmt(*r[k]) for k in ("Precision", "Recall", "FPR", "F1",
                                                                           "Accuracy")) + " \\\\")
    write_tex("main_pure", "\n".join(rows) + "\n")

    # confronto dei metodi di soglia su blocchi piccoli (B=25), dove le classi si sovrappongono
    small = {m: [] for m in ("zscore", "gauss", "youden")}
    for s in SEEDS:
        train, test = split(pure_blocks(ton, 25, s), s)
        for m in small:
            small[m].append(evaluate(learn_rules(train, m), test))
    res_s = {m: agg(r) for m, r in small.items()}
    RESULTS["methods_B25"] = res_s
    rows = []
    for n in ("TCP", "UDP", "ICMP", "Multi-OR", "Multi-AND", "TCP-AND-UDP"):
        cells = []
        for m in ("zscore", "gauss", "youden"):
            r = res_s[m][n]
            cells += [fmt(r["F1"][0], d=4), fmt(r["FPR"][0], d=4)]
        rows.append(f"{TEX_NAME[n]} & " + " & ".join(cells) + " \\\\")
    write_tex("methods", "\n".join(rows) + "\n")

    # Curve ROC sul test (seed 42) a blocchi da 100 per rendere visibili le differenze
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.1))
    roc_auc = {}
    for ax, B in zip(axes, (25, 5)):
        train, test = split(pure_blocks(ton, B, 42), 42)
        rules = learn_rules(train)
        y = np.array([f["true_label"] == "Malevolent" for f in test])
        roc_auc[B] = {}
        for p, c in zip(PROTOS, ("#2ca02c", "#ff7f0e", "#9467bd")):
            sgn = 1 if rules[p]["direction"] == "greater" else -1
            score = sgn * np.array([f[p] for f in test])
            ths = np.unique(score)[::-1]
            tpr = np.array([0] + [(score[y] >= t).mean() for t in ths] + [1])
            fpr = np.array([0] + [(score[~y] >= t).mean() for t in ths] + [1])
            auc = float(np.trapezoid(tpr, fpr))
            roc_auc[B][p] = auc
            ax.plot(fpr, tpr, color=c, lw=1.2, label=f"{p.upper()} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_xlabel("False Positive Rate")
        ax.set_title(f"({'a' if B == 25 else 'b'}) block size B = {B}")
        ax.legend(loc="lower right")
    axes[0].set_ylabel("True Positive Rate")
    save(fig, "roc")
    RESULTS["roc_auc"] = roc_auc


# ----------------------------------------------------------------------------------------
# E5 - Sensibilita' alla dimensione dei blocchi
# ----------------------------------------------------------------------------------------
def e5_block_size(ton):
    sizes = [10, 25, 50, 100, 250, 500, 1000]
    names = ["TCP", "UDP", "ICMP", "Multi-OR", "Multi-AND", "TCP-AND-UDP", "Band-TCP"]
    res = {}
    for B in sizes:
        runs = []
        for s in SEEDS[:5]:
            train, test = split(pure_blocks(ton, B, s), s)
            runs.append(evaluate(learn_rules(train), test, names))
        res[B] = agg(runs)
    RESULTS["block_size"] = {str(k): v for k, v in res.items()}
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.0))
    styles = {"TCP": ("#2ca02c", "o"), "UDP": ("#ff7f0e", "s"), "ICMP": ("#9467bd", "^"),
              "Multi-OR": ("#d62728", "v"), "Multi-AND": ("#1f77b4", "D"), "TCP-AND-UDP": ("#8c564b", "x"),
              "Band-TCP": ("#e377c2", "*")}
    for ax, k in zip(axes, ("F1", "FPR")):
        for n in names:
            c, mk = styles[n]
            ax.errorbar(sizes, [res[B][n][k][0] for B in sizes], yerr=[res[B][n][k][1] for B in sizes],
                        color=c, marker=mk, ms=3, lw=1, capsize=2, label=TEX_NAME[n].replace("$\\wedge$", "AND"))
        ax.set_xscale("log")
        ax.set_xlabel("block size B (records)")
        ax.set_ylabel(k)
    axes[0].legend(loc="lower right", ncol=2)
    axes[0].set_title("(a) F1-score")
    axes[1].set_title("(b) False Positive Rate")
    save(fig, "block_size")
    rows = []
    for B in sizes:
        rows.append(f"{B} & " + " & ".join(f"{res[B][n]['F1'][0]:.3f} / {res[B][n]['FPR'][0]:.3f}"
                                           for n in ("TCP", "Multi-OR", "Multi-AND", "TCP-AND-UDP", "Band-TCP"))
                    + " \\\\")
    write_tex("block_size", "\n".join(rows) + "\n")


# ----------------------------------------------------------------------------------------
# E6 - Rilevamento per categoria di attacco (blocchi puri per categoria)
# ----------------------------------------------------------------------------------------
def per_category(df, B, seed, normal_name):
    tr, te = split_records(df, seed)
    train, _ = split(pure_blocks(tr, B, seed), seed, test_size=0.0)
    rules = learn_rules(train)
    te = te.sample(frac=1, random_state=seed)
    out = {}
    for cat, g in te.groupby("original_type"):
        feats = block_features(g, B)
        out[cat] = {"blocks": len(feats), "records": int(len(g)),
                    "tcp_mean": float(np.mean([f["tcp"] for f in feats])) if feats else float("nan")}
        for n in CLASSIFIERS:
            out[cat][n] = detection_rate(rules, feats, n)
    return out, rules


def e6_categories(ton, unsw):
    B = 100
    res_t, _ = per_category(ton, B, 42, "normal")
    res_u, _ = per_category(unsw, B, 42, "Normal")
    RESULTS["per_category_ton_B100"] = res_t
    RESULTS["per_category_unsw_B100"] = res_u
    for name, res, normal in (("cat_ton", res_t, "normal"), ("cat_unsw", res_u, "Normal")):
        rows = []
        cats = [normal] + sorted(c for c in res if c != normal)
        for c in cats:
            r = res[c]
            if r["blocks"] == 0:
                continue
            label = f"\\textit{{{c}}} (FPR)" if c == normal else c
            rows.append(f"{label} & {r['blocks']} & {r['tcp_mean']:.2f} & " +
                        " & ".join(f"{r[n]:.2f}" for n in ("TCP", "ICMP", "Multi-OR", "Multi-AND",
                                                            "Band-TCP", "Band-Multi")) + " \\\\")
            if c == normal:
                rows.append("\\midrule")
        write_tex(name, "\n".join(rows) + "\n")


# ----------------------------------------------------------------------------------------
# E7 - Blocchi contaminati: frazione di attacco variabile
# ----------------------------------------------------------------------------------------
def e7_contamination(ton):
    B, n_blocks = MAIN_B, 300
    fracs = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0]
    names = ["TCP", "UDP", "ICMP", "Multi-OR", "Multi-AND", "TCP-AND-UDP", "Band-TCP", "Band-Multi"]
    curves = {n: [] for n in names}
    for s in SEEDS[:5]:
        tr, te = split_records(ton, s)
        train, _ = split(pure_blocks(tr, B, s), s, test_size=0.0)
        rules = learn_rules(train)
        rng = np.random.default_rng(s)
        ben = te[te["label"] == "Benevolent"]["proto"].to_numpy()
        mal = te[te["label"] == "Malevolent"]["proto"].to_numpy()
        per_seed = {n: [] for n in names}
        for p in fracs:
            k = int(round(p * B))
            feats = []
            for _ in range(n_blocks):
                blk = np.concatenate([rng.choice(mal, k, replace=False), rng.choice(ben, B - k, replace=False)])
                feats.append({q: float((blk == q).mean()) for q in PROTOS})
            for n in names:
                per_seed[n].append(detection_rate(rules, feats, n))
        for n in names:
            curves[n].append(per_seed[n])
    RESULTS["contamination"] = {"fracs": fracs,
                                "mean": {n: list(np.mean(curves[n], axis=0)) for n in names}}
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    styles = {"TCP": ("#2ca02c", "o"), "UDP": ("#ff7f0e", "s"), "ICMP": ("#9467bd", "^"),
              "Multi-OR": ("#d62728", "v"), "Multi-AND": ("#1f77b4", "D"), "TCP-AND-UDP": ("#8c564b", "x"),
              "Band-TCP": ("#e377c2", "*"), "Band-Multi": ("#17becf", "P")}
    for n in names:
        c, mk = styles[n]
        ax.plot(np.array(fracs) * 100, np.mean(curves[n], axis=0), color=c, marker=mk, ms=3, lw=1,
                label=TEX_NAME[n].replace("$\\wedge$", "AND"))
    ax.axvline(50, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("malicious records in the block (%)")
    ax.set_ylabel("fraction of blocks flagged")
    ax.legend(loc="center", bbox_to_anchor=(0.45, 0.55), fontsize=5.5)
    save(fig, "contamination")


# ----------------------------------------------------------------------------------------
# E8 - Traffico misto realistico (ordine cronologico, senza shuffle)
# ----------------------------------------------------------------------------------------
def e8_mixed(ton):
    out = {}
    chrono = ton.sort_values("ts", kind="stable").reset_index(drop=True)
    shuffled = ton.sample(frac=1, random_state=42).reset_index(drop=True)
    for name, d in (("file_order", ton), ("chronological", chrono), ("shuffled", shuffled)):
        feats = block_features(d, MAIN_B)
        labs = [f["true_label"] for f in feats]
        mf = np.array([f["mal_frac"] for f in feats])
        info = {"blocks": len(feats), "benign_blocks": labs.count("Benevolent"),
                "malicious_blocks": labs.count("Malevolent"),
                "impure_blocks": int(((mf > 0.05) & (mf < 0.95)).sum())}
        if 0 < info["benign_blocks"] < len(feats):
            r0 = learn_rules(split(feats, 0)[0])
            info["profile"] = {p: {"mu_b": float(r0[p]["mu_b"]), "sig_b": float(r0[p]["sig_b"]),
                                   "mu_m": float(r0[p]["mu_m"]), "sig_m": float(r0[p]["sig_m"])} for p in PROTOS}
            runs = [evaluate(learn_rules(tr), te) for tr, te in (split(feats, s) for s in SEEDS)]
            info["metrics"] = agg(runs)
        out[name] = info
    # split temporale: primi 70% dei blocchi (in ordine cronologico) per il training
    feats = block_features(chrono, MAIN_B)
    k = int(len(feats) * 0.7)
    tr, te = feats[:k], feats[k:]
    out["chrono_split"] = {"train_benign": sum(f["true_label"] == "Benevolent" for f in tr),
                           "train_mal": sum(f["true_label"] == "Malevolent" for f in tr),
                           "test_benign": sum(f["true_label"] == "Benevolent" for f in te),
                           "test_mal": sum(f["true_label"] == "Malevolent" for f in te)}
    if out["chrono_split"]["train_mal"] and out["chrono_split"]["train_benign"]:
        out["chrono_split"]["metrics"] = evaluate(learn_rules(tr), te)
    RESULTS["mixed"] = out
    rows = []
    for n in CLASSIFIERS:
        cells = []
        m = out["chronological"].get("metrics")
        cells += [fmt(*m[n]["Recall"]), fmt(*m[n]["FPR"]), fmt(*m[n]["F1"])]
        t = out["chrono_split"].get("metrics")
        cells += [fmt(t[n]["Recall"]), fmt(t[n]["FPR"]), fmt(t[n]["F1"])] if t else ["--"] * 3
        rows.append(f"{TEX_NAME[n]} & " + " & ".join(cells) + " \\\\")
    write_tex("mixed", "\n".join(rows) + "\n")

    # figura: frazione di record malevoli per blocco nei tre ordinamenti
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    for name, c in (("chronological", "#d62728"), ("shuffled", "#1f77b4")):
        d = {"file_order": ton, "chronological": chrono, "shuffled": shuffled}[name]
        f = block_features(d, MAIN_B)
        ax.plot([x["mal_frac"] for x in f], lw=0.6, color=c, label=name.replace("_", " "))
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xlabel("block index (B = 500)")
    ax.set_ylabel("malicious fraction")
    ax.legend(loc="upper right", fontsize=6)
    save(fig, "mixed_blocks")


# ----------------------------------------------------------------------------------------
# E9 - Generalizzazione su UNSW-NB15
# ----------------------------------------------------------------------------------------
def e9_unsw(ton, unsw):
    runs, cross = [], []
    for s in SEEDS:
        train, test = split(pure_blocks(unsw, MAIN_B, s), s)
        runs.append(evaluate(learn_rules(train), test))
        ton_train, _ = split(pure_blocks(ton, MAIN_B, s), s)
        cross.append(evaluate(learn_rules(ton_train), test))
    res, res_x = agg(runs), agg(cross)
    train, test = split(pure_blocks(unsw, MAIN_B, 42), 42)
    rules = learn_rules(train)
    RESULTS["unsw"] = {"within": res, "cross_from_ton": res_x, "blocks": len(train) + len(test),
                       "rules_seed42": {p: {"thr": float(rules[p]["threshold"]), "dir": rules[p]["direction"],
                                            "mu_b": float(rules[p]["mu_b"]), "mu_m": float(rules[p]["mu_m"])}
                                        for p in PROTOS}}
    rows = []
    for n in CLASSIFIERS:
        rows.append(f"{TEX_NAME[n]} & {fmt(*res[n]['Recall'])} & {fmt(*res[n]['FPR'])} & {fmt(*res[n]['F1'])} & "
                    f"{fmt(res_x[n]['Recall'][0])} & {fmt(res_x[n]['FPR'][0])} & {fmt(res_x[n]['F1'][0])} \\\\")
    write_tex("unsw", "\n".join(rows) + "\n")


def main():
    print("Caricamento dataset...")
    ton, unsw = load_ton(), load_unsw()
    steps = [("E0 dataset", lambda: e0_dataset(ton, unsw)), ("E1 shuffling", lambda: e1_shuffling(ton)),
             ("E2 distribuzioni", lambda: e2_distributions(ton)), ("E3/E4 confronto", lambda: e3_e4_main(ton)),
             ("E5 dimensione blocchi", lambda: e5_block_size(ton)),
             ("E6 per categoria", lambda: e6_categories(ton, unsw)),
             ("E7 contaminazione", lambda: e7_contamination(ton)), ("E8 traffico misto", lambda: e8_mixed(ton)),
             ("E9 UNSW-NB15", lambda: e9_unsw(ton, unsw))]
    for name, fn in steps:
        print(f"[{name}]")
        fn()
    with open(os.path.join(RES_DIR, "results.json"), "w") as fh:
        json.dump(RESULTS, fh, indent=1, default=float)
    print(f"Fatto. Figure in {FIG_DIR}, tabelle in {TAB_DIR}, risultati in {RES_DIR}/results.json")


if __name__ == "__main__":
    main()
