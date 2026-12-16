"""Class-wise results from the stored probe predictions: per-class recall table, confusion matrices and an
embedding projection of the test features.

Inputs are the per-image prediction files written by probe.py (results/probe/<model>/<dataset>/seed<k>.npz, with
the index rows, targets and class probabilities of the test set) and, for the projection, the extracted features.
The predicted class is the argmax of the probabilities. Predictions of all seeds are pooled before the confusion
matrix is formed; for the datasets with an official test partition the five seeds share the same test images.

Outputs (in --out):
  classwise_recall.tex      per-class recall for each model, one block of rows per dataset
  confusion_matrices.pdf    row-normalised confusion matrices, datasets x models
  embedding_<dataset>.pdf   UMAP projection of the test-set features of each model, coloured by class
  classwise_summary.json    the pooled confusion matrices and the settings used

Usage:
  python pipeline/class_report.py [--datasets breakhis bach bracs sicap panda] [--models ...] [--embedding bracs]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import (CODE_DIR, DATASET_ORDER, MODEL_ORDER, CLASS_NAMES, MODEL_COLORS, dataset_name, model_label,
                    model_name, order_by, setup_matplotlib)

MAIN_MODELS = ["vit_in1k", "ctranspath", "phikon", "conch", "uni2h", "virchow2"]
DEFAULT_DATASETS = ["breakhis", "bach", "bracs", "sicap", "panda"]  # the datasets that are not close to saturation
CLASS_LABELS = dict(CLASS_NAMES)
CLASS_LABELS.update({
    "breakhis": ["Benign", "Malignant"],
    "bracs": ["N", "PB", "UDH", "FEA", "ADH", "DCIS", "IC"],
    "sicap": ["NC", "G3", "G4", "G5"],
    "panda": ["ISUP 0", "ISUP 1", "ISUP 2", "ISUP 3", "ISUP 4", "ISUP 5"],
    "lung": ["Benign", "Adenocarcinoma", "Squamous"],
})
# Okabe-Ito, for up to nine classes
CLASS_COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#999999", "#000000"]


def class_labels(dataset):
    if dataset in CLASS_LABELS:
        return CLASS_LABELS[dataset]
    df = pd.read_csv(os.path.join(CODE_DIR, "indexes", dataset + ".csv"))
    return [str(df.loc[df.label == k, "class_name"].iloc[0]) for k in sorted(df.label.unique())]


def pooled_confusion(results, model, dataset):
    """Confusion matrix (rows = true class, columns = predicted class) summed over the seeds found on disk."""
    d = os.path.join(results, "probe", model, dataset)
    files = sorted(f for f in os.listdir(d) if f.startswith("seed") and f.endswith(".npz"))
    if not files:
        raise RuntimeError(f"no predictions in {d}")
    cm, n_seeds = None, 0
    for f in files:
        z = np.load(os.path.join(d, f), allow_pickle=True)
        y, p = z["targets"].astype(int), z["probs"].argmax(1)
        k = z["probs"].shape[1]
        cm = np.zeros((k, k), dtype=np.int64) if cm is None else cm
        np.add.at(cm, (y, p), 1)
        n_seeds += 1
    return cm, n_seeds


def recall_table(cms, models, datasets, out):
    cols = "ll" + "c" * len(models)
    lines = ["\\begin{tabular}{%s}" % cols, "\\toprule",
             "Dataset & Class & " + " & ".join(model_name(m) for m in models) + " \\\\", "\\midrule"]
    for ds in datasets:
        labels = class_labels(ds)
        for c, lab in enumerate(labels):
            vals = []
            for m in models:
                cm = cms[(m, ds)]
                vals.append(cm[c, c] / cm[c].sum() if cm[c].sum() else float("nan"))
            best = int(np.nanargmax(vals))
            cells = ["\\textbf{%.3f}" % v if i == best else "%.3f" % v for i, v in enumerate(vals)]
            first = ("\\multirow{%d}{*}{%s}" % (len(labels), dataset_name(ds))) if c == 0 else ""
            lines.append("%s & %s & %s \\\\" % (first, lab, " & ".join(cells)))
        if ds != datasets[-1]:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(out, "classwise_recall.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def confusion_figure(cms, models, datasets, out):
    import matplotlib.pyplot as plt
    n_r, n_c = len(datasets), len(models)
    fig, axes = plt.subplots(n_r, n_c, figsize=(7.16, 1.25 * n_r + 0.3), squeeze=False)
    for i, ds in enumerate(datasets):
        labels = class_labels(ds)
        for j, m in enumerate(models):
            ax = axes[i, j]
            cm = cms[(m, ds)].astype(float)
            norm = cm / cm.sum(1, keepdims=True)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            k = len(labels)
            fs = 5 if k <= 4 else 3.6
            for a in range(k):
                for b in range(k):
                    v = norm[a, b]
                    ax.text(b, a, "%d" % round(100 * v), ha="center", va="center", fontsize=fs,
                            color="white" if v > 0.6 else "black")
            ax.set_xticks(range(k))
            ax.set_yticks(range(k))
            short = [l.replace("ISUP ", "") for l in labels]
            ax.set_xticklabels(short if j == 0 or k <= 4 else short, fontsize=4, rotation=90 if k > 4 else 0)
            ax.set_yticklabels(short if j == 0 else [""] * k, fontsize=4)
            ax.tick_params(length=1.5, pad=1)
            if i == 0:
                ax.set_title(model_label(m), fontsize=6, pad=3)
            if j == 0:
                ax.set_ylabel(dataset_name(ds) + "\ntrue class", fontsize=5.5)
            if i == n_r - 1:
                ax.set_xlabel("predicted", fontsize=5)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.95, bottom=0.07, wspace=0.12, hspace=0.45)
    fig.savefig(os.path.join(out, "confusion_matrices.pdf"))
    plt.close(fig)


def embedding_figure(results, models, dataset, out, seed=42, n_neighbors=15, min_dist=0.1):
    import matplotlib.pyplot as plt
    import umap
    from extract import load_features
    labels = class_labels(dataset)
    z = np.load(os.path.join(results, "probe", models[0], dataset, "seed%d.npz" % seed), allow_pickle=True)
    rows, y = z["rows"], z["targets"].astype(int)
    fig, axes = plt.subplots(1, len(models), figsize=(7.16, 1.55), squeeze=False)
    for j, m in enumerate(models):
        feats, _ = load_features(m, dataset)
        x = feats[rows].astype(np.float32)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        emb = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=0).fit_transform(x)
        ax = axes[0, j]
        for c in range(len(labels)):
            sel = y == c
            ax.scatter(emb[sel, 0], emb[sel, 1], s=1.2, c=CLASS_COLORS[c], label=labels[c], linewidths=0,
                       rasterized=True)
        ax.set_title(model_label(m), fontsize=6, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(labels), fontsize=5, frameon=False, markerscale=4,
               handletextpad=0.2, columnspacing=0.8, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.14, wspace=0.05)
    fig.savefig(os.path.join(out, "embedding_%s.pdf" % dataset), dpi=300)
    plt.close(fig)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(CODE_DIR, "results"))
    ap.add_argument("--out", default=os.path.join(CODE_DIR, "generated_classwise"))
    ap.add_argument("--models", nargs="+", default=MAIN_MODELS)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--embedding", nargs="*", default=["bracs"], help="datasets for the UMAP figure")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    setup_matplotlib()
    models = order_by(a.models, MODEL_ORDER)
    datasets = order_by(a.datasets, DATASET_ORDER)
    cms, seeds = {}, {}
    for ds in datasets:
        for m in models:
            cms[(m, ds)], seeds[(m, ds)] = pooled_confusion(a.results, m, ds)
    recall_table(cms, models, datasets, a.out)
    confusion_figure(cms, models, datasets, a.out)
    n_points = {ds: embedding_figure(a.results, models, ds, a.out) for ds in a.embedding}
    summary = {"models": models, "datasets": datasets, "class_labels": {ds: class_labels(ds) for ds in datasets},
               "seeds_pooled": {f"{m}/{ds}": seeds[(m, ds)] for (m, ds) in cms},
               "confusion": {f"{m}/{ds}": cms[(m, ds)].tolist() for (m, ds) in cms},
               "embedding_points": n_points}
    with open(os.path.join(a.out, "classwise_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("written to", a.out)


if __name__ == "__main__":
    main()
