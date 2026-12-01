"""Step 7: build the comparison tables and figures from saved results.

Run from the project root (after baselines, deep_cv and robustness):
    python src/analyze.py
Writes outputs/results_table.md and outputs/figures/*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import COMMON_GRID, MARINE_CLASS_NAMES, load_marine_processed
from evaluation import FRACTIONS, OUTPUT_DIR, RESULTS_DIR, get_folds, latest_result, subsample
from models import ResNet1D

FIG_DIR = OUTPUT_DIR / "figures"
METHODS = [  # (result name, label, colour): the two methods compared
    ("resnet_scratch", "ResNet from scratch", "#9a9a9a"),
    ("transfer_finetune", "ResNet with transfer learning", "#257de0"),
]
# Raman bands commonly assigned in microbial spectra (for annotating importance)
BANDS = {785: "nucleic acids", 1003: "phenylalanine", 1125: "C–C / C–N stretch",
         1250: "amide III", 1335: "adenine, guanine", 1450: "CH₂ (lipids, proteins)",
         1580: "nucleic acids", 1660: "amide I"}

plt.rcParams.update({
    "figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.titlelocation": "left", "axes.titlesize": 11,
})


def pm(d, digits=3):
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"


def load_all():
    res = {}
    for name, _, _ in METHODS:
        for f in FRACTIONS:
            try:
                res[(name, f)] = latest_result(f"{name}_frac{f}")
            except FileNotFoundError:
                pass
    return res


def train_sizes(y, folds):
    return {f: int(np.mean([len(subsample(tr, y, f, k)) for k, (tr, _) in enumerate(folds)])) for f in FRACTIONS}


def write_tables(res, sizes):
    lines = ["# Results", "", "Stratified 5-fold cross-validation, mean ± std over folds.", "",
             "## Full training data", "", "| Method | Accuracy | Macro F1 |", "|---|---|---|"]
    try:
        d = latest_result("dummy_stratified")["summary"]
        lines.append(f"| Chance (stratified guess) | {pm(d['accuracy'])} | {pm(d['macro_f1'])} |")
    except FileNotFoundError:
        pass
    for name, label, _ in METHODS:
        if (name, 1.0) in res:
            s = res[(name, 1.0)]["summary"]
            lines.append(f"| {label} | {pm(s['accuracy'])} | {pm(s['macro_f1'])} |")

    lines += ["", "## Data efficiency: macro F1 vs training-set size", "",
              "| Method | " + " | ".join(f"{int(f * 100)}% (~{sizes[f]} spectra)" for f in FRACTIONS) + " |",
              "|---|" + "---|" * len(FRACTIONS)]
    for name, label, _ in METHODS:
        cells = [pm(res[(name, f)]["summary"]["macro_f1"]) if (name, f) in res else "–" for f in FRACTIONS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Data efficiency: accuracy vs training-set size", "",
              "| Method | " + " | ".join(f"{int(f * 100)}%" for f in FRACTIONS) + " |",
              "|---|" + "---|" * len(FRACTIONS)]
    for name, label, _ in METHODS:
        cells = [pm(res[(name, f)]["summary"]["accuracy"]) if (name, f) in res else "–" for f in FRACTIONS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    rob = RESULTS_DIR / "robustness_blocked_cv.json"
    if rob.exists():
        r = json.loads(rob.read_text())
        lines += ["", "## Leakage check: random vs blocked folds (macro F1, simple classifiers used only as a probe)", "",
                  f"Nearest neighbour of a spectrum is an adjacent row for {r['nn_adjacent_fraction']:.1%} of spectra.", "",
                  "| Model | Random folds | Blocked folds |", "|---|---|---|"]
        for m in ("pca_svm", "logreg"):
            lines.append(f"| {m} | {pm(r['results'][f'{m}_random']['macro_f1'])} | "
                         f"{pm(r['results'][f'{m}_blocked']['macro_f1'])} |")

    pre = RESULTS_DIR / "pretrain_bacteria.json"
    if pre.exists():
        p = json.loads(pre.read_text())
        lines += ["", "## Pretraining (Bacteria-ID, 30 classes)", "",
                  f"- Held-out reference accuracy: {p['heldout_reference_accuracy']:.3f}",
                  f"- 'test' split accuracy (different measurement conditions): {p['test_accuracy']:.3f}",
                  f"- Best epoch {p['history']['best_epoch']} of {p['history']['epochs_run']}, "
                  f"{p['history']['seconds'] / 60:.0f} min"]
    (OUTPUT_DIR / "results_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot_data_efficiency(res, sizes):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xs = [sizes[f] for f in FRACTIONS]
    for name, label, color in METHODS:
        pts = [(sizes[f], res[(name, f)]["summary"]["macro_f1"]) for f in FRACTIONS if (name, f) in res]
        if not pts:
            continue
        x = np.array([p[0] for p in pts])
        m = np.array([p[1]["mean"] for p in pts])
        s = np.array([p[1]["std"] for p in pts])
        ax.fill_between(x, m - s, np.minimum(m + s, 1), color=color, alpha=0.12, lw=0)
        ax.plot(x, m, color=color, lw=2, marker="o", ms=6, label=label,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xscale("log")
    ax.set_xticks(xs, [f"{s}\n({int(f * 100)}%)" for f, s in zip(FRACTIONS, xs)])
    ax.minorticks_off()
    ax.set_xlabel("Training spectra per fold (share of training fold)")
    ax.set_ylabel("Macro F1 on test fold")
    ax.set_ylim(top=1.005)
    ax.set_title("Data efficiency: how many labelled spectra does each method need?")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "data_efficiency.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusions(res, frac):
    names = [m for m in METHODS if (m[0], frac) in res]
    fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (name, label, _) in zip(axes, names):
        cm = np.array(res[(name, frac)]["summary"]["confusion_matrix"])
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(8):
            for j in range(8):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.6 else "#191919")
        ax.set_xticks(range(8), MARINE_CLASS_NAMES, rotation=45, fontsize=7)
        ax.set_yticks(range(8), MARINE_CLASS_NAMES, fontsize=7)
        ax.grid(False)
        ax.set_xlabel("Predicted")
        ax.set_title(label, fontsize=10)
    axes[0].set_ylabel("True strain")
    fig.suptitle(f"Confusion matrices, {int(frac * 100)}% training data (summed over 5 test folds)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"confusion_{int(frac * 100)}pct.png", bbox_inches="tight")
    plt.close(fig)


def plot_per_class(res, frac):
    present = [m for m in METHODS if (m[0], frac) in res]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.8 / len(present)
    for i, (name, label, color) in enumerate(present):
        pc = res[(name, frac)]["summary"]["per_class_f1"]
        x = np.arange(8) + (i - (len(present) - 1) / 2) * w
        ax.bar(x, pc["mean"], width=w * 0.85, color=color, label=label)
    ax.set_xticks(range(8), MARINE_CLASS_NAMES)
    ax.set_ylabel("F1 (mean over folds)")
    lo = min(min(res[(m[0], frac)]["summary"]["per_class_f1"]["mean"]) for m in present)
    ax.set_ylim(max(0, lo - 0.1), 1.0)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Per-strain F1 with {int(frac * 100)}% training data")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"per_class_f1_{int(frac * 100)}pct.png", bbox_inches="tight")
    plt.close(fig)


def saliency(model_prefix, X, y, folds):
    """Gradient x input of the true-class logit, |.| averaged per strain over test folds."""
    imp = np.zeros((8, X.shape[1]))
    counts = np.zeros(8)
    for k, (_, te) in enumerate(folds):
        path = OUTPUT_DIR / "models" / f"{model_prefix}_fold{k}.pt"
        if not path.exists():
            return None
        model = ResNet1D(8)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        x = torch.from_numpy(X[te]).requires_grad_(True)
        logits = model(x)
        logits.gather(1, torch.from_numpy(y[te]).unsqueeze(1)).sum().backward()
        g = (x.grad * x).abs().detach().numpy()
        for c in range(8):
            imp[c] += g[y[te] == c].sum(0)
            counts[c] += (y[te] == c).sum()
    imp /= counts[:, None]
    kernel = np.ones(9) / 9  # light smoothing for readability
    return np.stack([np.convolve(r, kernel, mode="same") for r in imp])


def plot_saliency(X, y, folds):
    imp = saliency("transfer_finetune", X, y, folds)
    title_model = "fine-tuned transfer model"
    if imp is None:
        imp = saliency("resnet_scratch", X, y, folds)
        title_model = "ResNet from scratch"
    if imp is None:
        return None
    overall = imp.mean(0)
    overall /= overall.max()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
    a1.fill_between(COMMON_GRID, overall, color="#257de0", alpha=0.25, lw=0)
    a1.plot(COMMON_GRID, overall, color="#257de0", lw=1.2)
    for wn, name in BANDS.items():
        a1.axvline(wn, color="#999999", lw=0.6, ls=":")
        a1.text(wn, 1.02, name, rotation=60, fontsize=7, color="#666666", ha="left", va="bottom")
    a1.set_ylabel("Importance\n(all strains)")
    a1.set_ylim(0, 1.0)
    a1.set_title(f"Which wavenumbers drive the {title_model}? (|gradient × input|)", pad=70)
    a2.imshow(imp / imp.max(1, keepdims=True), aspect="auto", cmap="Blues",
              extent=[COMMON_GRID[0], COMMON_GRID[-1], 7.5, -0.5])
    a2.set_yticks(range(8), MARINE_CLASS_NAMES, fontsize=8)
    a2.grid(False)
    a2.set_xlabel("Raman shift (cm⁻¹)")
    a2.set_ylabel("Per strain")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "saliency.png", bbox_inches="tight")
    plt.close(fig)
    # top regions (local maxima at least 30 cm^-1 apart)
    order, peaks = np.argsort(overall)[::-1], []
    for i in order:
        if all(abs(COMMON_GRID[i] - COMMON_GRID[j]) > 30 for j in peaks):
            peaks.append(i)
        if len(peaks) == 6:
            break
    return [round(float(COMMON_GRID[i])) for i in sorted(peaks)]


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_marine_processed()
    folds = get_folds(y)
    res = load_all()
    sizes = train_sizes(y, folds)
    write_tables(res, sizes)
    plot_data_efficiency(res, sizes)
    for f in (min(FRACTIONS), 1.0):
        plot_confusions(res, f)
        plot_per_class(res, f)
    peaks = plot_saliency(X, y, folds)
    if peaks:
        print("\nMost important wavenumbers (cm⁻¹):", peaks)
    print(f"\nFigures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
