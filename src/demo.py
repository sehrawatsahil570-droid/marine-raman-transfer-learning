"""Live demo: classify marine Raman spectra with the already-trained models.

Run from the project root (takes a few seconds, no training needed):
    python src/demo.py                 # accuracy check + 5 random spectra
    python src/demo.py --n 10          # show 10 random spectra
    python src/demo.py --index 523     # classify one specific spectrum (0-1137)
    python src/demo.py --show          # also open the plot window
    python src/demo.py --train-demo    # watch the ResNet train for 10 epochs (~15 s)

Each spectrum is classified by the model of the fold in which it was a TEST
spectrum, so the model never saw it during training.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import COMMON_GRID, MARINE_CLASS_NAMES, load_marine_processed
from evaluation import OUTPUT_DIR, get_folds
from models import ResNet1D

MODEL_DIR = OUTPUT_DIR / "models"
METHODS = {"resnet_scratch": "From scratch", "transfer_finetune": "Transfer learning"}


def load_model(method: str, fold: int) -> ResNet1D:
    model = ResNet1D(n_classes=8)
    model.load_state_dict(torch.load(MODEL_DIR / f"{method}_fold{fold}.pt", map_location="cpu"))
    return model.eval()


@torch.no_grad()
def predict(model, X):
    return torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=5, help="number of random spectra to show")
    ap.add_argument("--index", type=int, help="classify one specific spectrum (0-1137)")
    ap.add_argument("--seed", type=int, default=None, help="random seed for picking spectra")
    ap.add_argument("--show", action="store_true", help="open the plot window")
    ap.add_argument("--train-demo", action="store_true", help="train a ResNet for 10 epochs to show training")
    args = ap.parse_args()

    X, y = load_marine_processed()
    folds = get_folds(y)
    fold_of = np.empty(len(y), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_of[te] = k

    print("=" * 66)
    print(" Marine pathogen identification from Raman spectra - live demo")
    print("=" * 66)
    print(f" Dataset: {len(y)} spectra, 8 strains, {X.shape[1]} points (600-1790 cm^-1)\n")

    # 1. Recompute the headline accuracy from the saved models
    print("1) Accuracy of the trained models on their test folds (5-fold CV)")
    probs = {m: np.zeros((len(y), 8), dtype=np.float32) for m in METHODS}
    for m in METHODS:
        accs = []
        for k, (_, te) in enumerate(folds):
            p = predict(load_model(m, k), X[te])
            probs[m][te] = p
            accs.append((p.argmax(1) == y[te]).mean())
        wrong = int((probs[m].argmax(1) != y).sum())
        print(f"   {METHODS[m]:<18} accuracy {np.mean(accs) * 100:5.1f}% ± {np.std(accs, ddof=1) * 100:.1f}"
              f"   ({wrong} wrong out of {len(y)})")

    # 2. Classify individual spectra
    rng = np.random.default_rng(args.seed)
    idx = [args.index] if args.index is not None else sorted(rng.choice(len(y), args.n, replace=False))
    print(f"\n2) Classifying {len(idx)} spectr{'um' if len(idx) == 1 else 'a'} the models never trained on")
    print(f"   {'Spectrum':>8}  {'True strain':<12}{'From scratch':<22}{'Transfer learning':<22}")
    for i in idx:
        cells = []
        for m in METHODS:
            p = probs[m][i]
            mark = "OK " if p.argmax() == y[i] else "XX "
            cells.append(f"{mark}{MARINE_CLASS_NAMES[p.argmax()]} ({p.max() * 100:4.1f}%)")
        print(f"   {i:>8}  {MARINE_CLASS_NAMES[y[i]]:<12}{cells[0]:<22}{cells[1]:<22}")

    # 3. Plot the first chosen spectrum with each model's confidence per strain
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    i = idx[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    a1.plot(COMMON_GRID, X[i], color="#257de0", lw=1.2)
    a1.set_title(f"Spectrum {i} (true strain: {MARINE_CLASS_NAMES[y[i]]})", loc="left")
    a1.set_xlabel("Raman shift (cm$^{-1}$)")
    a1.set_ylabel("SNV intensity")
    pos = np.arange(8)
    a2.barh(pos - 0.2, probs["resnet_scratch"][i] * 100, height=0.4, color="#9a9a9a", label="From scratch")
    a2.barh(pos + 0.2, probs["transfer_finetune"][i] * 100, height=0.4, color="#257de0", label="Transfer learning")
    a2.set_yticks(pos, MARINE_CLASS_NAMES)
    a2.invert_yaxis()
    a2.set_xlim(0, 100)
    a2.set_xlabel("Predicted probability (%)")
    a2.set_title("Model confidence per strain", loc="left")
    a2.legend(frameon=False, fontsize=8, loc="lower right")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = OUTPUT_DIR / "demo_prediction.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\n3) Plot of spectrum {i} saved to {out.relative_to(OUTPUT_DIR.parent)}")
    if args.show:
        plt.show()

    # 4. Optional: show training happening live
    if args.train_demo:
        from evaluation import make_train_val_split
        from train_utils import fit
        print("\n4) Training a ResNet from scratch on fold 0 for 10 epochs (demo only)")
        tr, te = folds[0]
        fi, vi = make_train_val_split(tr, y)
        model = ResNet1D(8)
        fit(model, X[fi], y[fi], X[vi], y[vi], max_epochs=10, patience=100, verbose=True)
        acc = (predict(model.cpu().eval(), X[te]).argmax(1) == y[te]).mean()
        print(f"   Test accuracy after only 10 epochs: {acc * 100:.1f}% "
              "(the full run trains until early stopping)")


if __name__ == "__main__":
    main()
