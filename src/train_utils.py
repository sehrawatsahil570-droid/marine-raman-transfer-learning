"""Training loop with augmentation and early stopping (shared by all deep models)."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Apple-silicon GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random, physically plausible distortions of SNV spectra (training only).

    * intensity scaling   - laser power / focus varies between measurements
    * small wavenumber shift (+/-3 points) - calibration drift
    * sloped baseline     - residual fluorescence background
    * Gaussian noise      - detector noise
    """
    b, n = x.shape
    dev = x.device
    x = x * torch.empty(b, 1, device=dev).uniform_(0.9, 1.1)
    shifts = torch.randint(-3, 4, (b, 1), device=dev)
    idx = (torch.arange(n, device=dev).unsqueeze(0) - shifts).clamp(0, n - 1)
    x = torch.gather(x, 1, idx)
    ramp = torch.linspace(-1, 1, n, device=dev).unsqueeze(0)
    x = x + torch.empty(b, 1, device=dev).uniform_(-0.1, 0.1) * ramp
    x = x + torch.randn_like(x) * torch.empty(b, 1, device=dev).uniform_(0.0, 0.05)
    return x


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device=None, batch_size: int = 512) -> np.ndarray:
    device = device or get_device()
    model.eval().to(device)
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def _evaluate(model, X, y, loss_fn, device, batch_size=512):
    model.eval()
    total, correct, n = 0.0, 0, len(X)
    for i in range(0, n, batch_size):
        xb = X[i:i + batch_size].to(device)
        yb = y[i:i + batch_size].to(device)
        logits = model(xb)
        total += loss_fn(logits, yb).item() * len(xb)
        correct += (logits.argmax(1) == yb).sum().item()
    return total / n, correct / n


def fit(model: nn.Module, X_fit: np.ndarray, y_fit: np.ndarray,
        X_val: np.ndarray, y_val: np.ndarray, *,
        lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 64,
        max_epochs: int = 200, patience: int = 20, use_augment: bool = True,
        freeze_backbone: bool = False, label_smoothing: float = 0.05,
        device=None, verbose: bool = False, seed: int = 42) -> dict:
    """Train `model` in place; keep the weights with the lowest validation loss.

    Early stopping: stop once validation loss has not improved for `patience`
    epochs, then restore the best weights. Returns the training history.
    freeze_backbone=True trains only the head (backbone weights and its
    batch-norm statistics stay fixed).
    """
    device = device or get_device()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model.to(device)

    for p in model.backbone.parameters():
        p.requires_grad = not freeze_backbone
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(3, patience // 3))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    Xf, yf = torch.from_numpy(X_fit), torch.from_numpy(y_fit)
    Xv, yv = torch.from_numpy(X_val), torch.from_numpy(y_val)
    best_loss, best_state, best_epoch, wait = np.inf, None, 0, 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    t0 = time.time()

    for epoch in range(max_epochs):
        model.train()
        if freeze_backbone:
            model.backbone.eval()  # keep pretrained batch-norm statistics
        perm = torch.randperm(len(Xf), generator=gen)
        running = 0.0
        for i in range(0, len(Xf), batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:
                continue  # batch norm needs more than one sample
            xb, yb = Xf[idx].to(device), yf[idx].to(device)
            if use_augment:
                xb = augment(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)

        val_loss, val_acc = _evaluate(model, Xv, yv, loss_fn, device)
        sched.step(val_loss)
        history["train_loss"].append(running / len(Xf))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if verbose:
            print(f"  epoch {epoch + 1:3d}  train {running / len(Xf):.4f}  val {val_loss:.4f}  "
                  f"val acc {val_acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)

        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    for p in model.parameters():
        p.requires_grad = True
    history.update(best_epoch=best_epoch + 1, epochs_run=epoch + 1,
                   best_val_loss=float(best_loss), seconds=time.time() - t0)
    return history
