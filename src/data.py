"""Data loading for the marine-pathogen and bacteria (Bacteria-ID) Raman datasets.

Every loader returns (X, y, wavenumbers) with the wavenumber axis in ASCENDING
order, so the two datasets can be compared and resampled without surprises.
"""
from pathlib import Path
import ssl
import urllib.request

import certifi

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Yu et al. (2021), Anal. Chem. 93(32), 11089-11098, rehosted as a flat CSV:
# 1,138 rows x 1,201 columns, no header; 1,200 intensities + integer label (0-7).
MARINE_URL = (
    "https://raw.githubusercontent.com/zshicode/"
    "Raman-Spectra-Deep-Learning/main/multi.csv"
)
MARINE_CSV = DATA_DIR / "marine_multi.csv"
MARINE_CLASS_NAMES = [f"SX-{i}" for i in range(1, 9)]  # labels 0..7


def load_marine(data_dir: Path = DATA_DIR):
    """Load the 8-strain marine dataset, downloading the CSV once if needed.

    The source gives no wavenumber column, only that the 1,200 points span
    600-1800 cm^-1. The axis is therefore rebuilt as evenly spaced points:
    an approximation, not the instrument's real calibration.
    """
    csv_path = Path(data_dir) / MARINE_CSV.name
    if not csv_path.exists():
        print(f"Downloading marine dataset to {csv_path} ...")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        # certifi's CA bundle: python.org builds on macOS lack system certificates
        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(MARINE_URL, context=ctx) as r:
            csv_path.write_bytes(r.read())

    df = pd.read_csv(csv_path, header=None)
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
    y = df.iloc[:, -1].to_numpy(dtype=np.int64)
    wavenumbers = np.linspace(600.0, 1800.0, X.shape[1])
    return X, y, wavenumbers


def load_bacteria(split: str = "reference", data_dir: Path = DATA_DIR):
    """Load a Bacteria-ID split: 'reference' (60k), 'finetune' or 'test'.

    wavenumbers.npy is stored high-to-low, so both the axis and the spectra
    are flipped here to ascending order.
    """
    data_dir = Path(data_dir)
    X = np.load(data_dir / f"X_{split}.npy").astype(np.float32)
    y = np.load(data_dir / f"y_{split}.npy").astype(np.int64)
    wavenumbers = np.load(data_dir / "wavenumbers.npy")
    if wavenumbers[0] > wavenumbers[-1]:
        wavenumbers = wavenumbers[::-1].copy()
        X = X[:, ::-1].copy()
    return X, y, wavenumbers


# ---------------------------------------------------------------------------
# Shared preprocessing: one wavenumber grid and SNV, used by every method.
# ---------------------------------------------------------------------------
# Marine covers 600-1800 cm^-1 and bacteria 382-1792 cm^-1. Both are put on
# the same 1,000 evenly spaced points inside the shared range, so a network
# pretrained on bacteria sees marine spectra in exactly the same layout.
GRID_MIN, GRID_MAX, GRID_POINTS = 600.0, 1790.0, 1000
COMMON_GRID = np.linspace(GRID_MIN, GRID_MAX, GRID_POINTS)


def resample(X: np.ndarray, wavenumbers: np.ndarray, grid: np.ndarray = COMMON_GRID) -> np.ndarray:
    """Linearly interpolate every spectrum (row of X) onto `grid` (ascending axes)."""
    out = np.empty((X.shape[0], len(grid)), dtype=np.float32)
    for i in range(X.shape[0]):
        out[i] = np.interp(grid, wavenumbers, X[i])
    return out


def snv(X: np.ndarray) -> np.ndarray:
    """Standard normal variate: centre and scale each spectrum on its own.

    Removes overall intensity and offset differences between measurements.
    It uses only the spectrum itself, so it cannot leak test information.
    """
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-8
    return ((X - mu) / sd).astype(np.float32)


def load_marine_processed():
    """Marine spectra on COMMON_GRID with SNV applied: (X, y)."""
    X, y, wn = load_marine()
    return snv(resample(X, wn)), y


def load_bacteria_processed(split: str = "reference"):
    """Bacteria-ID spectra on COMMON_GRID with SNV applied: (X, y)."""
    X, y, wn = load_bacteria(split)
    return snv(resample(X, wn)), y
