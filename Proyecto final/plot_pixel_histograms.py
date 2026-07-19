#!/usr/bin/env python3
"""
plot_pixel_histograms.py

Genera histogramas de la distribucion de valores de pixeles de los master
frames (bias y flat), con la mediana/media marcada -- el mismo tipo de
grafico de diagnostico que se usa para verificar que el master bias no
tenga estructura rara y que el master flat este bien centrado en 1.0.

Genera:
    masterbias_histogram.png
    masterflat_histogram.png

Uso:
    python3 plot_pixel_histograms.py --masters-dir Masters --out-dir Plots
"""

import argparse
import os

import numpy as np
from astropy.io import fits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_histogram(fits_path, title, xlabel, out_path, bins=60, clip_pct=(0.1, 99.9)):
    data = fits.getdata(fits_path).astype(np.float64)
    finite = data[np.isfinite(data)]

    lo, hi = np.percentile(finite, clip_pct)
    mean = np.mean(finite)
    median = np.median(finite)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(finite, bins=bins, range=(lo, hi), color="tab:blue",
            edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.axvline(mean, color="red", linestyle="--", linewidth=1.5, label=f"mean={mean:.1f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cantidad de pixeles")
    ax.set_title(title)
    ax.legend()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}  (mean={mean:.3f}, median={median:.3f}, std={np.std(finite):.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masters-dir", default="Masters")
    ap.add_argument("--out-dir", default="Plots")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    bias_path = os.path.join(args.masters_dir, "MASTERBIAS.fits")
    flat_path = os.path.join(args.masters_dir, "MASTERFLAT_NORMALIZADO.fits")

    if os.path.exists(bias_path):
        plot_histogram(bias_path, "MASTERBIAS - Distribucion de counts", "ADU",
                        os.path.join(args.out_dir, "masterbias_histogram.png"))
    else:
        print(f"! No se encontro {bias_path}")

    if os.path.exists(flat_path):
        plot_histogram(flat_path, "MASTERFLAT NORMALIZADO - Distribucion de valores", "Valor normalizado",
                        os.path.join(args.out_dir, "masterflat_histogram.png"))
    else:
        print(f"! No se encontro {flat_path}")


if __name__ == "__main__":
    main()
