#!/usr/bin/env python3
"""
generate_diagnostic_plots.py

Genera los graficos de diagnostico del proyecto a partir de lo que ya
calcularon full_reduction_pipeline.py y photometry_pipeline.py (no vuelve
a correr nada pesado, solo lee los FITS/CSV/JSON ya generados):

    masterbias.png       - imagen del master bias
    masterflat.png        - imagen del master flat normalizado
    detected_stars.png    - target + referencias marcadas sobre el stack
    flux_vs_mag.png       - curva de crecimiento (flujo vs magnitud, grid de aperturas)
    mag_histogram.png     - histograma de la magnitud diferencial
    light_curve.png       - magnitud diferencial vs tiempo (con barras de error)
    time_series.png       - panel triple: flujo crudo, mag diferencial, residuos
    instrumental_mags.png - magnitudes instrumentales de todas las estrellas vs tiempo

El FWHM, la apertura optima, el annulus y el dannulus usados se leen de
Photometry/photometry_summary.json (generado por photometry_pipeline.py)
y se muestran en los titulos de los graficos.

Uso:
    python3 generate_diagnostic_plots.py --masters-dir Masters --photometry-dir Photometry --out-dir Plots
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from astropy.io import fits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def imshow_fits(path, title, out_path, cmap="gray", pct=(5, 99)):
    data = fits.getdata(path).astype(np.float64)
    vmin, vmax = np.nanpercentile(data, pct)
    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}  (mediana={np.nanmedian(data):.3f}, std={np.nanstd(data):.3f})")


def plot_detected_stars(stack_path, summary, out_path):
    stack = fits.getdata(stack_path).astype(np.float64)
    vmin, vmax = np.nanpercentile(stack, [5, 99])
    radius = summary["aperture_radius_px"]
    annulus_in = summary["annulus_in_px"]

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(stack, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    for label, xy in summary["positions"].items():
        x, y = xy["x"], xy["y"]
        ax.add_patch(plt.Circle((x, y), radius, edgecolor="cyan", facecolor="none", lw=1.2))
        ax.add_patch(plt.Circle((x, y), annulus_in, edgecolor="yellow", facecolor="none",
                                 lw=0.8, linestyle="--"))
        ax.text(x + 15, y + 15, label, color="white", fontsize=9,
                bbox=dict(facecolor="black", alpha=0.7, pad=1))
    ax.set_title(f"Detected Stars  |  FWHM={summary['fwhm_px']:.2f}px  "
                 f"apertura={radius:.1f}px  annulus={annulus_in:.1f}px  "
                 f"dannulus={summary['dannulus_px']:.1f}px")
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}")


def plot_flux_vs_mag(snr_grid_path, summary, out_path):
    df = pd.read_csv(snr_grid_path)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["flux"], df["mag"], "o-", color="tab:blue")
    for _, row in df.iterrows():
        ax.annotate(f"{row['fwhm_mult']}x", (row["flux"], row["mag"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Flujo neto (ADU)")
    ax.set_ylabel("Magnitud instrumental")
    ax.invert_yaxis()  # mas flujo = magnitud mas negativa, hacia arriba
    ax.set_title(f"Curva de crecimiento (radio = multiplo x FWHM={summary['fwhm_px']:.2f}px)")
    ax.grid(alpha=0.3)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}")


def plot_mag_histogram(ts, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(ts["diff_mag"].dropna(), bins=min(15, max(5, len(ts) // 2)),
            color="tab:purple", edgecolor="black", alpha=0.8)
    mean, std = ts["diff_mag"].mean(), ts["diff_mag"].std()
    ax.axvline(mean, color="red", linestyle="--", label=f"media={mean:.4f}")
    ax.set_xlabel("Magnitud diferencial")
    ax.set_ylabel("Cantidad de frames")
    ax.set_title(f"Histograma de magnitud diferencial (std={std:.4f})")
    ax.legend()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}")


def _time_axis(ts):
    if "mjd_obs" in ts.columns and ts["mjd_obs"].notna().all():
        t0 = ts["mjd_obs"].min()
        return (ts["mjd_obs"] - t0) * 24.0, "Tiempo desde el inicio (horas)"
    return np.arange(len(ts)), "Numero de frame"


def plot_light_curve(ts, out_path):
    t, tlabel = _time_axis(ts)
    yerr = None
    if "TARGET_mag_err" in ts.columns:
        ref_err_cols = [c for c in ts.columns if c.endswith("_mag_err") and not c.startswith("TARGET")]
        if ref_err_cols:
            ref_err = np.sqrt((ts[ref_err_cols] ** 2).sum(axis=1)) / len(ref_err_cols)
            yerr = np.sqrt(ts["TARGET_mag_err"] ** 2 + ref_err ** 2)
        else:
            yerr = ts["TARGET_mag_err"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(t, ts["diff_mag"], yerr=yerr, fmt="o", color="tab:blue",
                ecolor="tab:blue", capsize=3, markersize=5)
    mean, std = ts["diff_mag"].mean(), ts["diff_mag"].std()
    ax.axhline(mean, color="red", linestyle="--", alpha=0.7, label=f"media={mean:.4f}")
    ax.fill_between(t, mean - std, mean + std, color="red", alpha=0.1, label=f"1 sigma = {std:.4f}")
    ax.invert_yaxis()
    ax.set_xlabel(tlabel)
    ax.set_ylabel("Magnitud diferencial (target - refs)")
    ax.set_title("Curva de luz diferencial")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}")


def plot_instrumental_magnitudes(ts, out_path):
    """
    Grafica las magnitudes instrumentales de TARGET y todas las estrellas de referencia
    en función del tiempo (MJD).
    """
    # Identificar todas las columnas de magnitud (las que terminan en _mag)
    # PERO EXCLUYENDO diff_mag que es magnitud diferencial
    mag_cols = [col for col in ts.columns if col.endswith('_mag') and col != 'diff_mag']
    
    print(f"Columnas de magnitud instrumental encontradas: {mag_cols}")
    
    # Crear diccionario para colores y marcadores
    colors = {
        'TARGET_mag': 'blue',
        'REF-1_mag': 'red',
        'REF-2_mag': 'green',
        'REF-3_mag': 'orange',
        'REF-4_mag': 'purple'
    }
    
    markers = {
        'TARGET_mag': 'o',
        'REF-1_mag': 's',
        'REF-2_mag': '^',
        'REF-3_mag': 'D',
        'REF-4_mag': 'v'
    }
    
    # Obtener eje de tiempo
    t, tlabel = _time_axis(ts)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Graficar cada estrella
    for mag_col in mag_cols:
        # Encontrar la columna de error correspondiente
        err_col = mag_col.replace('_mag', '_mag_err')
        
        # Verificar que la columna de error existe
        if err_col not in ts.columns:
            print(f"Advertencia: No se encontró {err_col}, usando sin barras de error")
            err_data = None
        else:
            err_data = ts[err_col]
        
        # Extraer el nombre de la estrella (sin el sufijo _mag)
        star_name = mag_col.replace('_mag', '')
        
        # Obtener color y marcador
        color = colors.get(mag_col, 'gray')
        marker = markers.get(mag_col, 'o')
        
        # Graficar con barras de error si existen
        if err_data is not None:
            ax.errorbar(t, ts[mag_col], yerr=err_data, fmt=marker,
                       capsize=3, capthick=1.5, markersize=6,
                       color=color, ecolor=color, alpha=0.7,
                       label=star_name, markeredgecolor='black', markeredgewidth=0.5)
        else:
            ax.plot(t, ts[mag_col], marker, color=color, alpha=0.7,
                   label=star_name, markersize=6, markeredgecolor='black', markeredgewidth=0.5)
    
    # Configurar gráfico
    ax.set_xlabel(tlabel, fontsize=12)
    ax.set_ylabel("Magnitud instrumental", fontsize=12)
    ax.set_title("Magnitudes instrumentales de todas las estrellas", fontsize=14, fontweight='bold')
    ax.invert_yaxis()  # Magnitudes más brillantes arriba
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', fontsize=10, ncol=2)
    
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}")


def plot_time_series(ts, out_path):
    t, tlabel = _time_axis(ts)
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

    axes[0].plot(t, ts["TARGET_flux"], "o-", color="tab:green")
    axes[0].set_ylabel("Flujo crudo del target (ADU)")
    axes[0].set_title("Target Raw Flux")
    axes[0].grid(alpha=0.3)

    axes[1].plot(t, ts["diff_mag"], "o-", color="tab:blue")
    axes[1].invert_yaxis()
    axes[1].set_ylabel("Magnitud diferencial")
    axes[1].set_title("Differential Magnitude")
    axes[1].grid(alpha=0.3)

    resid = ts["diff_mag"] - ts["diff_mag"].mean()
    axes[2].plot(t, resid, "o-", color="tab:red")
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_ylabel("Residuos (mag)")
    axes[2].set_xlabel(tlabel)
    axes[2].set_title("Residuals from Mean")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masters-dir", default="Masters")
    ap.add_argument("--photometry-dir", default="Photometry")
    ap.add_argument("--out-dir", default="Plots")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    summary_path = os.path.join(args.photometry_dir, "photometry_summary.json")
    if not os.path.exists(summary_path):
        raise SystemExit(f"No se encontro {summary_path}. Corre primero photometry_pipeline.py "
                          "(version actualizada) para generarlo.")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    print(f"FWHM: {summary['fwhm_px']:.3f} px")
    print(f"Apertura optima: {summary['aperture_radius_px']:.3f} px ({summary['fwhm_multiplier']}x FWHM)")
    print(f"Annulus (radio interno del cielo): {summary['annulus_in_px']:.3f} px")
    print(f"Dannulus (ancho del anillo de cielo): {summary['dannulus_px']:.3f} px")
    print()

    imshow_fits(os.path.join(args.masters_dir, "MASTERBIAS.fits"),
                "Master Bias", os.path.join(args.out_dir, "masterbias.png"))
    imshow_fits(os.path.join(args.masters_dir, "MASTERFLAT_NORMALIZADO.fits"),
                "Master Flat Normalizado", os.path.join(args.out_dir, "masterflat.png"))

    plot_detected_stars(os.path.join(args.photometry_dir, "stack_for_detection.fits"),
                         summary, os.path.join(args.out_dir, "detected_stars.png"))

    plot_flux_vs_mag(os.path.join(args.photometry_dir, "snr_grid.csv"),
                      summary, os.path.join(args.out_dir, "flux_vs_mag.png"))

    ts = pd.read_csv(os.path.join(args.photometry_dir, "photometry_timeseries.csv"))
    plot_mag_histogram(ts, os.path.join(args.out_dir, "mag_histogram.png"))
    plot_light_curve(ts, os.path.join(args.out_dir, "light_curve.png"))
    plot_time_series(ts, os.path.join(args.out_dir, "time_series.png"))
    
    # NUEVO GRÁFICO: Magnitudes instrumentales de todas las estrellas
    plot_instrumental_magnitudes(ts, os.path.join(args.out_dir, "instrumental_mags.png"))

    print(f"\nListo. 8 graficos en '{args.out_dir}'.")


if __name__ == "__main__":
    main()