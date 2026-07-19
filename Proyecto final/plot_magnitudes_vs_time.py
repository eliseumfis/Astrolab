#!/usr/bin/env python3
"""
plot_magnitudes_vs_time.py

Script independiente, dedicado solo a graficos de magnitud vs tiempo.
Lee unicamente Photometry/photometry_timeseries.csv (no necesita los
FITS ni el JSON de resumen).

Genera 4 graficos:

  1. instrumental_target.png
     Magnitud instrumental del TARGET vs tiempo (horas), sola.

  2. instrumental_target_refs.png
     Magnitud instrumental del TARGET + todas las estrellas de
     referencia, superpuestas en el mismo grafico.

  3. light_curve.png
     Magnitud diferencial del target (target - promedio de refs) vs
     tiempo -- la curva de luz final.

  4. diff_mag_target_refs.png
     Magnitud diferencial del target JUNTO con la magnitud diferencial
     de cada estrella de referencia (cada ref comparada contra el
     promedio de las OTRAS refs, excluyendose a si misma). Sirve para
     confirmar visualmente que las referencias estan "planas" (estables)
     mientras el target puede variar.

Uso:
    python3 plot_magnitudes_vs_time.py --photometry-dir Photometry --out-dir Plots
"""

import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def time_axis(ts):
    if "mjd_obs" in ts.columns and ts["mjd_obs"].notna().all():
        t0 = ts["mjd_obs"].min()
        return (ts["mjd_obs"] - t0) * 24.0, "Tiempo (horas)"
    return np.arange(len(ts)), "Numero de frame"


def get_star_labels(ts):
    """Devuelve la lista de estrellas (TARGET, REF-1, REF-2...) a partir
    de las columnas *_mag presentes en el CSV (excluye diff_mag)."""
    labels = []
    for col in ts.columns:
        if col.endswith("_mag") and col != "diff_mag":
            labels.append(col[:-4])  # saca el sufijo "_mag"
    # TARGET primero, despues las REF en orden numerico
    labels.sort(key=lambda l: (l != "TARGET", l))
    return labels


def ensemble_error(ts, labels):
    """Error de la magnitud promedio de un conjunto de estrellas (propagacion
    en cuadratura de sus errores individuales, dividido por la cantidad)."""
    err_cols = [f"{l}_mag_err" for l in labels if f"{l}_mag_err" in ts.columns]
    if not err_cols:
        return None
    return np.sqrt((ts[err_cols] ** 2).sum(axis=1)) / len(err_cols)


# ----------------------------------------------------------------------
# 1. Magnitud instrumental del TARGET sola
# ----------------------------------------------------------------------
def plot_instrumental_target(ts, out_path):
    t, tlabel = time_axis(ts)
    yerr = ts["TARGET_mag_err"] if "TARGET_mag_err" in ts.columns else None

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(t, ts["TARGET_mag"], yerr=yerr, fmt="o-", color="tab:blue",
                ecolor="tab:blue", capsize=3, markersize=4, markeredgecolor="black",
                markeredgewidth=0.5)
    ax.invert_yaxis()
    ax.set_xlabel(tlabel)
    ax.set_ylabel("Magnitud instrumental")
    ax.set_title("Magnitud instrumental del TARGET vs tiempo")
    ax.grid(alpha=0.3)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}")


# ----------------------------------------------------------------------
# 2. Magnitud instrumental del TARGET + todas las referencias
# ----------------------------------------------------------------------
def plot_instrumental_target_refs(ts, labels, out_path):
    t, tlabel = time_axis(ts)

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "*"]

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, label in enumerate(labels):
        mag_col, err_col = f"{label}_mag", f"{label}_mag_err"
        color = "black" if label == "TARGET" else color_cycle[i % len(color_cycle)]
        marker = "o" if label == "TARGET" else marker_cycle[i % len(marker_cycle)]
        yerr = ts[err_col] if err_col in ts.columns else None
        ax.errorbar(t, ts[mag_col], yerr=yerr, fmt=marker, color=color, ecolor=color,
                    alpha=0.85, capsize=3, markersize=4, markeredgecolor="black",
                    markeredgewidth=0.4, label=label,
                    zorder=3 if label == "TARGET" else 2)

    ax.invert_yaxis()
    ax.set_xlabel(tlabel)
    ax.set_ylabel("Magnitud instrumental")
    ax.set_title("Magnitud instrumental: TARGET vs estrellas de referencia")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", ncol=2)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}")


# ----------------------------------------------------------------------
# 3. Curva de luz diferencial (target - promedio de refs)
# ----------------------------------------------------------------------
def plot_light_curve(ts, ref_labels, out_path):
    t, tlabel = time_axis(ts)
    yerr = None
    if "TARGET_mag_err" in ts.columns:
        ref_err = ensemble_error(ts, ref_labels)
        yerr = np.sqrt(ts["TARGET_mag_err"] ** 2 + ref_err ** 2) if ref_err is not None else ts["TARGET_mag_err"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(t, ts["diff_mag"], yerr=yerr, fmt="o", color="tab:blue",
                ecolor="tab:blue", capsize=3, markersize=4)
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


# ----------------------------------------------------------------------
# 4. Magnitud diferencial del target JUNTO con la de cada referencia
#    (cada ref comparada contra el promedio de las OTRAS refs)
# ----------------------------------------------------------------------
def compute_ref_diff_mags(ts, ref_labels):
    """Para cada ref, calcula su propia magnitud diferencial respecto al
    promedio de las demas refs (tecnica de 'check star' estandar), junto
    con el error propagado en cuadratura."""
    diffs = {}
    if len(ref_labels) < 2:
        print("  ! Solo hay 1 (o 0) referencias -- no se puede calcular la diferencial "
              "de una ref contra 'las otras', se omite ese calculo.")
        return diffs
    for label in ref_labels:
        others = [l for l in ref_labels if l != label]
        other_mags = ts[[f"{l}_mag" for l in others]]
        diff = ts[f"{label}_mag"] - other_mags.mean(axis=1)

        own_err_col = f"{label}_mag_err"
        others_err = ensemble_error(ts, others)
        if own_err_col in ts.columns and others_err is not None:
            err = np.sqrt(ts[own_err_col] ** 2 + others_err ** 2)
        elif own_err_col in ts.columns:
            err = ts[own_err_col]
        else:
            err = None
        diffs[label] = (diff, err)
    return diffs


def plot_diff_mag_target_refs(ts, ref_labels, out_path):
    t, tlabel = time_axis(ts)
    ref_diffs = compute_ref_diff_mags(ts, ref_labels)

    target_err = None
    if "TARGET_mag_err" in ts.columns:
        others_err = ensemble_error(ts, ref_labels)
        target_err = (np.sqrt(ts["TARGET_mag_err"] ** 2 + others_err ** 2)
                      if others_err is not None else ts["TARGET_mag_err"])

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.errorbar(t, ts["diff_mag"], yerr=target_err, fmt="o-", color="black", markersize=4,
                ecolor="black", capsize=3, markeredgecolor="black",
                label="TARGET", zorder=3)

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    marker_cycle = ["s", "^", "D", "v", "P", "X", "*"]
    for i, (label, (diff, err)) in enumerate(ref_diffs.items()):
        color = color_cycle[i % len(color_cycle)]
        ax.errorbar(t, diff, yerr=err, fmt=marker_cycle[i % len(marker_cycle)] + "-",
                    color=color, ecolor=color, alpha=0.75, markersize=4, capsize=2.5,
                    label=f"{label}", zorder=2)

    ax.axhline(ts["diff_mag"].mean(), color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.invert_yaxis()
    ax.set_xlabel(tlabel)
    ax.set_ylabel("Magnitud diferencial")
    ax.set_title("Magnitud diferencial: TARGET vs referencias")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", ncol=2, fontsize=9)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_path}")


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photometry-dir", default="Photometry")
    ap.add_argument("--out-dir", default="Plots")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    ts_path = os.path.join(args.photometry_dir, "photometry_timeseries.csv")
    if not os.path.exists(ts_path):
        raise SystemExit(f"No se encontro {ts_path}. Corre primero photometry_pipeline.py.")
    ts = pd.read_csv(ts_path)

    labels = get_star_labels(ts)
    ref_labels = [l for l in labels if l != "TARGET"]
    print(f"Estrellas encontradas: {labels}")

    plot_instrumental_target(ts, os.path.join(args.out_dir, "instrumental_target.png"))
    plot_instrumental_target_refs(ts, labels, os.path.join(args.out_dir, "instrumental_target_refs.png"))
    plot_light_curve(ts, ref_labels, os.path.join(args.out_dir, "light_curve.png"))
    plot_diff_mag_target_refs(ts, ref_labels, os.path.join(args.out_dir, "diff_mag_target_refs.png"))

    print(f"\nListo. 4 graficos en '{args.out_dir}'.")


if __name__ == "__main__":
    main()
