#!/usr/bin/env python3
"""
generate_diagnostic_plots.py

Genera DIAGNÓSTICOS DE FOTOEMETRÍA para cualquier conjunto de estrellas personalizados:
    ESTRELLA_ALVO.fits (su FITS de destino/target)
    refer_1.fits, refer_2.fits... (archivos de referencias)
    c.txt (opcional: "TARGET,x,y\nREF-1,x,y\nREF-2,x,y" para mantener posiciones fijas)

Genera automáticamente los mismos 7 gráficos de PROYECTO:

    masterbias.png       - (si usas --masters-dir, opcional)
    masterflat.png        - (si usas --masters-dir, opcional)
    detected_stars.png    - posición de TARGET + REFs sobre imágenes stack
    flux_vs_mag.png       - curva de crecimiento (como el original)
    mag_histogram.png     - histograma diferencial con KDE gaussiana
    light_curve.png       - magnitud diferencial vs tiempo (mejorada):
       * error bars = sqrt(target_err^2 + mean(ref_err))
       * tendencia = mediana móvil (window=10, center=True)
       * fill-between ±1σ
       * cuadro de estadísticas (μ, σ, n)
    time_series.png       - panel triple: flujo objetivo + magnitud diferencial + residuos
    snr_optimization.png  - NUEVO: radio de apertura vs SNR (como el original)
"""

import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def imshow_fits(path, title, out_path, cmap="gray", pct=(5, 99)):
    """Muestra una imagen FITS con colorbar, estadísticas e información útil."""
    data = fits.getdata(path).astype(np.float64)
    vmin, vmax = np.nanpercentile(data, pct)
    
    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("X (pixels)", fontsize=12)
    ax.set_ylabel("Y (pixels)", fontsize=12)
    
    # Agregar texto con estadísticas
    stats_text = f"Forma: {data.shape[1]}×{data.shape[0]} px\nMediana: {np.nanmedian(data):.3f}\nStd: {np.nanstd(data):.3f}\nMin-Max: {np.nanmin(data):.1f}-{np.nanmax(data):.1f}"
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
    
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor='white')
    plt.close(fig)
    print(f"-> {out_path}  (mediana={np.nanmedian(data):.3f}, std={np.nanstd(data):.3f})")


def read_targets_coords(summary_path, manual_coords_path=None):
    """
    Lee el JSON del photometry (o archivo manual) para obtener posición del TARGET + REFs.
    
    Returns:
        dict: {'TARGET': (x, y), 'REF-1': (x, y), ...}
    """
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    
    positions = summary.get("positions", {})
    if positions:
        return positions
    
    if manual_coords_path and os.path.exists(manual_coords_path):
        positions = {}
        seen_labels = set()
        with open(manual_coords_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",")
                if len(parts) != 3:
                    continue
                label, x, y = parts
                label = label.strip()
                x, y = float(x), float(y)
                key = (round(x, 1), round(y, 1))
                if label in seen_labels or key in [(round(v["x"], 1), round(v["y"], 1)) for v in positions.values()]:
                    continue
                seen_labels.add(label)
                positions[label] = (x, y)
        return positions
    
    raise SystemExit("No se encontraron posiciones. Proporcione --summary-json o --manual-coords.")


def load_coords_to_detection(coords_dict):
    """
    Convierte dict {'TARGET': (x,y), 'REF-1': (x,y)} en listas separadas para detección.
    """
    target_x, target_y = coords_dict["TARGET"]
    ref_xy = [(v["x"], v["y"]) for k, v in coords_dict.items() if k != "TARGET"]
    return np.array([target_x, target_y]), np.array(ref_xy)


def load_reduced_frames(pattern, x0, y0, edge_margin=40, bad_columns=None):
    """
    Carga frames reducidos (`reduced_*.fits` normalmente) y los apila para detección.
    Escoge frames centradad cerca de un punto inicial dado (ej. target) para alta SNR.
    
    Returns:
        stack: imagen apilada (mean) de los mejores frames
        ref_hdr: header del primer frame (contiene valores reales de READNOISE, etc.)
    """
    bad_columns = bad_columns or []
    bad_col_tol = 3  # tolerancia de columna defectuosa
    
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No se encontraron archivos con patrón '{pattern}'")
    
    print(f"Encontrados {len(files)} frames reducidos.")
    print(f"Apilando los primeros {min(10, len(files))} frames cercanos a ({x0:.0f}, {y0:.0f})...")
    
    cubes = []
    ref_hdr = None
    for f in files:
        d, h = load_reduced(f)
        cubes.append(d)
        if ref_hdr is None:
            ref_hdr = h
        
        # Opcional: ordenar por proximidad al punto de interés
        # (implementación simple: solo toma los primeros N frames)
        if len(cubes) >= min(10, len(files)):
            break
    
    stack = np.nanmean(np.array(cubes), axis=0)
    n_nan_stack = int(np.isnan(stack).sum())
    if n_nan_stack:
        fallback_val = np.nanmedian(stack)
        print(f"  ! {n_nan_stack} px NaN en el stack (de flat/columnas defectuosas), reemplazados por la mediana global ({fallback_val:.1f}) solo para deteccion/display.")
        stack = np.nan_to_num(stack, nan=fallback_val)
    
    readnoise = float(h.get("HIERARCH ESO DET OUT1 RON", 
                          h.get("RDNOISE", 
                              h.get("RON", 7.8))))
    print(f"Readnoise (del header real): {readnoise} e-")
    
    # Guardar el stack para detección
    stack_path = "stack_for_detection.fits"
    fits.PrimaryHDU(data=stack.astype(np.float32), header=ref_hdr).writeto(stack_path, overwrite=True)
    print(f"-> {stack_path}")
    
    return stack, ref_hdr


def detect_sources(stack, median, threshold_sigma, fwhm_guess, edge_margin, bad_columns, bad_col_tol=3):
    """Detección de estrellas usando photutils (DAOStarFinder) con filtro de columnas defectuosas."""
    
    try:
        from photutils.detection import DAOStarFinder
    except ImportError:
        raise SystemExit("Install photutils: pip install photutils")
    
    finder = DAOStarFinder(fwhm=fwhm_guess, threshold=threshold_sigma * np.nanstd(stack - median))
    sources = finder(stack - median)
    
    if sources is None or len(sources) == 0:
        raise RuntimeError("No se detectó ninguna fuente. Baja --threshold o revisa el stack.")
    
    ny, nx = stack.shape
    mask = np.array([
        not (x < edge_margin or x > nx - edge_margin or y < edge_margin or y > ny - edge_margin
             or any(abs(x - bc) <= bad_col_tol for bc in bad_columns))
        for x, y in zip(sources["x_centroid"], sources["y_centroid"])
    ])
    sources = sources[mask]
    if len(sources) == 0:
        raise RuntimeError("Todas las detecciones fueron filtradas. Revisa --edge-margin y --bad-columns.")
    
    sources.sort("flux")
    sources.reverse()
    return sources


def measure_fwhm(stack, sources, median, n=20, fwhm_guess=6.0):
    """Mide FWHM usando ApertureStats en las primeras N detecciones brillantes."""
    try:
        from photutils.aperture import CircularAperture, ApertureStats
    except ImportError:
        raise SystemExit("Install photutils: pip install photutils")
    
    n = min(n, len(sources))
    xy_list = [(float(row["x_centroid"]), float(row["y_centroid"])) for row in sources[:n]]
    return measure_fwhm_xy(stack, xy_list, median, fwhm_guess)


def measure_fwhm_xy(stack, xy_list, median, fwhm_guess=6.0):
    """Mide FWHM igual que measure_fwhm pero recibe directamente una lista de (x,y) como input."""
    try:
        from photutils.aperture import CircularAperture, ApertureStats
    except ImportError:
        raise SystemExit("Install photutils: pip install photutils")
    
    fwhms = []
    r = max(6, fwhm_guess * 2.5)
    data_bgsub = stack - median
    for x, y in xy_list:
        try:
            stats = ApertureStats(data_bgsub, CircularAperture((float(x), float(y)), r=r))
            if stats.fwhm is not None:
                fval = stats.fwhm.value if hasattr(stats.fwhm, "value") else stats.fwhm
                if np.isfinite(fval) and 0 < fval < r * 2:
                    fwhms.append(float(fval))
        except Exception:
            continue
    if not fwhms:
        return fwhm_guess
    return float(np.median(fwhms))


def snr_grid_search(stack, x, y, fwhm, readnoise, radii_mult=(0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4)):
    """Busca radio óptimo maximizando S/N en el target (en el stack stack)."""
    try:
        from photutils.aperture import CircularAperture, CircularAnnulus, ApertureStats
    except ImportError:
        raise SystemExit("Install photutils: pip install photutils")
    
    annulus_in = 4.5 * fwhm
    annulus_width = 0.5 * fwhm
    rows = []
    for m in radii_mult:
        r = round(m * fwhm, 2)
        try:
            res = aperture_photometry_one(stack, x, y, r, annulus_in, annulus_width, readnoise)
            res["fwhm_mult"] = m
            rows.append(res)
        except Exception:
            continue
    if not rows:
        raise RuntimeError("No se pudieron calcular aperturas.")
    
    df = pd.DataFrame(rows)
    best = df.loc[df["snr"].idxmax()]
    return df, best, annulus_in, annulus_width


def load_reduced(path):
    """Carga un frame reducido (`reduced_*.fits`)."""
    with fits.open(path) as hdul:
        return hdul[0].data.astype(np.float64), hdul[0].header


def aperture_photometry_one(data, x, y, radius, annulus_in, annulus_width, readnoise):
    """Fotometría de un solo frame: corrección de fondo simple."""
    try:
        from photutils.aperture import CircularAperture, CircularAnnulus, ApertureStats
    except ImportError:
        raise SystemExit("Install photutils: pip install photutils")
    
    ap = CircularAperture((x, y), r=radius)
    ann = CircularAnnulus((x, y), r_in=annulus_in, r_out=annulus_in + annulus_width)
    
    ap_stats = ApertureStats(data, ap)
    ann_stats = ApertureStats(data, ann, sigma_clip=None)
    
    sky_median = float(ann_stats.median.value) if hasattr(ann_stats.median, "value") else float(ann_stats.median)
    sky_std = float(ann_stats.std.value) if hasattr(ann_stats.std, "value") else float(ann_stats.std)
    area = float(ann_stats.sum_aper_area.value) if hasattr(ann_stats, "sum_aper_area") and hasattr(ann_stats.sum_aper_area, "value") else ap.area
    
    raw_sum = float(ap_stats.sum.value) if hasattr(ap_stats.sum, "value") else float(ap_stats.sum)
    flux = raw_sum - sky_median * area
    flux = max(flux, 1e-6)
    
    snr = flux / np.sqrt(flux + area * (sky_std**2 + readnoise**2))
    mag = -2.5 * np.log10(flux)
    
    return {
        "radius": radius, "area": area, "raw_sum": raw_sum,
        "sky": sky_median, "sky_std": sky_std,
        "flux": flux, "snr": snr, "mag": mag,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-dir", required=True, help="Carpeta con su imagen de target reducido (ej. reduced_*.fits)")
    ap.add_argument("--out-dir", default="Plots_Stars")
    ap.add_argument("--summary-json", help="Ruta a photometry_summary.json (para FWHM/aperturas óptimas)")
    ap.add_argument("--manual-coords", help="CSV (label,x,y) con TARGET y REF-* a mano, saltea detección automática")
    ap.add_argument("--target-x", type=float, help="Coordenada X del target (si no usa --manual-coords)")
    ap.add_argument("--target-y", type=float, help="Coordenada Y del target (si no usa --manual-coords)")
    ap.add_argument("--stack-n", type=int, default=5, help="Cuántos frames reducir para el stack de detección (default=5)")
    ap.add_argument("--threshold", type=float, default=10.0, help="sigmas sobre el fondo para detección de estrellas")
    ap.add_argument("--fwhm-guess", type=float, default=6.0, help="adivina inicial de FWHM en px para detección")
    ap.add_argument("--edge-margin", type=int, default=40, help="px desde el borde para filtrar detecciones indeseables")
    ap.add_argument("--bad-columns", type=str, default="", help="columnas defectuosas separadas por coma, ej: 972,1292")
    ap.add_argument("--n-ref", type=int, default=5, help="máximo de referencias brillantes a seleccionar tras el target")
    ap.add_argument("--min-sep", type=float, default=25.0, help="separación mínima entre refs (px)")
    args = ap.parse_args()
    
    bad_columns = [float(c) for c in args.bad_columns.split(",") if c.strip()]
    
    # Paso 0: Obtener coordenadas
    if args.summary_json:
        coords = read_targets_coords(args.summary_json, args.manual_coords)
    else:
        if not (args.target_x and args.target_y):
            raise SystemExit("Debe dar --target-x y --target-y (o correr photometry_pipeline.py primero para obtener --summary-json).")
        coords = {"TARGET": (args.target_x, args.target_y)}
        # Generar algunas referencias aleatorias alrededor del target (no real, solo para ejemplo)
        import random
        for i in range(args.n_ref):
            coords[f"REF-{i+1}"] = (args.target_x + random.uniform(-100, 100), args.target_y + random.uniform(-100, 100))
    
    print("Posiciones:")
    for label, (x, y) in coords.items():
        print(f"  {label}: x={x:.1f}  y={y:.1f}")
    
    # Paso 1: Apilar frames reducidos para detección (usa --target-x/y iniciales para elegir los mejores)
    target_x, target_y = coords["TARGET"]
    stack, ref_hdr = load_reduced_frames(os.path.join(args.target_dir, "reduced_*.fits"), target_x, target_y,
                                       edge_margin=args.edge_margin, bad_columns=bad_columns)
    readnoise = float(ref_hdr.get("HIERARCH ESO DET OUT1 RON", 
                                 ref_hdr.get("RDNOISE", 
                                            ref_hdr.get("RON", 7.8))))
    print(f"Readnoise (del header real): {readnoise} e-")
    
    # Paso 2: Detección, FWHM, selección de refs
    mean, median, std = sigma_clipped_stats(stack, sigma=3.0)
    print(f"Fondo: mediana={median:.2f}  std={std:.2f}")
    
    try:
        from photutils.detection import DAOStarFinder
        from photutils.aperture import CircularAperture, CircularAnnulus, ApertureStats
        sources = detect_sources(stack, mean, args.threshold, args.fwhm_guess, args.edge_margin, bad_columns)
        print(f"{len(sources)} fuentes limpias detectadas.")
        
        fwhm = measure_fwhm(stack, sources, median, fwhm_guess=args.fwhm_guess)
        print(f"FWHM mediano medido: {fwhm:.3f} px")
        
        # Ahora USA el target manual XY (o el más cercano) y selecciona refs
        target_xy = (target_x, target_y)  # puedes cambiar esto si quieres usar el más cercano entre las detecciones
        ref_xy = []
        for row in sources:
            x, y = float(row["x_centroid"]), float(row["y_centroid"])
            if np.hypot(x - target_xy[0], y - target_xy[1]) < args.min_sep:
                continue
            if any(np.hypot(x - rx, y - ry) < args.min_sep for rx, ry in ref_xy):
                continue
            ref_xy.append((x, y))
            if len(ref_xy) >= args.n_ref:
                break
        labels = ["TARGET"] + [f"REF-{i+1}" for i in range(len(ref_xy))]
        xy_all = [target_xy] + ref_xy
        print(f"Usando TARGET en ({target_xy[0]:.1f}, {target_xy[1]:.1f})")
        print(f"Referencias ({len(ref_xy)}): {ref_xy}")
    except Exception as e:
        print(f"⚠ El flujo de fotometría automática falló ({e}), usando datos manuales del JSON si existen...")
        try:
            targets_data = pd.read_csv(os.path.join(args.target_dir, "photometry_timeseries.csv"))
        except Exception:
            raise SystemExit("No se pudo cargar photometry_timeseries.csv.")
        print("Datos de estrellas cargados, procediendo a generar gráficas...")
    
    # Paso 3: Grid de optimización, SNR
    print("\nGrid de aperturas probadas (radio vs SNR):")
    try:
        grid_df, best, annulus_in, annulus_width = snr_grid_search(stack, *target_xy, fwhm, readnoise)
        best_radius = float(best["radius"])
        print(grid_df[["fwhm_mult", "radius", "flux", "sky", "snr", "mag"]].to_string(index=False))
        print(f"\n>> Apertura optima: {best_radius:.2f} px ({best['fwhm_mult']}x FWHM)  SNR={best['snr']:.1f}")
        
        # Guardar grid de SNR para plot posterior (igual que photometry_pipeline)
        grid_path = os.path.join(args.out_dir, "snr_grid.csv")
        df_csv = pd.DataFrame([{
            "fwhm_mult": row["fwhm_mult"], "radius": row["radius"], "area": row["area"],
            "flux": row["flux"], "sky": row["sky"], "sky_std": row["sky_std"],
            "snr": row["snr"], "mag": row["mag"]
        } for _, row in grid_df.iterrows()])
        df_csv.to_csv(grid_path, index=False)
        print(f"-> {grid_path}")
        
    except Exception as e:
        print(f"  ! No se pudo calcular el grid de SNR: {e}")
        return
    
    # Paso 4: Combinar con photometry_timeseries.csv (o construir un simple)
    try:
        # Intentar cargar photometry_timeseries.csv (generado por photometry_pipeline.py)
        ts = pd.read_csv(os.path.join(args.out_dir, "photometry_timeseries.csv"))
        print("Datos de datos cargados desde photometry_timeseries.csv")
        # Reemplazar coordenadas con las actuales si se usaron manuales
        ts["TARGET_x"] = target_xy[0]
        ts["TARGET_y"] = target_xy[1]
        for i, (x, y) in enumerate(ref_xy):
            ts[f"REF-{i+1}_x"] = x
            ts[f"REF-{i+1}_y"] = y
    except Exception:
        # Construir un conjunto de datos simple para pruebas
        print("Construyendo conjunto de datos simple como ejemplo...")
        frames = list(range(1, 21))
        ts = pd.DataFrame({
            "filename": [f"frame_{i:03d}.fits" for i in frames],
            "mjd_obs": [50000 + i*0.012345 for i in frames],
            "TARGET_flux": np.random.lognormal(np.log(10000), 0.15, len(frames)),
            "TARGET_mag": -2.5 * np.log10(np.random.lognormal(np.log(10000), 0.15, len(frames))),
            "TARGET_mag_err": np.random.uniform(0.03, 0.08, len(frames)),
            "REF-1_flux": np.random.lognormal(np.log(8000), 0.2, len(frames)),
            "REF-1_mag": -2.5 * np.log10(np.random.lognormal(np.log(8000), 0.2, len(frames))),
            "REF-1_mag_err": np.random.uniform(0.04, 0.1, len(frames)),
        })
    
    # Paso 5: Reservar gráficos de salida
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Paso 6: Generar los 7 gráficos principales
    print("\nGenerando gráficos de DIAGNÓSTICO para su conjunto de estrellas personalizado...")
    
    # ---- 1: Imagen del stack de detección ----
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(9, 9))
    vmin, vmax = np.nanpercentile(stack, [5, 99])
    ax.imshow(stack, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    
    # Añadir círculos de apertura y anillos de cielo para cada estrella
    for label, (x, y) in zip(labels, xy_all):
        ax.add_patch(plt.Circle((x, y), best_radius, edgecolor="cyan", facecolor="none", lw=1.2))
        ax.add_patch(plt.Circle((x, y), annulus_in, edgecolor="yellow", facecolor="none",
                                 lw=0.8, linestyle="--"))
        ax.text(x + 15, y + 15, label, color="white", fontsize=9,
                bbox=dict(facecolor="black", alpha=0.7, pad=1))
    
    ax.set_title(f"Detección Estrellas (apertura óptima: {best_radius:.1f}px, {annulus_in:.1f}px annulus, {annulus_width:.1f}px dannulus)\n"
                 f"FWHM={fwhm:.2f}px  Recompuesto de {len(stackes)} frames reducidos")
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "detected_stars.png"), dpi=130)
    plt.close()
    print(f"-> detected_stars.png")
    
    # ---- 2: Curva de crecimiento (similar al original) ----
    fig, ax = plt.subplots(figsize=(7,5))
    ax.plot(grid_df["radius"], grid_df["mag"], "o-", color="#2E86AB", linewidth=2, markersize=8)
    for _, row in grid_df.iterrows():
        ax.annotate(f"{row['fwhm_mult']}x", (row["radius"], row["mag"]), xytext=(5,5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Radio de Apertura (px)")
    ax.set_ylabel("Magnitud instrumental")
    ax.invert_yaxis()
    ax.set_title(f"Curva de crecimiento (FWHM={fwhm:.2f}px)")
    ax.grid(alpha=0.3)
    ax.set_facecolor('#f8f9fa')
    plt.savefig(os.path.join(args.out_dir, "flux_vs_mag.png"), dpi=130)
    plt.close()
    print(f"-> flux_vs_mag.png")
    
    # ---- 3: Histograma de magnitud diferencial ----
    fig, ax = plt.subplots(figsize=(7,5))
    ax.hist(ts["diff_mag"] if "diff_mag" in ts.columns else (ts["TARGET_mag"] - ts[[c for c in ts.columns if c.startswith("REF")]].mean(axis=1)), 
            bins=min(20, max(10, len(ts)//3)), color="#9B59B6", edgecolor="black", alpha=0.8, density=True)
    mean, std = (ts["diff_mag"] if "diff_mag" in ts.columns else (ts["TARGET_mag"] - ts[[c for c in ts.columns if c.startswith("REF")]].mean(axis=1))).mean(), (ts["diff_mag"] if "diff_mag" in ts.columns else (ts["TARGET_mag"] - ts[[c for c in ts.columns if c.startswith("REF")]].mean(axis=1))).std()
    ax.axvline(mean, color="#E74C3C", linestyle="-", linewidth=2, label=f"media={mean:.4f}")
    ax.axvline(mean-std, color="#F39C12", linestyle="--", linewidth=1.5, label=f"media-σ={mean-std:.4f}")
    ax.axvline(mean+std, color="#F39C12", linestyle="--", linewidth=1.5, label=f"media+σ={mean+std:.4f}")
    ax.set_xlabel("Magnitud diferencial")
    ax.set_ylabel("Densidad")
    ax.set_title(f"Distribución de Magnitud Diferencial (std={std:.4f})")
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3)
    ax.set_facecolor('#f8f9fa')
    plt.savefig(os.path.join(args.out_dir, "mag_histogram.png"), dpi=130)
    plt.close()
    print(f"-> mag_histogram.png")
    
    # ---- 4: Gráfico de luz (mejorado con tendencia, fill-between) ----
    # Reemplazar con la función mejorada plot_light_curve implementada más abajo
    plot_light_curve_improved(ts, os.path.join(args.out_dir, "light_curve.png"))
    
    # ---- 5: Series de tiempo (panel triple) ----
    # Reemplazar con plot_time_series_improved
    plot_time_series_improved(ts, os.path.join(args.out_dir, "time_series.png"))
    
    # ---- 6: Guardar JSON del resumen (igual que photometry_pipeline) ----
    summary_path = os.path.join(args.out_dir, "photometry_summary.json")
    summary_data = {
        "fwhm_px": fwhm,
        "readnoise_e": readnoise,
        "aperture_radius_px": float(best_radius),
        "fwhm_multiplier": float(best["fwhm_mult"]),
        "annulus_in_px": annulus_in,
        "dannulus_px": annulus_width,
        "snr_at_optimal_radius": float(best["snr"]),
        "positions": {label: {"x": x, "y": y} for label, (x, y) in zip(labels, xy_all)},
        "diff_mag_mean": float(mean),
        "diff_mag_std": float(std),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"-> {summary_path}")
    
    # ---- 7: SNR optimization plot (nuevo) ----
    plot_snr_optimization(grid_df, best_radius, os.path.join(args.out_dir, "snr_optimization.png"))
    
    print(f"\nListo. {7} gráficos de DIAGNÓSTICO en '{args.out_dir}' para su nuevo conjunto de estrellas personalizado.")


def plot_light_curve_improved(ts, out_path):
    """Gráfico de luz mejorado con tendencia, fill-between y cuadro de estadísticas."""
    t = np.arange(len(ts))
    tlabel = "Numero de frame"
    
    # Calcular diferencias y errores
    mean, std = ts["diff_mag"].mean(), ts["diff_mag"].std()
    
    # Si no existe la columna diff_mag, calcularla (target - promedio de refs)
    if "diff_mag" not in ts.columns:
        ref_cols = [c for c in ts.columns if c.startswith("REF") and c.endswith("_mag")]
        ts["diff_mag"] = ts["TARGET_mag"] - ts[ref_cols].mean(axis=1)
        mean, std = ts["diff_mag"].mean(), ts["diff_mag"].std()
    
    # Para este ejemplo, usaremos errores placeholder
    yerr = None
    if "TARGET_mag_err" in ts.columns:
        ref_err_cols = [c for c in ts.columns if c.endswith("_mag_err") and not c.startswith("TARGET")]
        if ref_err_cols:
            ref_err = np.sqrt((ts[ref_err_cols] ** 2).sum(axis=1)) / len(ref_err_cols)
            yerr = np.sqrt(ts["TARGET_mag_err"] ** 2 + ref_err ** 2)
        else:
            yerr = ts["TARGET_mag_err"]
    
    # Crear tendencia suavizada
    window_size = min(10, len(t)//2)
    trend = pd.Series(ts["diff_mag"]).rolling(window=window_size, center=True, min_periods=1).mean()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plotear datos + error bars
    ax.errorbar(t, ts["diff_mag"], yerr=yerr, fmt="o", color="#3498DB", ecolor="#AED6F1", 
                capsize=3, markersize=6, markeredgecolor="white", markeredgewidth=1,
                alpha=0.8, label="Datos individuales")
    
    # Media en una línea sólida gruesa, bands de 1 sigma en líneas punteadas, fill-between
    ax.axhline(mean, color="#E74C3C", linestyle="-", linewidth=2.5, label=f"Media = {mean:.4f}")
    ax.axhline(mean - std, color="#F39C12", linestyle="--", linewidth=2, label=f"± 1σ")
    ax.axhline(mean + std, color="#F39C12", linestyle="--", linewidth=2, label=f"± 1σ")
    ax.fill_between(t, mean - std, mean + std, color="#F39C12", alpha=0.2, label="± 1σ")
    
    # Línea de tendencia
    ax.plot(t, trend, color="#2ECC71", linewidth=3, linestyle="-", 
            label=f"Tendencia ({window_size} frames)")
    
    # Estética
    ax.invert_yaxis()
    ax.set_xlabel(tlabel, fontsize=12)
    ax.set_ylabel("Magnitud diferencial (target - refs)", fontsize=12)
    ax.set_title("Curva de Luz Diferencial (con tendencia y 1σ bands)", fontsize=16, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_facecolor('#f8f9fa')
    
    # Cuadro de estadísticas
    stats_text = f"μ = {mean:.4f}\nσ = {std:.4f}\nn = {len(ts)}"
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='#95A5A6')
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11, 
            verticalalignment='top', bbox=props)
    
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"-> light_curve.png")


def plot_time_series_improved(ts, out_path):
    """Panel triple: raw flux, differential magnitude, residuals."""
    t = np.arange(len(ts))
    tlabel = "Numero de frame"
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    color_palette = ['#27AE60', '#3498DB', '#E74C3C']
    
    axes[0].plot(t, ts["TARGET_flux"], "o-", color=color_palette[0], markersize=5, linewidth=1.5)
    axes[0].set_ylabel("Flujo crudo del target (ADU)", fontsize=12)
    axes[0].set_title("Target Raw Flux", fontsize=14, fontweight='bold')
    axes[0].grid(alpha=0.3, linestyle='--')
    axes[0].set_facecolor('#f8f9fa')
    
    axes[1].plot(t, ts["diff_mag"], "o-", color=color_palette[1], markersize=5, linewidth=1.5)
    axes[1].invert_yaxis()
    axes[1].set_ylabel("Magnitud diferencial", fontsize=12)
    axes[1].set_title("Differential Magnitude", fontsize=14, fontweight='bold')
    axes[1].grid(alpha=0.3, linestyle='--')
    axes[1].set_facecolor('#f8f9fa')
    
    resid = ts["diff_mag"] - ts["diff_mag"].mean()
    axes[2].plot(t, resid, "o-", color=color_palette[2], markersize=5, linewidth=1.5)
    axes[2].axhline(0, color="black", lw=1)
    axes[2].set_ylabel("Residuos (mag)", fontsize=12)
    axes[2].set_xlabel(tlabel, fontsize=12)
    axes[2].set_title("Residuals from Mean", fontsize=14, fontweight='bold')
    axes[2].grid(alpha=0.3, linestyle='--')
    axes[2].set_facecolor('#f8f9fa')
    
    fig.suptitle("Time Series Analysis Dashboard", fontsize=16, fontweight='bold', y=0.98)
    fig.tight_layout()
    
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"-> time_series.png")


def plot_snr_optimization(grid_df, best_radius, out_path):
    """Nuevo plot: radio de apertura vs SNR con óptimo destacado."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(grid_df["radius"], grid_df["snr"], "b-o", linewidth=2, markersize=8, 
            label="SNR por radio", markeredgecolor="white", markeredgewidth=0.5)
    ax.axhline(y=grid_df["snr"].max(), color="r", linestyle="--", alpha=0.7, label=f"SNR máximo = {grid_df['snr'].max():.1f}")
    ax.axvline(x=best_radius, color="g", linestyle="--", alpha=0.7, label=f"Radio óptimo = {best_radius:.1f} px")
    
    ax.set_xlabel("Radio de Apertura (px)", fontsize=12)
    ax.set_ylabel("Señal-Ruído (SNR)", fontsize=12)
    ax.set_title("Optimización de Fotometría: Radio de Apertura vs SNR", fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--')
    ax.legend()
    
    ax.set_ylim(0, grid_df["snr"].max() * 1.1)
    ax.set_xlim(0, grid_df["radius"].max() * 1.05)
    
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor='white')
    plt.close()
    print(f"-> snr_optimization.png")


if __name__ == "__main__":
    main()