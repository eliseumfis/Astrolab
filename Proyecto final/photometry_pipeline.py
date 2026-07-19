#!/usr/bin/env python3
"""
photometry_pipeline.py

Fotometria de apertura sobre los frames ya reducidos (reduced_*.fits),
siguiendo la misma logica que la guia de Abell/IRAF pero:
  - leyendo el READNOISE real del header de tus datos (no un valor fijo)
  - filtrando explicitamente los falsos positivos en las columnas
    defectuosas conocidas (ej. la 1292)
  - documentando TODO el grid de aperturas probado y cual maximiza el SNR

Pasos:
  1. Apila (mean) los primeros --stack-n frames reducidos para tener una
     imagen de deteccion de alto S/N.
  2. Detecta estrellas (DAOStarFinder) con umbral --threshold sigmas sobre
     el fondo, descarta detecciones cerca del borde (--edge-margin) y sobre
     columnas defectuosas conocidas (--bad-columns, ej. 972,1292).
  3. Estima el FWHM mediano real de las primeras 20 detecciones (momentos
     de 2do orden, via photutils).
  4. Identifica el TARGET (la deteccion mas cercana a --target-x/--target-y)
     y selecciona --n-ref estrellas de referencia brillantes y aisladas.
  5. Busca la apertura optima: prueba radios = [0.5,1,1.5,2,2.5,3,3.5,4] x FWHM
     sobre el TARGET en la imagen stack, calcula
        S/N = FLUX / sqrt(FLUX + AREA*(sky_std^2 + readnoise^2))
     y elige el radio que maximiza el S/N. Guarda la tabla completa.
  6. Con esa apertura fija, mide el flujo de TARGET y REFs en TODOS los
     frames reducidos (con recentrado local por frame), calcula magnitud
     instrumental y magnitud diferencial (target - promedio de refs).
  7. Genera:
       - snr_grid.csv          (grid de aperturas probadas + SNR de cada una)
       - photometry_timeseries.csv  (flujo/magnitud por frame, target+refs, diferencial)
       - detected_stars.png    (mismo tipo de figura que la guia, pero limpia)
       - detected_stars.reg    (region file para abrir en DS9 junto al stack)
       - stack_for_detection.fits (la imagen stack, para cargar en DS9)

Uso:
    python3 photometry_pipeline.py --reduced-dir Reduced --out-dir Photometry \
        --target-x 590 --target-y 1797 --bad-columns 972,1292

Requiere: astropy, numpy, photutils, pandas, matplotlib
    pip install astropy numpy photutils pandas matplotlib
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder
from photutils.aperture import CircularAperture, CircularAnnulus, ApertureStats
from photutils.centroids import centroid_sources


# ----------------------------------------------------------------------
def load_reduced(path):
    with fits.open(path) as hdul:
        return hdul[0].data.astype(np.float64), hdul[0].header


def xcol(sources):
    return "x_centroid" if "x_centroid" in sources.colnames else "xcentroid"


def ycol(sources):
    return "y_centroid" if "y_centroid" in sources.colnames else "ycentroid"


def get_readnoise(hdr, default=7.8):
    for k in ("HIERARCH ESO DET OUT1 RON", "RDNOISE", "RON"):
        if k in hdr:
            return float(hdr[k])
    print(f"  ! No se encontro READNOISE en el header, usando default={default} e-")
    return default


def compute_centroid_error(data, x, y, box_size=11):
    """
    Estima el error en la posición del centroide usando el método de 
    momentos de segundo orden.
    
    El error de centrado se calcula como: sigma_position / SNR
    
    Donde:
        sigma_position = sqrt( sum(I * (r - r_c)^2) / sum(I) )
        SNR ≈ sqrt( sum(I) ) para Poisson
    
    Parameters:
    -----------
    data : 2D array
        Imagen de datos
    x, y : float
        Coordenadas aproximadas del centroide
    box_size : int
        Tamaño de la caja alrededor de la estrella (debe ser impar)
    
    Returns:
    --------
    error_x, error_y : float
        Error estimado en X e Y (en píxeles)
    """
    # Asegurar que box_size sea impar
    if box_size % 2 == 0:
        box_size += 1
    
    half_box = box_size // 2
    x_int, y_int = int(round(x)), int(round(y))
    
    # Definir los límites de la subimagen
    x_min = max(0, x_int - half_box)
    x_max = min(data.shape[1], x_int + half_box + 1)
    y_min = max(0, y_int - half_box)
    y_max = min(data.shape[0], y_int + half_box + 1)
    
    # Extraer subimagen
    subim = data[y_min:y_max, x_min:x_max]
    
    # Si la subimagen está vacía o el pico es muy bajo, devolver NaN
    if subim.size == 0 or np.max(subim) <= 0:
        return np.nan, np.nan
    
    # Sustraer el fondo local (usar la mediana de los bordes)
    # Crear una máscara para los bordes de la subimagen
    mask = np.zeros_like(subim, dtype=bool)
    mask[0, :] = True
    mask[-1, :] = True
    mask[:, 0] = True
    mask[:, -1] = True
    sky_level = np.median(subim[mask])
    subim_bgsub = subim - sky_level
    subim_bgsub[subim_bgsub < 0] = 0  # No permitir valores negativos
    
    total_flux = np.sum(subim_bgsub)
    if total_flux <= 0:
        return np.nan, np.nan
    
    # Calcular el centro de masa
    y_coords, x_coords = np.indices(subim_bgsub.shape)
    cx = np.sum(subim_bgsub * x_coords) / total_flux
    cy = np.sum(subim_bgsub * y_coords) / total_flux
    
    # Calcular la dispersión espacial (momentos de segundo orden)
    x_diff = x_coords - cx
    y_diff = y_coords - cy
    sigma_x = np.sqrt(np.sum(subim_bgsub * x_diff**2) / total_flux)
    sigma_y = np.sqrt(np.sum(subim_bgsub * y_diff**2) / total_flux)
    
    # Calcular SNR usando la estimación de Poisson
    # SNR ≈ sqrt(total_flux) para Poisson puro
    # Para ser más precisos, usamos: SNR = total_flux / sqrt(total_flux + area * sky_var)
    # Pero para simplificar, usamos sqrt(total_flux)
    snr_est = np.sqrt(total_flux)
    
    if snr_est > 0:
        # El error de centrado es sigma / SNR
        # Esto es una aproximación, pero da una estimación razonable
        error_x = sigma_x / snr_est if sigma_x > 0 else np.nan
        error_y = sigma_y / snr_est if sigma_y > 0 else np.nan
    else:
        error_x, error_y = np.nan, np.nan
    
    return error_x, error_y


# ----------------------------------------------------------------------
def detect_sources(stack, mean, median, std, threshold_sigma, fwhm_guess,
                    edge_margin, bad_columns, bad_col_tol=3):
    finder = DAOStarFinder(fwhm=fwhm_guess, threshold=threshold_sigma * std)
    sources = finder(stack - median)
    if sources is None or len(sources) == 0:
        raise RuntimeError("No se detecto ninguna fuente. Bajar --threshold o revisar el stack.")

    ny, nx = stack.shape
    mask = np.array([
        not (x < edge_margin or x > nx - edge_margin or y < edge_margin or y > ny - edge_margin
             or any(abs(x - bc) <= bad_col_tol for bc in bad_columns))
        for x, y in zip(sources[xcol(sources)], sources[ycol(sources)])
    ])
    sources = sources[mask]
    if len(sources) == 0:
        raise RuntimeError("Todas las detecciones fueron filtradas (borde/columnas malas). "
                            "Revisa --edge-margin y --bad-columns.")

    sources.sort("flux")
    sources.reverse()  # descendente por brillo
    return sources


def measure_fwhm_xy(stack, xy_list, median, fwhm_guess=6.0):
    """Igual que measure_fwhm pero recibe directamente una lista de (x,y),
    sirve tanto para detecciones automaticas como para marcas manuales de DS9."""
    fwhms = []
    r = max(6, fwhm_guess * 2.5)
    data_bgsub = stack - median
    for x, y in xy_list:
        stats = ApertureStats(data_bgsub, CircularAperture((float(x), float(y)), r=r))
        if stats.fwhm is not None:
            fval = stats.fwhm.value if hasattr(stats.fwhm, "value") else stats.fwhm
            if np.isfinite(fval) and 0 < fval < r * 2:
                fwhms.append(float(fval))
    if not fwhms:
        return fwhm_guess
    return float(np.median(fwhms))


def measure_fwhm(stack, sources, median, n=20, fwhm_guess=6.0):
    n = min(n, len(sources))
    xy_list = [(float(row[xcol(sources)]), float(row[ycol(sources)])) for row in sources[:n]]
    return measure_fwhm_xy(stack, xy_list, median, fwhm_guess)


def parse_manual_coords_csv(path):
    """Lee un CSV simple (label,x,y) generado por pick_stars_interactive.py."""
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()  # header
        for line in f:
            line = line.strip()
            if not line:
                continue
            label, x, y = line.split(",")
            entries.append((label.strip(), float(x), float(y)))
    if not entries:
        raise RuntimeError(f"{path} esta vacio.")
    return entries


def parse_ds9_region_file(path):
    """Lee un .reg de DS9 (formato image, circulos con texto) y devuelve
    una lista de (label, x, y). Espera que cada circulo tenga
    'text={ETIQUETA}' -- una fuente etiquetada TARGET y el resto REF-*
    (el orden de aparicion en el archivo define el orden de las refs si
    no estan numeradas). Coordenadas DS9 son 1-indexadas, se convierten
    a 0-indexadas (convencion numpy/photutils)."""
    entries = []
    seen_labels = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("circle("):
                continue
            m = re.match(r"circle\(([\d.eE+-]+),([\d.eE+-]+),([\d.eE+-]+)\)(.*)", line)
            if not m:
                continue
            x, y, r, rest = m.groups()
            x, y = float(x) - 1, float(y) - 1  # DS9 image coords son 1-indexadas
            label_m = re.search(r"text=\{([^}]*)\}", rest)
            label = label_m.group(1).strip() if label_m else None
            if label is None:
                continue  # region sin etiqueta (ej. el anillo de cielo que dibujamos nosotros), se ignora
            key = (round(x, 1), round(y, 1))
            if label in seen_labels:
                continue  # evita duplicar si el .reg tiene apertura + anillo con el mismo texto
            seen_labels.add(label)
            entries.append((label, x, y))
    if not entries:
        raise RuntimeError(f"No se encontraron circulos con texto (text={{ETIQUETA}}) en {path}. "
                            "En DS9: al crear cada region, doble-click para abrir sus propiedades "
                            "y escribi TARGET o REF-1, REF-2... en el campo de texto.")
    return entries


# ----------------------------------------------------------------------
def _val(x):
    return float(x.value) if hasattr(x, "value") else float(x)


def aperture_photometry_one(data, x, y, radius, annulus_in, annulus_width, readnoise):
    ap = CircularAperture((x, y), r=radius)
    ann = CircularAnnulus((x, y), r_in=annulus_in, r_out=annulus_in + annulus_width)

    ap_stats = ApertureStats(data, ap)
    ann_stats = ApertureStats(data, ann, sigma_clip=None)

    sky_median = _val(ann_stats.median)
    sky_std = _val(ann_stats.std)
    area = _val(ap_stats.sum_aper_area) if hasattr(ap_stats, "sum_aper_area") else ap.area

    raw_sum = _val(ap_stats.sum)
    flux = raw_sum - sky_median * area
    flux = max(flux, 1e-6)

    snr = flux / np.sqrt(flux + area * (sky_std**2 + readnoise**2))
    mag = -2.5 * np.log10(flux)
    
    # Error en magnitud
    mag_err = 1.0857 / snr if snr > 0 else np.nan

    return {
        "radius": radius, 
        "area": area, 
        "raw_sum": raw_sum, 
        "sky": sky_median,
        "sky_std": sky_std, 
        "flux": flux, 
        "snr": snr, 
        "mag": mag,
        "mag_err": mag_err,
    }


def snr_grid_search(stack, x, y, fwhm, readnoise, radii_mult=(0.25,0.5,1.25,1.5,1.75,2,2.25,2.5,2.75,3,3.25,3.5,3.75,4),
                   annulus_factor=2.5):
    annulus_in = annulus_factor * fwhm
    annulus_width = annulus_factor * 0.2 * fwhm
    rows = []
    for m in radii_mult:
        r = round(m * fwhm, 2)
        res = aperture_photometry_one(stack, x, y, r, annulus_in, annulus_width, readnoise)
        res["fwhm_mult"] = m
        rows.append(res)
    df = pd.DataFrame(rows)
    best = df.loc[df["snr"].idxmax()]
    return df, best, annulus_in, annulus_width


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reduced-dir", required=True)
    ap.add_argument("--out-dir", default="Photometry")
    ap.add_argument("--pattern", default="reduced_*.fits")
    ap.add_argument("--stack-n", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=10.0, help="sigmas sobre el fondo para deteccion")
    ap.add_argument("--fwhm-guess", type=float, default=6.0)
    ap.add_argument("--edge-margin", type=int, default=40)
    ap.add_argument("--bad-columns", type=str, default="",
                     help="columnas defectuosas separadas por coma, ej: 972,1292")
    ap.add_argument("--target-x", type=float, default=None)
    ap.add_argument("--target-y", type=float, default=None)
    ap.add_argument("--target-tol", type=float, default=15.0,
                     help="tolerancia en px para matchear el target con una deteccion")
    ap.add_argument("--n-ref", type=int, default=4)
    ap.add_argument("--min-sep", type=float, default=25.0, help="separacion minima entre refs, px")
    ap.add_argument("--manual-regions", type=str, default=None,
                     help="Ruta a un .reg de DS9 con TARGET y REF-* marcados a mano. "
                          "Si se da, se SALTEA toda la deteccion/seleccion automatica.")
    ap.add_argument("--manual-coords", type=str, default=None,
                     help="Ruta a un CSV (columnas: label,x,y) generado por "
                          "pick_stars_interactive.py. Alternativa a --manual-regions "
                          "que no depende de DS9.")
    args = ap.parse_args()

    bad_columns = [float(c) for c in args.bad_columns.split(",") if c.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.reduced_dir, args.pattern)))
    if not files:
        raise SystemExit(f"No se encontraron archivos '{args.pattern}' en {args.reduced_dir}")
    print(f"{len(files)} frames reducidos encontrados.")

    # --- 1. Stack para deteccion ---
    stack_files = files[:args.stack_n]
    print(f"Apilando {len(stack_files)} frames para deteccion: {[os.path.basename(f) for f in stack_files]}")
    cubes = []
    ref_hdr = None
    for f in stack_files:
        d, h = load_reduced(f)
        cubes.append(d)
        if ref_hdr is None:
            ref_hdr = h
    stack = np.nanmean(np.array(cubes), axis=0)
    n_nan_stack = int(np.isnan(stack).sum())
    if n_nan_stack:
        fallback_val = np.nanmedian(stack)
        print(f"  ! {n_nan_stack} px NaN en el stack (de flat/columnas defectuosas), "
              f"se reemplazan por la mediana global ({fallback_val:.1f}) solo para deteccion/display.")
        stack = np.nan_to_num(stack, nan=fallback_val)
    readnoise = get_readnoise(ref_hdr)
    print(f"Readnoise (del header real): {readnoise} e-")

    stack_path = os.path.join(args.out_dir, "stack_for_detection.fits")
    fits.PrimaryHDU(data=stack.astype(np.float32), header=ref_hdr).writeto(stack_path, overwrite=True)

    # --- 2/3/4. Deteccion + FWHM + target/refs (automatico, o manual desde DS9) ---
    mean, median, std = sigma_clipped_stats(stack, sigma=3.0)
    print(f"Fondo: mediana={median:.2f}  std={std:.2f}")

    manual_source = args.manual_regions or args.manual_coords
    if manual_source:
        print(f"\nUsando marcas manuales de {manual_source} (se saltea deteccion automatica).")
        entries = (parse_ds9_region_file(args.manual_regions) if args.manual_regions
                   else parse_manual_coords_csv(args.manual_coords))
        labeled = {label: (x, y) for label, x, y in entries}
        if "TARGET" not in labeled:
            raise SystemExit("No hay ninguna marca 'TARGET'. Revisa que el primer click/region "
                              "este etiquetado exactamente como TARGET.")
        target_xy = labeled.pop("TARGET")
        # ordena las refs por el sufijo numerico si existe (REF-1, REF-2, ...), sino por orden de aparicion
        def ref_sort_key(item):
            label = item[0]
            m = re.search(r"(\d+)$", label)
            return int(m.group(1)) if m else 0
        ref_items = sorted(labeled.items(), key=ref_sort_key)
        labels = ["TARGET"] + [lbl for lbl, _ in ref_items]
        all_xy = [target_xy] + [xy for _, xy in ref_items]
        print(f"TARGET en {target_xy}")
        print(f"Referencias ({len(ref_items)}): {ref_items}")

        fwhm = measure_fwhm_xy(stack, [target_xy], median, fwhm_guess=args.fwhm_guess)
        print(f"FWHM medido en el target: {fwhm:.3f} px")
    else:
        sources = detect_sources(stack, mean, median, std, args.threshold, args.fwhm_guess,
                                  args.edge_margin, bad_columns)
        print(f"{len(sources)} fuentes limpias detectadas (tras filtrar bordes y columnas malas).")

        fwhm = measure_fwhm(stack, sources, median, fwhm_guess=args.fwhm_guess)
        print(f"FWHM mediano medido: {fwhm:.3f} px")

        if args.target_x is None or args.target_y is None:
            raise SystemExit("Sin --manual-regions, tenes que dar --target-x y --target-y "
                              "(o corre find_target_pixel.py para calcularlos).")

        dists = np.hypot(sources[xcol(sources)] - args.target_x, sources[ycol(sources)] - args.target_y)
        tgt_idx = int(np.argmin(dists))
        if dists[tgt_idx] > args.target_tol:
            print(f"  ! No se encontro deteccion a <{args.target_tol}px de ({args.target_x},{args.target_y}). "
                  f"Se usa la coordenada dada directamente como target (dist mas cercana: {dists[tgt_idx]:.1f}px).")
            target_xy = (args.target_x, args.target_y)
        else:
            target_xy = (float(sources[xcol(sources)][tgt_idx]), float(sources[ycol(sources)][tgt_idx]))
        print(f"TARGET en ({target_xy[0]:.1f}, {target_xy[1]:.1f})")

        refs = []
        for row in sources:
            x, y = float(row[xcol(sources)]), float(row[ycol(sources)])
            if np.hypot(x - target_xy[0], y - target_xy[1]) < args.min_sep:
                continue
            if any(np.hypot(x - rx, y - ry) < args.min_sep for rx, ry in refs):
                continue
            refs.append((x, y))
            if len(refs) >= args.n_ref:
                break
        if len(refs) < args.n_ref:
            print(f"  ! Solo se encontraron {len(refs)} referencias aisladas (se pidieron {args.n_ref}).")
        print(f"Referencias: {refs}")
        labels = ["TARGET"] + [f"REF-{i+1}" for i in range(len(refs))]
        all_xy = [target_xy] + refs

    # --- 5. Grid de SNR sobre el target (en el stack) ---
    grid_df, best, annulus_in, annulus_width = snr_grid_search(stack, *target_xy, fwhm, readnoise)
    grid_df.to_csv(os.path.join(args.out_dir, "snr_grid.csv"), index=False)
    print("\nGrid de aperturas probadas (radio en px = multiplo x FWHM):")
    print(grid_df[["fwhm_mult", "radius", "area", "flux", "sky", "snr", "mag"]].to_string(index=False))
    best_radius = float(best["radius"])
    print(f"\n>> Apertura optima: {best_radius:.2f} px ({best['fwhm_mult']}x FWHM)  "
          f"SNR={best['snr']:.1f}  (annulus_in={annulus_in:.1f}, width={annulus_width:.1f})")

    # --- 6. Fotometria en TODOS los frames, con la apertura optima ---
    print(f"\nMidiendo {len(files)} frames con radio={best_radius:.2f}px...")
    rows = []

    for f in files:
        data, hdr = load_reduced(f)
        mjd = hdr.get("MJD-OBS")
        xs = [p[0] for p in all_xy]
        ys = [p[1] for p in all_xy]
        
        # Recentrar las posiciones en este frame
        try:
            # Usar un box_size basado en el FWHM
            box_size = int(round(fwhm * 3))
            if box_size % 2 == 0:
                box_size += 1
            xs_r, ys_r = centroid_sources(data, xs, ys, box_size=box_size)
        except Exception as e:
            print(f"  ! Error al centrar en {os.path.basename(f)}: {e}")
            xs_r, ys_r = xs, ys

        row = {"filename": os.path.basename(f), "mjd_obs": mjd}
        mags = {}
        
        for label, x, y in zip(labels, xs_r, ys_r):
            # Fotometría de apertura
            res = aperture_photometry_one(data, x, y, best_radius, annulus_in, annulus_width, readnoise)
            
            # Calcular error en la posición para esta estrella en este frame
            err_x, err_y = compute_centroid_error(data, x, y, box_size=box_size)
            
            # Guardar todas las métricas
            row[f"{label}_flux"] = res["flux"]
            row[f"{label}_mag"] = res["mag"]
            row[f"{label}_mag_err"] = res["mag_err"]
            row[f"{label}_snr"] = res["snr"]
            row[f"{label}_x"] = x
            row[f"{label}_y"] = y
            row[f"{label}_x_err"] = err_x   # Error en posición X
            row[f"{label}_y_err"] = err_y   # Error en posición Y
            row[f"{label}_sky"] = res["sky"]  # Valor del cielo estimado
            row[f"{label}_sky_std"] = res["sky_std"]  # Desviación del cielo
            
            mags[label] = res["mag"]

        # Magnitud diferencial
        ref_mags = [mags[l] for l in labels if l != "TARGET"]
        row["diff_mag"] = mags["TARGET"] - np.mean(ref_mags) if ref_mags else np.nan
        rows.append(row)

    ts = pd.DataFrame(rows)
    ts_path = os.path.join(args.out_dir, "photometry_timeseries.csv")
    ts.to_csv(ts_path, index=False, encoding="utf-8-sig")
    print(f"-> {ts_path}")
    print(f"\nMagnitud diferencial: media={ts['diff_mag'].mean():.4f}  std={ts['diff_mag'].std():.4f}")

    # --- Resumen permanente ---
    summary_path = os.path.join(args.out_dir, "photometry_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("RESUMEN DE FOTOMETRIA\n")
        f.write("======================\n")
        f.write(f"FWHM medido: {fwhm:.3f} px\n")
        f.write(f"Readnoise: {readnoise} e-\n")
        f.write(f"Apertura optima (radio): {best_radius:.3f} px  ({best['fwhm_mult']}x FWHM)\n")
        f.write(f"Annulus (radio interno del anillo de cielo): {annulus_in:.3f} px\n")
        f.write(f"Dannulus (ancho del anillo de cielo): {annulus_width:.3f} px\n")
        f.write(f"Radio externo del anillo de cielo: {annulus_in + annulus_width:.3f} px\n")
        f.write(f"SNR en la apertura optima: {best['snr']:.2f}\n\n")
        f.write("Posiciones (frame 1):\n")
        for label, (x, y) in zip(labels, all_xy):
            f.write(f"  {label}: x={x:.2f}  y={y:.2f}\n")
        f.write(f"\nMagnitud diferencial: media={ts['diff_mag'].mean():.4f}  std={ts['diff_mag'].std():.4f}\n")
    print(f"-> {summary_path}")

    import json
    summary_json = {
        "fwhm_px": fwhm,
        "readnoise_e": readnoise,
        "aperture_radius_px": best_radius,
        "fwhm_multiplier": float(best["fwhm_mult"]),
        "annulus_in_px": annulus_in,
        "dannulus_px": annulus_width,
        "annulus_out_px": annulus_in + annulus_width,
        "snr_at_optimal_radius": float(best["snr"]),
        "positions": {label: {"x": xy[0], "y": xy[1]} for label, xy in zip(labels, all_xy)},
        "diff_mag_mean": float(ts["diff_mag"].mean()),
        "diff_mag_std": float(ts["diff_mag"].std()),
    }
    json_path = os.path.join(args.out_dir, "photometry_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)
    print(f"-> {json_path}")

    # --- 7. Figura y region file ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 9))
    vmin, vmax = np.nanpercentile(stack, [5, 99])
    ax.imshow(stack, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    for label, (x, y) in zip(labels, all_xy):
        ax.add_patch(plt.Circle((x, y), best_radius, edgecolor="cyan", facecolor="none", lw=1.2))
        ax.add_patch(plt.Circle((x, y), annulus_in, edgecolor="yellow", facecolor="none",
                                 lw=0.8, linestyle="--"))
        ax.text(x + 15, y + 15, label, color="white", fontsize=9,
                bbox=dict(facecolor="black", alpha=0.7, pad=1))
    ax.set_title("Estrellas detectadas")
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    png_path = os.path.join(args.out_dir, "detected_stars.png")
    fig.savefig(png_path, dpi=130, bbox_inches="tight")
    print(f"-> {png_path}")

    reg_path = os.path.join(args.out_dir, "detected_stars.reg")
    with open(reg_path, "w", encoding="utf-8") as f:
        f.write("# Region file format: DS9\nimage\n")
        for label, (x, y) in zip(labels, all_xy):
            f.write(f'circle({x+1:.2f},{y+1:.2f},{best_radius:.2f}) # color=cyan text={{{label}}}\n')
            f.write(f'circle({x+1:.2f},{y+1:.2f},{annulus_in:.2f}) # color=yellow dash=1\n')
    print(f"-> {reg_path}  (abrir junto a {stack_path} en DS9: Region > Load Regions)")

    print(f"\nListo. Todo en '{args.out_dir}'.")
    
    # --- 8. Plot de S/N vs Radio de Apertura ---
    optimization_path = os.path.join(args.out_dir, "snr_optimization.png")
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    ax2.plot(grid_df["radius"], grid_df["snr"], "b-o", linewidth=2, markersize=8, 
            label="SNR por radio")
    ax2.axhline(y=best["snr"], color="r", linestyle="--", alpha=0.7, label=f"Óptimo: {best['snr']:.1f}")
    ax2.axvline(x=best_radius, color="g", linestyle="--", alpha=0.7, label=f"Radio óptimo: {best_radius:.1f} px")

    ax2.set_xlabel("Radio de Apertura (px)", fontsize=12)
    ax2.set_ylabel("Señal-Ruído (SNR)", fontsize=12)
    ax2.set_title("Radio de Apertura vs SNR", fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_ylim(0, max(grid_df["snr"]) * 1.1)
    ax2.set_xlim(0, max(grid_df["radius"]) * 1.05)

    plt.tight_layout()
    fig2.savefig(optimization_path, dpi=150)
    print(f"-> {optimization_path}")    

if __name__ == "__main__":
    main()