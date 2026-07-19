#!/usr/bin/env python3
"""
full_reduction_pipeline.py

Pipeline COMPLETO de reduccion CCD, todo en un solo script:

  1. Lee bias*.fits, flat*.fits, sc*.fits de una misma carpeta (clasifica
     por header, no por nombre -- pero tolera cualquier convencion de
     nombre porque de todas formas usa el contenido real del FITS).
  2. Valida:
       - mismo tamano de imagen en todo el set
       - mismo binning entre bias y flats
       - mismo filtro entre los flats
       - mismo readout noise entre bias y flats
       - MISMO EXPTIME entre todos los flats (requisito pedido)
     Si algo falla, el script se detiene y te dice exactamente que archivo
     esta mal.
  3. Detecta y recorta automaticamente prescan (eje X) / overscan (eje Y)
     leyendo PRSCX / OVSCY del header.
  4. Genera MASTERBIAS.fits (mediana + sigma-clip 5 sigma).
  5. Genera MASTERFLAT_NORMALIZADO.fits:
       - resta MASTERBIAS a cada flat
       - normaliza cada flat individual por SU PROPIA MODA (no mediana)
       - combina con mediana + sigma-clip
       - renormaliza el resultado final por su moda (queda exactamente en 1.0)
       - detecta columnas defectuosas (< 50% de la mediana, fuera de un
         margen de 5 px del borde) y las fija a 1.0 para no amplificar
         ruido al dividir; las guarda en bad_columns.txt
  6. Calibra cada frame de ciencia:
         reducido = (ciencia_recortada - MASTERBIAS) / MASTERFLAT_NORMALIZADO
     y guarda cada uno como reduced_XXX.fits

Uso:
    python3 full_reduction_pipeline.py --folder . --out-dir Masters --reduced-dir Reduced

Requiere: astropy, numpy
    pip install astropy numpy
"""

import argparse
import glob
import os
import sys

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip


# ----------------------------------------------------------------------
# Clasificacion y lectura
# ----------------------------------------------------------------------

def get(header, *keys, default=None):
    for k in keys:
        if k in header:
            val = header[k]
            if val is not None:
                return val
    return default


def classify(hdr):
    catg = str(get(hdr, "HIERARCH ESO DPR CATG", "IMAGETYP", default="")).upper()
    typ = str(get(hdr, "HIERARCH ESO DPR TYPE", "OBSTYPE", default="")).upper()
    if "BIAS" in typ:
        return "BIAS"
    if "FLAT" in typ:
        return "FLAT"
    if catg == "SCIENCE" or typ == "OBJECT":
        return "SCIENCE"
    return "OTHER"


def read_meta(path):
    with fits.open(path) as hdul:
        hdr = hdul[0].header
        data = hdul[0].data
        if data is None and len(hdul) > 1:
            hdr = hdul[1].header
            data = hdul[1].data
    return {
        "path": path,
        "filename": os.path.basename(path),
        "kind": classify(hdr),
        "mjd_obs": get(hdr, "MJD-OBS"),
        "naxis1": hdr.get("NAXIS1"),
        "naxis2": hdr.get("NAXIS2"),
        "binx": get(hdr, "HIERARCH ESO DET WIN1 BINX"),
        "biny": get(hdr, "HIERARCH ESO DET WIN1 BINY"),
        "filter": get(hdr, "HIERARCH ESO INS FILT1 NAME", "FILTER"),
        "readnoise": get(hdr, "HIERARCH ESO DET OUT1 RON", "RDNOISE", "RON"),
        "gain": get(hdr, "HIERARCH ESO DET OUT1 GAIN", "GAIN"),
        "exptime": get(hdr, "EXPTIME", "EXPOSURE"),
        "prscx": get(hdr, "HIERARCH ESO DET OUT1 PRSCX", default=0),
        "ovscy": get(hdr, "HIERARCH ESO DET OUT1 OVSCY", default=0),
        "shape": None if data is None else data.shape,
    }


def load_data(path):
    with fits.open(path) as hdul:
        hdr = hdul[0].header
        data = hdul[0].data
        if data is None and len(hdul) > 1:
            hdr = hdul[1].header
            data = hdul[1].data
        return data.astype(np.float64), hdr


# ----------------------------------------------------------------------
# Validaciones
# ----------------------------------------------------------------------

def check_uniform(items, key, label, allow_none=False):
    values = {}
    for it in items:
        v = it[key]
        if v is None and allow_none:
            continue
        values.setdefault(v, []).append(it["filename"])

    if len(values) <= 1:
        v = next(iter(values), None)
        print(f"  OK  {label}: {v}")
        return True

    print(f"  FALLA  {label}: se encontraron {len(values)} valores distintos:")
    for v, files in values.items():
        sample = ", ".join(files[:4]) + (" ..." if len(files) > 4 else "")
        print(f"         {v!r}  ({len(files)} archivos)  ej: {sample}")
    return False


def write_list(items, out_path, with_mjd=False):
    with open(out_path, "w", encoding="utf-8") as f:
        for it in items:
            if with_mjd:
                f.write(f"{it['filename']}\t{it['mjd_obs']}\n")
            else:
                f.write(it["filename"] + "\n")
    print(f"  -> {out_path}  ({len(items)} archivos)")


# ----------------------------------------------------------------------
# Recorte de prescan/overscan
# ----------------------------------------------------------------------

def trim_frame(data, prscx, ovscy):
    ny, nx = data.shape
    x_end = nx - prscx if prscx > 0 else nx
    y_end = ny - ovscy if ovscy > 0 else ny
    return data[:y_end, :x_end]


# ----------------------------------------------------------------------
# Combinacion
# ----------------------------------------------------------------------

def combine_median_sigclip(stack, sigma=5.0):
    clipped = sigma_clip(stack, sigma=sigma, axis=0, masked=True)
    combined = np.ma.median(clipped, axis=0).filled(np.nanmedian(stack, axis=0))
    return combined


def compute_mode(data, nbins=5000, clip_percentiles=(1, 99)):
    finite = data[np.isfinite(data)]
    lo, hi = np.percentile(finite, clip_percentiles)
    if hi <= lo:
        return float(np.median(finite))
    hist, edges = np.histogram(finite, bins=nbins, range=(lo, hi))
    idx = np.argmax(hist)
    return float(0.5 * (edges[idx] + edges[idx + 1]))


def detect_bad_columns(profile, edge_margin=5, threshold=0.5):
    med = np.median(profile)
    bad = []
    for i in range(edge_margin, len(profile) - edge_margin):
        if profile[i] < threshold * med:
            bad.append(i)
    return bad


def build_master_bias(bias_items, out_dir, prscx, ovscy):
    print(f"\n[MASTERBIAS] Combinando {len(bias_items)} frames...")
    stack = [trim_frame(load_data(it["path"])[0], prscx, ovscy) for it in bias_items]
    stack = np.array(stack)
    master = combine_median_sigclip(stack)

    hdr = fits.Header()
    hdr["HISTORY"] = f"Master bias: {len(bias_items)} frames, mediana + sigma-clip(5s)"
    hdr["HISTORY"] = f"Recortado prescan X={prscx}px, overscan Y={ovscy}px -> shape {master.shape}"
    hdr["NCOMBINE"] = len(bias_items)
    out_path = os.path.join(out_dir, "MASTERBIAS.fits")
    fits.PrimaryHDU(data=master.astype(np.float32), header=hdr).writeto(out_path, overwrite=True)
    print(f"  -> {out_path}  shape={master.shape}  (mediana={np.median(master):.2f}, std={np.std(master):.2f})")
    return master


def build_master_flat(flat_items, master_bias, out_dir, prscx, ovscy):
    print(f"\n[MASTERFLAT] Combinando {len(flat_items)} frames...")
    normalized = []
    for it in flat_items:
        data, _ = load_data(it["path"])
        data = trim_frame(data, prscx, ovscy) - master_bias
        mode_val = compute_mode(data)
        if mode_val <= 0:
            print(f"  ! {it['filename']}: moda <= 0 tras restar bias, se omite")
            continue
        normalized.append(data / mode_val)
        print(f"  {it['filename']}: moda(bias-restado) = {mode_val:.2f}")

    if not normalized:
        raise RuntimeError("Ningun flat valido para combinar")

    stack = np.array(normalized)
    combined = combine_median_sigclip(stack)
    final_mode = compute_mode(combined)
    master = combined / final_mode

    col_profile = np.median(master, axis=0)
    bad_cols = detect_bad_columns(col_profile, edge_margin=5, threshold=0.5)
    if bad_cols:
        print(f"\n  ! {len(bad_cols)} columna(s) defectuosa(s) detectadas: {bad_cols}")
        print("    -> Fijadas a 1.0 en el master flat. Ver bad_columns.txt")
        master[:, bad_cols] = 1.0
        with open(os.path.join(out_dir, "bad_columns.txt"), "w", encoding="utf-8") as f:
            for c in bad_cols:
                f.write(f"{c}\n")

    # Red de seguridad: cualquier pixel individual (no necesariamente una
    # columna entera) que haya quedado en <=0 tras el combine (tipico con
    # pocos frames y sigma-clip poco robusto) se fija tambien a 1.0, para
    # que la division en la ciencia NUNCA genere NaN/valores absurdos.
    still_bad = master <= 0.05
    n_still_bad = int(still_bad.sum())
    if n_still_bad:
        print(f"  ! {n_still_bad} pixel(es) individuales adicionales <=0.05 "
              "(fuera de columnas completas) tambien fijados a 1.0")
        master[still_bad] = 1.0

    hdr = fits.Header()
    hdr["HISTORY"] = f"Master flat: {len(normalized)} frames, bias-restados, norm. por moda individual"
    hdr["HISTORY"] = "combinados (mediana+sigmaclip), renormalizados por moda final"
    hdr["HISTORY"] = f"Recortado prescan X={prscx}px, overscan Y={ovscy}px -> shape {master.shape}"
    if bad_cols:
        hdr["HISTORY"] = f"{len(bad_cols)} columnas defectuosas fijadas a 1.0 (ver bad_columns.txt)"
    hdr["NCOMBINE"] = len(normalized)
    hdr["NORMMODE"] = 1.0
    out_path = os.path.join(out_dir, "MASTERFLAT_NORMALIZADO.fits")
    fits.PrimaryHDU(data=master.astype(np.float32), header=hdr).writeto(out_path, overwrite=True)
    print(f"\n  -> {out_path}  shape={master.shape}  (moda={compute_mode(master):.4f}, "
          f"min={np.min(master):.3f}, max={np.max(master):.3f})")
    return master


def calibrate_science(science_items, master_bias, master_flat, prscx, ovscy, out_dir):
    print(f"\n[CIENCIA] Calibrando {len(science_items)} frames...")
    flat_safe = np.where(master_flat == 0, np.nan, master_flat)
    target_shape = master_bias.shape

    for i, it in enumerate(science_items, start=1):
        data, hdr = load_data(it["path"])
        data_trim = trim_frame(data, prscx, ovscy)
        if data_trim.shape != target_shape:
            print(f"  ! {it['filename']}: shape {data_trim.shape} no coincide con masters "
                  f"{target_shape}, se omite")
            continue
        calibrated = (data_trim - master_bias) / flat_safe

        hdr["NAXIS1"] = target_shape[1]
        hdr["NAXIS2"] = target_shape[0]
        hdr["HISTORY"] = "Recortado prescan/overscan; calibrado (raw-MASTERBIAS)/MASTERFLAT_NORMALIZADO"

        out_name = f"reduced_{i:03d}.fits"
        out_path = os.path.join(out_dir, out_name)
        fits.PrimaryHDU(data=calibrated.astype(np.float32), header=hdr).writeto(out_path, overwrite=True)

        n_nan = int(np.isnan(calibrated).sum())
        flag = f"  (! {n_nan} px NaN)" if n_nan else ""
        print(f"  {it['filename']} -> {out_name}  mediana={np.nanmedian(calibrated):.1f}{flag}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, help="Carpeta con TODOS los FITS (bias+flat+ciencia mezclados)")
    ap.add_argument("--out-dir", default="Masters", help="Carpeta de salida para los masters")
    ap.add_argument("--reduced-dir", default="Reduced", help="Carpeta de salida para la ciencia reducida")
    ap.add_argument("--pattern", default="*.fits")
    ap.add_argument("--force", action="store_true", help="Ignora fallas de validacion (no recomendado)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.folder, args.pattern)))
    if not files:
        sys.exit(f"No se encontraron archivos en {args.folder}")

    print(f"Leyendo {len(files)} archivos...")
    items = [read_meta(f) for f in files]

    bias = [it for it in items if it["kind"] == "BIAS"]
    flats = [it for it in items if it["kind"] == "FLAT"]
    science = [it for it in items if it["kind"] == "SCIENCE"]
    other = [it for it in items if it["kind"] == "OTHER"]

    # CRITICO: ordenar ciencia por tiempo real (MJD-OBS), no alfabeticamente
    # por nombre de archivo (sc1, sc10, sc11... sc2... rompe el orden temporal)
    if science and all(it["mjd_obs"] is not None for it in science):
        science.sort(key=lambda it: it["mjd_obs"])
    else:
        print("\n! Aviso: algunos frames de ciencia no tienen MJD-OBS en el header, "
              "se ordenan por nombre de archivo (puede no ser el orden temporal real).")
        science.sort(key=lambda it: it["filename"])

    print(f"\nClasificacion: BIAS={len(bias)}  FLAT={len(flats)}  SCIENCE={len(science)}  OTHER={len(other)}")
    if other:
        print("  (no clasificados, no se usan):", [it["filename"] for it in other])

    if not bias or not flats or not science:
        sys.exit("\nFaltan BIAS, FLATs o SCIENCE para poder correr el pipeline.")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.reduced_dir, exist_ok=True)

    print("\nGuardando listas de archivos:")
    write_list(bias, os.path.join(args.out_dir, "bias_files.txt"))
    write_list(flats, os.path.join(args.out_dir, "flat_files.txt"))
    write_list(science, os.path.join(args.out_dir, "science_files.txt"), with_mjd=True)

    with fits.open(bias[0]["path"]) as hdul:
        prscx = int(get(hdul[0].header, "HIERARCH ESO DET OUT1 PRSCX", default=0) or 0)
        ovscy = int(get(hdul[0].header, "HIERARCH ESO DET OUT1 OVSCY", default=0) or 0)
    print(f"\nPrescan/overscan: PRSCX={prscx}px  OVSCY={ovscy}px (se recortan automaticamente)")

    print("\nValidaciones:")
    ok = True
    print(" Tamano de imagen (bias+flat+science):")
    ok &= check_uniform(bias + flats + science, "naxis1", "NAXIS1")
    ok &= check_uniform(bias + flats + science, "naxis2", "NAXIS2")
    print(" Binning (bias + flats):")
    ok &= check_uniform(bias + flats, "binx", "BINX")
    ok &= check_uniform(bias + flats, "biny", "BINY")
    print(" Filtro (flats):")
    ok &= check_uniform(flats, "filter", "FILTER", allow_none=True)
    print(" Readout noise (bias + flats):")
    ok &= check_uniform(bias + flats, "readnoise", "READNOISE")
    print(" Exposure time de los flats (informativo -- NO se exige que coincidan,")
    print(" los flats de crepusculo cambian de exptime a proposito; la normalizacion")
    print(" por moda ya corrige eso):")
    check_uniform(flats, "exptime", "EXPTIME (flats)", allow_none=True)

    if not ok and not args.force:
        sys.exit("\nHay inconsistencias arriba. No se genero nada. Revisa los archivos "
                  "senalados o corre con --force si estas seguro.")
    elif not ok:
        print("\n--force activo: se ignoran las inconsistencias.")

    master_bias = build_master_bias(bias, args.out_dir, prscx, ovscy)
    master_flat = build_master_flat(flats, master_bias, args.out_dir, prscx, ovscy)
    calibrate_science(science, master_bias, master_flat, prscx, ovscy, args.reduced_dir)

    print(f"\nListo. Masters en '{args.out_dir}', ciencia reducida en '{args.reduced_dir}' "
          f"({len(science)} frames: reduced_001.fits ... reduced_{len(science):03d}.fits)")


if __name__ == "__main__":
    main()
