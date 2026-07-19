#!/usr/bin/env python3
"""
extract_headers_separated.py

Extrae metadata de header de TODOS los archivos en una carpeta (bias, flat,
ciencia mezclados) y genera TRES CSVs SEPARADOS:

    bias_headers.csv
    flat_headers.csv
    science_headers.csv

Clasifica por header (HIERARCH ESO DPR CATG/TYPE), no por nombre de archivo,
asi que no importa si tus archivos se llaman bias1.fits, flat7.fits, sc12.fits
o cualquier otra convencion -- el contenido real del header manda.

Uso:
    python3 extract_headers_separated.py --folder . --out-dir Tablas
"""

import argparse
import glob
import os

import pandas as pd
from astropy.io import fits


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


def extract_one(path):
    with fits.open(path) as hdul:
        hdr = hdul[0].header
        if len(hdr) < 5 and len(hdul) > 1:
            hdr = hdul[1].header
    return {
        "filename": os.path.basename(path),
        "kind": classify(hdr),
        "mjd_obs": get(hdr, "MJD-OBS"),
        "date_obs": get(hdr, "DATE-OBS"),
        "exptime": get(hdr, "EXPTIME", "EXPOSURE"),
        "object": get(hdr, "OBJECT"),
        "ra": get(hdr, "RA"),
        "dec": get(hdr, "DEC"),
        "filter": get(hdr, "HIERARCH ESO INS FILT1 NAME", "FILTER"),
        "naxis1": get(hdr, "NAXIS1"),
        "naxis2": get(hdr, "NAXIS2"),
        "binx": get(hdr, "HIERARCH ESO DET WIN1 BINX"),
        "biny": get(hdr, "HIERARCH ESO DET WIN1 BINY"),
        "gain": get(hdr, "HIERARCH ESO DET OUT1 GAIN", "GAIN"),
        "readnoise": get(hdr, "HIERARCH ESO DET OUT1 RON", "RDNOISE", "RON"),
        "prscx": get(hdr, "HIERARCH ESO DET OUT1 PRSCX", default=0),
        "ovscy": get(hdr, "HIERARCH ESO DET OUT1 OVSCY", default=0),
        "airmass_start": get(hdr, "HIERARCH ESO TEL AIRM START", "AIRMASS"),
        "airmass_end": get(hdr, "HIERARCH ESO TEL AIRM END"),
        "seeing_start": get(hdr, "HIERARCH ESO TEL AMBI FWHM START"),
        "seeing_end": get(hdr, "HIERARCH ESO TEL AMBI FWHM END"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--pattern", default="*.fits")
    ap.add_argument("--out-dir", default="Tablas")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.folder, args.pattern)))
    if not files:
        raise SystemExit(f"No se encontraron archivos en {args.folder}")

    rows = [extract_one(f) for f in files]
    df = pd.DataFrame(rows)

    os.makedirs(args.out_dir, exist_ok=True)

    for kind, fname in [("BIAS", "bias_headers.csv"),
                         ("FLAT", "flat_headers.csv"),
                         ("SCIENCE", "science_headers.csv")]:
        sub = df[df["kind"] == kind].drop(columns=["kind"])
        if "mjd_obs" in sub.columns:
            sub = sub.sort_values("mjd_obs")
        out_path = os.path.join(args.out_dir, fname)
        sub.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"{kind}: {len(sub)} archivos -> {out_path}")

    other = df[df["kind"] == "OTHER"]
    if len(other) > 0:
        print(f"\n! {len(other)} archivos no clasificados (OTHER), revisalos a mano:")
        for fn in other["filename"]:
            print(f"   {fn}")


if __name__ == "__main__":
    main()
