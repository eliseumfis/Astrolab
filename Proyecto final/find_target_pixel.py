#!/usr/bin/env python3
"""
find_target_pixel.py

Calcula la posicion en pixeles (x,y) de un objeto a partir de su RA/Dec real,
usando el WCS que trae el header del FITS (CRVAL, CRPIX, CD matrix). Mucho
mas confiable que adivinar la posicion mirando una imagen.

Por defecto usa las coordenadas de SDSS J105754.25+275947.5 (SDSS-1057):
    RA  = 164.447734 deg  (10:57:47.4)
    DEC =  27.988190 deg  (27:59:17.4)

Uso:
    python3 find_target_pixel.py --fits Reduced/reduced_001.fits
    python3 find_target_pixel.py --fits Reduced/reduced_001.fits --ra 164.447734 --dec 27.98819
"""

import argparse
from astropy.io import fits
from astropy.wcs import WCS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True, help="Un FITS reducido (o crudo) con WCS en el header")
    ap.add_argument("--ra", type=float, default=None,
                     help="RA en grados. Si no se da, se lee del propio header del archivo (RA=)")
    ap.add_argument("--dec", type=float, default=None,
                     help="DEC en grados. Si no se da, se lee del propio header del archivo (DEC=)")
    args = ap.parse_args()

    hdr = fits.getheader(args.fits)

    if "CRVAL1" not in hdr:
        raise SystemExit(f"El header de {args.fits} no tiene WCS (CRVAL1 no encontrado). "
                          "No se puede calcular la posicion por astrometria.")

    ra = args.ra
    dec = args.dec
    if ra is None or dec is None:
        if "RA" not in hdr or "DEC" not in hdr:
            raise SystemExit("No se dieron --ra/--dec y el header no tiene RA/DEC propios. "
                              "Pasalos a mano con --ra --dec.")
        ra = hdr["RA"]
        dec = hdr["DEC"]
        print(f"(usando RA/DEC del propio header del archivo, no un valor fijo de otra noche)")

    w = WCS(hdr)
    x, y = w.all_world2pix(ra, dec, 0)

    print(f"Archivo: {args.fits}")
    print(f"RA={ra}  DEC={dec}")
    print(f"CRVAL1={hdr.get('CRVAL1')}  CRVAL2={hdr.get('CRVAL2')}  "
          f"CRPIX1={hdr.get('CRPIX1')}  CRPIX2={hdr.get('CRPIX2')}")
    print(f"\n>> Posicion en pixeles: x={float(x):.2f}  y={float(y):.2f}")

    shape = (hdr.get("NAXIS2"), hdr.get("NAXIS1"))
    if shape[0] and (float(x) < 0 or float(x) > shape[1] or float(y) < 0 or float(y) > shape[0]):
        print(f"\n! ADVERTENCIA: la posicion calculada cae FUERA de la imagen ({shape[1]}x{shape[0]}). "
              "Revisa que el RA/DEC usado sea el correcto para ESTE archivo especifico "
              "(no asumas que es el mismo de otra noche/observacion).")

    print(f"\nUsalo asi en photometry_pipeline.py:")
    print(f"    --target-x {float(x):.1f} --target-y {float(y):.1f}")


if __name__ == "__main__":
    main()
