#!/usr/bin/env python3
"""
pick_stars_interactive.py

Alternativa a DS9 para marcar el target y las estrellas de referencia:
abre una ventana con la imagen apilada (buen contraste automatico) y
vos hacés click con el mouse sobre las estrellas.

Instrucciones en la ventana:
  - Primer click = TARGET (tu estrella objetivo)
  - Los siguientes clicks = REF-1, REF-2, REF-3... (en el orden que las cliques)
  - Click derecho o ENTER = terminar y guardar
  - Si te equivocas, click en el boton "atras" de matplotlib (flecha)
    NO borra el ultimo punto -- si te equivocas, mejor cerrar la ventana
    (Ctrl+C en la consola) y volver a correr el script.

Requiere una ventana grafica (no funciona por SSH sin X forwarding, pero
si corres esto en tu PC con Windows/Mac normal, funciona sin problema).

Uso:
    python3 pick_stars_interactive.py --fits Photometry/stack_for_detection.fits --out manual_coords.csv
"""

import argparse

import numpy as np
import matplotlib
matplotlib.use("TkAgg")  # backend interactivo estandar, deberia andar en Windows sin instalar nada mas
import matplotlib.pyplot as plt
from astropy.io import fits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True)
    ap.add_argument("--out", default="manual_coords.csv")
    ap.add_argument("--max-stars", type=int, default=10, help="target + hasta N-1 referencias")
    args = ap.parse_args()

    data = fits.getdata(args.fits).astype(np.float64)
    vmin, vmax = np.nanpercentile(data, [5, 99.5])

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(data, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title("Click IZQUIERDO: 1ro=TARGET, resto=REF-1,REF-2...  |  Click DERECHO o ENTER: terminar")
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")

    print("Se abrio una ventana grafica. Hace click sobre las estrellas:")
    print("  1er click = TARGET")
    print("  siguientes clicks = REF-1, REF-2, REF-3...")
    print("  click derecho o ENTER cuando termines")

    points = plt.ginput(n=args.max_stars, timeout=0, show_clicks=True)
    plt.close(fig)

    if not points:
        raise SystemExit("No se marco ningun punto, no se genero nada.")

    rows = [("TARGET", points[0][0], points[0][1])]
    for i, (x, y) in enumerate(points[1:], start=1):
        rows.append((f"REF-{i}", x, y))

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("label,x,y\n")
        for label, x, y in rows:
            f.write(f"{label},{x:.2f},{y:.2f}\n")

    print(f"\nGuardado en {args.out}:")
    for label, x, y in rows:
        print(f"  {label}: ({x:.1f}, {y:.1f})")


if __name__ == "__main__":
    main()
