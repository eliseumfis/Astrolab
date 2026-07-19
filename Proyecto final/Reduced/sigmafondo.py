#!/usr/bin/env python3
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

# Cargar imagen
data = fits.getdata('reduced_001.fits')

# Estadísticas robustas del fondo
mean, median, std = sigma_clipped_stats(data, sigma=3, maxiters=5)

print("=== ESTADÍSTICAS DEL FONDO ===")
print(f"Mediana del fondo: {median:.2f} ADU")
print(f"Sigma del fondo: {std:.2f} ADU")    # <--- ¡Este es el que buscas!
print(f"Media del fondo: {mean:.2f} ADU")
print(f"RMS del fondo: {std:.2f} ADU")

# Calcular el nivel de ruido
read_noise = 10  # Si conoces el read noise de tu cámara
poisson_noise = np.sqrt(median)
total_noise = np.sqrt(read_noise**2 + poisson_noise**2)

print(f"\nRuido Poisson: {poisson_noise:.2f} ADU")
print(f"Ruido total estimado: {total_noise:.2f} ADU")