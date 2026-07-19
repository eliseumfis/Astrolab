"""
Reproduce los gráficos de fotometría CCD a partir de photometry_timeseries.csv:
1) Magnitud instrumental: TARGET vs estrellas de referencia
2) Curva de luz diferencial (target - refs)

Coloca este script en la misma carpeta que 'photometry_timeseries.csv' y ejecútalo.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# 1. Carga de datos
# ------------------------------------------------------------------
CSV_PATH = "photometry_timeseries.csv"
df = pd.read_csv(CSV_PATH)

# Tiempo relativo en horas desde la primera observación
t_hours = (df["mjd_obs"] - df["mjd_obs"].iloc[0]) * 24.0

REF_NAMES = ["REF-1", "REF-2", "REF-3", "REF-4"]

# ------------------------------------------------------------------
# 2. Gráfico 1: Magnitud instrumental (TARGET vs referencias)
# ------------------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(12, 6))

# TARGET
ax1.errorbar(
    t_hours, df["TARGET_mag"], yerr=df["TARGET_mag_err"],
    fmt="o", color="black", ms=5, capsize=2, label="TARGET"
)

# Estrellas de referencia
markers = ["s", "^", "D", "v"]
colors = ["tab:orange", "tab:green", "tab:red", "tab:purple"]

for ref, marker, color in zip(REF_NAMES, markers, colors):
    ax1.errorbar(
        t_hours, df[f"{ref}_mag"], yerr=df[f"{ref}_mag_err"],
        fmt=marker, color=color, ms=6, mec="black", mew=0.5,
        capsize=2, label=ref
    )

ax1.set_xlabel("Tiempo (horas)")
ax1.set_ylabel("Magnitud instrumental")
ax1.set_title("Magnitud instrumental: TARGET vs estrellas de referencia")
ax1.invert_yaxis()  # magnitudes más brillantes = valores más negativos arriba
ax1.legend(ncol=2, loc="best")
ax1.grid(True, alpha=0.3)

fig1.tight_layout()
fig1.savefig("magnitud_instrumental.png", dpi=150)

# ------------------------------------------------------------------
# 3. Gráfico 2: Curva de luz diferencial
# ------------------------------------------------------------------
# diff_mag ya viene calculado en el CSV como TARGET_mag - <REF_mags>
diff_mag = df["diff_mag"]

# Propagación de error: TARGET combinado con el error promedio de las refs
ref_err_cols = [f"{ref}_mag_err" for ref in REF_NAMES]
n_refs = len(REF_NAMES)
combined_ref_err = np.sqrt((df[ref_err_cols] ** 2).sum(axis=1)) / n_refs
diff_mag_err = np.sqrt(df["TARGET_mag_err"] ** 2 + combined_ref_err ** 2)

media = diff_mag.mean()
sigma = diff_mag.std()

fig2, ax2 = plt.subplots(figsize=(9, 5))

ax2.errorbar(
    t_hours, diff_mag, yerr=diff_mag_err,
    fmt="o", color="tab:blue", ms=6, capsize=3
)

ax2.axhline(media, color="red", linestyle="--", label=f"media={media:.4f}")
ax2.axhspan(media - sigma, media + sigma, color="red", alpha=0.15,
            label=f"1 sigma = {sigma:.4f}")

ax2.set_xlabel("Tiempo (horas)")
ax2.set_ylabel("Magnitud diferencial (target - refs)")
ax2.set_title("Curva de luz diferencial")
ax2.legend(loc="best")
ax2.grid(True, alpha=0.3)

fig2.tight_layout()
fig2.savefig("curva_de_luz.png", dpi=150)

# ------------------------------------------------------------------
# 4. IMPRESIÓN EN CONSOLA DE VALORES
# ------------------------------------------------------------------
print("\n" + "="*100)
print("VALORES DE MAGNITUD INSTRUMENTAL")
print("="*100)
print(f"{'Tiempo (h)':>12} | {'TARGET':>12} | {'TARGET_err':>12} | ", end="")
for ref in REF_NAMES:
    print(f"{ref:>12} | {ref+'_err':>12} | ", end="")
print()
print("-"*100)

# Imprimir magnitudes instrumentales
for i in range(len(t_hours)):
    print(f"{t_hours.iloc[i]:>12.4f} | ", end="")
    print(f"{df['TARGET_mag'].iloc[i]:>12.6f} | ", end="")
    print(f"{df['TARGET_mag_err'].iloc[i]:>12.6f} | ", end="")
    for ref in REF_NAMES:
        print(f"{df[f'{ref}_mag'].iloc[i]:>12.6f} | ", end="")
        print(f"{df[f'{ref}_mag_err'].iloc[i]:>12.6f} | ", end="")
    print()

print("="*100)

# ------------------------------------------------------------------
# 5. IMPRESIÓN DE VALORES DIFERENCIALES
# ------------------------------------------------------------------
print("\n" + "="*80)
print("VALORES DE MAGNITUD DIFERENCIAL Y ERRORES")
print("="*80)
print(f"{'Tiempo (h)':>12} | {'Diff Mag':>12} | {'Error':>12}")
print("-"*80)

# Imprimir todos los valores diferenciales
for i in range(len(t_hours)):
    print(f"{t_hours.iloc[i]:>12.4f} | {diff_mag.iloc[i]:>12.6f} | {diff_mag_err.iloc[i]:>12.6f}")

# También mostrar estadísticas resumidas
print("="*80)
print("ESTADÍSTICAS RESUMIDAS")
print("="*80)
print(f"Número de observaciones: {len(t_hours)}")
print(f"Media de diff_mag: {media:.6f} ± {sigma:.6f}")
print(f"Rango de tiempo: {t_hours.min():.2f} - {t_hours.max():.2f} horas")
print("="*80)

plt.show()

print("\nListo. Se generaron 'magnitud_instrumental.png' y 'curva_de_luz.png'.")