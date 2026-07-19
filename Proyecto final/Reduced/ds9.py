#!/usr/bin/env python3
"""
ds9_simulator.py

Simulador de DS9 para análisis de imágenes FITS con funcionalidades:
- Visualización interactiva con ajuste de contraste
- Selección de estrellas con click
- Cálculo de FWHM, centroide, y estadísticas
- Apertura fotométrica básica
- Guardado de coordenadas y mediciones

Uso:
    python3 ds9_simulator.py --fits imagen.fits
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.modeling import models, fitting
from scipy.optimize import curve_fit
from scipy.ndimage import measurements, center_of_mass
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime


class StarAnalyzer:
    """Clase para analizar estrellas en imágenes FITS"""
    
    def __init__(self, data, pixel_scale=1.0):
        self.data = data
        self.pixel_scale = pixel_scale  # arcsec/pixel
        self.stars = []  # Lista de estrellas seleccionadas
        self.current_circle = None
        self.fig = None
        self.ax = None
        
    def gaussian_2d(self, x, y, amplitude, x0, y0, sigma_x, sigma_y, theta, offset):
        """Modelo 2D Gaussiano"""
        x_rot = (x - x0) * np.cos(theta) - (y - y0) * np.sin(theta)
        y_rot = (x - x0) * np.sin(theta) + (y - y0) * np.cos(theta)
        return offset + amplitude * np.exp(-0.5 * (x_rot**2 / sigma_x**2 + y_rot**2 / sigma_y**2))
    
    def fit_gaussian_2d(self, x, y, z, initial_guess=None):
        """Ajuste de perfil gaussiano 2D"""
        if initial_guess is None:
            # Centro de masa como estimación inicial
            cy, cx = center_of_mass(z)
            # Estimación de sigma
            sigma = np.std(z) * 0.5
            initial_guess = (np.max(z) - np.min(z), cx, cy, sigma, sigma, 0, np.min(z))
        
        try:
            # Ajuste usando curve_fit
            x_flat = x.flatten()
            y_flat = y.flatten()
            z_flat = z.flatten()
            
            # Eliminar valores atípicos
            valid = z_flat > np.percentile(z_flat, 10)
            x_flat = x_flat[valid]
            y_flat = y_flat[valid]
            z_flat = z_flat[valid]
            
            popt, _ = curve_fit(
                lambda xy, amp, x0, y0, sx, sy, theta, off: 
                    self.gaussian_2d(xy[0], xy[1], amp, x0, y0, sx, sy, theta, off),
                (x_flat, y_flat), z_flat, p0=initial_guess,
                bounds=([0, 0, 0, 0.5, 0.5, -np.pi, -np.inf],
                       [np.inf, self.data.shape[1], self.data.shape[0], 
                        np.inf, np.inf, np.pi, np.inf])
            )
            return popt
        except Exception as e:
            print(f"Error en ajuste gaussiano: {e}")
            return None
    
    def calculate_fwhm(self, x, y, size=15):
        """Calcula FWHM de una estrella usando varios métodos"""
        x = int(round(x))
        y = int(round(y))
        
        # Extraer región alrededor de la estrella
        half = size // 2
        x_start = max(0, x - half)
        x_end = min(self.data.shape[1], x + half + 1)
        y_start = max(0, y - half)
        y_end = min(self.data.shape[0], y + half + 1)
        
        region = self.data[y_start:y_end, x_start:x_end]
        ny, nx = region.shape
        
        if ny < 3 or nx < 3:
            return None, None, None
        
        # Crear grid de coordenadas
        x_grid, y_grid = np.meshgrid(np.arange(nx), np.arange(ny))
        
        # 1. Método de centro de masa
        cy, cx = center_of_mass(region)
        
        # 2. Método de ajuste gaussiano 2D
        try:
            params = self.fit_gaussian_2d(x_grid, y_grid, region)
            if params is not None:
                amp, cx_fit, cy_fit, sigma_x, sigma_y, theta, offset = params
                # FWHM = 2.3548 * sigma
                fwhm_x = 2.3548 * sigma_x
                fwhm_y = 2.3548 * sigma_y
                fwhm_mean = np.mean([fwhm_x, fwhm_y])
                
                # Redondear coordenadas ajustadas
                cx_fit = cx_fit + x_start
                cy_fit = cy_fit + y_start
                
                # Convertir FWHM a arcsec si hay escala
                fwhm_arcsec = fwhm_mean * self.pixel_scale
                
                # Cálculo de la razón de aspecto
                aspect_ratio = sigma_x / sigma_y if sigma_y != 0 else 1.0
                
                return {
                    'x': cx_fit,
                    'y': cy_fit,
                    'fwhm_pix': fwhm_mean,
                    'fwhm_arcsec': fwhm_arcsec,
                    'sigma_x': sigma_x,
                    'sigma_y': sigma_y,
                    'aspect_ratio': aspect_ratio,
                    'theta': theta,
                    'amplitude': amp,
                    'offset': offset,
                    'centroid_method': 'gaussian_fit'
                }
        except:
            pass
        
        # 3. Método alternativo: cálculo de sigma a partir de la distribución
        try:
            # Calcular la desviación estándar ponderada
            total_flux = np.sum(region)
            if total_flux > 0:
                x_weighted = np.sum(x_grid * region) / total_flux
                y_weighted = np.sum(y_grid * region) / total_flux
                
                x_var = np.sum(((x_grid - x_weighted)**2) * region) / total_flux
                y_var = np.sum(((y_grid - y_weighted)**2) * region) / total_flux
                
                sigma_x = np.sqrt(x_var)
                sigma_y = np.sqrt(y_var)
                
                if sigma_x > 0 and sigma_y > 0:
                    fwhm_x = 2.3548 * sigma_x
                    fwhm_y = 2.3548 * sigma_y
                    fwhm_mean = np.mean([fwhm_x, fwhm_y])
                    fwhm_arcsec = fwhm_mean * self.pixel_scale
                    
                    return {
                        'x': x_weighted + x_start,
                        'y': y_weighted + y_start,
                        'fwhm_pix': fwhm_mean,
                        'fwhm_arcsec': fwhm_arcsec,
                        'sigma_x': sigma_x,
                        'sigma_y': sigma_y,
                        'aspect_ratio': sigma_x / sigma_y if sigma_y != 0 else 1.0,
                        'theta': 0,
                        'amplitude': np.max(region) - np.min(region),
                        'offset': np.min(region),
                        'centroid_method': 'weighted_std'
                    }
        except:
            pass
        
        return None
    
    def calculate_photometry(self, x, y, inner_radius=5, outer_radius=15):
        """Calcula fotometría de apertura simple"""
        x = int(round(x))
        y = int(round(y))
        ny, nx = self.data.shape
        
        # Crear máscara de apertura
        y_grid, x_grid = np.ogrid[:ny, :nx]
        distances = np.sqrt((x_grid - x)**2 + (y_grid - y)**2)
        
        # Apertura circular para la estrella
        star_mask = distances <= inner_radius
        
        # Anillo para el fondo
        sky_mask = (distances > inner_radius + 2) & (distances <= outer_radius)
        
        # Flux de la estrella
        star_flux = np.sum(self.data[star_mask])
        
        # Estimación del fondo
        sky_values = self.data[sky_mask]
        if len(sky_values) > 0:
            sky_median = np.median(sky_values)
            sky_std = np.std(sky_values)
            sky_flux = sky_median * np.sum(star_mask)
        else:
            sky_median = 0
            sky_std = 0
            sky_flux = 0
        
        # Flux corregido por fondo
        net_flux = star_flux - sky_flux
        
        # SNR estimado
        if net_flux > 0:
            snr = net_flux / np.sqrt(net_flux + np.sum(star_mask) * sky_std**2 + sky_std**2)
        else:
            snr = 0
        
        return {
            'star_flux': star_flux,
            'sky_median': sky_median,
            'sky_std': sky_std,
            'sky_flux': sky_flux,
            'net_flux': net_flux,
            'snr': snr,
            'pixels': np.sum(star_mask)
        }
    
    def detect_stars(self, threshold=5, min_distance=10):
        """Detección automática de estrellas"""
        ny, nx = self.data.shape
        
        # Calcular estadísticas de fondo
        mean, median, std = sigma_clipped_stats(self.data, sigma=3, maxiters=5)
        
        # Umbral de detección
        threshold_value = median + threshold * std
        
        # Encontrar objetos
        labeled, num_features = measurements.label(self.data > threshold_value)
        
        stars = []
        for i in range(1, num_features + 1):
            positions = np.where(labeled == i)
            if len(positions[0]) > 3:  # Mínimo 3 pixeles
                y_center, x_center = center_of_mass(self.data, labeled, i)
                
                # Calcular tamaño aproximado
                size = np.sqrt(len(positions[0]) / np.pi)
                
                stars.append({
                    'x': x_center,
                    'y': y_center,
                    'size': size,
                    'flux': np.sum(self.data[labeled == i])
                })
        
        # Filtrar por distancia mínima
        if len(stars) > 1:
            filtered_stars = []
            used_indices = set()
            
            for i, star1 in enumerate(stars):
                if i in used_indices:
                    continue
                
                close_stars = [i]
                for j, star2 in enumerate(stars[i+1:], i+1):
                    if j in used_indices:
                        continue
                    
                    distance = np.sqrt((star1['x'] - star2['x'])**2 + 
                                     (star1['y'] - star2['y'])**2)
                    
                    if distance < min_distance:
                        # Mantener la más brillante
                        if star2['flux'] > star1['flux']:
                            close_stars.append(i)
                            star1 = star2
                        else:
                            close_stars.append(j)
                
                filtered_stars.append(star1)
                used_indices.update(close_stars)
            
            stars = filtered_stars
        
        # Ordenar por brillo (descendente)
        stars.sort(key=lambda s: s['flux'], reverse=True)
        
        return stars


class DS9Simulator:
    """Simulador principal de DS9"""
    
    def __init__(self, fits_file, pixel_scale=1.0, max_stars=20):
        self.fits_file = fits_file
        self.pixel_scale = pixel_scale
        self.max_stars = max_stars
        
        # Cargar datos
        self.data = fits.getdata(fits_file).astype(np.float64)
        self.header = fits.getheader(fits_file)
        
        # Inicializar analizador
        self.analyzer = StarAnalyzer(self.data, pixel_scale)
        
        # Variables de estado
        self.star_points = []
        self.star_labels = []
        self.current_target = None
        self.analysis_results = []
        
        # Configurar figura
        self.setup_plot()
    
    def setup_plot(self):
        """Configurar la ventana de visualización"""
        # Calcular contraste automático
        vmin, vmax = np.nanpercentile(self.data, [2, 99.5])
        
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        self.im = self.ax.imshow(self.data, origin='lower', cmap='gray', 
                                 vmin=vmin, vmax=vmax)
        
        self.ax.set_title("SDSS J105754.25+275947.5 ")
        self.ax.set_xlabel("X (pixels)")
        self.ax.set_ylabel("Y (pixels)")
        
        # Añadir barra de color
        self.colorbar = self.fig.colorbar(self.im, ax=self.ax, fraction=0.046, pad=0.04)
        self.colorbar.set_label('Intensidad (ADU)')
        
        # Conectar eventos
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        
        # Añadir botón para auto-detección
        from matplotlib.widgets import Button
        ax_button = plt.axes([0.85, 0.02, 0.1, 0.04])
        self.auto_button = Button(ax_button, 'Auto-detectar')
        self.auto_button.on_clicked(self.auto_detect)
        
        # Añadir botón para calcular estadísticas
        ax_stats = plt.axes([0.72, 0.02, 0.12, 0.04])
        self.stats_button = Button(ax_stats, 'Estadísticas')
        self.stats_button.on_clicked(self.show_statistics)
        
        # Añadir botón para guardar PNG
        ax_save = plt.axes([0.46, 0.02, 0.12, 0.04])
        self.save_button = Button(ax_save, 'Guardar PNG')
        self.save_button.on_clicked(self.save_png)

        # Añadir botón para limpiar
        ax_clear = plt.axes([0.59, 0.02, 0.12, 0.04])
        self.clear_button = Button(ax_clear, 'Limpiar')
        self.clear_button.on_clicked(self.clear_all)
        
        print("Presiona 'a' para auto-detección de estrellas")
        print("Presiona 'c' para limpiar selecciones")
        print("Presiona 's' para mostrar estadísticas")
        print("Presiona 'f' para ajustar contraste automáticamente")
        print("Presiona 'r' para resetear vista")
        print("Presiona 'p' para guardar la vista actual como PNG\n")
    
    def on_click(self, event):
        """Manejar eventos de click"""
        if event.inaxes != self.ax:
            return
        
        if event.button == 1:  # Click izquierdo
            x, y = event.xdata, event.ydata
            self.select_star(x, y)
            
        elif event.button == 3:  # Click derecho
            print("\nTerminando selección...")
            self.finish_selection()
            plt.close(self.fig)
    
    def on_key(self, event):
        """Manejar eventos de teclado"""
        if event.key == 'enter':
            self.finish_selection()
            plt.close(self.fig)
        elif event.key == 'a':
            self.auto_detect(None)
        elif event.key == 'c':
            self.clear_all(None)
        elif event.key == 's':
            self.show_statistics(None)
        elif event.key == 'f':
            self.auto_contrast()
        elif event.key == 'r':
            self.reset_view()
        elif event.key == 'p':
            self.save_png(None)
    
    def select_star(self, x, y):
        """Seleccionar y analizar una estrella"""
        # Verificar que está dentro de la imagen
        if x < 0 or x >= self.data.shape[1] or y < 0 or y >= self.data.shape[0]:
            print("Posición fuera de la imagen")
            return
        
        # Realizar análisis
        result = self.analyzer.calculate_fwhm(x, y)
        if result is None:
            print("No se pudo analizar la estrella en ({:.1f}, {:.1f})".format(x, y))
            return
        
        # Calcular fotometría
        photometry = self.analyzer.calculate_photometry(x, y)
        
        # Guardar resultados
        star_info = {
            'x': result['x'],
            'y': result['y'],
            'fwhm_pix': result['fwhm_pix'],
            'fwhm_arcsec': result['fwhm_arcsec'],
            'sigma_x': result['sigma_x'],
            'sigma_y': result['sigma_y'],
            'aspect_ratio': result['aspect_ratio'],
            'centroid_method': result['centroid_method'],
            'photometry': photometry
        }
        
        self.star_points.append((result['x'], result['y']))
        star_num = len(self.star_points)
        self.star_labels.append(f"Star-{star_num}")
        self.analysis_results.append(star_info)
        
        # Dibujar círculo alrededor de la estrella
        circle = Circle((result['x'], result['y']), result['fwhm_pix'] * 0.5, 
                       fill=False, color='yellow', linewidth=2)
        self.ax.add_patch(circle)
        
        # Añadir etiqueta
        label = f"Star-{star_num}\nFWHM: {result['fwhm_arcsec']:.2f}\""
        self.ax.text(result['x'] + result['fwhm_pix'] * 0.5, 
                    result['y'] + result['fwhm_pix'] * 0.5,
                    label, color='yellow', fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.6))
        
        self.fig.canvas.draw()
        
        # Imprimir resultados
        print(f"\n--- {self.star_labels[-1]} ---")
        print(f"  Posición: ({result['x']:.1f}, {result['y']:.1f}) pixeles")
        print(f"  FWHM: {result['fwhm_arcsec']:.2f} arcsec ({result['fwhm_pix']:.2f} pixeles)")
        print(f"  Sigma: {result['sigma_x']:.2f} x {result['sigma_y']:.2f} pixeles")
        print(f"  Aspect ratio: {result['aspect_ratio']:.3f}")
        print(f"  Método de centroide: {result['centroid_method']}")
        print(f"  SNR: {photometry['snr']:.1f}")
        print(f"  Flux neto: {photometry['net_flux']:.0f} ADU")
        print(f"  Sky (mediana): {photometry['sky_median']:.1f} ADU")
        print(f"  Pixeles en apertura: {photometry['pixels']}")
    
    def auto_detect(self, event):
        """Detección automática de estrellas"""
        print("\nDetectando estrellas automáticamente...")
        
        stars = self.analyzer.detect_stars()
        if not stars:
            print("No se detectaron estrellas")
            return
        
        print(f"Se detectaron {len(stars)} estrellas")
        
        # Seleccionar las N más brillantes
        for i, star in enumerate(stars[:self.max_stars]):
            self.select_star(star['x'], star['y'])
            
            if i >= self.max_stars - 1:
                break
        
        print(f"\nSe seleccionaron {len(self.star_points)} estrellas")
    
    def show_statistics(self, event):
        """Mostrar estadísticas de las estrellas seleccionadas"""
        if not self.analysis_results:
            print("No hay estrellas seleccionadas para mostrar estadísticas")
            return
        
        print("\n=== ESTADÍSTICAS DE ESTRELLAS ===")
        print(f"Número de estrellas: {len(self.analysis_results)}")
        
        # Preparar datos para DataFrame
        data = []
        for i, star in enumerate(self.analysis_results):
            data.append({
                'Estrella': f"Star-{i+1}",
                'X': f"{star['x']:.1f}",
                'Y': f"{star['y']:.1f}",
                'FWHM (")': f"{star['fwhm_arcsec']:.2f}",
                'FWHM (pix)': f"{star['fwhm_pix']:.2f}",
                'Sigma X': f"{star['sigma_x']:.2f}",
                'Sigma Y': f"{star['sigma_y']:.2f}",
                'Aspect Ratio': f"{star['aspect_ratio']:.3f}",
                'SNR': f"{star['photometry']['snr']:.1f}",
                'Flux Neto': f"{star['photometry']['net_flux']:.0f}",
                'Sky Mediana': f"{star['photometry']['sky_median']:.1f}"
            })
        
        df = pd.DataFrame(data)
        print(df.to_string(index=False))
        
        # Estadísticas de FWHM
        fwhms = [s['fwhm_arcsec'] for s in self.analysis_results]
        print(f"\nEstadísticas de FWHM:")
        print(f"  Media: {np.mean(fwhms):.3f}\"")
        print(f"  Mediana: {np.median(fwhms):.3f}\"")
        print(f"  Desv. Estándar: {np.std(fwhms):.3f}\"")
        print(f"  Min: {np.min(fwhms):.3f}\"")
        print(f"  Max: {np.max(fwhms):.3f}\"")
    
    def clear_all(self, event):
        """Limpiar todas las selecciones"""
        self.star_points = []
        self.star_labels = []
        self.analysis_results = []
        
        # Limpiar los patches del ax
        for patch in self.ax.patches:
            patch.remove()
        
        self.fig.canvas.draw()
        print("Selecciones limpiadas")
    
    def auto_contrast(self):
        """Ajustar contraste automáticamente"""
        vmin, vmax = np.nanpercentile(self.data, [2, 99.5])
        self.im.set_clim(vmin, vmax)
        self.fig.canvas.draw()
        print(f"Contraste ajustado: [2%, 99.5%] = [{vmin:.0f}, {vmax:.0f}]")
    
    def reset_view(self):
        """Resetear la vista a la imagen completa"""
        self.ax.set_xlim(0, self.data.shape[1])
        self.ax.set_ylim(0, self.data.shape[0])
        self.fig.canvas.draw()
        print("Vista reseteada")
    
    def save_png(self, event):

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        png_file = (
            self.fits_file
            .replace(".fits", f"_{timestamp}.png")
            .replace(".fit", f"_{timestamp}.png")
        )

        self.fig.savefig(
            png_file,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"\nImagen guardada en: {png_file}")
    
    def finish_selection(self):
        """Finalizar selección y guardar resultados"""
        if not self.analysis_results:
            print("No se seleccionó ninguna estrella")
            return
        
        print(f"\n=== RESUMEN FINAL ===")
        print(f"Estrellas seleccionadas: {len(self.analysis_results)}")
        
        # Guardar coordenadas
        coords_file = self.fits_file.replace('.fits', '_coords.csv').replace('.fit', '_coords.csv')
        with open(coords_file, 'w') as f:
            f.write("# Coordenadas de estrellas seleccionadas\n")
            f.write("# Formato: X, Y (pixeles)\n")
            f.write("label,x,y,fwhm_arcsec,snr\n")
            for i, star in enumerate(self.analysis_results):
                label = f"Star-{i+1}"
                f.write(f"{label},{star['x']:.2f},{star['y']:.2f},"
                       f"{star['fwhm_arcsec']:.3f},{star['photometry']['snr']:.1f}\n")
        
        print(f"Coordenadas guardadas en: {coords_file}")
        
        # Guardar resultados completos en CSV
        results_file = self.fits_file.replace('.fits', '_analysis.csv').replace('.fit', '_analysis.csv')
        data = []
        for i, star in enumerate(self.analysis_results):
            data.append({
                'label': f"Star-{i+1}",
                'x': star['x'],
                'y': star['y'],
                'fwhm_arcsec': star['fwhm_arcsec'],
                'fwhm_pixels': star['fwhm_pix'],
                'sigma_x': star['sigma_x'],
                'sigma_y': star['sigma_y'],
                'aspect_ratio': star['aspect_ratio'],
                'snr': star['photometry']['snr'],
                'net_flux': star['photometry']['net_flux'],
                'sky_median': star['photometry']['sky_median'],
                'centroid_method': star['centroid_method']
            })
        
        df = pd.DataFrame(data)
        df.to_csv(results_file, index=False)
        print(f"Resultados completos guardados en: {results_file}")
        
        # Mostrar resumen
        fwhms = [s['fwhm_arcsec'] for s in self.analysis_results]
        print(f"\nResumen de FWHM:")
        print(f"  Media: {np.mean(fwhms):.3f}\"")
        print(f"  Mediana: {np.median(fwhms):.3f}\"")
        print(f"  Std: {np.std(fwhms):.3f}\"")
        
        return coords_file, results_file
    
    def run(self):
        """Ejecutar el simulador"""
        plt.show()
    
    def save_region_file(self, filename="ds9.reg"):
        """Guardar archivo de región DS9"""
        if not self.analysis_results:
            print("No hay estrellas para guardar en archivo de región")
            return
        
        with open(filename, 'w') as f:
            f.write("# Region file format: DS9 version 4.1\n")
            f.write("global color=green dashlist=8 3 width=1 font=\"helvetica 10 normal roman\" select=1 highlite=1 dash=0 fixed=0 edit=1 move=1 delete=1 include=1 source=1\n")
            f.write("image\n")
            
            for star in self.analysis_results:
                f.write(f"circle({star['x']:.2f},{star['y']:.2f},5) # color=green width=2\n")
        
        print(f"Archivo de región guardado en: {filename}")


def main():
    parser = argparse.ArgumentParser(description="Simulador de DS9 para análisis de imágenes FITS")
    parser.add_argument("--fits", required=True, help="Archivo FITS de entrada")
    parser.add_argument("--pixel-scale", type=float, default=1.0, 
                       help="Escala de pixel en arcsec/pixel (default: 1.0)")
    parser.add_argument("--max-stars", type=int, default=20, 
                       help="Número máximo de estrellas a seleccionar")
    parser.add_argument("--detect", action="store_true", 
                       help="Auto-detectar estrellas al inicio")
    args = parser.parse_args()
    
    # Crear simulador
    simulator = DS9Simulator(args.fits, args.pixel_scale, args.max_stars)
    
    # Auto-detección si se solicita
    if args.detect:
        simulator.auto_detect(None)
    
    # Ejecutar
    simulator.run()
    
    print("\nSimulación terminada")


if __name__ == "__main__":
    main()