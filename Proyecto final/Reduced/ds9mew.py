#!/usr/bin/env python3
"""
ds9_simulator_enhanced.py

Simulador DS9 con visualización mejorada usando algoritmo ZScale
Ejes profesionales sin superposición
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from astropy.io import fits
from scipy import ndimage
import warnings
warnings.filterwarnings('ignore')


class DS9Visualization:
    """Clase para visualización estilo DS9"""
    
    @staticmethod
    def zscale(data, contrast=0.25, samples=500):
        """
        Algoritmo ZScale de DS9
        Implementación basada en el código original de IRAF
        """
        # Obtener muestra representativa de la imagen
        if data.size > samples:
            indices = np.random.choice(data.size, samples, replace=False)
            sample = data.flat[indices]
        else:
            sample = data.flat[:]
        
        # Eliminar NaN e Inf
        sample = sample[np.isfinite(sample)]
        if len(sample) == 0:
            return 0, 1
        
        # Ordenar muestra
        sample.sort()
        
        # Estadísticas robustas
        median = np.median(sample)
        mad = np.median(np.abs(sample - median))
        
        if mad == 0:
            return np.min(sample), np.max(sample)
        
        # Calcular límites usando ZScale
        zmin = median - contrast * mad * 2
        zmax = median + contrast * mad * 2
        
        # Ajustar para evitar extremos
        min_val = np.percentile(sample, 0.1)
        max_val = np.percentile(sample, 99.9)
        
        zmin = max(zmin, min_val)
        zmax = min(zmax, max_val)
        
        return zmin, zmax
    
    @staticmethod
    def apply_transfer_function(data, zmin, zmax, function='linear', 
                               exponent=1.5, alpha=0.1):
        """Aplicar función de transferencia estilo DS9"""
        normalized = (data - zmin) / (zmax - zmin)
        normalized = np.clip(normalized, 0, 1)
        
        if function == 'linear':
            result = normalized
        elif function == 'log':
            result = np.log1p(normalized * 10) / np.log1p(10)
        elif function == 'power':
            result = np.power(normalized, 1/exponent)
        elif function == 'sinh':
            result = np.sinh(normalized * 3) / np.sinh(3)
        elif function == 'asinh':
            result = np.arcsinh(normalized * 10) / np.arcsinh(10)
        else:
            result = normalized
        
        return result
    
    @staticmethod
    def create_ds9_colormap(name='grey'):
        """Crear colormap estilo DS9"""
        if name == 'grey':
            colors = [(0, 0, 0), (1, 1, 1)]
            return LinearSegmentedColormap.from_list('ds9_grey', colors)
        elif name == 'bb':
            colors = [(0, 0, 0), (0.5, 0, 0), (1, 0, 0), 
                     (1, 0.5, 0), (1, 1, 0), (1, 1, 1)]
            return LinearSegmentedColormap.from_list('ds9_bb', colors)
        elif name == 'heat':
            colors = [(0, 0, 0), (0.5, 0, 0), (1, 0, 0), 
                     (1, 1, 0), (1, 1, 1)]
            return LinearSegmentedColormap.from_list('ds9_heat', colors)
        elif name == 'cool':
            colors = [(0, 0, 1), (0, 1, 1), (0, 1, 0)]
            return LinearSegmentedColormap.from_list('ds9_cool', colors)
        else:
            return plt.cm.gray


class DS9SimulatorEnhanced:
    """Simulador DS9 mejorado con visualización realista"""
    
    def __init__(self, fits_file, transfer='linear', colormap='grey',
                 smooth=False, contrast=0.25):
        self.fits_file = fits_file
        self.transfer = transfer
        self.colormap_name = colormap
        self.smooth = smooth
        self.contrast = contrast
        
        # Cargar datos
        self.data = fits.getdata(fits_file).astype(np.float64)
        self.header = fits.getheader(fits_file)
        
        # Configurar visualización
        self.setup_visualization()
    
    def setup_visualization(self):
        """Configurar visualización estilo DS9 con ejes profesionales"""
        viz = DS9Visualization()
        self.zmin, self.zmax = viz.zscale(self.data, contrast=self.contrast)
        
        self.display_data = viz.apply_transfer_function(
            self.data, self.zmin, self.zmax, self.transfer
        )
        
        if self.smooth:
            self.display_data = viz.smooth_image(self.display_data, 'gaussian', 0.5)
        
        self.cmap = viz.create_ds9_colormap(self.colormap_name)
        
        # Configurar figura con mejor distribución
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # --- IMAGEN PRINCIPAL (estilo DS9) ---
        self.im1 = self.ax1.imshow(self.display_data, origin='lower', 
                                   cmap=self.cmap, interpolation='bilinear')
        
        # Configurar ejes limpios sin superposición
        self.ax1.set_xlabel('X (pixels)', fontsize=11, fontweight='bold', 
                           labelpad=10)
        self.ax1.set_ylabel('Y (pixels)', fontsize=11, fontweight='bold',
                           labelpad=10)
        
        # Título con información
        self.ax1.set_title(f"DS9 Style Visualization\n"
                          f"Transfer: {self.transfer.upper()} | Colormap: {self.colormap_name.upper()}",
                          fontsize=12, fontweight='bold', pad=15)
        
        # Añadir grid sutil
        self.ax1.grid(False)
        
        # Añadir información de píxeles
        self.ax1.text(0.02, 0.98, f"Size: {self.data.shape[1]}×{self.data.shape[0]} pix",
                     transform=self.ax1.transAxes, fontsize=9,
                     verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        # --- IMAGEN DE COMPARACIÓN (estándar) ---
        vmin, vmax = np.nanpercentile(self.data, [2, 99.5])
        self.im2 = self.ax2.imshow(self.data, origin='lower', cmap='gray',
                                   vmin=vmin, vmax=vmax)
        
        self.ax2.set_xlabel('X (pixels)', fontsize=11, fontweight='bold',
                           labelpad=10)
        self.ax2.set_ylabel('Y (pixels)', fontsize=11, fontweight='bold',
                           labelpad=10)
        self.ax2.set_title("Standard Percentile Display\n(2% - 99.5%)",
                          fontsize=12, fontweight='bold', pad=15)
        self.ax2.grid(False)
        
        # Añadir colorbars
        self.cbar1 = self.fig.colorbar(self.im1, ax=self.ax1, fraction=0.046, 
                                       pad=0.04, label='Intensity (normalized)')
        self.cbar2 = self.fig.colorbar(self.im2, ax=self.ax2, fraction=0.046, 
                                       pad=0.04, label='Intensity (ADU)')
        
        # Ajustar diseño para evitar superposición
        plt.tight_layout()
        
        # Mostrar estadísticas
        self.show_statistics()
        
        # Conectar eventos
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        
        # Para mostrar coordenadas
        self.coord_text = None
    
    def on_mouse_move(self, event):
        """Mostrar coordenadas del mouse en tiempo real"""
        if event.inaxes == self.ax1 and event.xdata is not None:
            x, y = int(event.xdata), int(event.ydata)
            if 0 <= x < self.data.shape[1] and 0 <= y < self.data.shape[0]:
                intensity = self.data[y, x]
                
                # Actualizar texto en la esquina
                if self.coord_text is None:
                    self.coord_text = self.ax1.text(0.02, 0.02, 
                        f"X: {x}  Y: {y}  I: {intensity:.1f}",
                        transform=self.ax1.transAxes, fontsize=9,
                        verticalalignment='bottom',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                else:
                    self.coord_text.set_text(f"X: {x}  Y: {y}  I: {intensity:.1f}")
                
                self.fig.canvas.draw_idle()
    
    def show_statistics(self):
        """Mostrar estadísticas de la imagen"""
        data_valid = self.data[np.isfinite(self.data)]
        
        print("\n" + "="*60)
        print("                 IMAGE STATISTICS")
        print("="*60)
        print(f"  Dimensions:        {self.data.shape[1]} × {self.data.shape[0]} pixels")
        print(f"  Total pixels:      {self.data.size:,}")
        print(f"  Valid pixels:      {len(data_valid):,}")
        print(f"  Min value:         {np.min(data_valid):.2f} ADU")
        print(f"  Max value:         {np.max(data_valid):.2f} ADU")
        print(f"  Mean:              {np.mean(data_valid):.2f} ADU")
        print(f"  Median:            {np.median(data_valid):.2f} ADU")
        print(f"  Std Dev:           {np.std(data_valid):.2f} ADU")
        print(f"  ZScale range:      [{self.zmin:.2f}, {self.zmax:.2f}]")
        print("="*60)
    
    def on_key(self, event):
        """Manejar eventos de teclado"""
        if event.key in ('t', 'T'):
            transfers = ['linear', 'log', 'power', 'sinh', 'asinh']
            current_idx = transfers.index(self.transfer)
            self.transfer = transfers[(current_idx + 1) % len(transfers)]
            self.update_display()
            print(f"Transfer function: {self.transfer}")
        
        elif event.key in ('c', 'C'):
            colormaps = ['grey', 'bb', 'heat', 'cool']
            current_idx = colormaps.index(self.colormap_name)
            self.colormap_name = colormaps[(current_idx + 1) % len(colormaps)]
            self.update_display()
            print(f"Colormap: {self.colormap_name}")
        
        elif event.key in ('s', 'S'):
            self.smooth = not self.smooth
            self.update_display()
            print(f"Smoothing: {'ON' if self.smooth else 'OFF'}")
        
        elif event.key in ('z', 'Z'):
            self.contrast = 0.25 if self.contrast == 0.5 else 0.5
            viz = DS9Visualization()
            self.zmin, self.zmax = viz.zscale(self.data, contrast=self.contrast)
            self.update_display()
            print(f"Contrast: {self.contrast}")
        
        elif event.key == 'r':
            # Resetear zoom
            self.ax1.set_xlim(0, self.data.shape[1])
            self.ax1.set_ylim(0, self.data.shape[0])
            self.fig.canvas.draw()
            print("View reset")
        
        elif event.key == 'help':
            self.show_help()
        
        elif event.key == 'q':
            plt.close(self.fig)
    
    def on_scroll(self, event):
        """Manejar scroll del mouse para zoom"""
        if event.inaxes == self.ax1:
            scale = 0.85 if event.button == 'down' else 1.15
            xlim = self.ax1.get_xlim()
            ylim = self.ax1.get_ylim()
            
            x_center = event.xdata
            y_center = event.ydata
            
            if x_center is not None and y_center is not None:
                width = (xlim[1] - xlim[0]) * scale
                height = (ylim[1] - ylim[0]) * scale
                
                # Mantener dentro de los límites
                new_xlim = [x_center - width/2, x_center + width/2]
                new_ylim = [y_center - height/2, y_center + height/2]
                
                # No permitir zoom más allá de los límites de la imagen
                if new_xlim[0] < 0:
                    new_xlim[0] = 0
                    new_xlim[1] = width
                if new_xlim[1] > self.data.shape[1]:
                    new_xlim[1] = self.data.shape[1]
                    new_xlim[0] = self.data.shape[1] - width
                
                if new_ylim[0] < 0:
                    new_ylim[0] = 0
                    new_ylim[1] = height
                if new_ylim[1] > self.data.shape[0]:
                    new_ylim[1] = self.data.shape[0]
                    new_ylim[0] = self.data.shape[0] - height
                
                self.ax1.set_xlim(new_xlim)
                self.ax1.set_ylim(new_ylim)
                self.fig.canvas.draw()
    
    def update_display(self):
        """Actualizar visualización"""
        viz = DS9Visualization()
        
        self.display_data = viz.apply_transfer_function(
            self.data, self.zmin, self.zmax, self.transfer
        )
        
        if self.smooth:
            self.display_data = viz.smooth_image(self.display_data, 'gaussian', 0.5)
        
        self.cmap = viz.create_ds9_colormap(self.colormap_name)
        
        self.im1.set_data(self.display_data)
        self.im1.set_cmap(self.cmap)
        self.im1.set_clim(0, 1)
        
        self.ax1.set_title(f"DS9 Style Visualization\n"
                          f"Transfer: {self.transfer.upper()} | "
                          f"Colormap: {self.colormap_name.upper()} | "
                          f"Smooth: {'ON' if self.smooth else 'OFF'}",
                          fontsize=12, fontweight='bold', pad=15)
        
        self.fig.canvas.draw()
    
    def show_help(self):
        """Mostrar ayuda de teclas"""
        print("\n" + "="*60)
        print("                   KEYBOARD SHORTCUTS")
        print("="*60)
        print("  t/T  : Change transfer function (linear, log, power, sinh, asinh)")
        print("  c/C  : Change colormap (grey, bb, heat, cool)")
        print("  s/S  : Toggle smoothing")
        print("  z/Z  : Toggle contrast (0.25 ↔ 0.5)")
        print("  r    : Reset zoom")
        print("  q    : Quit")
        print("  help : Show this help")
        print("="*60)
        print("\n  Mouse: Scroll to zoom in/out")
        print("  Mouse: Hover to see pixel coordinates and intensity")
        print("="*60)
    
    def run(self):
        """Ejecutar visualizador"""
        self.show_help()
        plt.show()
        plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Simulador DS9 mejorado con ejes profesionales")
    parser.add_argument("--fits", required=True, help="Archivo FITS")
    parser.add_argument("--transfer", default='linear', 
                       choices=['linear', 'log', 'power', 'sinh', 'asinh'],
                       help="Función de transferencia")
    parser.add_argument("--colormap", default='grey',
                       choices=['grey', 'bb', 'heat', 'cool'],
                       help="Colormap estilo DS9")
    parser.add_argument("--smooth", action='store_true',
                       help="Aplicar suavizado")
    parser.add_argument("--contrast", type=float, default=0.25,
                       help="Contraste ZScale (0.25-0.5)")
    args = parser.parse_args()
    
    viz = DS9SimulatorEnhanced(
        args.fits,
        transfer=args.transfer,
        colormap=args.colormap,
        smooth=args.smooth,
        contrast=args.contrast
    )
    
    viz.run()


if __name__ == "__main__":
    main()