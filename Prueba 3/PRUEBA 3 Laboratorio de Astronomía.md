# ***PRUEBA 3: Laboratorio de Astronomía***



## \#Clase 01/06/2026

Comandos imexam:

COMMANDS



&#x20;                               Cursor Keys



&#x20;   ?       Print help

&#x20;   a       Aperture sum, moment parameters, and profile fit

&#x20;   b       Box coordinates for two cursor positions - c1 c2 l1 l2

&#x20;   c       Column plot

&#x20;   d       Load the image display

&#x20;   e       Contour plot

&#x20;   f       Redraw the last graph

&#x20;   g       Graphics cursor

&#x20;   h       Histogram plot

&#x20;   i       Image cursor

&#x20;   j       Fit 1D gaussian to image lines

&#x20;   k       Fit 1D gaussian to image columns

&#x20;   l       Line plot

&#x20;   m       Statistics

&#x20;               image\[section] npixels mean median stddev min max

&#x20;   n       Next frame or image

&#x20;   o       Overplot

&#x20;   p       Previous frame or image

&#x20;   q       Quit

&#x20;   r       Radial profile plot with fit and aperture sum values

&#x20;   s       Surface plot

&#x20;   t       Output image centered on cursor (parameters output, ncoutput, nloutput)

&#x20;   u       Centered vector plot from two cursor positions

&#x20;   v       Vector plot between two cursor positions

&#x20;   w       Toggle write to logfile

&#x20;   x       Print coordinates

&#x20;               col line pixval \[xorign yorigin dx dy r theta]

&#x20;   y       Set origin for relative positions

&#x20;   z       Print grid of pixel values - 10 x 10 grid

&#x20;   ,       Quick Gaussian/Moffat photometry

&#x20;   .       Quick Gaussian/Moffat radial profile plot and fit



\##########################

ecl> noao

noao> digiphot

digiphot> apphot



###### centerpars: Centrado de la estrella



apphot> lpar centerpars

&#x20; (calgorithm = "centroid")     Centering algorithm

&#x20;       (cbox = 5.)             Centering box width in scale units

&#x20; (cthreshold = 0.)             Centering threshold in sigma above background

&#x20; (minsnratio = 1.)             Minimum signal-to-noise ratio for centering algorithm

&#x20;   (cmaxiter = 10)             Maximum number of iterations for centering algorithm

&#x20;   (maxshift = 1.)             Maximum center shift in scale units

&#x20;      (clean = no)             Symmetry clean before centering ?

&#x20;     (rclean = 1.)             Cleaning radius in scale units

&#x20;      (rclip = 2.)             Clipping radius in scale units

&#x20;     (kclean = 3.)             Rejection limit in sigma

&#x20;   (mkcenter = no)             Mark the computed center on display ?

&#x20;       (mode = "ql"



###### datapars: Características de la imagen



apphot> lpar datapars

&#x20;      (scale = 1.)             Image scale in units per pixel

&#x20;    (fwhmpsf = 2.5)            FWHM of the PSF in scale units

&#x20;   (emission = yes)            Features are positive ?

&#x20;      (sigma = INDEF)          Standard deviation of background in counts

&#x20;    (datamin = INDEF)          Minimum good data value

&#x20;    (datamax = INDEF)          Maximum good data value

&#x20;      (noise = "poisson")      Noise model

&#x20;    (ccdread = "")             CCD readout noise image header keyword

&#x20;       (gain = "")             CCD gain image header keyword

&#x20;  (readnoise = 0.)             CCD readout noise in electrons

&#x20;      (epadu = 1.)             Gain in electrons per count

&#x20;   (exposure = "")             Exposure time image header keyword

&#x20;    (airmass = "")             Airmass image header keyword

&#x20;     (filter = "")             Filter image header keyword

&#x20;    (obstime = "")             Time of observation image header keyword

&#x20;      (itime = 1.)             Exposure time

&#x20;   (xairmass = INDEF)          Airmass

&#x20;    (ifilter = "INDEF")        Filter

&#x20;      (otime = "INDEF")        Time of observation

&#x20;       (mode = "ql")



\#######

Para poder ver las estadísticas de un solo pedazo de imagen usamos:



ecl> imstat Img.fits\[x\_0:x\_f,y\_0:y\_f]



\#### Analizamos el archivo abell, y buscamos en el fondo en el display de DS9 para ver el sigma de fondo:



valor de sigma de fondo para Abell: 100 (estimado)



pongo datamin=1 en datapars



\#########

Para ver fhshw vamos a imexam, usamos tecla r en estrella, y el terminal suelta muchos números, los últimos 3 corresponden al fhshw



\############# Trabajaré con Abell, seleccionemos algunas coordenadas de estrellas parecidas en flujo:

1029.67 1029.49

1271.82 928.99

1098.84 976.68

1240.83 1074.74

989.02 921.83

873.30 947.0

\#### Usamos lista para marcar estrellas en abell en el frame 1



ecl> tv

ecl> tvmark 1 coords\_list.txt

ecl> phot Abell.fits

&#x20;Usar tecla espacio





## Clase 04/06/2026



Prueba de fotometría:



Basada en datos reducidos sacaremos fotometría de apertura

