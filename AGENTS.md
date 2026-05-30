# Astrolab IRAF Processing Workflow

This repository contains FITS images and documentation for astronomical data reduction using IRAF.

## Standard Processing Sequence

Follow this exact sequence for processing astronomical frames:

1. **Examine headers**
   ```bash
   imhead *.fits > headers.txt
   ```

2. **Identify frame types**
   ```bash
   match "BIAS" headers.txt
   match "FLAT" headers.txt
   match "WASP" headers.txt  # or "EFOS" for science frames
   ```

3. **Rename files for clarity** (optional but recommended)
   ```bash
   mv ORIGINAL_NAME.fits BIAS001.fits
   ```

4. **Create file lists**
   ```bash
   ls BIAS*.fits > bias_list.txt
   ls FLAT*.fits > flats_list.txt
   ls WASP*.fits > wasps_list.txt
   ```

5. **Verify image statistics**
   ```bash
   imstat BIAS*.fits
   imstat FLAT*.fits
   imstat WASP*.fits
   ```

6. **Check critical parameters** (must match between FLAT and SCIENCE frames)
   ```bash
   # Filter name
   imhead FLAT*.fits l+ | match "FILT1 NAME"
   imhead WASP*.fits l+ | match "FILT1 NAME"
   
   # Binning
   imhead FLAT*.fits l+ | match "CDELT1"
   imhead FLAT*.fits l+ | match "CDELT2"
   imhead WASP*.fits l+ | match "CDELT1"
   imhead WASP*.fits l+ | match "CDELT2"
   
   # Readout noise
   imhead FLAT*.fits l+ | match "RON"
   imhead WASP*.fits l+ | match "RON"
   ```

7. **Create master bias**
   ```bash
   imcombine @bias_list.txt MASTERBIAS.fits reject=sigclip
   ```

8. **Process flats**
   ```bash
   # Subtract bias from flats
   imarith @flats_list - MASTERBIAS.fits @flats_list2
   
   # Create master flat
   imcombine @flats_list2.txt MASTERFLAT.fits
   
   # Normalize by mode (value from procedimientowassp.txt: 36263)
   imarith MASTERFLAT.fits / 36263 MASTERFLAT_NORM.fits
   ```

9. **Process science frames**
   ```bash
   # Combine science frames
   imcombine @wasps_list.txt MASTERCIENCE.fits
   
   # Subtract bias
   imarith MASTERCIENCE.fits - MASTERBIAS.fits NUMERADOR.fits
   
   # Apply flat field correction
   imarith NUMERADOR.fits / MASTERFLAT_NORM.fits FINAL.fits
   ```

## Important Notes

- The `reject=sigclip` parameter in `imcombine` was specifically needed (per procedimientowassp.txt)
- Always verify that FLAT and SCIENCE frames use identical filters, binning, and readout noise
- File naming convention: BIASxxx.fits, FLATxxx.fits, WASPxxx.fits (or EFOSxxx.fits)
- Intermediate files created: headers.txt, bias_list.txt, flats_list.txt, wasps_list.txt, flats_list2.txt
- Final products: MASTERBIAS.fits, MASTERFLAT_NORM.fits, FINAL.fits

## Verification Steps

After processing, check:
- NPIX values are consistent across frame types
- Header keywords match between calibration and science frames
- No unusual values in imstat output