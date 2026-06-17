# Agent Instructions

## Repository Purpose
Astronomical data reduction repository for university lab course. Contains raw FITS data, calibration frames, and IRAF reduction workflows.

## Data Structure
- **FITS files**: Raw astronomical images (`.fits` format)
- **List files**: Text manifests (`*_list.txt`) that catalog FITS files by type
- **PDFs**: Lab instructions, presentations, and reduction guides

## Directory Layout
- `Prueba 2/`: Main working directory with raw data and reduced products
  - `bfore/`: Contains organized data with manifests and reduced files
  - `wsp/`: Additional data subset with headers and reduced output
- `Data reduction apuntes y tips/`: Reduction procedures and IRAF guides
- `Presentaciones clases Lab de astro/`: Lab course presentations
- `Prueba 3/`: Additional course materials

## Key Conventions
- List files are generated with `ls *.fits > *_list.txt` commands
- BIAS, FLAT, and science frames are separated into different lists
- Master calibration frames: `MASTERBIAS.fits`, `MASTERFLAT.fits`, `MASTERFLAT_NORM.fits`
- Reduced science frames are typically named `FINAL.fits`

## Data Reduction Workflow
Standard IRAF pipeline (see `Data reduction apuntes y tips/Procedimiento WASP5 Data Reduction.txt`):
1. Extract headers: `imhead *.fits > headers.txt`
2. Identify frame types using header keywords
3. Create lists for each frame type
4. Combine BIAS frames: `imcombine @bias_list.txt MASTERBIAS.fits`
5. Subtract BIAS from FLATs: `imarith @flats_list - MASTERBIAS.fits @flats_list2`
6. Combine FLATs: `imcombine @flats_list2.txt MASTERFLAT.fits`
7. Normalize FLAT: `imarith MASTERFLAT.fits / 36263 MASTERFLAT_NORM.fits`
8. Reduce science: subtract BIAS, divide by normalized FLAT

## Important Notes
- FITS headers contain observation metadata (filter, binning, readout noise)
- Verify matching filters and binning between science and calibration frames
- Use `imstat` to check pixel statistics and header consistency
- No build system or tests - this is a data repository, not a software project