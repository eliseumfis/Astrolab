# Agent Instructions

This repository contains astronomical FITS data and metadata.

## Data Structure

The repository is organized by file types, with `.txt` files acting as manifests for different categories of FITS files:

- `wasps_list.txt`: List of target observation files (EFOSC format).
- `flats_list.txt`: List of flat field calibration files.
- `bias_list.txt`: List of bias calibration files.
- `marka_list.txt`: List of marker/calibration files.
- `pg_list.txt`: List of specific target files (PG series).
- `sas_list.txt`: List of SA files.

## Useful Information

- **FITS Headers**: Some header information can be found in `headers.txt`.
- **File Formats**: All primary data files are in `.fits` format.

When performing data processing or analysis tasks, use the manifest files to locate the required calibration or target frames.
