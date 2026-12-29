"""
Central paths for the whole TFM pipeline. Every script imports its paths from here.

Paths are derived from the location of this file (python_scripts/ -> project root), so the
project works wherever it is cloned, as long as the `Data/` folder sits next to `python_scripts/`:

    <project root>/
    ├── python_scripts/   (this file)
    ├── figures/          every figure the scripts make (not data, so not under Data/)
    └── Data/
        ├── SM/
        │   ├── cci_gapfilled/    raw CCI daily files, one subfolder per year
        │   ├── era5_land_SM/     raw ERA5-Land monthly hourly files
        │   └── processed/        every NetCDF the scripts produce (figures go to figures/)
        ├── land_cover/           raw land cover maps (cci_lc/, corine/)
        ├── climate/
        │   ├── eobs/             raw E-OBS files (full period, all of Europe)
        │   ├── era5_land/        raw ERA5-Land climate variables (precipitation)
        │   ├── esa_cci/          ESA CCI variables cut to Iberia (lst/, fire/, water_vapour/)
        │   └── processed/        climate variables cut to the analysis grid
        └── indices/              climate indices (e.g. NAO)

Overrides (environment variables, kept for compatibility with the earlier scripts):
    ROCK_DATA   -> the `Data` folder
    ROCK_BASE   -> the `Data/SM/processed` folder
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA = Path(os.environ.get("ROCK_DATA", PROJECT_ROOT / "Data"))
PROCESSED = Path(os.environ.get("ROCK_BASE", DATA / "SM" / "processed"))

# --- raw inputs ---
RAW_CCI_DIR = DATA / "SM" / "cci_gapfilled"
RAW_ERA5_DIR = DATA / "SM" / "era5_land_SM"
RAW_ERA5_MONTHLY_DIR = DATA / "SM" / "era5_land_SM_monthly"   # ERA5-Land monthly means, 1991-2024 (long series)
INDICES_DIR = DATA / "indices"
RAW_CCI_LC_DIR = DATA / "land_cover" / "cci_lc"      # ESA CCI / C3S land cover, one file per year
RAW_CORINE_DIR = DATA / "land_cover" / "corine"      # CORINE Land Cover (downloaded by hand)
RAW_EOBS_DIR = DATA / "climate" / "eobs"             # E-OBS gridded station data, full files
RAW_ERA5_CLIMATE_DIR = DATA / "climate" / "era5_land"  # ERA5-Land climate variables (precipitation)
CLIMATE_ESA_CCI = DATA / "climate" / "esa_cci"       # ESA CCI variables cut to Iberia (lst, fire, water_vapour)
CLIMATE_PROCESSED = DATA / "climate" / "processed"   # climate variables on the 0.25 deg analysis grid
CLIMATE_STL_RESULTS = CLIMATE_PROCESSED / "stl_results"  # STL of the monthly climate variables
CLIMATE_ANOMALIES = CLIMATE_PROCESSED / "anomalies"      # monthly zanom of the climate variables
CLIMATE_ROCKPCA_RESULTS = CLIMATE_PROCESSED / "rock_pca_results"  # ROCK PCA of the climate variables
RAW_SOILGRIDS_DIR = DATA / "soil" / "soilgrids"      # SoilGrids 2.0 texture (clay, sand, silt), cut to Iberia

# --- processed outputs (one subfolder per pipeline stage) ---
DAILY_DIR = PROCESSED / "daily"
MASKS_DIR = PROCESSED / "masks"
MONTHLY_DIR = PROCESSED / "aggregated" / "monthly"
DEKAD_DIR = PROCESSED / "aggregated" / "dekad"
ANOM_DIR = PROCESSED / "aggregated" / "monthly_anomalies"
ROCKPCA_RESULTS_DIR = PROCESSED / "rock_pca_results"
STL_RESULTS_DIR = PROCESSED / "stl_results"
SOIL_PROCESSED_DIR = PROCESSED / "soil"          # soil texture on the 0.25 deg grid
HOMOGENEITY_DIR = PROCESSED / "homogeneity"      # break test of CCI against ERA5-Land, 1991-2024
FIGURES_DIR = PROJECT_ROOT / "figures"   # figures are not data: own folder at the project root

# --- frequently used files ---
CCI_DAILY = DAILY_DIR / "cci_sm_iberia_2010_2024.nc"
ERA5_DAILY = DAILY_DIR / "era5land_sm_iberia_2010_2024.nc"
ERA5_DAILY_REGRID = DAILY_DIR / "era5land_sm_iberia_2010_2024_regridded_025deg.nc"
VALID_FRACTION_MASK = MASKS_DIR / "valid_data_fraction.nc"
IBERIA_MASK = MASKS_DIR / "iberia_mask.nc"


if __name__ == "__main__":
    # Quick check: `python config.py` prints every path and whether it exists.
    for name, value in sorted(globals().items()):
        if isinstance(value, Path):
            print(f"{name:22s} {'ok ' if value.exists() else '-- '} {value}")
