# 03_masks_aggregation: masks, temporal aggregation and anomalies

Run in this order:

| Script | Output (`Data/SM/processed/`) | Purpose |
|---|---|---|
| `check_valid_data_mask.py` | `masks/valid_data_fraction.nc` + figure | Fraction of valid days per pixel and common ERA5-Land ∩ CCI mask (`common_mask_full`, 1173 pixels). |
| `make_iberia_mask.py` | `masks/iberia_mask.nc` | Keeps only Spain, Portugal, Andorra and Gibraltar (1000 pixels). Each cell is assigned to the country covering most of its area (Natural Earth 10m). |
| `aggregate_temporal.py` | `aggregated/monthly/`, `aggregated/dekad/` | Monthly (180 steps) and dekad (540 steps) means within the common mask. |
| `make_anomalies.py` | `aggregated/monthly_anomalies/` | Subtracts from each pixel the monthly climatology of its own product. Produces `anom` (in m³/m³) and `zanom` (divided by one standard deviation per pixel). |
| `plot_study_area_and_observed_fraction.py` | `figures/masks/study_area_observed_fraction.png` (project root) | Thesis figure: study area (mask by country) and fraction of days with a real CCI observation, 2010-2024. Prints the numbers quoted in the text. |

Details:

- Anomalies are computed with the climatology of the product **itself**. ERA5-Land and CCI have different absolute biases, so they are never mixed.
- `zanom` uses a single standard deviation per pixel, not one per month, so as not to amplify low-variability months.
