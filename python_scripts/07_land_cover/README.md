# 07_land_cover: land cover maps (ESA CCI / C3S LC and CORINE)

The logic is in the [`../land_cover/`](../land_cover/) package. Each script is a short recipe: the settings are constants at the top (years, products, area…) and the steps follow in order. There are no command-line options.

| Script | What it does | Output |
|---|---|---|
| `download_cci_lc.py` | Downloads the ESA CCI / C3S land cover maps (CDS dataset `satellite-land-cover`), one file per year, 2010-2022 (2023-2024 not yet published in the CDS, checked on 28-oct-2026). Version `v2_0_7cds` up to 2015 and `v2_1_1` from 2016. 300 m, 22 LCCS classes (`lccs_class`) plus 4 quality layers. Area: 0.25° grid edges + ~0.1° margin, `[44.1, -9.6, 35.65, 4.6]` (N, W, S, E). | `Data/land_cover/cci_lc/cci_lc_<year>.nc` |
| `download_corine.py` | Downloads CORINE Land Cover 2012, 2018 and the change layer 2012-2018 (raster 100 m, version V2020_20u1) through the CLMS download API. GeoTIFF in the original projection EPSG:3035, same area as CCI LC. | `Data/land_cover/corine/{clc2012,clc2018,cha2012_2018}/` |
| `plot_native_maps.py` | Class maps at native resolution (one image pixel per map cell), each in its own projection, with the official colours and the outline of the 1000-pixel Iberia mask. The legend gives the percentage of each class inside the mask. Prints the same table. | `figures/land_cover/01_native_maps/` |
| `compute_fractions.py` | Fraction of each original class and of each group (defined in `land_cover/fractions.py`) inside each 0.25° pixel of the mask, CCI 2010-2022 and CORINE 2012 and 2018, plus the share of each pixel excluded as sea and as no data. Checks before saving that classes and groups add up to 1. | `Data/SM/processed/land_cover/{cci_lc_fractions_2010_2022, corine_fractions_2012_2018}.nc` |
| `plot_group_fractions.py` | How mixed the pixels are (year `YEAR = 2018`): one map per group with its fraction, the dominant group and its fraction, and the histogram of the fraction of the dominant group. Prints how many pixels each group dominates and how many have a dominant group above 30-90 %. | `figures/land_cover/02_group_fractions/` |
| `plot_trend_by_land_cover.py` | STL trend curves (5-year window) by land cover group (2018): pixels where a group occupies >= 50 % (`MINIMUM_FRACTION`), groups with >= 10 pixels (`MINIMUM_PIXELS`); curves centred (each pixel minus its mean), median and 25-75 % band, and a map of the selected pixels. ERA5-Land and CCI x CORINE level 2 and CCI LC groups. Descriptive: each group is concentrated in a few regions, so a curve mixes land cover and regional climate. | `figures/land_cover/03_trend_by_group/` |
| `plot_land_cover_change.py` | How much the land cover changes in each pixel: net change (share of the pixel that changed group, `land_cover/change.py`) of CCI LC every year 2011-2022 with respect to 2010 and of CORINE 2012 → 2018. Maps of CCI 2010 → 2022 and CORINE 2012 → 2018, and the mean over the mask year by year (CCI, with the change of version 2015/2016 marked). Prints the median, 95th percentile and maximum per pixel and the mean gain or loss of each group. | `figures/land_cover/04_change/` |
| `plot_thesis_figures.py` | Figures of the thesis (Section 4.4), land cover of 2018: the dominant CORINE level 2 class of each pixel and its fraction (as `plot_group_fractions.py`, legend with only the classes present), and the curves of `plot_trend_by_land_cover.py` for CCI soil moisture only, with CORINE level 2 and with the CCI Land Cover groups, in two columns and without the note under the panels (`land_cover/plots.py`, `n_columns`, `show_footnote`). | `figures/land_cover/02_group_fractions/thesis_dominant_class_corine_2018.png`, `figures/land_cover/03_trend_by_group/thesis_trend_cci_corine_5y_centred.png`, `figures/land_cover/03_trend_by_group/thesis_trend_cci_cci_lc_5y_centred.png` |

```
python python_scripts\07_land_cover\download_cci_lc.py
python python_scripts\07_land_cover\download_corine.py
python python_scripts\07_land_cover\plot_native_maps.py
python python_scripts\07_land_cover\compute_fractions.py
python python_scripts\07_land_cover\plot_group_fractions.py
python python_scripts\07_land_cover\plot_trend_by_land_cover.py
python python_scripts\07_land_cover\plot_land_cover_change.py
python python_scripts\07_land_cover\plot_thesis_figures.py
```

## Class percentages inside the mask

Share of the **land area with data** inside the 1000 pixels:
- a cell counts if its centre falls in one of the mask pixels;
- sea is excluded: CORINE class 523; for CCI, which has a single class 210 for sea and inland water, the cells whose centre falls on CORINE 2018 sea;
- cells without data are excluded (CCI 0; CORINE 48 and -128, e.g. Andorra, which CORINE does not cover);
- CCI cells are weighted by their area (cos of the latitude); CORINE cells are all 100 m × 100 m.

## Requirements and pitfalls

- **CCI LC:** `~/.cdsapirc` and, once, accept the dataset licence on the CDS web page (Download tab). The CDS also asks to accept its general terms of use when they change (rev. 13 on 28-oct-2026): downloads fail with *required licences / site policies not accepted* until then. The CDS delivers a ZIP; the script extracts the `.nc`.
- **CORINE:** a CLMS service key (user profile → *API Tokens*), saved **outside the repository** in `~/.clms_service_key.json`. Needs `PyJWT` and `cryptography`.
  - The status endpoint may keep saying `Queued` after the result is ready (the e-mail arrives first). The script also checks whether the result ZIP already exists on the download server, using the `FMETaskId` given by the API. This is not documented; if it stops working, use the link in the e-mail.
  - The download server answers 403 to the default `python-requests` User-Agent; the script sends a browser one.
  - Bounding box order in the API: `[West, North, East, South]` in EPSG:4326 (checked on the files received).
- **Antivirus HTTPS scanning (Avast):** it replaces the server certificates and Python rejects the connection (`CERTIFICATE_VERIFY_FAILED`). Disable HTTPS scanning or add an exception for the CDS.
- **CORINE raster values** are an index 1-44 of the 44 CLC classes (1 → 111 … 44 → 523), 48 = NODATA, -128 = outside the coverage. The legend (index, code, name, colour) is read from the documentation ZIP of each product.
- **CORINE change layer:** `CHA1218_12` is the class before the change (2012) and `CHA1218_18` the class after (2018), only where land cover changed (5 ha minimum mapping unit; 25 ha for the full maps).
