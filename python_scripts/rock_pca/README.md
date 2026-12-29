# rock_pca: ROCK PCA package

ROCK PCA is a rotated complex kernel PCA (Rotated Complex Kernel PCA), by Bueso, Piles and Camps-Valls (2020), *IEEE TGRS*, doi:10.1109/TGRS.2020.2969813.

**The algorithm itself is not included in this repository.** The original code, https://github.com/DiegoBueso/ROCK-PCA (Python port by Niclas Rieger), has no licence, so the versions of `rock.py` and `rotation.py` adapted for this work cannot be redistributed here. Everything else works without them; only `RockPCARun.fit()` needs them, and it stops with a message if they are missing.

To run ROCK PCA, copy `python_code/rock.py` and `python_code/rotation.py` from that repository into this folder and apply the changes below.

Changes needed for the code to run in this package:

- In `rock.py`, `from rotation import promax` becomes `from .rotation import promax`, and `np.product` becomes `np.prod` (removed in NumPy 2.0).
- `rock()` takes the extra arguments used in `pipeline.py` and also returns the diagnostics that the original computes and discards: the optimal number of rotated components and power, the kurtosis of each combination, the sigma values and which of them are valid.
- In `rotation.py`, the default `maxIter` goes from 1000 to 10000, because Varimax with 20 components may need about 2000 iterations.

Changes in the method, which affect the results:

1. **Kernel:** complex Hermitian distance, `d_ij = sum_k (x_ik - conj(x_jk))^2`, as in the authors' Matlab code. The Python port uses a real distance, which splits one oscillation into two components.
2. **Kurtosis:** computed on the real part of the components, as defined in the paper. The denominator of the port is close to zero for complex data.
3. **Promax power:** the smallest power searched is 1, so the rotation is always applied.
4. **Degenerate sigmas:** values of sigma whose centred kernel has more than half of its squared norm on the diagonal are excluded from the selection.

| Module | Content |
|---|---|
| `pipeline.py` | `RockPCARun` and `compare_runs`. TFM's own code: loads an aggregated NetCDF, applies the mask, calls `rock()`, returns an `xarray.Dataset` with real coordinates and draws the figures with Cartopy. |
| `component_parts.py` | TFM's own code: loads the `zanom` anomalies with their ROCK-PCA result and computes the part of each pixel's series that each component explains (used by `04_rock_pca/interpretacion_zanom.py` and `05_stl/plot_stl_slopes.py`). |
| `plots_thesis.py` | TFM's own code: the ROCK-PCA figures of the thesis, in English (`plot_common_modes`: leading components of ERA5-Land and CCI side by side; `plot_component_vs_trend`: one component against the per-pixel trend). Used by `04_rock_pca/plot_zanom_common_modes.py` and `04_rock_pca/interpretacion_zanom.py`. |

Minimal usage:

```python
import config
from rock_pca import RockPCARun

run = RockPCARun(name="ERA5 monthly", nc_path=str(config.MONTHLY_DIR / "era5_monthly.nc"),
                 var_name="swvl1_daily_mean", time_dim="day",
                 mask_path=str(config.IBERIA_MASK), n_rot=20, n_pow=1, n_sig=100)
run.fit()
run.component_summary()
```
