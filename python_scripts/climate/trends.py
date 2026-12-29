"""
Slopes of the STL trend for the comparison between soil moisture and climate variables, and the
classification of each pixel by the direction of the two slopes.
"""
import numpy as np

from stl_tools.decompose import stl_cube
from stl_tools.results import verify_stl_cube
from stl_tools.slopes import slope_map

# Classes of sign_agreement_classes (0 = no data)
BOTH_DOWN = 1
BOTH_UP = 2
SOIL_UP_CLIMATE_DOWN = 3
SOIL_DOWN_CLIMATE_UP = 4
FLAT = 5


def slopes_for_both_periods(cube, saved_trend, trend_window, estimator):
    """
    Slope map (per decade, 2D numpy array) of the saved STL trend ("2010-2024") and of the STL trend
    recomputed without 2010 ("2011-2024_stl"; the decomposition is checked and kept only in memory).
    cube: monthly series (time, lat, lon) 2010-2024; saved_trend: its saved STL trend.
    """
    cube_2011 = cube.sel(time=slice("2011-01-01", None))
    decomposition = stl_cube(cube_2011, trend_window)
    verify_stl_cube(decomposition, cube_2011)
    return {"2010-2024": slope_map(saved_trend, estimator).values,
            "2011-2024_stl": slope_map(decomposition["trend"], estimator).values}


def flat_limit(slopes, pixels, percentile):
    """Absolute slope below which a pixel counts as flat: the given percentile of |slope| over `pixels`."""
    return float(np.percentile(np.abs(slopes[pixels]), percentile))


def sign_agreement_classes(soil_slope, climate_slope, pixels, soil_flat_limit=0.0, climate_flat_limit=0.0):
    """
    2D integer map with the direction of the two slopes in each pixel of `pixels` (0 elsewhere):
      BOTH_DOWN, BOTH_UP, SOIL_UP_CLIMATE_DOWN, SOIL_DOWN_CLIMATE_UP, or FLAT when |slope| of either
      variable is below its flat limit (with limits 0, no pixel is flat unless a slope is exactly 0).
    """
    classes = np.zeros(soil_slope.shape, dtype=int)
    for i in range(soil_slope.shape[0]):
        for j in range(soil_slope.shape[1]):
            if not pixels[i, j]:
                continue
            soil = soil_slope[i, j]
            climate = climate_slope[i, j]
            if abs(soil) <= soil_flat_limit or abs(climate) <= climate_flat_limit:
                classes[i, j] = FLAT
            elif soil < 0 and climate < 0:
                classes[i, j] = BOTH_DOWN
            elif soil > 0 and climate > 0:
                classes[i, j] = BOTH_UP
            elif soil > 0:
                classes[i, j] = SOIL_UP_CLIMATE_DOWN
            else:
                classes[i, j] = SOIL_DOWN_CLIMATE_UP
    return classes
