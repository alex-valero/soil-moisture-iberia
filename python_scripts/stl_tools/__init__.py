"""
stl_tools: STL decomposition (trend + seasonal cycle + residual) of monthly soil moisture.

Modules (import them directly, e.g. `from stl_tools.decompose import stl_series`):
  data         loading of ERA5-Land, CCI GAPFILLED and the CCI gapmask, with the Iberia mask
  decompose    STL of one series and of a whole cube; trend window in years -> odd months
  diagnostics  objective checks of a decomposition
  pixels       selection of the reference pixels (criteria declared before looking at the results)
  results      saving, checking and reading the STL results of all pixels
  slopes       per-pixel slope per decade (Theil-Sen or least squares)
  plots        figures
The scripts that use them are in python_scripts/05_stl/.
"""
