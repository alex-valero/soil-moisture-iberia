"""
Downloads the Natural Earth first-level administrative units (admin_1_states_provinces, scale 1:10m,
public domain, https://www.naturalearthdata.com) through cartopy, and lists the Spanish units of the
Mediterranean region (Catalonia, Valencian Community, Balearic Islands) to check their names.

They are used to define the Mediterranean region of the regional trend curves (decided on 10-nov-2026): a 0.25 deg pixel belongs to the region if its centre falls inside one of those units.

Cartopy keeps the files in its own data folder (printed at the end), outside the repository; once
downloaded, cartopy reads them from there without internet.
Needs internet.

Usage (from CarpetaDeTrabajo):
    python python_scripts\\08_climate\\01_download\\download_admin_regions.py
"""
from cartopy.io import shapereader

# ---------------- settings ----------------
RESOLUTION = "10m"
NAME = "admin_1_states_provinces"
COUNTRY = "Spain"

# ---------------- steps ----------------
path = shapereader.natural_earth(resolution=RESOLUTION, category="cultural", name=NAME)
print("file:", path)

reader = shapereader.Reader(path)
print(f"\nUnits of {COUNTRY} (name | region):")
for record in reader.records():
    if record.attributes["admin"] == COUNTRY:
        print(f"  {record.attributes['name']} | {record.attributes['region']}")
