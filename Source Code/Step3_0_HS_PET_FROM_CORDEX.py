import xarray as xr
import numpy as np
import pandas as pd

# =========================
# USER SETTINGS
# =========================

# Input files
tmin_path = "tasmin_bd_tasminAdjust_GBC-50_ICHEC-EC-EARTH_rcp85_r12i1p1_SMHI-RCA4_v1_CLMcom-CCLM4-8-17-CLM3-5_v1_CCLM5-0-2_v1_GSWP3-W5E5-1950-2019_day_20200101-20991231.nc"
tmax_path = "tasmax_bd_tasmaxAdjust_GBC-50_ICHEC-EC-EARTH_rcp85_r12i1p1_SMHI-RCA4_v1_CLMcom-CCLM4-8-17-CLM3-5_v1_CCLM5-0-2_v1_GSWP3-W5E5-1950-2019_day_20200101-20991231.nc"
ra_path   = "Ra_bd.nc"

# Output files
output_pet_nc = "PET_bd_rcp8.5.nc"
excel_point_1 = "PET_sanity_Dhaka_usingCelcius.xlsx"
excel_point_2 = "PET_sanity_Coastal_usingCelcius.xlsx"

# Variable names in NetCDF
TMIN_VAR = "tasmin"
TMAX_VAR = "tasmax"
RA_VAR   = "Ra"

# Sanity check grid points
point_1 = {"name": "Dhaka",   "lat": 23.75, "lon": 90.40}
point_2 = {"name": "Coastal", "lat": 22.30, "lon": 92.20}
# 22.3023,92.1864
# =========================
# LOAD DATASETS
# =========================

ds_tmin = xr.open_dataset(tmin_path)
ds_tmax = xr.open_dataset(tmax_path)
ds_ra   = xr.open_dataset(ra_path)

Tmin = ds_tmin[TMIN_VAR]
Tmax = ds_tmax[TMAX_VAR]
Ra   = ds_ra[RA_VAR]  # Ra(day, lat, lon)

# =========================
# CONVERT KELVIN → CELSIUS
# =========================

Tmin = Tmin - 273.15
Tmax = Tmax - 273.15

Tmin.attrs["units"] = "degC"
Tmax.attrs["units"] = "degC"

# =========================
# ALIGN Ra TO TIME (HANDLE LEAP YEARS)
# =========================

# Compute 0-based day-of-year index
doy_index = Tmin['time'].dt.dayofyear - 1  # 0..365 possible

# Map leap-year Feb 29 to Feb 28 (index 364)
doy_index = xr.where(doy_index >= 365, 364, doy_index)

# Broadcast Ra to each timestep
Ra_time = Ra.isel(day=doy_index)  # Now has dimensions (time, lat, lon)

# =========================
# HARGREAVES PET CALCULATION
# =========================

# Mean temperature
Tmean = (Tmax + Tmin) / 2.0

# Diurnal temperature range
dT = Tmax - Tmin
dT = xr.where(dT < 0, 0, dT)  # ensure non-negative

# Hargreaves equation (FAO-56)
PET = 0.0023 * Ra_time * (Tmean + 17.8) * np.sqrt(dT)

# Ensure PET non-negative
PET = xr.where(PET < 0, 0, PET)
PET.name = "PET"
PET.attrs = {
    "long_name": "Potential Evapotranspiration",
    "units": "mm/day",
    "method": "Hargreaves-Samani (FAO-56)",
    "Ra_units": "MJ m-2 day-1",
    "note": "Feb 29 mapped to Feb 28 for 365-day Ra array"
}

# =========================
# SAVE PET TO NETCDF
# =========================

PET.to_dataset().to_netcdf(
    output_pet_nc,
    encoding={"PET": {"zlib": True, "complevel": 4}}
)

print("✅ PET_bd.nc written successfully")

# =========================
# EXCEL SANITY CHECK FUNCTION
# =========================

def export_sanity_excel(Tmin, Tmax, Ra_time, PET, point, outfile):
    ds_point = xr.Dataset({
        "Tmin": Tmin.sel(lat=point["lat"], lon=point["lon"], method="nearest"),
        "Tmax": Tmax.sel(lat=point["lat"], lon=point["lon"], method="nearest"),
        "Ra":   Ra_time.sel(lat=point["lat"], lon=point["lon"], method="nearest"),
        "PET":  PET.sel(lat=point["lat"], lon=point["lon"], method="nearest"),
    })

    df = ds_point.to_dataframe().reset_index()
    df.to_excel(outfile, index=False)
    print(f"📊 Sanity check exported for {point['name']} → {outfile}")

# =========================
# EXPORT SANITY CHECKS
# =========================

export_sanity_excel(Tmin, Tmax, Ra_time, PET, point_1, excel_point_1)
export_sanity_excel(Tmin, Tmax, Ra_time, PET, point_2, excel_point_2)
