import xarray as xr
import xesmf as xe
import numpy as np

# -----------------------------
# File paths
# -----------------------------
era5_file = "ERA5_PET_monthly_mean_mm_per_day_1950_2019.nc"
cordex_file = "CORDEX_HS_PET_monthly_mean_1950_2019.nc"

output_file = "ERA5_PET_PM_monthly_mean_mm_day_on_CORDEX_grid_1950_2019.nc"

# -----------------------------
# Open datasets
# -----------------------------
ds_era5 = xr.open_dataset(era5_file)
ds_cordex = xr.open_dataset(cordex_file)

# -----------------------------
# Standardize coordinate names
# -----------------------------
ds_era5 = ds_era5.rename({
    "latitude": "lat",
    "longitude": "lon"
})

# Ensure increasing latitude (important for xESMF)
if ds_era5.lat[0] > ds_era5.lat[-1]:
    ds_era5 = ds_era5.sortby("lat")

if ds_cordex.lat[0] > ds_cordex.lat[-1]:
    ds_cordex = ds_cordex.sortby("lat")

# -----------------------------
# Build regridder (conservative)
# -----------------------------
regridder = xe.Regridder(
    ds_era5,
    ds_cordex,
    method="conservative",
    periodic=False,
    reuse_weights=False
)

# -----------------------------
# Apply regridding
# -----------------------------
pet_regridded = regridder(ds_era5["PET"])

# -----------------------------
# Create output dataset
# -----------------------------
ds_out = xr.Dataset(
    data_vars=dict(
        PET=pet_regridded
    ),
    coords=dict(
        time=pet_regridded.time,
        lat=ds_cordex.lat,
        lon=ds_cordex.lon
    ),
    attrs=ds_era5.attrs
)

# -----------------------------
# Update metadata
# -----------------------------
ds_out["PET"].attrs.update({
    "long_name": "Monthly mean Potential Evapotranspiration",
    "units": "mm/day",
    "source": "ERA5 reanalysis",
    "spatial_regridding": "Conservative remapping (ERA5 → CORDEX grid)",
    "note": "Area-weighted mean PET preserved during regridding"
})

# -----------------------------
# NetCDF encoding
# -----------------------------
encoding = {
    "PET": {
        "zlib": True,
        "complevel": 4,
        "_FillValue": np.nan
    }
}

# -----------------------------
# Save output
# -----------------------------
ds_out.to_netcdf(
    output_file,
    format="NETCDF4",
    encoding=encoding
)

print("✅ ERA5 PET conservatively regridded to CORDEX grid:")
print(output_file)
