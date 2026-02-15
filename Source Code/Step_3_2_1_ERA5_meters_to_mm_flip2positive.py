import xarray as xr
import numpy as np

# -----------------------------
# File paths
# -----------------------------
era5_file = "ERA5_monthly_potential_evaporation_1950_2019.nc"
output_file = "ERA5_PET_monthly_mean_mm_per_day_1950_2019_positive.nc"

# -----------------------------
# Open ERA5 dataset
# -----------------------------
ds = xr.open_dataset(
    era5_file,
    decode_times=True,
    mask_and_scale=True
)

print(ds)

# -----------------------------
# Rename time dimension for consistency
# -----------------------------
if "valid_time" in ds.dims:
    ds = ds.rename({"valid_time": "time"})

# -----------------------------
# Select PET variable
# -----------------------------
pet_m = ds["pev"]  # units: m/day (monthly mean)

# -----------------------------
# Convert units: m/day → mm/day
# -----------------------------
pet_mm_day = pet_m * -1000.0

# -----------------------------
# Create output dataset
# -----------------------------
ds_out = xr.Dataset(
    data_vars=dict(
        PET=pet_mm_day
    ),
    coords=dict(
        time=pet_mm_day.time,
        latitude=ds.latitude,
        longitude=ds.longitude
    ),
    attrs=ds.attrs
)

# -----------------------------
# Update metadata
# -----------------------------
ds_out["PET"].attrs.update({
    "long_name": "Monthly mean Potential Evapotranspiration",
    "units": "mm/day",
    "source": "ERA5 reanalysis",
    "original_units": "m",
    "temporal_representation": "Monthly mean daily rate",
    "conversion": "PET_mm_day = PET_m * 1000"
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
# Save file
# -----------------------------
ds_out.to_netcdf(
    output_file,
    format="NETCDF4",
    encoding=encoding
)

print("✅ ERA5 PET converted to mm/day successfully:")
print(output_file)
