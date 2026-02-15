import xarray as xr
import numpy as np

# -----------------------------
# File paths
# -----------------------------
cordex_file = "PET_bd_historical_celcius_1950-2019.nc"
output_file = "CORDEX_HS_PET_monthly_mean_1950_2019.nc"

# -----------------------------
# Open dataset
# -----------------------------
ds = xr.open_dataset(
    cordex_file,
    decode_times=True,
    mask_and_scale=True
)

# -----------------------------
# Sanity check
# -----------------------------
print(ds)
print(ds.time.encoding)

# -----------------------------
# Ensure time is datetime64
# -----------------------------
if not np.issubdtype(ds.time.dtype, np.datetime64):
    ds['time'] = xr.decode_cf(ds).time

# -----------------------------
# Monthly averaging
# -----------------------------
# PET is in mm/day → monthly mean mm/day
ds_monthly = (
    ds['PET']
    .resample(time='MS')   # Month Start
    .mean(dim='time', skipna=True)
)

# -----------------------------
# Create output dataset
# -----------------------------
ds_out = xr.Dataset(
    data_vars=dict(
        PET=ds_monthly
    ),
    coords=dict(
        time=ds_monthly.time,
        lat=ds.lat,
        lon=ds.lon
    ),
    attrs=ds.attrs
)

# -----------------------------
# Update variable metadata
# -----------------------------
ds_out['PET'].attrs.update({
    "long_name": "Monthly mean Potential Evapotranspiration",
    "units": "mm/day",
    "method": "Hargreaves-Samani (FAO-56)",
    "temporal_aggregation": "Monthly mean from daily values"
})

# -----------------------------
# Encoding (NetCDF hygiene)
# -----------------------------
encoding = {
    "PET": {
        "zlib": True,
        "complevel": 4,
        "_FillValue": np.nan
    }
}

# -----------------------------
# Save NetCDF
# -----------------------------
ds_out.to_netcdf(
    output_file,
    format="NETCDF4",
    encoding=encoding
)

print("✅ Monthly CORDEX HS PET file written successfully:")
print(output_file)
