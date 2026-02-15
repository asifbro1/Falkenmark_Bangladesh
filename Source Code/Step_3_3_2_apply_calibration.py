import xarray as xr
import numpy as np
import os

# -----------------------------
# User Inputs
# -----------------------------
calib_file = "PET_HS_calibration_v2_postive.nc"  # Output from previous step	
new_hs_file = "CORDEX_HS_PET_monthly_mean_1950_2019.nc"                          # New uncalibrated PET_HS
output_file = "CORDEX_HS_PET_monthly_mean_1950_2019_calibrated.nc"

# -----------------------------
# Load Calibration Coefficients
# -----------------------------
calib = xr.open_dataset(calib_file)

# a and b arrays
a = calib['a_calib']       # dims: lat, lon, month
b = calib['b_calib']

# -----------------------------
# Load New PET_HS
# -----------------------------
hs = xr.open_dataarray(new_hs_file)   # dims: time, lat, lon

# Ensure time coordinates are datetime
hs['time'] = xr.cftime_range(start=str(hs['time.year'][0].values), periods=hs.sizes['time'], freq='MS')

# -----------------------------
# Apply Calibration
# -----------------------------
# Create empty array for calibrated PET
calibrated = xr.full_like(hs, np.nan)

for m in range(1, 13):
    # select month
    hs_month = hs.sel(time=hs['time.month'] == m)
    
    # broadcast a and b for this month
    a_m = a.sel(month=m)
    b_m = b.sel(month=m)
    
    # Apply calibration: PET_HS_calibrated = a + b * PET_HS
    calibrated.loc[hs_month['time']] = a_m + b_m * hs_month

# -----------------------------
# Save Output
# -----------------------------
calibrated.name = 'PET_HS_calibrated'
calibrated.attrs['units'] = hs.attrs.get('units', 'mm/month')
calibrated.to_netcdf(output_file)

print(f"Calibrated PET_HS saved to {output_file}")
