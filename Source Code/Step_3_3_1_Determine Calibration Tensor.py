import xarray as xr
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

# -----------------------------
# User Inputs / File Paths
# -----------------------------
era5_file = "ERA5_PET_mm_day_conservative_CORDEX_geo2D.nc"       # ERA5 PET (monthly)
cordex_file = "CORDEX_HS_PET_monthly_mean_1950_2019.nc"   # CORDEX Hargreaves PET (monthly)

output_dir = "./calibration_output"
os.makedirs(output_dir, exist_ok=True)

# Calibration / Validation periods
calib_years = np.arange(1950, 1990)  # 1950–1989
valid_years = np.arange(1990, 2020)  # 1990–2019

# -----------------------------
# Load Data
# -----------------------------
era5 = xr.open_dataarray(era5_file)    # dims: time, lat, lon
cordex = xr.open_dataarray(cordex_file)  # dims: time, lat, lon

# Make sure time is datetime64
era5['time'] = xr.cftime_range(start=str(era5['time.year'][0].values), periods=era5.sizes['time'], freq='MS')
cordex['time'] = xr.cftime_range(start=str(cordex['time.year'][0].values), periods=cordex.sizes['time'], freq='MS')

# -----------------------------
# Prepare Output Arrays
# -----------------------------
months = 12
lat_len = cordex.sizes['lat']
lon_len = cordex.sizes['lon']

# Calibration outputs
a_calib = np.full((lat_len, lon_len, months), np.nan)
b_calib = np.full((lat_len, lon_len, months), np.nan)
rmse_calib = np.full((lat_len, lon_len, months), np.nan)
mae_calib = np.full((lat_len, lon_len, months), np.nan)
r2_calib = np.full((lat_len, lon_len, months), np.nan)

# Validation outputs
rmse_valid = np.full((lat_len, lon_len, months), np.nan)
mae_valid = np.full((lat_len, lon_len, months), np.nan)
r2_valid = np.full((lat_len, lon_len, months), np.nan)

# -----------------------------
# Main Loop: Grid Cell + Month
# -----------------------------
for i in range(lat_len):
    for j in range(lon_len):
        for m in range(1, months+1):
            # Select monthly data across all years
            era5_month = era5.sel(time=era5['time.month'] == m).isel(lat=i, lon=j).values
            cordex_month = cordex.sel(time=cordex['time.month'] == m).isel(lat=i, lon=j).values
            
            # Skip if all NaNs
            if np.all(np.isnan(era5_month)) or np.all(np.isnan(cordex_month)):
                continue
            
            # Calibration period
            calib_mask = (era5['time.year'].values[era5['time.month'] == m] >= calib_years[0]) & \
                         (era5['time.year'].values[era5['time.month'] == m] <= calib_years[-1])
            
            X_calib = cordex_month[calib_mask].reshape(-1, 1)
            y_calib = era5_month[calib_mask]
            
            # Remove NaNs
            mask = ~np.isnan(X_calib.flatten()) & ~np.isnan(y_calib)
            if mask.sum() < 2:
                continue
            
            X_calib = X_calib[mask]
            y_calib = y_calib[mask]
            
            # Linear regression
            lr = LinearRegression()
            lr.fit(X_calib, y_calib)
            
            a_calib[i, j, m-1] = lr.intercept_
            b_calib[i, j, m-1] = lr.coef_[0]
            
            y_pred_calib = lr.predict(X_calib)
            rmse_calib[i, j, m-1] = np.sqrt(mean_squared_error(y_calib, y_pred_calib))
            mae_calib[i, j, m-1] = mean_absolute_error(y_calib, y_pred_calib)
            r2_calib[i, j, m-1] = lr.score(X_calib, y_calib)
            
            # Validation
            valid_mask = (era5['time.year'].values[era5['time.month'] == m] >= valid_years[0]) & \
                         (era5['time.year'].values[era5['time.month'] == m] <= valid_years[-1])
            
            X_valid = cordex_month[valid_mask].reshape(-1, 1)
            y_valid = era5_month[valid_mask]
            
            # Remove NaNs
            mask_val = ~np.isnan(X_valid.flatten()) & ~np.isnan(y_valid)
            if mask_val.sum() < 2:
                continue
            
            X_valid = X_valid[mask_val]
            y_valid = y_valid[mask_val]
            
            y_pred_valid = lr.predict(X_valid)
            rmse_valid[i, j, m-1] = np.sqrt(mean_squared_error(y_valid, y_pred_valid))
            mae_valid[i, j, m-1] = mean_absolute_error(y_valid, y_pred_valid)
            r2_valid[i, j, m-1] = lr.score(X_valid, y_valid)

# -----------------------------
# Save Outputs to NetCDF
# -----------------------------
coords = {'lat': cordex['lat'], 'lon': cordex['lon'], 'month': np.arange(1, 13)}
xr.Dataset({
    'a_calib': (('lat', 'lon', 'month'), a_calib),
    'b_calib': (('lat', 'lon', 'month'), b_calib),
    'RMSE_calib': (('lat', 'lon', 'month'), rmse_calib),
    'MAE_calib': (('lat', 'lon', 'month'), mae_calib),
    'R2_calib': (('lat', 'lon', 'month'), r2_calib),
    'RMSE_valid': (('lat', 'lon', 'month'), rmse_valid),
    'MAE_valid': (('lat', 'lon', 'month'), mae_valid),
    'R2_valid': (('lat', 'lon', 'month'), r2_valid)
}, coords=coords).to_netcdf(os.path.join(output_dir, "PET_HS_calibration.nc"))

print("Calibration & validation finished. NetCDF saved.")
