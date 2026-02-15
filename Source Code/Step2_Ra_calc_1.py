import numpy as np
import xarray as xr

# ============================================================
# USER INPUT
# ============================================================

# Any one of your clipped CORDEX files (only lat/lon needed)
INPUT_NC = r"/run/media/user/Local Disk/Career/ACADEMICS/After Undergrad/GIS/_Water Vulnerability/Steps/1_Cookie_cut_cordex/BD_subset/pr_bd_prAdjust_GBC-50_ICHEC-EC-EARTH_rcp85_r12i1p1_SMHI-RCA4_v1_CLMcom-CCLM4-8-17-CLM3-5_v1_CCLM5-0-2_v1_GSWP3-W5E5-1950-2019_day_19500101-20191231.nc"

# Output file
OUTPUT_NC = "Ra_bd.nc"

# Solar constant (FAO-56)
GSC = 0.0820  # MJ m-2 min-1

# ============================================================
# 1. READ LAT/LON
# ============================================================

ds = xr.open_dataset(INPUT_NC)

lat = ds['lat']
lon = ds['lon']

# Handle 2D lat/lon (CORDEX sometimes does this)
if lat.ndim == 2:
    lat_1d = lat[:, 0]
else:
    lat_1d = lat

if lon.ndim == 2:
    lon_1d = lon[0, :]
else:
    lon_1d = lon

# Convert latitude to radians
phi = np.deg2rad(lat_1d)

# ============================================================
# 2. JULIAN DAYS (1–365)
# ============================================================

J = np.arange(1, 366)  # Julian day
J_da = xr.DataArray(J, dims="day", name="day")

# ============================================================
# 3. SOLAR GEOMETRY (FAO-56)
# ============================================================

# Inverse relative distance Earth–Sun
dr = 1 + 0.033 * np.cos(2 * np.pi * J_da / 365)

# Solar declination
delta = 0.409 * np.sin(2 * np.pi * J_da / 365 - 1.39)

# ============================================================
# 4. COMPUTE Ra (DAY × LAT)
# ============================================================

# Broadcast latitude and day
phi_2d = xr.DataArray(phi, dims="lat", coords={"lat": lat_1d})

# Sunset hour angle
omega_s = xr.apply_ufunc(
    np.arccos,
    -np.tan(phi_2d) * np.tan(delta),
    dask="allowed"
)

# Ra calculation (MJ m-2 day-1)
Ra_lat_day = (
    (24 * 60 / np.pi)
    * GSC
    * dr
    * (
        omega_s * np.sin(phi_2d) * np.sin(delta)
        + np.cos(phi_2d) * np.cos(delta) * np.sin(omega_s)
    )
)

# Dimensions now: (day, lat)

# ============================================================
# 5. EXPAND ACROSS LONGITUDE
# ============================================================

Ra = Ra_lat_day.expand_dims(lon=lon_1d)

# Reorder dimensions
Ra = Ra.transpose("day", "lat", "lon")

# ============================================================
# 6. CREATE OUTPUT DATASET
# ============================================================

Ra_ds = xr.Dataset(
    {
        "Ra": Ra
    },
    coords={
        "day": J,
        "lat": lat_1d,
        "lon": lon_1d
    }
)

# Variable attributes
Ra_ds["Ra"].attrs = {
    "units": "MJ m-2 day-1",
    "long_name": "Extraterrestrial radiation",
    "standard_name": "toa_shortwave_radiation",
    "method": "FAO-56",
    "description": "Extraterrestrial radiation as a function of latitude and Julian day"
}

# Global attributes
Ra_ds.attrs = {
    "title": "Extraterrestrial Radiation over Bangladesh Domain",
    "source": "Computed from FAO-56 equations",
    "institution": "BUET, Department of Civil Engineering",
    "created_by": "Asif Mahmoud",
    "note": "Independent of longitude and year; valid for Hargreaves PET"
}

# ============================================================
# 7. SAVE NETCDF
# ============================================================

Ra_ds.to_netcdf(OUTPUT_NC)

print("✅ Ra NetCDF successfully created:", OUTPUT_NC)
