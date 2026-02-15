import cdsapi

c = cdsapi.Client()

c.retrieve(
    "reanalysis-era5-single-levels-monthly-means",
    {
        "product_type": "monthly_averaged_reanalysis",
        "variable": "potential_evaporation",
        "year": [str(y) for y in range(1950, 2020)],
        "month": [f"{m:02d}" for m in range(1, 13)],
        "time": "00:00",
        "area": [27, 88, 20.5, 92.8],
        "format": "netcdf"
    },
    "ERA5_monthly_potential_evaporation_1950_2019_v2.nc"
)
