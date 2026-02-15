import xarray as xr

pr_ds  = xr.open_dataset("pr_bd_prAdjust_GBC-50_ICHEC-EC-EARTH_rcp85_r12i1p1_SMHI-RCA4_v1_CLMcom-CCLM4-8-17-CLM3-5_v1_CCLM5-0-2_v1_GSWP3-W5E5-1950-2019_day_20200101-20991231.nc")
pet_ds = xr.open_dataset("PET_bd_8.5.nc")


pr_ds, pet_ds = xr.align(pr_ds, pet_ds, join="exact")


Pr_daily  = pr_ds["pr"]
PET_daily = pet_ds["PET"]   # change if your PET variable name differs


print(pet_ds.data_vars)


Pr_annual = Pr_daily.groupby("time.year").sum(dim="time", skipna=True)
PET_annual = PET_daily.groupby("time.year").sum(dim="time", skipna=True)


WB_annual = Pr_annual - PET_annual
WB_annual = WB_annual.rename("Pr_minus_PET")


WB_annual.attrs.update({
    "long_name": "Annual climatic water balance",
    "description": "Annual precipitation minus annual potential evapotranspiration",
    "units": "mm/year"
})


WB_ds = WB_annual.to_dataset()

WB_ds.attrs.update({
    "title": "Annual Climatic Water Balance over Bangladesh",
    "method": "Daily CORDEX precipitation and Hargreaves PET aggregated to annual sums",
    "scenario": "RCP8.5",
    "created_by": "Asif Mahmoud",
    "institution": "BUET"
})

WB_ds.to_netcdf("WB_annual_bd.nc")