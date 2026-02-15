#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PET Calibration Performance Analysis Script
Author: Climate Data Scientist
Description:
    - Seasonal aggregation of calibration/validation metrics
    - Grouped bar charts with spatial error bars
    - Boxplots of spatial distributions
    - Scatter plots (before vs after calibration)
    - Spatial RMSE maps
    - Excel exports
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress

# ============================
# File Paths (EDIT IF NEEDED)
# ============================

CALIB_FILE = "PET_HS_calibration_v2_postive.nc"
ERA5_FILE = "ERA5_PET_mm_day_conservative_CORDEX_geo2D_positive.nc"
HS_FILE = "CORDEX_HS_PET_monthly_mean_1950_2019.nc"
HS_CALIB_FILE = "CORDEX_HS_PET_monthly_mean_1950_2019_calibrated_positive.nc"

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================
# Season Definitions
# ============================

DRY_MONTHS = [11, 12, 1, 2, 3, 4]
WET_MONTHS = [6, 7, 8, 9, 10]

SEASONS = {
    "Dry": DRY_MONTHS,
    "Wet": WET_MONTHS
}

# ============================
# Utility Functions
# ============================

def seasonal_mean_std(data_array, months):
    """
    Compute per-grid-cell seasonal mean (across months),
    then compute spatial mean and std.
    """
    da = data_array.sel(month=months)
    per_grid = da.mean(dim="month", skipna=True)
    spatial_mean = float(per_grid.mean(dim=["lat", "lon"], skipna=True))
    spatial_std = float(per_grid.std(dim=["lat", "lon"], skipna=True))
    return spatial_mean, spatial_std, per_grid


def save_excel_summary(summary_df, gridcell_df):
    summary_path = os.path.join(OUTPUT_DIR, "seasonal_metrics_summary.xlsx")
    gridcell_path = os.path.join(OUTPUT_DIR, "gridcell_seasonal_metrics.xlsx")

    summary_df.to_excel(summary_path, index=False)
    gridcell_df.to_excel(gridcell_path, index=False)


def plot_grouped_bar(metric_name, summary_df):
    plt.figure(figsize=(8, 6))
    seasons = ["Dry", "Wet"]
    x = np.arange(len(seasons))
    width = 0.35

    calib_vals = []
    calib_err = []
    valid_vals = []
    valid_err = []

    for season in seasons:
        row_cal = summary_df[(summary_df.Dataset == "Calibration") &
                             (summary_df.Season == season)]
        row_val = summary_df[(summary_df.Dataset == "Validation") &
                             (summary_df.Season == season)]

        calib_vals.append(row_cal[f"{metric_name}_mean"].values[0])
        calib_err.append(row_cal[f"{metric_name}_std"].values[0])
        valid_vals.append(row_val[f"{metric_name}_mean"].values[0])
        valid_err.append(row_val[f"{metric_name}_std"].values[0])

    plt.bar(x - width/2, calib_vals, width,
            yerr=calib_err, label="Calibration", capsize=5)
    plt.bar(x + width/2, valid_vals, width,
            yerr=valid_err, label="Validation", capsize=5)

    plt.xticks(x, seasons)
    plt.ylabel(metric_name)
    plt.title(f"{metric_name} Seasonal Comparison")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"bar_{metric_name}.png"), dpi=300)
    plt.close()


def plot_boxplot(metric_name, gridcell_df):
    plt.figure(figsize=(8, 6))
    sns.boxplot(
        data=gridcell_df,
        x="Group",
        y=metric_name
    )
    plt.ylabel(metric_name)
    plt.title(f"{metric_name} Spatial Distribution")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"boxplot_{metric_name}.png"), dpi=300)
    plt.close()


def scatter_plot(pm, hs, season_name, stage_name, filename):
    pm_flat = pm.values.flatten()
    hs_flat = hs.values.flatten()

    mask = np.isfinite(pm_flat) & np.isfinite(hs_flat)
    pm_flat = pm_flat[mask]
    hs_flat = hs_flat[mask]

    if len(pm_flat) > 20000:
        idx = np.random.choice(len(pm_flat), 20000, replace=False)
        pm_flat = pm_flat[idx]
        hs_flat = hs_flat[idx]

    slope, intercept, r_value, _, _ = linregress(pm_flat, hs_flat)

    plt.figure(figsize=(7, 7))
    plt.scatter(pm_flat, hs_flat, alpha=0.3)

    min_val = min(pm_flat.min(), hs_flat.min())
    max_val = max(pm_flat.max(), hs_flat.max())
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")

    x_line = np.linspace(min_val, max_val, 100)
    plt.plot(x_line, intercept + slope * x_line)

    plt.xlabel("PET_PM")
    plt.ylabel("PET_HS")
    plt.title(f"{season_name} - {stage_name}")
    plt.text(0.05, 0.95,
             f"R² = {r_value**2:.3f}",
             transform=plt.gca().transAxes,
             verticalalignment="top")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()


def spatial_map(data_array, title, filename):
    plt.figure(figsize=(6, 5))
    plt.pcolormesh(data_array.lon, data_array.lat, data_array,
                   shading="auto")
    plt.colorbar(label="RMSE")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()


# ============================
# Main Execution
# ============================

def main():

    ds = xr.open_dataset(CALIB_FILE)

    metrics = ["RMSE", "MAE", "R2"]
    summary_rows = []
    gridcell_rows = []

    for metric in metrics:
        for dataset in ["calib", "valid"]:

            var_name = f"{metric}_{dataset}"
            da = ds[var_name]

            for season_name, months in SEASONS.items():
                mean_val, std_val, per_grid = seasonal_mean_std(da, months)

                summary_rows.append({
                    "Dataset": "Calibration" if dataset == "calib" else "Validation",
                    "Season": season_name,
                    f"{metric}_mean": mean_val,
                    f"{metric}_std": std_val
                })

                for lat in ds.lat.values:
                    for lon in ds.lon.values:
                        val = per_grid.sel(lat=lat, lon=lon).values.item()
                        gridcell_rows.append({
                            "lat": lat,
                            "lon": lon,
                            "Dataset": "Calibration" if dataset == "calib" else "Validation",
                            "Season": season_name,
                            "Group": f"{season_name} {'Calibration' if dataset == 'calib' else 'Validation'}",
                            metric: val
                        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.groupby(["Dataset", "Season"]).first().reset_index()

    gridcell_df = pd.DataFrame(gridcell_rows)

    save_excel_summary(summary_df, gridcell_df)

    for metric in metrics:
        plot_grouped_bar(metric, summary_df)
        plot_boxplot(metric, gridcell_df)

    # ============================
    # Scatter Plots
    # ============================

    ds_pm = xr.open_dataset(ERA5_FILE)
    ds_hs = xr.open_dataset(HS_FILE)
    ds_hs_cal = xr.open_dataset(HS_CALIB_FILE)

    pm = ds_pm[list(ds_pm.data_vars)[0]]
    hs = ds_hs[list(ds_hs.data_vars)[0]]
    hs_cal = ds_hs_cal[list(ds_hs_cal.data_vars)[0]]

    for season_name, months in SEASONS.items():

        pm_season = pm.sel(time=pm["time.month"].isin(months))
        hs_season = hs.sel(time=hs["time.month"].isin(months))
        hs_cal_season = hs_cal.sel(time=hs_cal["time.month"].isin(months))

        scatter_plot(pm_season, hs_season,
                     season_name, "Before Calibration",
                     f"scatter_{season_name.lower()}_before.png")

        scatter_plot(pm_season, hs_cal_season,
                     season_name, "After Calibration",
                     f"scatter_{season_name.lower()}_after.png")

    # ============================
    # Spatial Maps
    # ============================

    rmse_cal_mean = ds["RMSE_calib"].mean(dim="month", skipna=True)
    rmse_val_mean = ds["RMSE_valid"].mean(dim="month", skipna=True)

    spatial_map(rmse_cal_mean,
                "Mean Annual RMSE - Calibration",
                "map_RMSE_calib.png")

    spatial_map(rmse_val_mean,
                "Mean Annual RMSE - Validation",
                "map_RMSE_valid.png")


if __name__ == "__main__":
    main()
