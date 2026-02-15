import xarray as xr
from pathlib import Path

# ===============================
# USER SETTINGS
# ===============================
INPUT_DIR  = Path(".")
OUTPUT_DIR = Path("BD_subset")
OUTPUT_DIR.mkdir(exist_ok=True)

LAT_MIN, LAT_MAX = 20.5, 27.0
LON_MIN, LON_MAX = 88.0, 92.8

VALID_VARS = ["pr", "tasmin", "tasmax"]

# ===============================
# LOOP THROUGH FILES
# ===============================
for nc_file in sorted(INPUT_DIR.glob("*.nc")):
    print(f"\n🔍 Inspecting: {nc_file.name}")

    try:
        ds = xr.open_dataset(nc_file)
    except Exception as e:
        print(f"❌ Cannot open → skipped ({e})")
        continue

    # Detect variable INSIDE file
    found_var = None
    for v in VALID_VARS:
        if v in ds.data_vars:
            found_var = v
            break

    if found_var is None:
        print("⏭ No pr / tasmin / tasmax found — skipped")
        ds.close()
        continue

    print(f"✅ Detected variable: {found_var}")

    # -------------------------------
    # Bangladesh cookie cutter
    # -------------------------------
    ds_bd = ds.sel(
        lat=slice(LAT_MIN, LAT_MAX),
        lon=slice(LON_MIN, LON_MAX)
    )

    # -------------------------------
    # SAFE FillValue handling
    # -------------------------------
    fill_value = ds[found_var].attrs.get(
        "_FillValue",
        ds[found_var].attrs.get("missing_value", None)
    )

    encoding = {
        found_var: {
            "zlib": True,
            "complevel": 4
        }
    }

    if fill_value is not None:
        encoding[found_var]["_FillValue"] = fill_value

    # -------------------------------
    # Write output
    # -------------------------------
    out_name = f"{found_var}_bd_{nc_file.stem}.nc"
    out_path = OUTPUT_DIR / out_name

    ds_bd.to_netcdf(
        out_path,
        format="NETCDF4",
        encoding=encoding
    )

    ds.close()
    ds_bd.close()

    print(f"💾 Written → {out_path.name}")

print("\n🎯 DONE: All CORDEX files subset for Bangladesh.")
