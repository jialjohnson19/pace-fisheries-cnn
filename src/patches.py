"""
Patch utilities shared by the notebooks and the interface:
find the PACE composite for a date, extract a 9 x 9 patch around a
location, simulate multispectral bands, and preprocess for the model.
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

PATCH = 9
HALF = PATCH // 2

# Approximate VIIRS ocean-color bands: (center nm, full width nm)
VIIRS_BANDS = [(410, 20), (443, 20), (486, 20), (551, 20), (671, 20)]


def composite_index(pace_dir):
    """Table of PACE composites in a folder with their start/end dates,
    parsed from filenames like PACE_OCI.20240601_20240608.L3m.8D...nc"""
    rows = []
    for p in sorted(Path(pace_dir).glob("*.nc")):
        m = re.search(r"\.(\d{8})_(\d{8})\.", p.name)
        if m:
            rows.append({"path": p,
                         "start": pd.to_datetime(m.group(1)),
                         "end": pd.to_datetime(m.group(2))})
    return pd.DataFrame(rows)


def find_composite(comps, date):
    """Path of the composite whose date range contains `date`, or None."""
    date = pd.to_datetime(date).normalize()
    hit = comps[(comps["start"] <= date) & (comps["end"] >= date)]
    return hit["path"].iloc[0] if len(hit) else None


def extract_patch(nc_path, lat, lon):
    """Cut a 9 x 9 Rrs window centered on (lat, lon) from a cropped composite.
    Returns a dict with the patch (wavelength, 9, 9), wavelengths, the grid
    cell actually used, and the full 555 nm image for a location map."""
    with xr.open_dataset(nc_path) as ds:
        ds = ds[["Rrs"]].load()
    full555 = ds["Rrs"].sel(wavelength=555, method="nearest")

    # Pad with NaN so locations near the edge still get a full window
    padded = ds.pad(lat=HALF, lon=HALF, constant_values=np.nan)
    lats, lons = padded["lat"].values, padded["lon"].values
    yi = int(np.nanargmin(np.abs(lats - lat)))
    xi = int(np.nanargmin(np.abs(lons - lon)))

    win = (padded["Rrs"]
           .isel(lat=slice(yi - HALF, yi + HALF + 1), lon=slice(xi - HALF, xi + HALF + 1))
           .transpose("wavelength", "lat", "lon"))
    return {"rrs": win.values.astype("float32"),
            "wavelengths": ds["wavelength"].values,
            "lat": float(lats[yi]), "lon": float(lons[xi]),
            "full555": full555}


def to_multispectral(rrs, wavelengths, bands=VIIRS_BANDS):
    """Average hyperspectral Rrs (wavelength, H, W) within each VIIRS band window.
    NaN-aware, matching the xarray mean used when building the dataset."""
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)   # all-NaN pixels
        for center, width in bands:
            sel = (wavelengths >= center - width / 2) & (wavelengths <= center + width / 2)
            out.append(np.nanmean(rrs[sel], axis=0))
    return np.stack(out).astype("float32")


def preprocess(raw, band_mean, band_std):
    """Normalize one patch (bands, 9, 9) with saved statistics, fill NaNs,
    and append the validity mask. Returns (model input (1, C+1, 9, 9), valid fraction)."""
    raw = np.asarray(raw, dtype="float32")
    mask = np.isfinite(raw).all(axis=0).astype("float32")
    mu = np.asarray(band_mean, dtype="float32")[:, None, None]
    sd = np.asarray(band_std, dtype="float32")[:, None, None]
    x = np.nan_to_num((raw - mu) / sd, nan=0.0)
    x = np.concatenate([x, mask[None]], axis=0)[None].astype("float32")
    return x, float(mask.mean())