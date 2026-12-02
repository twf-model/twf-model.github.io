from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Tuple

import numpy as np
import requests
import xarray as xr

from .base_fetcher import BaseFetcher, ECCODES_LOCK, ModelFieldData

logger = logging.getLogger(__name__)

UKMO_S3_HTTPS = "https://met-office-atmospheric-model-data.s3.amazonaws.com/global-deterministic-10km"


def _extract_ukmo_2d(
    nc_path: Path,
    target_pressure_hpa: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open a UKMO Global 10km NetCDF file safely under lock and return (lat, lon, 2d_field)."""
    with ECCODES_LOCK:
        ds = xr.open_dataset(str(nc_path), engine="netcdf4")
        try:
            # Find primary data variable (ignore bounds/crs helper vars)
            data_var = None
            for name, da in ds.data_vars.items():
                if "bnds" in name.lower() or "bounds" in name.lower() or "crs" in name.lower():
                    continue
                if da.ndim >= 2:
                    data_var = da
                    break
            if data_var is None:
                raise KeyError(f"No 2D/3D meteorological variable found in {nc_path.name}")

            # Select pressure level if requested
            if target_pressure_hpa is not None:
                p_dim = None
                for d in data_var.dims:
                    if "pressure" in d.lower() or "level" in d.lower():
                        p_dim = d
                        break
                if p_dim is None:
                    raise KeyError(f"No pressure dimension in {nc_path.name}: dims={data_var.dims}")

                p_vals = np.asarray(ds[p_dim].values, dtype=np.float64)
                # UKMO NetCDF pressure is typically in Pa (50000, 85000) or hPa (500, 850)
                target_val = target_pressure_hpa * 100.0 if np.nanmax(p_vals) > 2000.0 else target_pressure_hpa
                idx = int(np.argmin(np.abs(p_vals - target_val)))
                if abs(p_vals[idx] - target_val) > (500.0 if np.nanmax(p_vals) > 2000.0 else 5.0):
                    raise ValueError(f"Pressure level {target_pressure_hpa} hPa not in {nc_path.name}")
                data_var = data_var.isel({p_dim: idx})

            # Squeeze any remaining singleton dims (e.g., time)
            data_var = data_var.squeeze(drop=True)

            lat_name = next((c for c in data_var.coords if "lat" in c.lower()), None)
            lon_name = next((c for c in data_var.coords if "lon" in c.lower()), None)
            if lat_name is None or lon_name is None:
                raise KeyError(f"Missing lat/lon coords in {nc_path.name}")

            lat = np.asarray(data_var[lat_name].values, dtype=np.float64).copy()
            lon = np.asarray(data_var[lon_name].values, dtype=np.float64).copy()
            vals = np.asarray(data_var.values, dtype=np.float32).copy()
            return lat, lon, vals
        finally:
            ds.close()


class UKMOGlobalFetcher(BaseFetcher):
    """Fetcher for Met Office UKMO Global 10km (AWS S3 NetCDF, 0-168h)."""

    model_id = "ukmo_global"
    label = "UKMO"

    def _download_nc(self, session: requests.Session, url: str, target: Path) -> Path:
        if target.exists() and target.stat().st_size > 100_000:
            return target
        resp = session.get(url, timeout=self.timeout, stream=True)
        resp.raise_for_status()
        tmp = target.with_suffix(".nc.part")
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
        tmp.replace(target)
        return target

    def fetch(self, run_time: datetime, lead_hour: int) -> ModelFieldData:
        cache_dir = self.run_cache_dir(run_time)
        run_iso = run_time.strftime("%Y%m%dT%H00Z")
        valid_iso = (run_time + timedelta(hours=lead_hour)).strftime("%Y%m%dT%H00Z")
        pt_str = f"PT{lead_hour:04d}H00M"

        z500_file = cache_dir / f"ukmo_z500_f{lead_hour:03d}.nc"
        mslp_file = cache_dir / f"ukmo_mslp_f{lead_hour:03d}.nc"
        t850_file = cache_dir / f"ukmo_t850_f{lead_hour:03d}.nc"

        base_prefix = f"{UKMO_S3_HTTPS}/{run_iso}/{valid_iso}-{pt_str}"
        session = requests.Session()

        self._download_nc(session, f"{base_prefix}-geopotential_height_on_pressure_levels.nc", z500_file)
        self._download_nc(session, f"{base_prefix}-pressure_at_mean_sea_level.nc", mslp_file)
        self._download_nc(session, f"{base_prefix}-temperature_on_pressure_levels.nc", t850_file)

        lat, lon, z_raw = _extract_ukmo_2d(z500_file, target_pressure_hpa=500.0)
        _, _, p_raw = _extract_ukmo_2d(mslp_file, target_pressure_hpa=None)
        _, _, t_raw = _extract_ukmo_2d(t850_file, target_pressure_hpa=850.0)
        t500 = None
        try:
            _, _, t5_raw = _extract_ukmo_2d(t850_file, target_pressure_hpa=500.0)
            t500 = t5_raw - 273.15 if float(np.nanmedian(t5_raw)) > 100.0 else t5_raw
        except Exception as exc:
            logger.debug("[UKMO] T500 extraction skipped: %s", exc)

        # Units: geopotential_height (m) -> /10 -> dam; MSLP (Pa) -> /100 -> hPa; T (K) -> -273.15 -> C
        z500 = z_raw / 9.80665 / 10.0 if float(np.nanmedian(z_raw)) > 15000.0 else (
            z_raw / 10.0 if float(np.nanmedian(z_raw)) > 1000.0 else z_raw
        )
        mslp = p_raw / 100.0 if float(np.nanmedian(p_raw)) > 2000.0 else p_raw
        t850 = t_raw - 273.15 if float(np.nanmedian(t_raw)) > 100.0 else t_raw

        lat, lon, z500, mslp, t850, t500 = self.standardize_lat_lon(lat, lon, z500, mslp, t850, t500)

        # Subset to buffered target domain for fast regridding
        buf = 2.0
        lat_min = float(self.grid_config["lat_min"])
        lat_max = float(self.grid_config["lat_max"])
        lon_min = float(self.grid_config["lon_min"])
        lon_max = float(self.grid_config["lon_max"])
        lat_mask = (lat >= lat_min - buf) & (lat <= lat_max + buf)
        if lon_min <= -179.0 and lon_max >= 179.0:
            lon_mask = np.ones(len(lon), dtype=bool)
        else:
            lon_mask = (lon >= lon_min - buf) & (lon <= lon_max + buf)
        lat = lat[lat_mask]
        lon = lon[lon_mask]
        z500 = z500[np.ix_(lat_mask, lon_mask)]
        mslp = mslp[np.ix_(lat_mask, lon_mask)]
        t850 = t850[np.ix_(lat_mask, lon_mask)]
        if t500 is not None:
            t500 = t500[np.ix_(lat_mask, lon_mask)]

        return ModelFieldData(
            model_id=self.model_id,
            label=self.label,
            run_time=run_time,
            lead_hour=lead_hour,
            lat=lat,
            lon=lon,
            z500=z500,
            mslp=mslp,
            t850=t850,
            t500=t500,
            precip6h=None,
            source_info=f"UKMO Global 10km S3 {run_iso} +{lead_hour}h",
        )
