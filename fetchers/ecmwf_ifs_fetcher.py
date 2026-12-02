from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Tuple

import cfgrib
import numpy as np
from ecmwf.opendata import Client

from .base_fetcher import BaseFetcher, ECCODES_LOCK, ModelFieldData

logger = logging.getLogger(__name__)

G_ACCEL = 9.80665


def _read_ecmwf_grib_field_with_units(
    grib_path: Path,
    filter_keys: dict,
    expected_vars: Tuple[str, ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    """Read a single 2D field and its GRIB units string from an ECMWF GRIB2 file."""
    with ECCODES_LOCK:
        for use_filter in (True, False):
            bkwargs = {"indexpath": ""}
            if use_filter and filter_keys:
                bkwargs["filter_by_keys"] = filter_keys
            datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs=bkwargs)
            for ds in datasets:
                try:
                    for var_name in expected_vars:
                        if var_name in ds.data_vars:
                            da = ds[var_name]
                            lat = ds["latitude"].values.copy()
                            lon = ds["longitude"].values.copy()
                            vals = np.squeeze(da.values).astype(np.float32).copy()
                            units = str(da.attrs.get("units", ""))
                            return lat, lon, vals, var_name, units
                finally:
                    ds.close()

    raise KeyError(f"Variables {expected_vars} not found in {grib_path}")


def _read_ecmwf_grib_field(
    grib_path: Path,
    filter_keys: dict,
    expected_vars: Tuple[str, ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    lat, lon, vals, var_name, _ = _read_ecmwf_grib_field_with_units(
        grib_path, filter_keys, expected_vars
    )
    return lat, lon, vals, var_name


def _read_ecmwf_wind10m(grib_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read both 10m U and V wind components (m/s) from a combined ECMWF GRIB2 file."""
    u10 = None
    v10 = None
    with ECCODES_LOCK:
        datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})
        for ds in datasets:
            try:
                for u_name in ("u10", "10u", "u"):
                    if u_name in ds.data_vars and u10 is None:
                        u10 = np.squeeze(ds[u_name].values).astype(np.float32).copy()
                for v_name in ("v10", "10v", "v"):
                    if v_name in ds.data_vars and v10 is None:
                        v10 = np.squeeze(ds[v_name].values).astype(np.float32).copy()
            finally:
                ds.close()
    if u10 is None or v10 is None:
        raise KeyError(f"10m U/V wind not found in {grib_path}")
    return u10, v10


def _tp_to_mm(vals: np.ndarray, units: str) -> np.ndarray:
    u = units.strip().lower()
    if u in ("m", "m of water equivalent", "meter", "meters"):
        return vals * 1000.0
    if "kg" in u or "mm" in u:
        return vals
    # Fallback heuristic: accumulated global max in meters is typically < 1.5, in mm is > 10
    p99 = float(np.nanpercentile(vals, 99.5))
    return vals * 1000.0 if p99 < 1.5 else vals


class ECMWFIFSFetcher(BaseFetcher):
    """Fetcher for ECMWF IFS Open Data (0.25 deg GRIB2 via ecmwf-opendata)."""

    model_id = "ecmwf_ifs"
    label = "IFS"

    def _download_if_missing(self, client: Client, request: dict, target: Path) -> Path:
        if target.exists() and target.stat().st_size > 10_000:
            return target
        tmp_target = target.with_suffix(".grib2.part")
        if tmp_target.exists():
            tmp_target.unlink()
        client.retrieve(request=request, target=str(tmp_target))
        tmp_target.replace(target)
        return target

    def fetch(self, run_time: datetime, lead_hour: int) -> ModelFieldData:
        cache_dir = self.run_cache_dir(run_time)
        date_str = run_time.strftime("%Y%m%d")
        run_hour = run_time.hour

        sfc_file = cache_dir / f"ifs_msl_f{lead_hour:03d}.grib2"
        z500_file = cache_dir / f"ifs_z500_f{lead_hour:03d}.grib2"
        t850_file = cache_dir / f"ifs_t850_f{lead_hour:03d}.grib2"
        t500_file = cache_dir / f"ifs_t500_f{lead_hour:03d}.grib2"
        t2m_file = cache_dir / f"ifs_t2m_f{lead_hour:03d}.grib2"

        client = Client(source="ecmwf", model="ifs", resol="0p25")

        # 1. MSLP
        self._download_if_missing(
            client,
            {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "param": "msl"},
            sfc_file,
        )

        # 2. 500 hPa geopotential height
        try:
            self._download_if_missing(
                client,
                {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "levtype": "pl", "levelist": 500, "param": "gh"},
                z500_file,
            )
        except Exception:
            self._download_if_missing(
                client,
                {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "levtype": "pl", "levelist": 500, "param": "z"},
                z500_file,
            )

        # 3. 850 hPa temperature
        self._download_if_missing(
            client,
            {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "levtype": "pl", "levelist": 850, "param": "t"},
            t850_file,
        )

        # 4. Optional 500 hPa temperature
        t500 = None
        try:
            self._download_if_missing(
                client,
                {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "levtype": "pl", "levelist": 500, "param": "t"},
                t500_file,
            )
            _, _, t5_raw, _ = _read_ecmwf_grib_field(
                t500_file, {"typeOfLevel": "isobaricInhPa", "level": 500}, ("t",)
            )
            t500 = t5_raw - 273.15 if float(np.nanmedian(t5_raw)) > 100.0 else t5_raw
        except Exception as exc:
            logger.debug("[IFS] T500 optional fetch skipped: %s", exc)

        lat, lon, msl_raw, _ = _read_ecmwf_grib_field(
            sfc_file, {"typeOfLevel": "meanSea"}, ("msl", "prmsl")
        )
        _, _, z_raw, z_var = _read_ecmwf_grib_field(
            z500_file, {"typeOfLevel": "isobaricInhPa", "level": 500}, ("gh", "z")
        )
        _, _, t_raw, _ = _read_ecmwf_grib_field(
            t850_file, {"typeOfLevel": "isobaricInhPa", "level": 850}, ("t",)
        )

        # 4b. Optional 2m surface temperature (for realistic snow-risk determination)
        t2m = None
        try:
            self._download_if_missing(
                client,
                {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "param": "2t"},
                t2m_file,
            )
            _, _, t2_raw, _ = _read_ecmwf_grib_field(t2m_file, {}, ("t2m", "2t", "t"))
            t2m = t2_raw - 273.15 if float(np.nanmedian(t2_raw)) > 100.0 else t2_raw
        except Exception as exc:
            logger.debug("[IFS] T2m optional fetch skipped: %s", exc)

        # 4c. Optional 10m wind components (10u + 10v in a single GRIB2 fetch)
        u10, v10 = None, None
        try:
            wind_file = cache_dir / f"ifs_wind10m_f{lead_hour:03d}.grib2"
            self._download_if_missing(
                client,
                {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "param": ["10u", "10v"]},
                wind_file,
            )
            u10, v10 = _read_ecmwf_wind10m(wind_file)
        except Exception as exc:
            logger.debug("[IFS] 10m wind optional fetch skipped: %s", exc)

        # 5. Optional 6h accumulated precipitation (tp(h) - tp(h-6))
        precip6h = None
        if lead_hour == 0:
            precip6h = np.zeros_like(msl_raw, dtype=np.float32)
        elif lead_hour >= 6:
            try:
                tp_cur_file = cache_dir / f"ifs_tp_f{lead_hour:03d}.grib2"
                self._download_if_missing(
                    client,
                    {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "param": "tp"},
                    tp_cur_file,
                )
                _, _, tp_cur_raw, _, u_cur = _read_ecmwf_grib_field_with_units(tp_cur_file, {}, ("tp",))
                tp_cur_mm = _tp_to_mm(tp_cur_raw, u_cur)

                prev_h = lead_hour - 6
                if prev_h == 0:
                    precip6h = np.maximum(tp_cur_mm, 0.0).astype(np.float32)
                else:
                    tp_prev_file = cache_dir / f"ifs_tp_f{prev_h:03d}.grib2"
                    self._download_if_missing(
                        client,
                        {"date": date_str, "time": run_hour, "step": prev_h, "type": "fc", "param": "tp"},
                        tp_prev_file,
                    )
                    _, _, tp_prev_raw, _, u_prev = _read_ecmwf_grib_field_with_units(tp_prev_file, {}, ("tp",))
                    tp_prev_mm = _tp_to_mm(tp_prev_raw, u_prev)
                    precip6h = np.maximum(tp_cur_mm - tp_prev_mm, 0.0).astype(np.float32)
            except Exception as exc:
                logger.debug("[IFS] 6h precip optional fetch skipped: %s", exc)

        if z_var == "z" or float(np.nanmedian(z_raw)) > 15000.0:
            z500 = z_raw / G_ACCEL / 10.0
        elif float(np.nanmedian(z_raw)) > 1000.0:
            z500 = z_raw / 10.0
        else:
            z500 = z_raw

        mslp = msl_raw / 100.0 if float(np.nanmedian(msl_raw)) > 2000.0 else msl_raw
        t850 = t_raw - 273.15 if float(np.nanmedian(t_raw)) > 100.0 else t_raw

        lat, lon, z500, mslp, t850, t500, t2m, precip6h, u10, v10 = self.standardize_lat_lon(
            lat, lon, z500, mslp, t850, t500, t2m, precip6h, u10, v10
        )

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
            t2m=t2m,
            precip6h=precip6h,
            u10=u10,
            v10=v10,
            source_info=f"ecmwf-opendata ifs {date_str} {run_hour:02d}Z +{lead_hour}h",
        )
