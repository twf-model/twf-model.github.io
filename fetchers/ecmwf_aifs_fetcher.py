from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
from ecmwf.opendata import Client

from .base_fetcher import BaseFetcher, ModelFieldData
from .ecmwf_ifs_fetcher import G_ACCEL, _read_ecmwf_grib_field

logger = logging.getLogger(__name__)


class ECMWFAIFSFetcher(BaseFetcher):
    """Fetcher for ECMWF AIFS (AI Forecasting System, aifs-single 0.25 deg GRIB2)."""

    model_id = "ecmwf_aifs"
    label = "AIFS"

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

        sfc_file = cache_dir / f"aifs_msl_f{lead_hour:03d}.grib2"
        z500_file = cache_dir / f"aifs_z500_f{lead_hour:03d}.grib2"
        t850_file = cache_dir / f"aifs_t850_f{lead_hour:03d}.grib2"

        client = Client(source="ecmwf", model="aifs-single", resol="0p25")

        # 1. MSLP
        self._download_if_missing(
            client,
            {
                "date": date_str,
                "time": run_hour,
                "step": lead_hour,
                "type": "fc",
                "param": "msl",
            },
            sfc_file,
        )

        # 2. 500 hPa geopotential (AIFS publishes 'z' in m^2/s^2)
        self._download_if_missing(
            client,
            {
                "date": date_str,
                "time": run_hour,
                "step": lead_hour,
                "type": "fc",
                "levtype": "pl",
                "levelist": 500,
                "param": "z",
            },
            z500_file,
        )

        # 3. 850 hPa temperature
        self._download_if_missing(
            client,
            {
                "date": date_str,
                "time": run_hour,
                "step": lead_hour,
                "type": "fc",
                "levtype": "pl",
                "levelist": 850,
                "param": "t",
            },
            t850_file,
        )

        lat, lon, msl_raw, _ = _read_ecmwf_grib_field(
            sfc_file, {"typeOfLevel": "meanSea"}, ("msl", "prmsl")
        )
        _, _, z_raw, z_var = _read_ecmwf_grib_field(
            z500_file, {"typeOfLevel": "isobaricInhPa", "level": 500}, ("z", "gh")
        )
        _, _, t_raw, _ = _read_ecmwf_grib_field(
            t850_file, {"typeOfLevel": "isobaricInhPa", "level": 850}, ("t",)
        )

        # ECMWF 'z' -> z / 9.80665 / 10 -> dam
        if z_var == "z" or float(np.nanmedian(z_raw)) > 15000.0:
            z500 = z_raw / G_ACCEL / 10.0
        elif float(np.nanmedian(z_raw)) > 1000.0:
            z500 = z_raw / 10.0
        else:
            z500 = z_raw

        mslp = msl_raw / 100.0 if float(np.nanmedian(msl_raw)) > 2000.0 else msl_raw
        t850 = t_raw - 273.15 if float(np.nanmedian(t_raw)) > 100.0 else t_raw

        lat, lon, z500, mslp, t850 = self.standardize_lat_lon(lat, lon, z500, mslp, t850)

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
            source_info=f"ecmwf-opendata aifs-single {date_str} {run_hour:02d}Z +{lead_hour}h",
        )
