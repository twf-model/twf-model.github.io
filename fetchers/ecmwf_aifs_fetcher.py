from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
from ecmwf.opendata import Client

from .base_fetcher import BaseFetcher, ModelFieldData
from .ecmwf_ifs_fetcher import (
    G_ACCEL,
    _read_ecmwf_grib_field,
    _read_ecmwf_grib_field_with_units,
    _read_ecmwf_wind10m,
    _tp_to_mm,
)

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
        t500_file = cache_dir / f"aifs_t500_f{lead_hour:03d}.grib2"
        t2m_file = cache_dir / f"aifs_t2m_f{lead_hour:03d}.grib2"

        client = Client(source="ecmwf", model="aifs-single", resol="0p25")

        self._download_if_missing(
            client,
            {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "param": "msl"},
            sfc_file,
        )
        self._download_if_missing(
            client,
            {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "levtype": "pl", "levelist": 500, "param": "z"},
            z500_file,
        )
        self._download_if_missing(
            client,
            {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "levtype": "pl", "levelist": 850, "param": "t"},
            t850_file,
        )

        # Optional T500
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
            logger.debug("[AIFS] T500 optional fetch skipped: %s", exc)

        lat, lon, msl_raw, _ = _read_ecmwf_grib_field(
            sfc_file, {"typeOfLevel": "meanSea"}, ("msl", "prmsl")
        )
        _, _, z_raw, z_var = _read_ecmwf_grib_field(
            z500_file, {"typeOfLevel": "isobaricInhPa", "level": 500}, ("z", "gh")
        )
        _, _, t_raw, _ = _read_ecmwf_grib_field(
            t850_file, {"typeOfLevel": "isobaricInhPa", "level": 850}, ("t",)
        )

        # Optional 2m surface temperature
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
            logger.debug("[AIFS] T2m optional fetch skipped: %s", exc)

        # Optional 10m wind components (10u + 10v in a single GRIB2 fetch)
        u10, v10 = None, None
        try:
            wind_file = cache_dir / f"aifs_wind10m_f{lead_hour:03d}.grib2"
            self._download_if_missing(
                client,
                {"date": date_str, "time": run_hour, "step": lead_hour, "type": "fc", "param": ["10u", "10v"]},
                wind_file,
            )
            u10, v10 = _read_ecmwf_wind10m(wind_file)
        except Exception as exc:
            logger.debug("[AIFS] 10m wind optional fetch skipped: %s", exc)

        # Optional 6h accumulated precipitation
        precip6h = None
        if lead_hour == 0:
            precip6h = np.zeros_like(msl_raw, dtype=np.float32)
        elif lead_hour >= 6:
            try:
                tp_cur_file = cache_dir / f"aifs_tp_f{lead_hour:03d}.grib2"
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
                    tp_prev_file = cache_dir / f"aifs_tp_f{prev_h:03d}.grib2"
                    self._download_if_missing(
                        client,
                        {"date": date_str, "time": run_hour, "step": prev_h, "type": "fc", "param": "tp"},
                        tp_prev_file,
                    )
                    _, _, tp_prev_raw, _, u_prev = _read_ecmwf_grib_field_with_units(tp_prev_file, {}, ("tp",))
                    tp_prev_mm = _tp_to_mm(tp_prev_raw, u_prev)
                    precip6h = np.maximum(tp_cur_mm - tp_prev_mm, 0.0).astype(np.float32)
            except Exception as exc:
                logger.debug("[AIFS] 6h precip optional fetch skipped: %s", exc)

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
            source_info=f"ecmwf-opendata aifs-single {date_str} {run_hour:02d}Z +{lead_hour}h",
        )
