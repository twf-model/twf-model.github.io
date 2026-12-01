from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import requests

from .base_fetcher import BaseFetcher, ModelFieldData
from .gfs_fetcher import _read_gfs_single_grib

logger = logging.getLogger(__name__)

MSC_DAY_ROOTS = [
    "https://dd.weather.gc.ca/today/model_gdps/15km",
    "https://dd.weather.gc.ca/yesterday/model_gdps/15km",
]


class GEMGDPSFetcher(BaseFetcher):
    """Fetcher for CMC GEM / GDPS 15km (MSC Datamart dd.weather.gc.ca, GRIB2, 0-240h)."""

    model_id = "gem_gdps"
    label = "GEM"

    def _download_file(self, session: requests.Session, url: str, target: Path) -> Path:
        if target.exists() and target.stat().st_size > 10_000:
            return target
        resp = session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        tmp = target.with_suffix(".grib2.part")
        tmp.write_bytes(resp.content)
        tmp.replace(target)
        return target

    def fetch(self, run_time: datetime, lead_hour: int) -> ModelFieldData:
        cache_dir = self.run_cache_dir(run_time)
        run_tag = run_time.strftime("%Y%m%dT%HZ")
        hh = f"{run_time.hour:02d}"
        fff = f"{lead_hour:03d}"

        z500_file = cache_dir / f"gem_z500_f{fff}.grib2"
        mslp_file = cache_dir / f"gem_mslp_f{fff}.grib2"
        t850_file = cache_dir / f"gem_t850_f{fff}.grib2"

        if not (z500_file.exists() and mslp_file.exists() and t850_file.exists()):
            session = requests.Session()
            last_err: Optional[Exception] = None
            downloaded = False

            z_name = f"{run_tag}_MSC_GDPS_GeopotentialHeight_IsbL-0500_LatLon0.15_PT{fff}H.grib2"
            p_name = f"{run_tag}_MSC_GDPS_Pressure_MSL_LatLon0.15_PT{fff}H.grib2"
            t_name = f"{run_tag}_MSC_GDPS_AirTemp_IsbL-0850_LatLon0.15_PT{fff}H.grib2"

            for root in MSC_DAY_ROOTS:
                base_dir = f"{root}/{hh}/{fff}"
                try:
                    self._download_file(session, f"{base_dir}/{z_name}", z500_file)
                    self._download_file(session, f"{base_dir}/{p_name}", mslp_file)
                    self._download_file(session, f"{base_dir}/{t_name}", t850_file)
                    downloaded = True
                    break
                except Exception as exc:
                    last_err = exc
                    logger.debug("[GEM] Root %s failed: %s", root, exc)

            if not downloaded:
                raise RuntimeError(f"MSC Datamart GDPS failed for {run_tag} +{lead_hour}h: {last_err}")

        lat, lon, z_raw = _read_gfs_single_grib(z500_file, ("gh", "z"))
        _, _, p_raw = _read_gfs_single_grib(mslp_file, ("prmsl", "msl"))
        _, _, t_raw = _read_gfs_single_grib(t850_file, ("t",))

        z500 = z_raw / 9.80665 / 10.0 if float(np.nanmedian(z_raw)) > 15000.0 else (
            z_raw / 10.0 if float(np.nanmedian(z_raw)) > 1000.0 else z_raw
        )
        mslp = p_raw / 100.0 if float(np.nanmedian(p_raw)) > 2000.0 else p_raw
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
            source_info=f"CMC GEM/GDPS 15km {run_tag} +{lead_hour}h",
        )
