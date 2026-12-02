from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import requests

from .base_fetcher import BaseFetcher, ModelFieldData, download_file_with_deadline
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

    def _download_file(
        self, session: requests.Session, url: str, target: Path, max_seconds: float = 16.0
    ) -> Path:
        if target.exists() and target.stat().st_size > 10_000:
            return target
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                return download_file_with_deadline(
                    session,
                    url,
                    target,
                    max_seconds=min(float(self.timeout), max_seconds),
                    connect_timeout=5.0,
                    read_timeout=10.0,
                )
            except Exception as exc:
                last_exc = exc
                if attempt == 0 and not isinstance(exc, requests.HTTPError):
                    continue
                break
        raise last_exc  # type: ignore[misc]

    def fetch(self, run_time: datetime, lead_hour: int) -> ModelFieldData:
        cache_dir = self.run_cache_dir(run_time)
        run_tag = run_time.strftime("%Y%m%dT%HZ")
        hh = f"{run_time.hour:02d}"
        fff = f"{lead_hour:03d}"

        z500_file = cache_dir / f"gem_z500_f{fff}.grib2"
        mslp_file = cache_dir / f"gem_mslp_f{fff}.grib2"
        t850_file = cache_dir / f"gem_t850_f{fff}.grib2"
        t500_file = cache_dir / f"gem_t500_f{fff}.grib2"
        p6h_file = cache_dir / f"gem_p6h_f{fff}.grib2"

        need_download = not (
            z500_file.exists()
            and mslp_file.exists()
            and t850_file.exists()
            and t500_file.exists()
            and (lead_hour < 6 or p6h_file.exists())
        )
        if need_download:
            session = requests.Session()
            last_err: Optional[Exception] = None
            downloaded = False

            z_name = f"{run_tag}_MSC_GDPS_GeopotentialHeight_IsbL-0500_LatLon0.15_PT{fff}H.grib2"
            p_name = f"{run_tag}_MSC_GDPS_Pressure_MSL_LatLon0.15_PT{fff}H.grib2"
            t_name = f"{run_tag}_MSC_GDPS_AirTemp_IsbL-0850_LatLon0.15_PT{fff}H.grib2"
            t5_name = f"{run_tag}_MSC_GDPS_AirTemp_IsbL-0500_LatLon0.15_PT{fff}H.grib2"
            p6_name = f"{run_tag}_MSC_GDPS_Precip-Accum6h_Sfc_LatLon0.15_PT{fff}H.grib2"

            for root in MSC_DAY_ROOTS:
                base_dir = f"{root}/{hh}/{fff}"
                try:
                    self._download_file(session, f"{base_dir}/{z_name}", z500_file)
                    self._download_file(session, f"{base_dir}/{p_name}", mslp_file)
                    self._download_file(session, f"{base_dir}/{t_name}", t850_file)
                    try:
                        self._download_file(session, f"{base_dir}/{t5_name}", t500_file)
                    except Exception:
                        pass
                    if lead_hour >= 6:
                        try:
                            self._download_file(session, f"{base_dir}/{p6_name}", p6h_file)
                        except Exception:
                            pass
                    downloaded = True
                    break
                except requests.HTTPError as exc:
                    last_err = exc
                    logger.debug("[GEM] Root %s HTTP error: %s", root, exc)
                except Exception as exc:
                    # Network/connect timeout on dd.weather.gc.ca: don't waste time retrying yesterday on same host
                    last_err = exc
                    logger.debug("[GEM] Root %s network error (stopping fallback): %s", root, exc)
                    break

            if not downloaded:
                raise RuntimeError(f"MSC Datamart GDPS failed for {run_tag} +{lead_hour}h: {last_err}")

        lat, lon, z_raw = _read_gfs_single_grib(z500_file, ("gh", "z"))
        _, _, p_raw = _read_gfs_single_grib(mslp_file, ("prmsl", "msl"))
        _, _, t_raw = _read_gfs_single_grib(t850_file, ("t",))

        t500 = None
        if t500_file.exists():
            try:
                _, _, t5_raw = _read_gfs_single_grib(t500_file, ("t",))
                t500 = t5_raw - 273.15 if float(np.nanmedian(t5_raw)) > 100.0 else t5_raw
            except Exception as exc:
                logger.debug("[GEM] T500 read skipped: %s", exc)

        precip6h = None
        if lead_hour == 0:
            precip6h = np.zeros_like(p_raw, dtype=np.float32)
        elif p6h_file.exists():
            try:
                _, _, p6_raw = _read_gfs_single_grib(p6h_file, ("tp", "apcp"))
                precip6h = np.maximum(p6_raw, 0.0).astype(np.float32)
            except Exception as exc:
                logger.debug("[GEM] Precip-Accum6h read skipped: %s", exc)

        z500 = z_raw / 9.80665 / 10.0 if float(np.nanmedian(z_raw)) > 15000.0 else (
            z_raw / 10.0 if float(np.nanmedian(z_raw)) > 1000.0 else z_raw
        )
        mslp = p_raw / 100.0 if float(np.nanmedian(p_raw)) > 2000.0 else p_raw
        t850 = t_raw - 273.15 if float(np.nanmedian(t_raw)) > 100.0 else t_raw

        lat, lon, z500, mslp, t850, t500, precip6h = self.standardize_lat_lon(
            lat, lon, z500, mslp, t850, t500, precip6h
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
            precip6h=precip6h,
            source_info=f"CMC GEM/GDPS 15km {run_tag} +{lead_hour}h",
        )
