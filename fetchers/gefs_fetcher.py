from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import requests

from .base_fetcher import BaseFetcher, ModelFieldData
from .gfs_fetcher import REQUIRED_RECORDS, _parse_gfs_idx, _read_gfs_single_grib

logger = logging.getLogger(__name__)

GEFS_BASES = [
    "https://noaa-gefs-pds.s3.amazonaws.com",
    "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gens/prod",
]


class GEFSMeanFetcher(BaseFetcher):
    """Fetcher for NOAA GEFS Ensemble Mean (geavg 0.50 deg GRIB2 via AWS S3 .idx byte-range)."""

    model_id = "gefs_mean"
    label = "GEFS"

    def _download_record(
        self,
        session: requests.Session,
        grib_url: str,
        byte_range: Tuple[int, Optional[int]],
        target: Path,
    ) -> Path:
        if target.exists() and target.stat().st_size > 5_000:
            return target
        start_b, end_b = byte_range
        range_hdr = f"bytes={start_b}-{end_b}" if end_b is not None else f"bytes={start_b}-"
        resp = session.get(grib_url, headers={"Range": range_hdr}, timeout=self.timeout)
        resp.raise_for_status()
        tmp = target.with_suffix(".grib2.part")
        tmp.write_bytes(resp.content)
        tmp.replace(target)
        return target

    def fetch(self, run_time: datetime, lead_hour: int) -> ModelFieldData:
        cache_dir = self.run_cache_dir(run_time)
        date_str = run_time.strftime("%Y%m%d")
        hh = f"{run_time.hour:02d}"
        fff = f"{lead_hour:03d}"

        z500_file = cache_dir / f"gefs_z500_f{fff}.grib2"
        mslp_file = cache_dir / f"gefs_mslp_f{fff}.grib2"
        t850_file = cache_dir / f"gefs_t850_f{fff}.grib2"

        if not (z500_file.exists() and mslp_file.exists() and t850_file.exists()):
            rel_path = f"gefs.{date_str}/{hh}/atmos/pgrb2ap5/geavg.t{hh}z.pgrb2a.0p50.f{fff}"
            session = requests.Session()
            last_err: Optional[Exception] = None
            downloaded = False

            for base in GEFS_BASES:
                grib_url = f"{base}/{rel_path}"
                idx_url = f"{grib_url}.idx"
                try:
                    idx_resp = session.get(idx_url, timeout=self.timeout)
                    idx_resp.raise_for_status()
                    ranges = _parse_gfs_idx(idx_resp.text)
                    missing = [k for k in REQUIRED_RECORDS if k not in ranges]
                    if missing:
                        raise ValueError(f"Missing records in GEFS idx: {missing}")

                    self._download_record(session, grib_url, ranges["z500"], z500_file)
                    self._download_record(session, grib_url, ranges["mslp"], mslp_file)
                    self._download_record(session, grib_url, ranges["t850"], t850_file)
                    downloaded = True
                    break
                except Exception as exc:
                    last_err = exc
                    logger.debug("[GEFS] Source %s failed: %s", base, exc)

            if not downloaded:
                raise RuntimeError(f"All GEFS sources failed for {date_str} {hh}Z +{lead_hour}h: {last_err}")

        lat, lon, z_raw = _read_gfs_single_grib(z500_file, ("gh", "z"))
        _, _, p_raw = _read_gfs_single_grib(mslp_file, ("prmsl", "msl"))
        _, _, t_raw = _read_gfs_single_grib(t850_file, ("t",))

        z500 = z_raw / 10.0 if float(np.nanmedian(z_raw)) > 1000.0 else z_raw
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
            source_info=f"NOAA GEFS Mean (geavg) {date_str} {hh}Z +{lead_hour}h",
        )
