from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cfgrib
import numpy as np
import requests

from .base_fetcher import BaseFetcher, ECCODES_LOCK, ModelFieldData

logger = logging.getLogger(__name__)

GFS_BASES = [
    "https://noaa-gfs-bdp-pds.s3.amazonaws.com",
    "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod",
]

REQUIRED_RECORDS = {
    "z500": ":HGT:500 mb:",
    "mslp": ":PRMSL:mean sea level:",
    "t850": ":TMP:850 mb:",
}


def _parse_gfs_idx(
    idx_text: str, lead_hour: Optional[int] = None
) -> Dict[str, Tuple[int, Optional[int]]]:
    """Parse a GFS/GEFS .idx file and return byte ranges for core + optional T500 & 6h APCP."""
    lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
    offsets: List[Tuple[int, str]] = []
    for ln in lines:
        parts = ln.split(":")
        if len(parts) < 5:
            continue
        try:
            byte_start = int(parts[1])
        except ValueError:
            continue
        offsets.append((byte_start, ln))

    apcp_pattern = f":APCP:surface:{lead_hour - 6}-{lead_hour} hour acc fcst:" if (lead_hour is not None and lead_hour >= 6) else None

    ranges: Dict[str, Tuple[int, Optional[int]]] = {}
    for i, (start_b, ln) in enumerate(offsets):
        end_b = offsets[i + 1][0] - 1 if i + 1 < len(offsets) else None
        for key, pattern in REQUIRED_RECORDS.items():
            if pattern in ln and key not in ranges:
                ranges[key] = (start_b, end_b)
        if ":TMP:500 mb:" in ln and "t500" not in ranges:
            ranges["t500"] = (start_b, end_b)
        if ":TMP:2 m above ground:" in ln and "t2m" not in ranges:
            ranges["t2m"] = (start_b, end_b)
        if ":UGRD:10 m above ground:" in ln and "u10" not in ranges:
            ranges["u10"] = (start_b, end_b)
        if ":VGRD:10 m above ground:" in ln and "v10" not in ranges:
            ranges["v10"] = (start_b, end_b)
        if apcp_pattern and apcp_pattern in ln and "apcp6h" not in ranges:
            ranges["apcp6h"] = (start_b, end_b)

    return ranges


def _read_gfs_single_grib(grib_path: Path, candidate_vars: Tuple[str, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with ECCODES_LOCK:
        datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})
        for ds in datasets:
            try:
                for v in candidate_vars:
                    if v in ds.data_vars:
                        lat = ds["latitude"].values.copy()
                        lon = ds["longitude"].values.copy()
                        vals = np.squeeze(ds[v].values).astype(np.float32).copy()
                        return lat, lon, vals
                if len(ds.data_vars) == 1:
                    v = next(iter(ds.data_vars))
                    lat = ds["latitude"].values.copy()
                    lon = ds["longitude"].values.copy()
                    vals = np.squeeze(ds[v].values).astype(np.float32).copy()
                    return lat, lon, vals
            finally:
                ds.close()
    raise KeyError(f"Could not find {candidate_vars} in {grib_path}")


class GFSFetcher(BaseFetcher):
    """Fetcher for NOAA GFS 0.25 deg GRIB2 via AWS S3 byte-range (.idx) with NOMADS fallback."""

    model_id = "gfs"
    label = "GFS"

    def _download_record(
        self,
        session: requests.Session,
        grib_url: str,
        byte_range: Tuple[int, Optional[int]],
        target: Path,
    ) -> Path:
        if target.exists() and target.stat().st_size > 2_000:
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

        z500_file = cache_dir / f"gfs_z500_f{fff}.grib2"
        mslp_file = cache_dir / f"gfs_mslp_f{fff}.grib2"
        t850_file = cache_dir / f"gfs_t850_f{fff}.grib2"
        t500_file = cache_dir / f"gfs_t500_f{fff}.grib2"
        t2m_file = cache_dir / f"gfs_t2m_f{fff}.grib2"
        u10_file = cache_dir / f"gfs_u10_f{fff}.grib2"
        v10_file = cache_dir / f"gfs_v10_f{fff}.grib2"
        apcp_file = cache_dir / f"gfs_apcp6h_f{fff}.grib2"

        need_download = not (
            z500_file.exists()
            and mslp_file.exists()
            and t850_file.exists()
            and t500_file.exists()
            and t2m_file.exists()
            and u10_file.exists()
            and v10_file.exists()
            and (lead_hour < 6 or apcp_file.exists())
        )
        if need_download:
            rel_path = f"gfs.{date_str}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fff}"
            session = requests.Session()
            last_err: Optional[Exception] = None
            downloaded = False

            for base in GFS_BASES:
                grib_url = f"{base}/{rel_path}"
                idx_url = f"{grib_url}.idx"
                try:
                    idx_resp = session.get(idx_url, timeout=self.timeout)
                    idx_resp.raise_for_status()
                    ranges = _parse_gfs_idx(idx_resp.text, lead_hour=lead_hour)
                    missing = [k for k in REQUIRED_RECORDS if k not in ranges]
                    if missing:
                        raise ValueError(f"Missing records in GFS idx: {missing}")

                    self._download_record(session, grib_url, ranges["z500"], z500_file)
                    self._download_record(session, grib_url, ranges["mslp"], mslp_file)
                    self._download_record(session, grib_url, ranges["t850"], t850_file)
                    if "t500" in ranges:
                        self._download_record(session, grib_url, ranges["t500"], t500_file)
                    if "t2m" in ranges:
                        self._download_record(session, grib_url, ranges["t2m"], t2m_file)
                    if "u10" in ranges and "v10" in ranges:
                        self._download_record(session, grib_url, ranges["u10"], u10_file)
                        self._download_record(session, grib_url, ranges["v10"], v10_file)
                    if "apcp6h" in ranges:
                        self._download_record(session, grib_url, ranges["apcp6h"], apcp_file)
                    downloaded = True
                    break
                except Exception as exc:
                    last_err = exc
                    logger.debug("[GFS] Source %s failed: %s", base, exc)

            if not downloaded:
                raise RuntimeError(f"All GFS sources failed for {date_str} {hh}Z +{lead_hour}h: {last_err}")

        lat, lon, z_raw = _read_gfs_single_grib(z500_file, ("gh", "z"))
        _, _, p_raw = _read_gfs_single_grib(mslp_file, ("prmsl", "msl"))
        _, _, t_raw = _read_gfs_single_grib(t850_file, ("t",))

        t500 = None
        if t500_file.exists():
            try:
                _, _, t5_raw = _read_gfs_single_grib(t500_file, ("t",))
                t500 = t5_raw - 273.15 if float(np.nanmedian(t5_raw)) > 100.0 else t5_raw
            except Exception as exc:
                logger.debug("[GFS] T500 read skipped: %s", exc)

        t2m = None
        if t2m_file.exists():
            try:
                _, _, t2_raw = _read_gfs_single_grib(t2m_file, ("t2m", "t"))
                t2m = t2_raw - 273.15 if float(np.nanmedian(t2_raw)) > 100.0 else t2_raw
            except Exception as exc:
                logger.debug("[GFS] T2m read skipped: %s", exc)

        precip6h = None
        if lead_hour == 0:
            precip6h = np.zeros_like(p_raw, dtype=np.float32)
        elif apcp_file.exists():
            try:
                _, _, ap_raw = _read_gfs_single_grib(apcp_file, ("tp", "apcp"))
                precip6h = np.maximum(ap_raw, 0.0).astype(np.float32)
            except Exception as exc:
                logger.debug("[GFS] APCP read skipped: %s", exc)

        u10, v10 = None, None
        if u10_file.exists() and v10_file.exists():
            try:
                _, _, u10_raw = _read_gfs_single_grib(u10_file, ("u10", "u"))
                _, _, v10_raw = _read_gfs_single_grib(v10_file, ("v10", "v"))
                u10, v10 = u10_raw, v10_raw
            except Exception as exc:
                logger.debug("[GFS] 10m wind read skipped: %s", exc)

        z500 = z_raw / 10.0 if float(np.nanmedian(z_raw)) > 1000.0 else z_raw
        mslp = p_raw / 100.0 if float(np.nanmedian(p_raw)) > 2000.0 else p_raw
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
            source_info=f"NOAA GFS 0.25 {date_str} {hh}Z +{lead_hour}h",
        )
