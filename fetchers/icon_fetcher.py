from __future__ import annotations

import bz2
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Tuple

import eccodes
import numpy as np
import requests
from scipy.spatial import cKDTree

from .base_fetcher import (
    BaseFetcher,
    ECCODES_LOCK,
    ModelFieldData,
    download_bytes_with_deadline,
)

logger = logging.getLogger(__name__)

DWD_ICON_BASE = "https://opendata.dwd.de/weather/nwp/icon/grib"
G_ACCEL = 9.80665
# Class-level flag: if DWD throttles a burst, back off optional T500/TOT_PREC so core ICON stays fast.
_DWD_THROTTLED_UNTIL: float = 0.0


def _read_eccodes_1d_values(grib_path: Path) -> np.ndarray:
    """Read raw 1D values from a DWD ICON icosahedral GRIB2 file using eccodes."""
    with ECCODES_LOCK:
        with open(grib_path, "rb") as f:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                raise ValueError(f"Empty or unreadable GRIB2 file: {grib_path}")
            try:
                vals = eccodes.codes_get_values(gid).astype(np.float32).copy()
                return vals
            finally:
                eccodes.codes_release(gid)


class ICONGlobalFetcher(BaseFetcher):
    """Fetcher for DWD ICON Global (icosahedral GRIB2.bz2 interpolated onto common lat/lon grid)."""

    model_id = "icon_global"
    label = "ICON"

    def _download_and_decompress(
        self,
        session: requests.Session,
        url: str,
        target_grib: Path,
        max_seconds: float = 16.0,
    ) -> Path:
        global _DWD_THROTTLED_UNTIL
        if target_grib.exists() and target_grib.stat().st_size > 100_000:
            return target_grib
        t0 = time.monotonic()
        try:
            raw_bz2 = download_bytes_with_deadline(
                session,
                url,
                max_seconds=min(float(self.timeout), max_seconds),
                connect_timeout=6.0,
                read_timeout=10.0,
                headers={"Connection": "close"},
            )
        except Exception:
            _DWD_THROTTLED_UNTIL = time.monotonic() + 180.0
            raise
        elapsed = time.monotonic() - t0
        if elapsed > 7.5:
            # DWD rate-limiter is actively throttling this IP; back off optional files
            _DWD_THROTTLED_UNTIL = time.monotonic() + 180.0
        raw_grib = bz2.decompress(raw_bz2)
        tmp = target_grib.with_suffix(".grib2.part")
        tmp.write_bytes(raw_grib)
        tmp.replace(target_grib)
        return target_grib

    def _find_time_invariant_url(self, session: requests.Session, run_hour: int, var_lower: str) -> str:
        """Find CLAT/CLON file URL from DWD directory listing."""
        hh = f"{run_hour:02d}"
        for h_try in [hh, "00", "12", "06", "18"]:
            dir_url = f"{DWD_ICON_BASE}/{h_try}/{var_lower}/"
            try:
                r = session.get(dir_url, timeout=(6, 10), headers={"Connection": "close"})
                r.raise_for_status()
                matches = re.findall(
                    rf'href="(icon_global_icosahedral_time-invariant_\d+_{var_lower.upper()}\.grib2\.bz2)"',
                    r.text,
                )
                if matches:
                    return f"{dir_url}{matches[-1]}"
            except Exception:
                continue
        raise RuntimeError(f"Could not locate DWD ICON {var_lower.upper()} grid file.")

    def _get_or_build_idw_cache(
        self, session: requests.Session, run_hour: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build and cache k=4 IDW interpolation indices/weights from ICON icosahedral to target grid."""
        lat_min = float(self.grid_config["lat_min"])
        lat_max = float(self.grid_config["lat_max"])
        lon_min = float(self.grid_config["lon_min"])
        lon_max = float(self.grid_config["lon_max"])
        res = float(self.grid_config["resolution"])

        cache_file = self.data_dir / f"icon_idw_{lat_min}_{lat_max}_{lon_min}_{lon_max}_{res}.npz"
        if cache_file.exists():
            npz = np.load(cache_file)
            return npz["target_lat"], npz["target_lon"], npz["indices"], npz["weights"]

        clat_grib = self.data_dir / "icon_global_CLAT.grib2"
        clon_grib = self.data_dir / "icon_global_CLON.grib2"

        if not clat_grib.exists():
            clat_url = self._find_time_invariant_url(session, run_hour, "clat")
            self._download_and_decompress(session, clat_url, clat_grib)
        if not clon_grib.exists():
            clon_url = self._find_time_invariant_url(session, run_hour, "clon")
            self._download_and_decompress(session, clon_url, clon_grib)

        clat = _read_eccodes_1d_values(clat_grib)
        clon = _read_eccodes_1d_values(clon_grib)
        # Normalize clon to [-180, 180]
        clon = ((clon + 180.0) % 360.0) - 180.0

        # Filter points to buffered target domain for fast KDTree construction
        buf = 3.0
        if lon_min <= -179.0 and lon_max >= 179.0:
            mask = (clat >= lat_min - buf) & (clat <= lat_max + buf)
        else:
            mask = (
                (clat >= lat_min - buf)
                & (clat <= lat_max + buf)
                & (clon >= lon_min - buf)
                & (clon <= lon_max + buf)
            )
        orig_indices = np.nonzero(mask)[0].astype(np.int32)
        sub_lat = clat[mask].astype(np.float64)
        sub_lon = clon[mask].astype(np.float64)

        # Convert to 3D unit sphere coordinates for accurate spherical nearest neighbors
        def _to_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
            lat_r = np.deg2rad(lat_deg)
            lon_r = np.deg2rad(lon_deg)
            cos_lat = np.cos(lat_r)
            return np.column_stack([cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)])

        tree = cKDTree(_to_xyz(sub_lat, sub_lon))

        target_lat = np.round(np.arange(lat_min, lat_max + res * 0.5, res), 4)
        target_lon = np.round(np.arange(lon_min, lon_max + res * 0.5, res), 4)
        lon2d, lat2d = np.meshgrid(target_lon, target_lat)
        query_xyz = _to_xyz(lat2d.ravel(), lon2d.ravel())

        dists, local_idx = tree.query(query_xyz, k=4, workers=-1)
        # Inverse distance weighting (avoid division by zero)
        inv_d = 1.0 / np.maximum(dists, 1e-9)
        weights = (inv_d / inv_d.sum(axis=1, keepdims=True)).astype(np.float32)
        global_idx = orig_indices[local_idx].astype(np.int32)

        np.savez(
            cache_file,
            target_lat=target_lat,
            target_lon=target_lon,
            indices=global_idx,
            weights=weights,
        )
        return target_lat, target_lon, global_idx, weights

    def fetch(self, run_time: datetime, lead_hour: int) -> ModelFieldData:
        cache_dir = self.run_cache_dir(run_time)
        run_str = run_time.strftime("%Y%m%d%H")
        hh = f"{run_time.hour:02d}"
        fff = f"{lead_hour:03d}"

        pmsl_file = cache_dir / f"icon_pmsl_f{fff}.grib2"
        fi500_file = cache_dir / f"icon_fi500_f{fff}.grib2"
        t850_file = cache_dir / f"icon_t850_f{fff}.grib2"
        t500_file = cache_dir / f"icon_t500_f{fff}.grib2"

        session = requests.Session()

        pmsl_url = f"{DWD_ICON_BASE}/{hh}/pmsl/icon_global_icosahedral_single-level_{run_str}_{fff}_PMSL.grib2.bz2"
        fi500_url = f"{DWD_ICON_BASE}/{hh}/fi/icon_global_icosahedral_pressure-level_{run_str}_{fff}_500_FI.grib2.bz2"
        t850_url = f"{DWD_ICON_BASE}/{hh}/t/icon_global_icosahedral_pressure-level_{run_str}_{fff}_850_T.grib2.bz2"
        t500_url = f"{DWD_ICON_BASE}/{hh}/t/icon_global_icosahedral_pressure-level_{run_str}_{fff}_500_T.grib2.bz2"

        self._download_and_decompress(session, pmsl_url, pmsl_file)
        self._download_and_decompress(session, fi500_url, fi500_file)
        self._download_and_decompress(session, t850_url, t850_file)

        target_lat, target_lon, idx, weights = self._get_or_build_idw_cache(session, run_time.hour)
        shape = (len(target_lat), len(target_lon))

        def _interp(raw_1d: np.ndarray) -> np.ndarray:
            return np.sum(raw_1d[idx] * weights, axis=1, dtype=np.float32).reshape(shape)

        p_raw = _interp(_read_eccodes_1d_values(pmsl_file))
        fi_raw = _interp(_read_eccodes_1d_values(fi500_file))
        t_raw = _interp(_read_eccodes_1d_values(t850_file))

        # Optional T500 (skip automatically if DWD is currently throttling this IP)
        t500 = None
        if time.monotonic() >= _DWD_THROTTLED_UNTIL:
            try:
                self._download_and_decompress(session, t500_url, t500_file, max_seconds=9.0)
                t5_raw = _interp(_read_eccodes_1d_values(t500_file))
                t500 = t5_raw - 273.15 if float(np.nanmedian(t5_raw)) > 100.0 else t5_raw
            except Exception as exc:
                logger.debug("[ICON] T500 optional fetch skipped: %s", exc)

        # Optional 6h accumulated precip (TOT_PREC(h) - TOT_PREC(h-6))
        precip6h = None
        if lead_hour == 0:
            precip6h = np.zeros(shape, dtype=np.float32)
        elif lead_hour >= 6 and time.monotonic() >= _DWD_THROTTLED_UNTIL:
            try:
                tp_cur_file = cache_dir / f"icon_tp_f{fff}.grib2"
                tp_cur_url = f"{DWD_ICON_BASE}/{hh}/tot_prec/icon_global_icosahedral_single-level_{run_str}_{fff}_TOT_PREC.grib2.bz2"
                self._download_and_decompress(session, tp_cur_url, tp_cur_file, max_seconds=9.0)
                tp_cur = _interp(_read_eccodes_1d_values(tp_cur_file))

                prev_h = lead_hour - 6
                if prev_h == 0:
                    precip6h = np.maximum(tp_cur, 0.0).astype(np.float32)
                else:
                    pfff = f"{prev_h:03d}"
                    tp_prev_file = cache_dir / f"icon_tp_f{pfff}.grib2"
                    tp_prev_url = f"{DWD_ICON_BASE}/{hh}/tot_prec/icon_global_icosahedral_single-level_{run_str}_{pfff}_TOT_PREC.grib2.bz2"
                    self._download_and_decompress(session, tp_prev_url, tp_prev_file, max_seconds=9.0)
                    tp_prev = _interp(_read_eccodes_1d_values(tp_prev_file))
                    precip6h = np.maximum(tp_cur - tp_prev, 0.0).astype(np.float32)
            except Exception as exc:
                logger.debug("[ICON] 6h precip optional fetch skipped: %s", exc)

        # DWD ICON FI is geopotential (m^2/s^2) -> / 9.80665 / 10 -> dam
        z500 = fi_raw / G_ACCEL / 10.0 if float(np.nanmedian(fi_raw)) > 15000.0 else fi_raw / 10.0
        mslp = p_raw / 100.0 if float(np.nanmedian(p_raw)) > 2000.0 else p_raw
        t850 = t_raw - 273.15 if float(np.nanmedian(t_raw)) > 100.0 else t_raw

        return ModelFieldData(
            model_id=self.model_id,
            label=self.label,
            run_time=run_time,
            lead_hour=lead_hour,
            lat=target_lat,
            lon=target_lon,
            z500=z500,
            mslp=mslp,
            t850=t850,
            t500=t500,
            precip6h=precip6h,
            source_info=f"DWD ICON Global {run_str}Z +{lead_hour}h",
        )
