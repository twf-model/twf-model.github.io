from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import requests

logger = logging.getLogger(__name__)

# eccodes / netCDF4 C libraries are not thread-safe on Windows; serialize all file reads.
ECCODES_LOCK = threading.Lock()


def download_bytes_with_deadline(
    session: requests.Session,
    url: str,
    max_seconds: float = 25.0,
    connect_timeout: float = 8.0,
    read_timeout: float = 12.0,
    headers: Optional[Dict[str, str]] = None,
) -> bytes:
    """Download URL into memory enforcing a hard total wall-clock deadline (beats slow-drip tarpits)."""
    deadline = time.monotonic() + max_seconds
    with session.get(
        url,
        headers=headers,
        timeout=(connect_timeout, read_timeout),
        stream=True,
    ) as resp:
        resp.raise_for_status()
        chunks = []
        for chunk in resp.iter_content(chunk_size=131072):
            if chunk:
                chunks.append(chunk)
            if time.monotonic() > deadline:
                raise TimeoutError(f"Wall-clock deadline ({max_seconds:.0f}s) exceeded for {url}")
        return b"".join(chunks)


def download_file_with_deadline(
    session: requests.Session,
    url: str,
    target: Path,
    max_seconds: float = 40.0,
    connect_timeout: float = 8.0,
    read_timeout: float = 15.0,
    headers: Optional[Dict[str, str]] = None,
) -> Path:
    """Stream URL directly to disk atomically with a hard total wall-clock deadline."""
    deadline = time.monotonic() + max_seconds
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        with session.get(
            url,
            headers=headers,
            timeout=(connect_timeout, read_timeout),
            stream=True,
        ) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=262144):
                    if chunk:
                        f.write(chunk)
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Wall-clock deadline ({max_seconds:.0f}s) exceeded for {url}")
        tmp.replace(target)
        return target
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


@dataclass
class ModelFieldData:
    """Standardized atmospheric field container returned by every fetcher."""

    model_id: str
    label: str
    run_time: datetime  # UTC
    lead_hour: int
    lat: np.ndarray  # 1D ascending degrees North (-90..90)
    lon: np.ndarray  # 1D ascending degrees East (-180..180)
    z500: np.ndarray  # 2D (lat, lon) in dam
    mslp: np.ndarray  # 2D (lat, lon) in hPa
    t850: np.ndarray  # 2D (lat, lon) in deg C
    t500: Optional[np.ndarray] = None  # 2D (lat, lon) in deg C
    t2m: Optional[np.ndarray] = None  # 2D (lat, lon) 2-meter surface temperature in deg C
    precip6h: Optional[np.ndarray] = None  # 2D (lat, lon) 6-hour precip in mm
    u10: Optional[np.ndarray] = None  # 2D (lat, lon) 10m zonal wind in m/s
    v10: Optional[np.ndarray] = None  # 2D (lat, lon) 10m meridional wind in m/s
    source_info: str = ""


class BaseFetcher(ABC):
    """Abstract base class for all NWP and AI model fetchers."""

    model_id: str = "base"
    label: str = "BASE"

    def __init__(
        self,
        data_dir: Path | str,
        model_config: Dict[str, Any],
        grid_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.data_dir = Path(data_dir) / self.model_id
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config = model_config
        self.grid_config = grid_config or {
            "lat_min": 5.0,
            "lat_max": 90.0,
            "lon_min": -180.0,
            "lon_max": 180.0,
            "resolution": 0.25,
        }
        self.timeout = int(model_config.get("timeout_seconds", 90))

    def max_lead_for_run(self, run_hour: int) -> int:
        short_runs = self.config.get("short_runs", {}) or {}
        if run_hour in short_runs:
            return int(short_runs[run_hour])
        if str(run_hour) in short_runs:
            return int(short_runs[str(run_hour)])
        return int(self.config.get("max_lead_hours", 240))

    def is_available_for(self, run_time: datetime, lead_hour: int) -> bool:
        if not self.config.get("enabled", True):
            return False
        runs = self.config.get("runs", [0, 6, 12, 18])
        if run_time.hour not in runs:
            return False
        if lead_hour > self.max_lead_for_run(run_time.hour):
            return False
        step = self.config.get("step_hours")
        if step and (lead_hour % int(step) != 0):
            return False
        return True

    def run_cache_dir(self, run_time: datetime) -> Path:
        folder = self.data_dir / run_time.strftime("%Y%m%d_%HZ")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @abstractmethod
    def fetch(self, run_time: datetime, lead_hour: int) -> ModelFieldData:
        """Download (or load cached) fields for the given UTC run_time and lead_hour."""
        raise NotImplementedError

    def safe_fetch(self, run_time: datetime, lead_hour: int) -> Optional[ModelFieldData]:
        """Fetch with full fault tolerance: returns None on any error/timeout."""
        if not self.is_available_for(run_time, lead_hour):
            logger.info(
                "[%s] Run %sZ +%dh not supported/available (max=%dh).",
                self.label,
                run_time.strftime("%Y-%m-%d %H"),
                lead_hour,
                self.max_lead_for_run(run_time.hour),
            )
            return None
        try:
            data = self.fetch(run_time, lead_hour)
            self._validate_units(data)
            return data
        except Exception as exc:
            logger.warning(
                "[%s] Failed for %sZ +%dh: %s",
                self.label,
                run_time.strftime("%Y-%m-%d %H"),
                lead_hour,
                exc,
            )
            return None

    @staticmethod
    def _validate_units(data: ModelFieldData) -> None:
        """Sanity check physical ranges to guarantee unit consistency."""
        z_med = float(np.nanmedian(data.z500))
        p_med = float(np.nanmedian(data.mslp))
        t_med = float(np.nanmedian(data.t850))

        if not (420.0 <= z_med <= 640.0):
            raise ValueError(f"[{data.label}] Z500 median out of dam range: {z_med:.2f}")
        if not (900.0 <= p_med <= 1080.0):
            raise ValueError(f"[{data.label}] MSLP median out of hPa range: {p_med:.2f}")
        if not (-60.0 <= t_med <= 50.0):
            raise ValueError(f"[{data.label}] T850 median out of deg C range: {t_med:.2f}")

        if data.t500 is not None:
            t5_med = float(np.nanmedian(data.t500))
            if not (-80.0 <= t5_med <= 15.0):
                logger.warning("[%s] T500 median out of range (%.2f); ignoring T500.", data.label, t5_med)
                data.t500 = None

        if data.t2m is not None:
            t2_med = float(np.nanmedian(data.t2m))
            if not (-85.0 <= t2_med <= 65.0):
                logger.warning("[%s] T2m median out of range (%.2f); ignoring T2m.", data.label, t2_med)
                data.t2m = None

        if data.precip6h is not None:
            data.precip6h = np.clip(np.nan_to_num(data.precip6h, nan=0.0), 0.0, 500.0).astype(np.float32)

        if data.u10 is not None and data.v10 is not None:
            w_p99 = float(np.nanpercentile(np.hypot(data.u10, data.v10), 99.5))
            if not (0.5 <= w_p99 <= 120.0):
                logger.warning("[%s] 10m wind p99 out of m/s range (%.2f); ignoring wind10m.", data.label, w_p99)
                data.u10 = None
                data.v10 = None
        else:
            data.u10 = None
            data.v10 = None

    @staticmethod
    def standardize_lat_lon(
        lat: np.ndarray, lon: np.ndarray, *fields: Optional[np.ndarray]
    ):
        """Ensure lon is in [-180, 180] ascending and lat is ascending (supports None fields)."""
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        out_fields = [None if f is None else np.asarray(f, dtype=np.float32) for f in fields]

        # Shift 0..360 longitudes to -180..180
        if np.nanmax(lon) > 180.0:
            lon = ((lon + 180.0) % 360.0) - 180.0

        lon_order = np.argsort(lon)
        lon = lon[lon_order]
        out_fields = [None if f is None else f[:, lon_order] for f in out_fields]

        # Ensure ascending latitude
        if lat[0] > lat[-1]:
            lat = lat[::-1]
            out_fields = [None if f is None else f[::-1, :] for f in out_fields]

        return (lat, lon, *out_fields)
