from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cfgrib
import numpy as np
import requests

from .base_fetcher import BaseFetcher, ECCODES_LOCK, ModelFieldData

logger = logging.getLogger(__name__)


class GLOBOFetcher(BaseFetcher):
    """
    Fetcher for CNR-ISAC Bologna GLOBO (GRIB2, 0-168h).
    Uses strict 15s connection timeout and gracefully skips when CNR-ISAC /
    ItaliaMeteo MeteoHub raw GRIB2 archive is unreachable or requires credentials.
    """

    model_id = "globo"
    label = "GLOBO"

    def _candidate_urls(self, run_time: datetime, lead_hour: int) -> List[str]:
        ymd = run_time.strftime("%Y%m%d")
        hh = f"{run_time.hour:02d}"
        fff = f"{lead_hour:03d}"
        urls = [
            f"https://www.isac.cnr.it/dinamica/projects/forecasts/globo_newNH/grib/globo_{ymd}_{hh}_{fff}.grib2",
            f"https://meteo.isac.cnr.it/data/globo/{ymd}{hh}/globo_{ymd}{hh}_{fff}.grib2",
        ]
        custom = os.environ.get("TWF_GLOBO_URL_TEMPLATE")
        if custom:
            urls.insert(0, custom.format(ymd=ymd, hh=hh, fff=fff))
        return urls

    def fetch(self, run_time: datetime, lead_hour: int) -> ModelFieldData:
        cache_dir = self.run_cache_dir(run_time)
        fff = f"{lead_hour:03d}"
        grib_file = cache_dir / f"globo_f{fff}.grib2"

        connect_to = int(self.config.get("connect_timeout_seconds", 15))
        read_to = int(self.config.get("timeout_seconds", 25))

        if not (grib_file.exists() and grib_file.stat().st_size > 10_000):
            session = requests.Session()
            last_err: Optional[Exception] = None
            downloaded = False
            for url in self._candidate_urls(run_time, lead_hour):
                try:
                    resp = session.get(url, timeout=(connect_to, read_to))
                    resp.raise_for_status()
                    if not resp.content.startswith(b"GRIB"):
                        raise ValueError(f"Non-GRIB payload from {url}")
                    tmp = grib_file.with_suffix(".grib2.part")
                    tmp.write_bytes(resp.content)
                    tmp.replace(grib_file)
                    downloaded = True
                    break
                except Exception as exc:
                    last_err = exc
                    logger.debug("[GLOBO] URL %s unavailable: %s", url, exc)

            if not downloaded:
                raise RuntimeError(
                    "CNR-ISAC GLOBO raw GRIB2 unavailable (public ISAC portal serves PNG maps; "
                    f"MeteoHub GRIB requires API registration). Last error: {last_err}"
                )

        # Parse GRIB2 under ECCODES_LOCK
        lat = lon = z_raw = p_raw = t_raw = None
        with ECCODES_LOCK:
            datasets = cfgrib.open_datasets(str(grib_file), backend_kwargs={"indexpath": ""})
            for ds in datasets:
                try:
                    if lat is None and "latitude" in ds:
                        lat = ds["latitude"].values.copy()
                        lon = ds["longitude"].values.copy()
                    for v in ("gh", "z"):
                        if v in ds.data_vars and "isobaricInhPa" in ds[v].dims:
                            z_raw = np.squeeze(ds[v].sel(isobaricInhPa=500).values).astype(np.float32).copy()
                    for v in ("msl", "prmsl"):
                        if v in ds.data_vars:
                            p_raw = np.squeeze(ds[v].values).astype(np.float32).copy()
                    if "t" in ds.data_vars and "isobaricInhPa" in ds["t"].dims:
                        t_raw = np.squeeze(ds["t"].sel(isobaricInhPa=850).values).astype(np.float32).copy()
                finally:
                    ds.close()

        if any(x is None for x in (lat, lon, z_raw, p_raw, t_raw)):
            raise ValueError(f"Incomplete variables in GLOBO GRIB2: {grib_file}")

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
            source_info=f"CNR-ISAC GLOBO {run_time.strftime('%Y%m%d %HZ')} +{lead_hour}h",
        )
