from __future__ import annotations

import bz2
import logging
import re
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cfgrib
import numpy as np
import requests
import xarray as xr
from ecmwf.opendata import Client
from scipy.interpolate import RegularGridInterpolator

from fetchers.base_fetcher import (
    ECCODES_LOCK,
    download_bytes_with_deadline,
    download_file_with_deadline,
)

logger = logging.getLogger(__name__)

# Focused Turkey + 3 Seas (Black Sea, Aegean, Eastern Med + Crete) analysis grid (0.25 deg)
# Matches the full domains.turkey LambertConformal viewport edge-to-edge with zero blank margins
RADAR_LAT_MIN, RADAR_LAT_MAX = 27.5, 50.5
RADAR_LON_MIN, RADAR_LON_MAX = 13.0, 55.0
RADAR_RES = 0.25
RADAR_LAT = np.round(np.arange(RADAR_LAT_MIN, RADAR_LAT_MAX + 1e-6, RADAR_RES), 4)
RADAR_LON = np.round(np.arange(RADAR_LON_MIN, RADAR_LON_MAX + 1e-6, RADAR_RES), 4)
_LON2D, _LAT2D = np.meshgrid(RADAR_LON, RADAR_LAT)
_RADAR_PTS = np.column_stack([_LAT2D.ravel(), _LON2D.ravel()])
RADAR_SHAPE = (len(RADAR_LAT), len(RADAR_LON))

# Pure sea-level coastal & island METAR stations around Turkey & 3 Seas (no high-altitude QNH bias!)
METAR_STATIONS: Dict[str, Tuple[str, str, float, float]] = {
    # ICAO: (Display Name, Sea/Region, lat, lon)
    "LTFM": ("İstanbul", "Karadeniz/Marmara", 41.26, 28.74),
    "LTBJ": ("İzmir", "Ege", 38.29, 27.16),
    "LTFE": ("Bodrum", "Ege", 37.25, 27.66),
    "LTBS": ("Dalaman", "D. Akdeniz", 36.71, 28.79),
    "LTAI": ("Antalya", "D. Akdeniz", 36.90, 30.80),
    "LTDA": ("Hatay", "D. Akdeniz", 36.36, 36.28),
    "LTFH": ("Samsun", "Karadeniz", 41.25, 36.56),
    "LTCG": ("Trabzon", "Karadeniz", 41.00, 39.79),
    "LGAV": ("Atina", "Ege", 37.94, 23.94),
    "LGRP": ("Rodos", "D. Akdeniz/Ege", 36.41, 28.09),
    "LGIR": ("Girit (Heraklion)", "D. Akdeniz", 35.34, 25.18),
    "LCLK": ("Kıbrıs (Larnaka)", "D. Akdeniz", 34.88, 33.62),
    "LCPH": ("Kıbrıs (Baf)", "D. Akdeniz", 34.72, 32.49),
    "LROP": ("Bükreş", "Batı Karadeniz", 44.57, 26.08),
    "UGSB": ("Batum", "Doğu Karadeniz", 41.61, 41.60),
}


def interp_to_radar_grid(src_lat: np.ndarray, src_lon: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Interpolate a 2D (lat, lon) field onto the Turkey+3-Sea 0.25 deg radar grid."""
    lat = np.asarray(src_lat, dtype=np.float64)
    lon = np.asarray(src_lon, dtype=np.float64)
    arr = np.asarray(field, dtype=np.float64)

    if np.nanmax(lon) > 180.0:
        lon = ((lon + 180.0) % 360.0) - 180.0
    lon_ord = np.argsort(lon)
    lon = lon[lon_ord]
    arr = arr[:, lon_ord]

    if lat[0] > lat[-1]:
        lat = lat[::-1]
        arr = arr[::-1, :]

    # Pre-crop source to buffered radar bbox for speed
    lat_m = (lat >= RADAR_LAT_MIN - 2.0) & (lat <= RADAR_LAT_MAX + 2.0)
    lon_m = (lon >= RADAR_LON_MIN - 2.0) & (lon <= RADAR_LON_MAX + 2.0)
    lat = lat[lat_m]
    lon = lon[lon_m]
    arr = arr[np.ix_(lat_m, lon_m)]

    lat_u, lat_idx = np.unique(lat, return_index=True)
    lon_u, lon_idx = np.unique(lon, return_index=True)
    arr = arr[np.ix_(lat_idx, lon_idx)]

    interp = RegularGridInterpolator(
        (lat_u, lon_u), arr, method="linear", bounds_error=False, fill_value=np.nan
    )
    return interp(_RADAR_PTS).reshape(RADAR_SHAPE).astype(np.float32)


def fetch_satellite_sst(cache_dir: Path) -> Tuple[Optional[np.ndarray], str]:
    """
    Fetch real daily satellite + buoy Sea Surface Temperature (NOAA OISST v2.1, 0.25 deg)
    over Turkey & 3 Seas. Returns (sst_2d_celsius_on_radar_grid, source_date_str).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    today_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    npz_cache = cache_dir / f"oisst_{today_tag}.npz"
    if npz_cache.exists():
        try:
            d = np.load(npz_cache, allow_pickle=True)
            return d["sst"].astype(np.float32), str(d["date_str"])
        except Exception:
            pass

    session = requests.Session()

    # Source 1 (freshest, 1-2 day lag): NOAA NCEI OISST v2.1 direct daily NetCDF
    try:
        now = datetime.now(timezone.utc)
        for back_days in range(1, 7):
            dt = now - timedelta(days=back_days)
            ym = dt.strftime("%Y%m")
            ymd = dt.strftime("%Y%m%d")
            dir_url = f"https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/{ym}/"
            r = session.get(dir_url, timeout=(6, 10))
            if r.status_code != 200:
                continue
            matches = re.findall(rf'href="(oisst-avhrr-v02r01\.{ymd}[^"]*\.nc)"', r.text)
            if not matches:
                continue
            nc_path = cache_dir / matches[-1]
            download_file_with_deadline(session, dir_url + matches[-1], nc_path, max_seconds=25.0)
            with ECCODES_LOCK:
                ds = xr.open_dataset(str(nc_path), engine="netcdf4")
                try:
                    sst_raw = np.squeeze(ds["sst"].values).astype(np.float32)
                    lat = ds["lat"].values.astype(np.float64)
                    lon = ds["lon"].values.astype(np.float64)
                finally:
                    ds.close()
            sst_radar = interp_to_radar_grid(lat, lon, sst_raw)
            date_str = dt.strftime("%Y-%m-%d")
            np.savez(npz_cache, sst=sst_radar, date_str=date_str)
            logger.info("[RADAR-SST] Loaded NOAA OISST v2.1 (NCEI %s)", date_str)
            return sst_radar, f"NOAA OISST ({date_str})"
    except Exception as exc:
        logger.warning("[RADAR-SST] NCEI OISST failed (%s), trying ERDDAP...", exc)

    # Source 2 fallback: NOAA CoastWatch ERDDAP OISST v2.1
    erddap_url = (
        "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.json"
        f"?sst[(last)][(0.0)][({RADAR_LAT_MIN}):({RADAR_LAT_MAX})][({RADAR_LON_MIN}):({RADAR_LON_MAX})]"
    )
    try:
        raw = download_bytes_with_deadline(session, erddap_url, max_seconds=25.0, connect_timeout=8.0, read_timeout=18.0)
        import json

        payload = json.loads(raw.decode("utf-8"))
        rows = payload["table"]["rows"]
        if rows:
            date_str = str(rows[0][0])[:10]
            lats = sorted({float(r[2]) for r in rows})
            lons = sorted({float(r[3]) for r in rows})
            lat_map = {v: i for i, v in enumerate(lats)}
            lon_map = {v: i for i, v in enumerate(lons)}
            grid = np.full((len(lats), len(lons)), np.nan, dtype=np.float32)
            for r in rows:
                val = r[4]
                if val is not None:
                    grid[lat_map[float(r[2])], lon_map[float(r[3])]] = float(val)
            sst_radar = interp_to_radar_grid(np.array(lats), np.array(lons), grid)
            np.savez(npz_cache, sst=sst_radar, date_str=date_str)
            logger.info("[RADAR-SST] Loaded NOAA OISST v2.1 (ERDDAP %s)", date_str)
            return sst_radar, f"NOAA OISST ({date_str})"
    except Exception as exc:
        logger.warning("[RADAR-SST] ERDDAP OISST fallback failed: %s", exc)

    return None, "Uydu SST alınamadı"


def fetch_live_metar_stations() -> List[Dict[str, Any]]:
    """Fetch real-time observed pressure (hPa), temp (°C), wind (kt) from 17 coastal/island METAR stations."""
    ids = ",".join(METAR_STATIONS.keys())
    url = f"https://aviationweather.gov/api/data/metar?ids={ids}&format=json"
    try:
        r = requests.get(url, timeout=(6, 10))
        r.raise_for_status()
        items = r.json()
        out: List[Dict[str, Any]] = []
        seen = set()
        for it in items:
            icao = str(it.get("icaoId", "")).upper()
            if icao not in METAR_STATIONS or icao in seen:
                continue
            seen.add(icao)
            name, sea, lat, lon = METAR_STATIONS[icao]
            # Prefer sea-level pressure (slp), fall back to altimeter (altim, already hPa in aviationweather JSON)
            p_val = it.get("slp")
            if p_val is None:
                p_val = it.get("altim")
            if p_val is None:
                continue
            p_hpa = float(p_val)
            if p_hpa < 100.0:  # inHg safety conversion
                p_hpa *= 33.8639
            if not (940.0 <= p_hpa <= 1065.0):
                continue
            temp_c = it.get("temp")
            wspd = it.get("wspd")
            wdir = it.get("wdir")
            obs_time = str(it.get("reportTime", ""))[:16].replace("T", " ")
            out.append(
                {
                    "icao": icao,
                    "name": name,
                    "region": sea,
                    "lat": lat,
                    "lon": lon,
                    "obs_mslp": round(p_hpa, 1),
                    "temp_c": round(float(temp_c), 1) if temp_c is not None else None,
                    "wspd_kt": int(round(float(wspd))) if wspd is not None else None,
                    "wdir": str(wdir) if wdir is not None else "-",
                    "obs_time_utc": obs_time,
                }
            )
        logger.info("[RADAR-METAR] Fetched %d live coastal/island stations.", len(out))
        return out
    except Exception as exc:
        logger.warning("[RADAR-METAR] Live METAR fetch failed: %s", exc)
        return []


def fetch_icon_eu_mslp(
    cache_dir: Path, run_time: datetime, lead_hour: int
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Fetch DWD ICON-EU 6.5 km Limited-Area Model MSLP (0-120h, regular 0.0625 deg lat/lon).
    Returns (lat, lon, mslp_hpa) cropped to Turkey+3-Seas, or None if >120h / unavailable.
    """
    if lead_hour > 120:
        return None
    run_str = run_time.strftime("%Y%m%d%H")
    hh = f"{run_time.hour:02d}"
    fff = f"{lead_hour:03d}"
    grib_path = cache_dir / f"iconeu_pmsl_{run_str}_f{fff}.grib2"
    url = (
        f"https://opendata.dwd.de/weather/nwp/icon-eu/grib/{hh}/pmsl/"
        f"icon-eu_europe_regular-lat-lon_single-level_{run_str}_{fff}_PMSL.grib2.bz2"
    )
    try:
        if not (grib_path.exists() and grib_path.stat().st_size > 100_000):
            session = requests.Session()
            raw_bz2 = download_bytes_with_deadline(
                session,
                url,
                max_seconds=16.0,
                connect_timeout=6.0,
                read_timeout=10.0,
                headers={"Connection": "close"},
            )
            tmp = grib_path.with_suffix(".grib2.part")
            tmp.write_bytes(bz2.decompress(raw_bz2))
            tmp.replace(grib_path)

        with ECCODES_LOCK:
            datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})
            try:
                ds = datasets[0]
                var_name = next((v for v in ("prmsl", "msl") if v in ds.data_vars), next(iter(ds.data_vars)))
                lat = ds["latitude"].values.astype(np.float64).copy()
                lon = ds["longitude"].values.astype(np.float64).copy()
                vals = np.squeeze(ds[var_name].values).astype(np.float32).copy()
            finally:
                for d in datasets:
                    d.close()

        mslp = vals / 100.0 if float(np.nanmedian(vals)) > 2000.0 else vals
        if lat[0] > lat[-1]:
            lat = lat[::-1]
            mslp = mslp[::-1, :]
        lat_m = (lat >= RADAR_LAT_MIN - 1.0) & (lat <= RADAR_LAT_MAX + 1.0)
        lon_m = (lon >= RADAR_LON_MIN - 1.0) & (lon <= RADAR_LON_MAX + 1.0)
        return lat[lat_m], lon[lon_m], mslp[np.ix_(lat_m, lon_m)]
    except Exception as exc:
        logger.warning("[RADAR-ICON-EU] Failed for +%dh: %s", lead_hour, exc)
        return None


def _read_single_grib(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with ECCODES_LOCK:
        datasets = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
        try:
            ds = datasets[0]
            v = next(iter(ds.data_vars))
            lat = ds["latitude"].values.astype(np.float64).copy()
            lon = ds["longitude"].values.astype(np.float64).copy()
            vals = np.squeeze(ds[v].values).astype(np.float32).copy()
            return lat, lon, vals
        finally:
            for d in datasets:
                d.close()


def fetch_gfs_dynamics(
    cache_dir: Path, run_time: datetime, lead_hour: int
) -> Dict[str, np.ndarray]:
    """
    Fetch GFS 0.25 deg upper-air cyclogenesis trigger fields from AWS S3 byte-range:
    mslp (hPa), u300/v300 -> jet300_kt (knots), absv500 (1e-5 s^-1), t500 (C), t850 (C), cape (J/kg).
    """
    date_str = run_time.strftime("%Y%m%d")
    hh = f"{run_time.hour:02d}"
    fff = f"{lead_hour:03d}"
    grib_url = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{date_str}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fff}"
    idx_url = f"{grib_url}.idx"

    patterns = {
        "mslp": ":PRMSL:mean sea level:",
        "u300": ":UGRD:300 mb:",
        "v300": ":VGRD:300 mb:",
        "absv500": ":ABSV:500 mb:",
        "t500": ":TMP:500 mb:",
        "t850": ":TMP:850 mb:",
        "cape": ":CAPE:surface:",
    }

    session = requests.Session()
    out: Dict[str, np.ndarray] = {}
    try:
        idx_text = download_bytes_with_deadline(session, idx_url, max_seconds=12.0).decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
        offsets: List[Tuple[int, str]] = []
        for ln in lines:
            parts = ln.split(":")
            if len(parts) >= 5:
                try:
                    offsets.append((int(parts[1]), ln))
                except ValueError:
                    pass

        ranges: Dict[str, Tuple[int, Optional[int]]] = {}
        for i, (sb, ln) in enumerate(offsets):
            eb = offsets[i + 1][0] - 1 if i + 1 < len(offsets) else None
            for key, pat in patterns.items():
                if pat in ln and key not in ranges:
                    ranges[key] = (sb, eb)

        raw_fields: Dict[str, np.ndarray] = {}
        for key, (sb, eb) in ranges.items():
            fpath = cache_dir / f"gfs_dyn_{key}_{date_str}{hh}_f{fff}.grib2"
            if not (fpath.exists() and fpath.stat().st_size > 2000):
                rhdr = f"bytes={sb}-{eb}" if eb is not None else f"bytes={sb}-"
                data = download_bytes_with_deadline(
                    session, grib_url, max_seconds=15.0, headers={"Range": rhdr}
                )
                tmp = fpath.with_suffix(".grib2.part")
                tmp.write_bytes(data)
                tmp.replace(fpath)
            lat, lon, vals = _read_single_grib(fpath)
            raw_fields[key] = interp_to_radar_grid(lat, lon, vals)

        if "mslp" in raw_fields:
            m = raw_fields["mslp"]
            out["mslp"] = (m / 100.0) if float(np.nanmedian(m)) > 2000.0 else m
        if "u300" in raw_fields and "v300" in raw_fields:
            out["u300"] = raw_fields["u300"]
            out["v300"] = raw_fields["v300"]
            out["jet300_kt"] = (np.hypot(raw_fields["u300"], raw_fields["v300"]) * 1.94384).astype(np.float32)
        if "absv500" in raw_fields:
            # Convert s^-1 -> 1e-5 s^-1
            out["absv500"] = (raw_fields["absv500"] * 1e5).astype(np.float32)
        if "t500" in raw_fields:
            t5 = raw_fields["t500"]
            out["t500"] = (t5 - 273.15) if float(np.nanmedian(t5)) > 100.0 else t5
        if "t850" in raw_fields:
            t8 = raw_fields["t850"]
            out["t850"] = (t8 - 273.15) if float(np.nanmedian(t8)) > 100.0 else t8
        if "cape" in raw_fields:
            out["cape"] = np.maximum(raw_fields["cape"], 0.0).astype(np.float32)
    except Exception as exc:
        logger.warning("[RADAR-GFS-DYN] Failed for +%dh: %s", lead_hour, exc)

    return out


def _fetch_ecmwf_pf_stack(
    cache_dir: Path, run_time: datetime, lead_hour: int, model_name: str, tag: str
) -> Optional[np.ndarray]:
    """
    Fetch ALL 50 individual perturbed members from ECMWF Open Data (model='ifs' or 'aifs-ens',
    stream='enfo', type='pf', param='msl', 0.25 deg) -> (50, RADAR_H, RADAR_W) in hPa.
    """
    date_str = run_time.strftime("%Y%m%d")
    hh = f"{run_time.hour:02d}"
    fff = f"{lead_hour:03d}"
    npz_path = cache_dir / f"{tag}_msl_{date_str}{hh}_f{fff}.npz"
    if npz_path.exists():
        try:
            return np.load(npz_path)["mslp"].astype(np.float32)
        except Exception:
            pass

    grib_path = cache_dir / f"{tag}_msl_{date_str}{hh}_f{fff}.grib2"
    try:
        client = Client(source="ecmwf", model=model_name, resol="0p25")
        tmp = grib_path.with_suffix(".grib2.part")
        if tmp.exists():
            tmp.unlink()
        client.retrieve(
            request={
                "date": date_str,
                "time": run_time.hour,
                "step": lead_hour,
                "stream": "enfo",
                "type": "pf",
                "param": "msl",
            },
            target=str(tmp),
        )
        tmp.replace(grib_path)

        with ECCODES_LOCK:
            datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})
            try:
                ds = datasets[0]
                v = next((k for k in ("msl", "prmsl") if k in ds.data_vars), next(iter(ds.data_vars)))
                lat = ds["latitude"].values.astype(np.float64).copy()
                lon = ds["longitude"].values.astype(np.float64).copy()
                raw = ds[v].values.astype(np.float32).copy()  # (50, lat, lon)
            finally:
                for d in datasets:
                    d.close()

        try:
            grib_path.unlink()
        except OSError:
            pass

        if raw.ndim == 2:
            raw = raw[None, :, :]
        if float(np.nanmedian(raw[0])) > 2000.0:
            raw = raw / 100.0

        if np.nanmax(lon) > 180.0:
            lon = ((lon + 180.0) % 360.0) - 180.0
        lon_ord = np.argsort(lon)
        lon = lon[lon_ord]
        raw = raw[:, :, lon_ord]
        if lat[0] > lat[-1]:
            lat = lat[::-1]
            raw = raw[:, ::-1, :]

        lat_m = (lat >= RADAR_LAT_MIN - 1.0) & (lat <= RADAR_LAT_MAX + 1.0)
        lon_m = (lon >= RADAR_LON_MIN - 1.0) & (lon <= RADAR_LON_MAX + 1.0)
        sub_lat = lat[lat_m]
        sub_lon = lon[lon_m]
        sub_raw = raw[:, lat_m, :][:, :, lon_m]

        if (
            sub_lat.shape == RADAR_LAT.shape
            and sub_lon.shape == RADAR_LON.shape
            and np.allclose(sub_lat, RADAR_LAT, atol=1e-3)
            and np.allclose(sub_lon, RADAR_LON, atol=1e-3)
        ):
            stack = sub_raw.astype(np.float32)
        else:
            stack = np.stack(
                [interp_to_radar_grid(sub_lat, sub_lon, sub_raw[i]) for i in range(sub_raw.shape[0])],
                axis=0,
            )

        np.savez(npz_path, mslp=stack)
        logger.info("[RADAR-%s] Loaded %d members for +%dh.", tag.upper(), stack.shape[0], lead_hour)
        return stack
    except Exception as exc:
        logger.warning("[RADAR-%s] Failed for +%dh: %s", tag.upper(), lead_hour, exc)
        if grib_path.exists():
            try:
                grib_path.unlink()
            except OSError:
                pass
        return None


def fetch_ecmwf_50_members_mslp(
    cache_dir: Path, run_time: datetime, lead_hour: int
) -> Optional[np.ndarray]:
    """Fetch ALL 50 individual perturbed ECMWF IFS ENS members (0.25 deg)."""
    return _fetch_ecmwf_pf_stack(cache_dir, run_time, lead_hour, model_name="ifs", tag="ens50")


def fetch_aifs_50_members_mslp(
    cache_dir: Path, run_time: datetime, lead_hour: int
) -> Optional[np.ndarray]:
    """Fetch ALL 50 individual perturbed ECMWF AIFS-ENS AI members (0.25 deg)."""
    return _fetch_ecmwf_pf_stack(cache_dir, run_time, lead_hour, model_name="aifs-ens", tag="aifs50")


def fetch_ukmo_10km_mslp(
    cache_dir: Path, run_time: datetime, lead_hour: int
) -> Optional[np.ndarray]:
    """Fetch Met Office UKMO Global 10km MSLP (~4 MB S3 NetCDF, 0-168h) onto the radar grid."""
    if lead_hour > 168:
        return None
    run_iso = run_time.strftime("%Y%m%dT%H00Z")
    valid_iso = (run_time + timedelta(hours=lead_hour)).strftime("%Y%m%dT%H00Z")
    pt_str = f"PT{lead_hour:04d}H00M"
    nc_path = cache_dir / f"ukmo_mslp_{run_iso}_f{lead_hour:03d}.nc"
    url = (
        f"https://met-office-atmospheric-model-data.s3.amazonaws.com/global-deterministic-10km/"
        f"{run_iso}/{valid_iso}-{pt_str}-pressure_at_mean_sea_level.nc"
    )
    try:
        if not (nc_path.exists() and nc_path.stat().st_size > 100_000):
            session = requests.Session()
            download_file_with_deadline(session, url, nc_path, max_seconds=20.0, connect_timeout=7.0, read_timeout=12.0)
        with ECCODES_LOCK:
            ds = xr.open_dataset(str(nc_path), engine="netcdf4")
            try:
                da = next(
                    v for n, v in ds.data_vars.items()
                    if "bnds" not in n.lower() and "bounds" not in n.lower() and "crs" not in n.lower() and v.ndim >= 2
                ).squeeze(drop=True)
                lat_c = next(c for c in da.coords if "lat" in c.lower())
                lon_c = next(c for c in da.coords if "lon" in c.lower())
                lat = np.asarray(da[lat_c].values, dtype=np.float64).copy()
                lon = np.asarray(da[lon_c].values, dtype=np.float64).copy()
                vals = np.asarray(da.values, dtype=np.float32).copy()
            finally:
                ds.close()
        try:
            nc_path.unlink()
        except OSError:
            pass
        mslp = vals / 100.0 if float(np.nanmedian(vals)) > 2000.0 else vals
        return interp_to_radar_grid(lat, lon, mslp)
    except Exception as exc:
        logger.debug("[RADAR-UKMO] Failed for +%dh: %s", lead_hour, exc)
        return None


def fetch_gefs_30_members_mslp(
    cache_dir: Path, run_time: datetime, lead_hour: int
) -> Optional[np.ndarray]:
    """
    Fetch ALL 30 individual perturbed NOAA GEFS members (gep01..gep30, 0.50 deg)
    in parallel from AWS S3 byte-range (:PRMSL:mean sea level:) -> (N, RADAR_H, RADAR_W) in hPa.
    """
    date_str = run_time.strftime("%Y%m%d")
    hh = f"{run_time.hour:02d}"
    fff = f"{lead_hour:03d}"
    npz_path = cache_dir / f"gefs30_msl_{date_str}{hh}_f{fff}.npz"
    if npz_path.exists():
        try:
            return np.load(npz_path)["mslp"].astype(np.float32)
        except Exception:
            pass

    def _fetch_member(m_idx: int) -> Optional[np.ndarray]:
        mem = f"gep{m_idx:02d}"
        base = f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{date_str}/{hh}/atmos/pgrb2ap5/{mem}.t{hh}z.pgrb2a.0p50.f{fff}"
        sess = requests.Session()
        fpath = cache_dir / f"{mem}_msl_{date_str}{hh}_f{fff}.grib2"
        try:
            idx_txt = download_bytes_with_deadline(sess, base + ".idx", max_seconds=10.0).decode("utf-8", errors="ignore")
            lines = [ln.strip() for ln in idx_txt.splitlines() if ln.strip()]
            offsets = []
            for ln in lines:
                parts = ln.split(":")
                if len(parts) >= 5:
                    try:
                        offsets.append((int(parts[1]), ln))
                    except ValueError:
                        pass
            rng = None
            for i, (sb, ln) in enumerate(offsets):
                if ":PRMSL:mean sea level:" in ln:
                    eb = offsets[i + 1][0] - 1 if i + 1 < len(offsets) else None
                    rng = (sb, eb)
                    break
            if rng is None:
                return None
            rhdr = f"bytes={rng[0]}-{rng[1]}" if rng[1] is not None else f"bytes={rng[0]}-"
            gdata = download_bytes_with_deadline(sess, base, max_seconds=12.0, headers={"Range": rhdr})
            fpath.write_bytes(gdata)
            lat, lon, vals = _read_single_grib(fpath)
            try:
                fpath.unlink()
            except OSError:
                pass
            mslp = vals / 100.0 if float(np.nanmedian(vals)) > 2000.0 else vals
            return interp_to_radar_grid(lat, lon, mslp)
        except Exception:
            if fpath.exists():
                try:
                    fpath.unlink()
                except OSError:
                    pass
            return None

    pool = ThreadPoolExecutor(max_workers=10)
    futs = [pool.submit(_fetch_member, m) for m in range(1, 31)]
    done, not_done = wait(futs, timeout=35.0)
    members: List[np.ndarray] = []
    for f in done:
        try:
            arr = f.result()
            if arr is not None:
                members.append(arr)
        except Exception:
            pass
    pool.shutdown(wait=False, cancel_futures=True)

    if not members:
        logger.warning("[RADAR-GEFS30] Zero GEFS members succeeded for +%dh.", lead_hour)
        return None

    stack = np.stack(members, axis=0).astype(np.float32)
    np.savez(npz_path, mslp=stack)
    logger.info("[RADAR-GEFS30] Loaded %d GEFS members for +%dh.", stack.shape[0], lead_hour)
    return stack
