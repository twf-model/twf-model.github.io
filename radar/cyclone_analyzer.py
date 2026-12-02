from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter

from .data_sources import RADAR_LAT, RADAR_LON, RADAR_SHAPE, interp_to_radar_grid

logger = logging.getLogger(__name__)

# 3 Sea Monitoring Basins around Turkey
SEA_BOXES: Dict[str, Dict[str, Any]] = {
    "ege": {
        "name_tr": "Ege Denizi",
        "lat_min": 35.0,
        "lat_max": 41.0,
        "lon_min": 22.0,
        "lon_max": 27.8,
    },
    "akdeniz": {
        "name_tr": "Doğu Akdeniz (Girit–Rodos–Kıbrıs)",
        "lat_min": 32.0,
        "lat_max": 37.2,
        "lon_min": 23.0,
        "lon_max": 36.5,
    },
    "karadeniz": {
        "name_tr": "Karadeniz",
        "lat_min": 40.9,
        "lat_max": 45.8,
        "lon_min": 27.5,
        "lon_max": 42.0,
    },
}

# Turkish geographic hotspot labels for detected AB centers
GEO_ANCHORS: List[Tuple[float, float, str]] = [
    (35.3, 25.0, "Girit Açıkları"),
    (36.0, 27.8, "Girit – Rodos Arası"),
    (36.4, 30.6, "Antalya Körfezi"),
    (35.2, 31.8, "Kıbrıs Batısı"),
    (34.7, 34.2, "Kıbrıs Güneyi / Doğusu"),
    (36.2, 35.4, "İskenderun – Kıbrıs Hattı"),
    (34.0, 27.5, "Güneydoğu Akdeniz"),
    (37.5, 25.2, "Güney Ege (Kikladlar)"),
    (39.0, 25.4, "Orta Ege (Midilli – Sakız)"),
    (40.3, 25.2, "Kuzey Ege (Saros – Çanakkale)"),
    (40.7, 28.2, "Marmara Denizi"),
    (41.9, 29.3, "Batı Karadeniz (İstanbul Açıkları)"),
    (42.5, 32.8, "Batı–Orta Karadeniz (Sinop–Zonguldak)"),
    (42.4, 36.8, "Orta Karadeniz (Samsun Açıkları)"),
    (42.2, 40.2, "Doğu Karadeniz (Trabzon–Batum)"),
    (44.2, 33.8, "Kırım Güneyi (Karadeniz)"),
    (43.5, 29.0, "Kuzeybatı Karadeniz"),
]


def nearest_sea_label(lat: float, lon: float) -> str:
    best_name = "Doğu Akdeniz / Türkiye"
    best_d = 1e9
    for alat, alon, name in GEO_ANCHORS:
        d = (lat - alat) ** 2 + (lon - alon) ** 2
        if d < best_d:
            best_d = d
            best_name = name
    return best_name


@dataclass
class DetectedCenter:
    lat: float
    lon: float
    min_p_hpa: float
    prominence_hpa: float
    source: str  # "ens", "gefs", "icon_eu", "gfs"
    weight: float = 1.0


@dataclass
class RadarStepAnalysis:
    run_time: datetime
    lead_hour: int
    lat: np.ndarray
    lon: np.ndarray
    # Grids
    ens_mean_mslp: np.ndarray  # hPa
    strike_prob_pct: np.ndarray  # 0..100% spatial AB center probability heatmap
    sst_c: Optional[np.ndarray]  # real satellite SST (C)
    sst_minus_t500: Optional[np.ndarray]  # C (sea fuel)
    sst_minus_t850: Optional[np.ndarray]  # C
    jet300_kt: Optional[np.ndarray]  # knots
    u300: Optional[np.ndarray]
    v300: Optional[np.ndarray]
    absv500: Optional[np.ndarray]  # 1e-5 s^-1
    cape: Optional[np.ndarray]  # J/kg
    icon_eu_lat: Optional[np.ndarray]
    icon_eu_lon: Optional[np.ndarray]
    icon_eu_mslp: Optional[np.ndarray]
    # Detected centers & summaries
    member_centers: List[DetectedCenter] = field(default_factory=list)
    total_members: int = 0
    ens_count: int = 0
    aifs_count: int = 0
    gefs_count: int = 0
    icon_eu_available: bool = False
    ukmo_available: bool = False
    sst_source: str = ""
    sea_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    overall_ab_prob: float = 0.0
    dominant_sea: str = ""
    dominant_location: str = "Belirgin AB yok"


class TurkeyABRadarAnalyzer:
    """
    Multi-source Tepki AB (cyclogenesis) detector & physical fuel analyzer for
    Turkey and its 3 seas (Aegean, Eastern Med, Black Sea).
    """

    def __init__(self) -> None:
        self.lat = RADAR_LAT
        self.lon = RADAR_LON
        self.lon2d, self.lat2d = np.meshgrid(self.lon, self.lat)
        # Precompute boolean masks for the 3 seas
        self.sea_masks: Dict[str, np.ndarray] = {}
        for key, box in SEA_BOXES.items():
            self.sea_masks[key] = (
                (self.lat2d >= box["lat_min"])
                & (self.lat2d <= box["lat_max"])
                & (self.lon2d >= box["lon_min"])
                & (self.lon2d <= box["lon_max"])
            )

    def _detect_closed_lows(
        self, mslp_2d: np.ndarray, source: str, weight: float = 1.0
    ) -> List[DetectedCenter]:
        """
        Detect genuine closed cyclonic lows (Tepki AB) in a single MSLP field:
          - Local minimum in a 9x9 (~2.25 deg) neighborhood
          - Central pressure <= 1014.5 hPa
          - Surrounding ~2.5 deg ring mean pressure at least +2.2 hPa higher (true closed circulation)
        """
        arr = np.nan_to_num(mslp_2d, nan=1025.0).astype(np.float32)
        smooth = gaussian_filter(arr, sigma=1.0, mode="nearest")
        local_min = minimum_filter(smooth, size=9, mode="nearest")
        is_min = (smooth == local_min) & (smooth <= 1014.5)

        h, w = smooth.shape
        # Exclude 3-pixel border edge artifacts
        is_min[:3, :] = False
        is_min[-3:, :] = False
        is_min[:, :3] = False
        is_min[:, -3:] = False

        ys, xs = np.nonzero(is_min)
        centers: List[DetectedCenter] = []
        ring_r = 9  # ~2.25 degrees radius on 0.25 deg grid
        for y, x in zip(ys, xs):
            p_center = float(smooth[y, x])
            y0, y1 = max(0, y - ring_r), min(h, y + ring_r + 1)
            x0, x1 = max(0, x - ring_r), min(w, x + ring_r + 1)
            patch = smooth[y0:y1, x0:x1]
            # Perimeter ring of the patch
            ring_vals = np.concatenate([patch[0, :], patch[-1, :], patch[1:-1, 0], patch[1:-1, -1]])
            prominence = float(np.mean(ring_vals) - p_center)
            if prominence >= 2.0 or (p_center <= 1007.0 and prominence >= 1.4):
                centers.append(
                    DetectedCenter(
                        lat=float(self.lat[y]),
                        lon=float(self.lon[x]),
                        min_p_hpa=p_center,
                        prominence_hpa=prominence,
                        source=source,
                        weight=weight,
                    )
                )
        return centers

    def analyze_step(
        self,
        run_time: datetime,
        lead_hour: int,
        ens50_mslp: Optional[np.ndarray],
        aifs50_mslp: Optional[np.ndarray],
        gefs30_mslp: Optional[np.ndarray],
        gfs_dyn: Dict[str, np.ndarray],
        icon_eu_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        ukmo_mslp: Optional[np.ndarray],
        sst_c: Optional[np.ndarray],
        sst_source: str,
        prev24_sea_min_p: Optional[Dict[str, float]] = None,
    ) -> RadarStepAnalysis:
        """Combine 130 individual ensemble members (50 IFS + 50 AIFS-AI + 30 GEFS) + ICON-EU 6.5km + UKMO 10km + Satellite SST."""
        all_members: List[Tuple[np.ndarray, str, float]] = []
        ens_n = 0
        aifs_n = 0
        gefs_n = 0

        # Optimal skill-balanced ensemble weighting:
        # 50 ECMWF IFS ENS = 40%, 50 ECMWF AIFS-ENS (AI) = 35%, 30 NOAA GEFS = 25%
        if ens50_mslp is not None and ens50_mslp.shape[0] > 0:
            ens_n = int(ens50_mslp.shape[0])
            w_ens = 0.40 / ens_n
            for i in range(ens_n):
                all_members.append((ens50_mslp[i], "ens", w_ens))

        if aifs50_mslp is not None and aifs50_mslp.shape[0] > 0:
            aifs_n = int(aifs50_mslp.shape[0])
            w_aifs = 0.35 / aifs_n
            for i in range(aifs_n):
                all_members.append((aifs50_mslp[i], "aifs", w_aifs))

        if gefs30_mslp is not None and gefs30_mslp.shape[0] > 0:
            gefs_n = int(gefs30_mslp.shape[0])
            w_gefs = 0.25 / gefs_n
            for i in range(gefs_n):
                all_members.append((gefs30_mslp[i], "gefs", w_gefs))

        # Re-normalize member weights if any ensemble subset is missing
        total_w = sum(w for _, _, w in all_members)
        if total_w > 0:
            all_members = [(arr, src, w / total_w) for arr, src, w in all_members]
        elif "mslp" in gfs_dyn:
            all_members = [(gfs_dyn["mslp"], "gfs", 1.0)]

        total_members = ens_n + aifs_n + gefs_n
        ens_mean_mslp = np.mean([arr for arr, _, _ in all_members], axis=0).astype(np.float32)

        # Detect closed lows in every single member & build spatial strike probability heatmap
        member_centers: List[DetectedCenter] = []
        strike_weight_grid = np.zeros(RADAR_SHAPE, dtype=np.float32)

        # Per-sea member hit accumulators
        sea_hit_w = {k: 0.0 for k in SEA_BOXES}
        sea_deep_w = {k: 0.0 for k in SEA_BOXES}
        sea_hit_count = {k: 0 for k in SEA_BOXES}
        sea_hit_pressures: Dict[str, List[float]] = {k: [] for k in SEA_BOXES}
        sea_hit_coords: Dict[str, List[Tuple[float, float, float]]] = {k: [] for k in SEA_BOXES}

        # Strike radius (~1.25 deg) for spatial probability map
        radius_deg = 1.35

        for arr, src, w in all_members:
            centers = self._detect_closed_lows(arr, source=src, weight=w)
            member_centers.extend(centers)

            # Member-level hit grid (capped at 1 hit per pixel per member)
            if centers:
                hit_map = np.zeros(RADAR_SHAPE, dtype=bool)
                for c in centers:
                    d2 = (self.lat2d - c.lat) ** 2 + (self.lon2d - c.lon) ** 2
                    hit_map |= d2 <= (radius_deg ** 2)
                strike_weight_grid[hit_map] += w

            # Basin-level hits
            for skey, box in SEA_BOXES.items():
                in_box = [
                    c
                    for c in centers
                    if box["lat_min"] <= c.lat <= box["lat_max"] and box["lon_min"] <= c.lon <= box["lon_max"]
                ]
                if in_box:
                    best_c = min(in_box, key=lambda c: c.min_p_hpa)
                    sea_hit_w[skey] += w
                    sea_hit_count[skey] += 1
                    sea_hit_pressures[skey].append(best_c.min_p_hpa)
                    sea_hit_coords[skey].append((best_c.lat, best_c.lon, best_c.min_p_hpa))
                    if best_c.min_p_hpa <= 1006.0 or best_c.prominence_hpa >= 4.5:
                        sea_deep_w[skey] += w

        strike_prob_pct = gaussian_filter(strike_weight_grid * 100.0, sigma=1.1, mode="nearest")
        strike_prob_pct = np.clip(strike_prob_pct, 0.0, 100.0).astype(np.float32)

        # ICON-EU 6.5 km Limited-Area & UKMO 10 km Global confirmation
        icon_eu_lat = icon_eu_lon = icon_eu_mslp = None
        icon_eu_centers: List[DetectedCenter] = []
        if icon_eu_tuple is not None:
            icon_eu_lat, icon_eu_lon, icon_eu_mslp = icon_eu_tuple
            icon_on_radar = interp_to_radar_grid(icon_eu_lat, icon_eu_lon, icon_eu_mslp)
            icon_eu_centers = self._detect_closed_lows(icon_on_radar, source="icon_eu", weight=1.0)

        ukmo_centers: List[DetectedCenter] = []
        if ukmo_mslp is not None:
            ukmo_centers = self._detect_closed_lows(ukmo_mslp, source="ukmo", weight=1.0)

        # Physical Sea Fuel & Upper-Air Triggers (Satellite SST + GFS 300 hPa Jet + 500 hPa Vort + CAPE)
        t500 = gfs_dyn.get("t500")
        t850 = gfs_dyn.get("t850")
        jet300 = gfs_dyn.get("jet300_kt")
        absv500 = gfs_dyn.get("absv500")
        cape = gfs_dyn.get("cape")

        sst_minus_t500 = None
        sst_minus_t850 = None
        if sst_c is not None and t500 is not None:
            sst_minus_t500 = (sst_c - t500).astype(np.float32)
        if sst_c is not None and t850 is not None:
            sst_minus_t850 = (sst_c - t850).astype(np.float32)

        # Compute comprehensive per-sea metrics
        sea_stats: Dict[str, Dict[str, Any]] = {}
        for skey, box in SEA_BOXES.items():
            mask = self.sea_masks[skey]
            ab_prob = round(float(np.clip(sea_hit_w[skey] * 100.0, 0.0, 100.0)), 1)
            deep_prob = round(float(np.clip(sea_deep_w[skey] * 100.0, 0.0, 100.0)), 1)

            # Sea water pixels only (where satellite SST is valid)
            if sst_c is not None:
                water_mask = mask & np.isfinite(sst_c)
            else:
                water_mask = mask

            sst_mean = float(np.nanmean(sst_c[water_mask])) if (sst_c is not None and np.any(water_mask)) else None
            st500_max = float(np.nanpercentile(sst_minus_t500[water_mask], 95)) if (sst_minus_t500 is not None and np.any(water_mask)) else None
            st850_max = float(np.nanpercentile(sst_minus_t850[water_mask], 95)) if (sst_minus_t850 is not None and np.any(water_mask)) else None
            jet_max = float(np.nanpercentile(jet300[mask], 95)) if jet300 is not None else None
            vort_max = float(np.nanpercentile(absv500[mask], 95)) if absv500 is not None else None
            cape_max = float(np.nanpercentile(cape[water_mask], 95)) if (cape is not None and np.any(water_mask)) else None

            # Physical Cyclogenesis Fuel Index (0..100) from non-MSLP physical drivers:
            # 1) SST-T500 (30..45 C -> 0..40 pts)
            # 2) SST-T850 (8..18 C -> 0..20 pts)
            # 3) 300 hPa Jet Streak (50..120 kt -> 0..20 pts)
            # 4) 500 hPa Absolute Vorticity (10..24 e-5 s^-1 -> 0..15 pts)
            # 5) Marine CAPE (50..800 J/kg -> 0..5 pts)
            p_st5 = np.clip(((st500_max or 28.0) - 30.0) / 14.0, 0.0, 1.0) * 40.0
            p_st8 = np.clip(((st850_max or 6.0) - 8.0) / 10.0, 0.0, 1.0) * 20.0
            p_jet = np.clip(((jet_max or 40.0) - 50.0) / 70.0, 0.0, 1.0) * 20.0
            p_vrt = np.clip(((vort_max or 9.0) - 10.0) / 14.0, 0.0, 1.0) * 15.0
            p_cap = np.clip(((cape_max or 0.0) - 50.0) / 750.0, 0.0, 1.0) * 5.0
            fuel_score = round(float(p_st5 + p_st8 + p_jet + p_vrt + p_cap), 1)

            # Mean & deepest MSLP in this basin
            mean_basin_min = float(np.nanmin(ens_mean_mslp[mask]))
            mean_hit_p = float(np.mean(sea_hit_pressures[skey])) if sea_hit_pressures[skey] else mean_basin_min
            deepest_p = float(np.min(sea_hit_pressures[skey])) if sea_hit_pressures[skey] else mean_basin_min

            # 24-hour deepening delta (negative = deepening!)
            dp_24h = None
            if prev24_sea_min_p and skey in prev24_sea_min_p:
                dp_24h = round(mean_basin_min - prev24_sea_min_p[skey], 1)

            # ICON-EU 6.5km & UKMO 10km confirmations in this sea
            icon_in_box = [
                c
                for c in icon_eu_centers
                if box["lat_min"] <= c.lat <= box["lat_max"] and box["lon_min"] <= c.lon <= box["lon_max"]
            ]
            icon_eu_min_p = round(min(c.min_p_hpa for c in icon_in_box), 1) if icon_in_box else None

            ukmo_in_box = [
                c
                for c in ukmo_centers
                if box["lat_min"] <= c.lat <= box["lat_max"] and box["lon_min"] <= c.lon <= box["lon_max"]
            ]
            ukmo_min_p = round(min(c.min_p_hpa for c in ukmo_in_box), 1) if ukmo_in_box else None

            # Most probable AB center coordinates & Turkish geographic name
            if sea_hit_coords[skey]:
                c_lat = float(np.mean([x[0] for x in sea_hit_coords[skey]]))
                c_lon = float(np.mean([x[1] for x in sea_hit_coords[skey]]))
                loc_label = nearest_sea_label(c_lat, c_lon)
            else:
                c_lat = c_lon = None
                loc_label = "Belirgin AB merkezi yok"

            # Risk level classification
            if ab_prob >= 60.0 or (ab_prob >= 45.0 and fuel_score >= 60.0):
                risk_level = "YÜKSEK"
            elif ab_prob >= 30.0 or (ab_prob >= 20.0 and fuel_score >= 55.0):
                risk_level = "ORTA"
            elif ab_prob >= 12.0:
                risk_level = "DÜŞÜK"
            else:
                risk_level = "ZAYIF"

            sea_stats[skey] = {
                "name_tr": box["name_tr"],
                "ab_prob_pct": ab_prob,
                "deep_ab_prob_pct": deep_prob,
                "member_hits": sea_hit_count[skey],
                "total_members": total_members,
                "mean_min_p_hpa": round(mean_hit_p, 1),
                "deepest_p_hpa": round(deepest_p, 1),
                "basin_mean_min_hpa": round(mean_basin_min, 1),
                "dp_24h_hpa": dp_24h,
                "icon_eu_confirmed": icon_eu_min_p is not None,
                "icon_eu_min_p_hpa": icon_eu_min_p,
                "ukmo_confirmed": ukmo_min_p is not None,
                "ukmo_min_p_hpa": ukmo_min_p,
                "center_lat": round(c_lat, 2) if c_lat is not None else None,
                "center_lon": round(c_lon, 2) if c_lon is not None else None,
                "location_tr": loc_label,
                "sst_mean_c": round(sst_mean, 1) if sst_mean is not None else None,
                "sst_minus_t500_c": round(st500_max, 1) if st500_max is not None else None,
                "sst_minus_t850_c": round(st850_max, 1) if st850_max is not None else None,
                "jet300_max_kt": round(jet_max, 0) if jet_max is not None else None,
                "vort500_max": round(vort_max, 1) if vort_max is not None else None,
                "cape_max": round(cape_max, 0) if cape_max is not None else None,
                "fuel_score": fuel_score,
                "risk_level": risk_level,
            }

        best_sea = max(sea_stats.keys(), key=lambda k: (sea_stats[k]["ab_prob_pct"], sea_stats[k]["fuel_score"]))
        overall_prob = sea_stats[best_sea]["ab_prob_pct"]
        dom_loc = sea_stats[best_sea]["location_tr"] if overall_prob >= 10.0 else "3 Denizde Belirgin AB Yok"

        return RadarStepAnalysis(
            run_time=run_time,
            lead_hour=lead_hour,
            lat=self.lat,
            lon=self.lon,
            ens_mean_mslp=ens_mean_mslp,
            strike_prob_pct=strike_prob_pct,
            sst_c=sst_c,
            sst_minus_t500=sst_minus_t500,
            sst_minus_t850=sst_minus_t850,
            jet300_kt=jet300,
            u300=gfs_dyn.get("u300"),
            v300=gfs_dyn.get("v300"),
            absv500=absv500,
            cape=cape,
            icon_eu_lat=icon_eu_lat,
            icon_eu_lon=icon_eu_lon,
            icon_eu_mslp=icon_eu_mslp,
            member_centers=member_centers,
            total_members=total_members,
            ens_count=ens_n,
            aifs_count=aifs_n,
            gefs_count=gefs_n,
            icon_eu_available=icon_eu_mslp is not None,
            ukmo_available=ukmo_mslp is not None,
            sst_source=sst_source,
            sea_stats=sea_stats,
            overall_ab_prob=overall_prob,
            dominant_sea=sea_stats[best_sea]["name_tr"],
            dominant_location=dom_loc,
        )

    def compare_metar_with_model(
        self, metar_stations: List[Dict[str, Any]], model_mslp_now: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Compare live coastal/island METAR pressure against the nearest current valid model hour."""
        enriched: List[Dict[str, Any]] = []
        for st in metar_stations:
            ilat = int(np.argmin(np.abs(self.lat - st["lat"])))
            ilon = int(np.argmin(np.abs(self.lon - st["lon"])))
            mod_p = float(model_mslp_now[ilat, ilon])
            obs_p = float(st["obs_mslp"])
            diff = round(obs_p - mod_p, 1)
            row = dict(st)
            row["model_mslp"] = round(mod_p, 1)
            row["diff_hpa"] = diff
            if obs_p <= 1014.0 and diff <= -2.0:
                row["signal"] = "AB ERKEN DERİNLEŞİYOR"
            elif obs_p > 1014.0 and diff <= -2.5:
                row["signal"] = "YB GEVŞİYOR"
            elif mod_p <= 1014.0 and diff >= 2.5:
                row["signal"] = "MODEL FAZLA DERİN"
            else:
                row["signal"] = "UYUMLU"
            enriched.append(row)
        enriched.sort(key=lambda x: x["diff_hpa"])
        return enriched
