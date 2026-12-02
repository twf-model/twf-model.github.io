from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from fetchers.base_fetcher import ModelFieldData

# Lat/lon boxes for per-domain consensus score computation
DOMAIN_CONSENSUS_BOXES: Dict[str, Tuple[float, float, float, float]] = {
    "europe": (28.0, 72.0, -42.0, 46.0),
    "europe_lcc": (25.0, 78.0, -60.0, 65.0),
    "nh": (15.0, 90.0, -180.0, 180.0),
    "turkey": (32.0, 46.0, 22.0, 46.0),
}


@dataclass
class BlendedEnsembleResult:
    """Output of the TWF Regional Super-Ensemble Blender."""

    system_name: str
    run_time: datetime  # UTC
    lead_hour: int
    lat: np.ndarray
    lon: np.ndarray
    z500: np.ndarray  # dam
    mslp: np.ndarray  # hPa
    t850: np.ndarray  # deg C
    z500_std: np.ndarray
    mslp_std: np.ndarray
    t850_std: np.ndarray
    active_models: List[str]
    active_model_ids: List[str]
    skipped_model_ids: List[str]
    consensus_score: float  # Europe default 0..100
    t500: Optional[np.ndarray] = None  # deg C
    t2m: Optional[np.ndarray] = None  # 2-meter surface temperature in deg C
    t2m_models: List[str] = field(default_factory=list)
    precip6h: Optional[np.ndarray] = None  # 6-hour PMM precipitation in mm
    precip_models: List[str] = field(default_factory=list)
    wind10m_kmh: Optional[np.ndarray] = None  # 10m mean wind speed in km/h (scalar-blended)
    u10: Optional[np.ndarray] = None  # 10m zonal wind in m/s (vector-blended for direction)
    v10: Optional[np.ndarray] = None  # 10m meridional wind in m/s (vector-blended for direction)
    wind_models: List[str] = field(default_factory=list)
    domain_consensus: Dict[str, float] = field(default_factory=dict)
    mean_effective_weights: Dict[str, float] = field(default_factory=dict)
    outlier_fraction: Dict[str, float] = field(default_factory=dict)
    dynamic_weights_applied: bool = False
    model_status: Dict[str, str] = field(default_factory=dict)


class RegionalSuperBlender:
    """
    Smooth Gaussian 2D regional weight blending with:
      - Lead-time adaptation (AIFS, ECMWF ENS, GEFS Mean weight boost after 120h)
      - Dynamic normalization when models are missing or past their max lead time
      - Grid-point outlier suppression (> 2 * std from median -> 50% weight penalty)
      - Probability-Matched Mean (PMM) for 6-hour precipitation (preserves sharp intensities)
      - Per-domain consensus/confidence score (0-100%)
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = copy.deepcopy(config)
        self.system_name = str(config.get("system", {}).get("name", "TWF"))
        self.blend_cfg = self.config.get("blending", {})

    def _lead_multiplier(self, model_id: str, lead_hour: int) -> float:
        """Increase AIFS, ECMWF ENS, and GEFS Mean weights smoothly after 120h."""
        lta = self.blend_cfg.get("lead_time_adaptation", {})
        start_h = float(lta.get("boost_start_hour", 120))
        max_h = float(lta.get("boost_max_hour", 240))

        if model_id == "ecmwf_aifs":
            max_mult = float(lta.get("aifs_max_multiplier", 1.45))
        elif model_id == "ecmwf_ens":
            max_mult = float(lta.get("ens_max_multiplier", 1.40))
        elif model_id == "gefs_mean":
            max_mult = float(lta.get("gefs_max_multiplier", 1.30))
        else:
            return 1.0

        if lead_hour <= start_h:
            return 1.0
        if lead_hour >= max_h:
            return max_mult
        frac = (lead_hour - start_h) / max(max_h - start_h, 1.0)
        return 1.0 + frac * (max_mult - 1.0)

    def build_spatial_weights(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        active_model_ids: List[str],
        lead_hour: int,
        custom_region_weights: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> np.ndarray:
        """Compute smooth 2D normalized weight tensor of shape (M, H, W)."""
        lon2d, lat2d = np.meshgrid(lon, lat)
        h, w = lat2d.shape
        m_count = len(active_model_ids)

        bg_weights = self.blend_cfg.get("background_weights", {})
        regions = self.blend_cfg.get("regions", {})
        bg_strength = 0.25

        region_envelopes: List[Tuple[np.ndarray, Dict[str, float]]] = []
        envelope_sum = np.full((h, w), bg_strength, dtype=np.float64)

        for r_key, r_cfg in regions.items():
            c_lat = float(r_cfg["center_lat"])
            c_lon = float(r_cfg["center_lon"])
            s_lat = max(float(r_cfg["sigma_lat"]), 0.5)
            s_lon = max(float(r_cfg["sigma_lon"]), 0.5)
            strength = float(r_cfg.get("strength", 1.0))

            g = strength * np.exp(
                -0.5 * (((lat2d - c_lat) / s_lat) ** 2 + ((lon2d - c_lon) / s_lon) ** 2)
            )
            r_w = (
                custom_region_weights[r_key]
                if (custom_region_weights and r_key in custom_region_weights)
                else r_cfg.get("weights", {})
            )
            region_envelopes.append((g, r_w))
            envelope_sum += g

        raw_weights = np.zeros((m_count, h, w), dtype=np.float64)

        for idx, mid in enumerate(active_model_ids):
            w_bg = float(bg_weights.get(mid, 0.125))
            w_num = np.full((h, w), bg_strength * w_bg, dtype=np.float64)
            for g, r_w in region_envelopes:
                w_num += g * float(r_w.get(mid, w_bg))
            w_map = w_num / envelope_sum
            w_map *= self._lead_multiplier(mid, lead_hour)
            raw_weights[idx] = np.maximum(w_map, 1e-6)

        w_sum = np.sum(raw_weights, axis=0, keepdims=True)
        return raw_weights / np.maximum(w_sum, 1e-12)

    def _blend_single_field(
        self,
        stack: np.ndarray,
        base_weights: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Blend a single variable stack (M, H, W) with outlier suppression & NaN normalization."""
        m_count = stack.shape[0]
        weights = base_weights.copy()

        valid_mask = np.isfinite(stack)
        weights = np.where(valid_mask, weights, 0.0)

        if m_count >= 2:
            field_std = np.nanstd(stack, axis=0).astype(np.float32)
        else:
            field_std = np.zeros(stack.shape[1:], dtype=np.float32)

        outlier_frac = 0.0
        out_cfg = self.blend_cfg.get("outlier_protection", {})
        if out_cfg.get("enabled", True) and m_count >= int(out_cfg.get("min_models", 3)):
            thresh = float(out_cfg.get("std_threshold", 2.0))
            penalty = float(out_cfg.get("penalty_factor", 0.5))

            med = np.nanmedian(stack, axis=0, keepdims=True)
            std_k = np.nanstd(stack, axis=0, keepdims=True)
            is_outlier = valid_mask & (std_k > 1e-6) & (np.abs(stack - med) > thresh * std_k)
            weights = np.where(is_outlier, weights * penalty, weights)
            outlier_frac = float(np.mean(is_outlier))

        w_sum = np.sum(weights, axis=0, keepdims=True)
        norm_w = np.divide(weights, w_sum, out=np.zeros_like(weights), where=w_sum > 1e-12)

        safe_stack = np.where(valid_mask, stack, 0.0)
        blended = np.sum(safe_stack * norm_w, axis=0).astype(np.float32)
        blended = np.where(w_sum[0] > 1e-12, blended, np.nan).astype(np.float32)

        return blended, field_std, norm_w, outlier_frac

    @staticmethod
    def _blend_precip_pmm(
        precip_stack: np.ndarray,
        weights: np.ndarray,
        lat: np.ndarray,
        lon: np.ndarray,
    ) -> np.ndarray:
        """
        Probability-Matched Mean (PMM) for 6-hour precipitation:
          - Spatial pattern/placement comes from the regional weighted ensemble mean
          - Intensity distribution (mm) is quantile-matched to the pooled member distribution
            inside the Europe-Atlantic-Turkey sector so heavy rainfall isn't smeared out.
        """
        valid = np.isfinite(precip_stack)
        w = np.where(valid, weights, 0.0)
        w_sum = np.sum(w, axis=0, keepdims=True)
        norm_w = np.divide(w, w_sum, out=np.zeros_like(w), where=w_sum > 1e-12)
        # Suppress GRIB quantization trace noise (< 0.20 mm) before PMM so dry land stays pure white
        clean_stack = np.where(valid & (precip_stack >= 0.20), precip_stack, 0.0)
        p_mean = np.sum(clean_stack * norm_w, axis=0).astype(np.float32)

        if precip_stack.shape[0] < 2:
            return p_mean

        # Apply PMM over the European-Atlantic-Turkey analysis sector
        lat_m = (lat >= 20.0) & (lat <= 78.0)
        lon_m = (lon >= -65.0) & (lon <= 60.0)
        sub_mean = p_mean[np.ix_(lat_m, lon_m)]
        sub_members = np.nan_to_num(clean_stack[:, lat_m, :][:, :, lon_m], nan=0.0)

        flat_mean = sub_mean.ravel()
        n = flat_mean.size
        if n == 0 or float(np.max(flat_mean)) < 0.2:
            return p_mean

        # Pooled sorted distribution across all participating precip models, downsampled to size n
        pooled = np.sort(sub_members.ravel())
        m_cnt = sub_members.shape[0]
        matched_vals = pooled[m_cnt // 2 :: m_cnt][:n]
        if matched_vals.size < n:
            matched_vals = np.pad(matched_vals, (0, n - matched_vals.size), mode="edge")

        order = np.argsort(flat_mean)
        pmm_flat = np.zeros(n, dtype=np.float32)
        pmm_flat[order] = matched_vals.astype(np.float32)

        # Keep very low-probability trace dry (< 0.20 mm in weighted mean stays 0)
        pmm_flat = np.where(flat_mean >= 0.20, pmm_flat, 0.0)

        out = p_mean.copy()
        out[np.ix_(lat_m, lon_m)] = pmm_flat.reshape(sub_mean.shape)
        return out

    def _compute_box_consensus(
        self,
        z500_std: np.ndarray,
        mslp_std: np.ndarray,
        t850_std: np.ndarray,
        num_models: int,
        lat: np.ndarray,
        lon: np.ndarray,
        box: Optional[Tuple[float, float, float, float]] = None,
    ) -> float:
        """Compute 0-100% consensus/confidence score inside a lat/lon bounding box."""
        if num_models <= 1:
            return 50.0

        c_cfg = self.blend_cfg.get("consensus", {})
        z_ref = float(c_cfg.get("z500_ref_std_dam", 9.0))
        p_ref = float(c_cfg.get("mslp_ref_std_hpa", 6.5))
        t_ref = float(c_cfg.get("t850_ref_std_c", 4.0))
        mw = c_cfg.get("metric_weights", {"z500": 0.45, "mslp": 0.30, "t850": 0.25})

        if box is not None:
            lat0, lat1, lon0, lon1 = box
            lat_m = (lat >= lat0) & (lat <= lat1)
            lon_m = (lon >= lon0) & (lon <= lon1)
            if np.any(lat_m) and np.any(lon_m):
                z_s = z500_std[np.ix_(lat_m, lon_m)]
                p_s = mslp_std[np.ix_(lat_m, lon_m)]
                t_s = t850_std[np.ix_(lat_m, lon_m)]
            else:
                z_s, p_s, t_s = z500_std, mslp_std, t850_std
        else:
            z_s, p_s, t_s = z500_std, mslp_std, t850_std

        z_ratio = float(np.nanmean(z_s)) / max(z_ref, 1e-6)
        p_ratio = float(np.nanmean(p_s)) / max(p_ref, 1e-6)
        t_ratio = float(np.nanmean(t_s)) / max(t_ref, 1e-6)

        combined_ratio = (
            float(mw.get("z500", 0.45)) * z_ratio
            + float(mw.get("mslp", 0.30)) * p_ratio
            + float(mw.get("t850", 0.25)) * t_ratio
        )

        score = 100.0 * float(np.exp(-0.75 * combined_ratio))
        return round(float(np.clip(score, 0.0, 100.0)), 1)

    def blend(
        self,
        model_fields: List[ModelFieldData],
        run_time: datetime,
        lead_hour: int,
        all_requested_ids: Optional[List[str]] = None,
        custom_region_weights: Optional[Dict[str, Dict[str, float]]] = None,
        dynamic_weights_applied: bool = False,
        model_status: Optional[Dict[str, str]] = None,
    ) -> BlendedEnsembleResult:
        if not model_fields:
            raise ValueError("Cannot blend: zero models available for this run/lead hour.")

        lat = model_fields[0].lat
        lon = model_fields[0].lon
        active_ids = [m.model_id for m in model_fields]
        active_labels = [m.label for m in model_fields]
        skipped_ids = [mid for mid in (all_requested_ids or []) if mid not in active_ids]

        base_weights = self.build_spatial_weights(
            lat=lat,
            lon=lon,
            active_model_ids=active_ids,
            lead_hour=lead_hour,
            custom_region_weights=custom_region_weights,
        )

        z_stack = np.stack([m.z500 for m in model_fields], axis=0)
        p_stack = np.stack([m.mslp for m in model_fields], axis=0)
        t_stack = np.stack([m.t850 for m in model_fields], axis=0)

        z500_b, z500_std, w_z, out_z = self._blend_single_field(z_stack, base_weights)
        mslp_b, mslp_std, w_p, out_p = self._blend_single_field(p_stack, base_weights)
        t850_b, t850_std, w_t, out_t = self._blend_single_field(t_stack, base_weights)

        # Blend optional T500 across participating models
        t500_b = None
        t500_indices = [i for i, m in enumerate(model_fields) if m.t500 is not None]
        if t500_indices:
            t5_stack = np.stack([model_fields[i].t500 for i in t500_indices], axis=0)
            t5_w = base_weights[t500_indices]
            t5_w = t5_w / np.maximum(np.sum(t5_w, axis=0, keepdims=True), 1e-12)
            t500_b, _, _, _ = self._blend_single_field(t5_stack, t5_w)

        # Blend optional 2m surface temperature across participating models
        t2m_b = None
        t2m_labels: List[str] = []
        t2m_indices = [i for i, m in enumerate(model_fields) if m.t2m is not None]
        if t2m_indices:
            t2_stack = np.stack([model_fields[i].t2m for i in t2m_indices], axis=0)
            t2_w = base_weights[t2m_indices]
            t2_w = t2_w / np.maximum(np.sum(t2_w, axis=0, keepdims=True), 1e-12)
            t2m_b, _, _, _ = self._blend_single_field(t2_stack, t2_w)
            t2m_labels = [model_fields[i].label for i in t2m_indices]

        # Blend optional 6-hour precipitation via PMM across participating models
        precip6h_b = None
        precip_labels: List[str] = []
        p6_indices = [i for i, m in enumerate(model_fields) if m.precip6h is not None]
        if p6_indices:
            p6_stack = np.stack([model_fields[i].precip6h for i in p6_indices], axis=0)
            p6_w = base_weights[p6_indices]
            p6_w = p6_w / np.maximum(np.sum(p6_w, axis=0, keepdims=True), 1e-12)
            precip6h_b = self._blend_precip_pmm(p6_stack, p6_w, lat, lon)
            precip_labels = [model_fields[i].label for i in p6_indices]

        # Blend optional 10m wind: scalar-blended speed (km/h) preserves peak winds,
        # vector-blended (u10, v10) gives consensus wind direction arrows
        wind10m_kmh_b = None
        u10_b = None
        v10_b = None
        wind_labels: List[str] = []
        w_indices = [
            i for i, m in enumerate(model_fields)
            if m.u10 is not None and m.v10 is not None
        ]
        if w_indices:
            u_stack = np.stack([model_fields[i].u10 for i in w_indices], axis=0)
            v_stack = np.stack([model_fields[i].v10 for i in w_indices], axis=0)
            spd_stack = np.hypot(u_stack, v_stack).astype(np.float32) * 3.6
            w_w = base_weights[w_indices]
            w_w = w_w / np.maximum(np.sum(w_w, axis=0, keepdims=True), 1e-12)
            wind10m_kmh_b, _, _, _ = self._blend_single_field(spd_stack, w_w)
            u10_b, _, _, _ = self._blend_single_field(u_stack, w_w)
            v10_b, _, _, _ = self._blend_single_field(v_stack, w_w)
            wind_labels = [model_fields[i].label for i in w_indices]

        # Per-domain consensus scores
        domain_consensus: Dict[str, float] = {}
        for d_key, box in DOMAIN_CONSENSUS_BOXES.items():
            domain_consensus[d_key] = self._compute_box_consensus(
                z500_std, mslp_std, t850_std, len(model_fields), lat, lon, box=box
            )

        # Default overall consensus = Europe domain consensus
        consensus = domain_consensus.get("europe", 50.0)

        mean_eff = {
            active_ids[i]: round(float(np.nanmean((w_z[i] + w_p[i] + w_t[i]) / 3.0)), 4)
            for i in range(len(active_ids))
        }

        return BlendedEnsembleResult(
            system_name=self.system_name,
            run_time=run_time,
            lead_hour=lead_hour,
            lat=lat,
            lon=lon,
            z500=z500_b,
            mslp=mslp_b,
            t850=t850_b,
            t500=t500_b,
            t2m=t2m_b,
            t2m_models=t2m_labels,
            precip6h=precip6h_b,
            precip_models=precip_labels,
            wind10m_kmh=wind10m_kmh_b,
            u10=u10_b,
            v10=v10_b,
            wind_models=wind_labels,
            z500_std=z500_std,
            mslp_std=mslp_std,
            t850_std=t850_std,
            active_models=active_labels,
            active_model_ids=active_ids,
            skipped_model_ids=skipped_ids,
            consensus_score=consensus,
            domain_consensus=domain_consensus,
            mean_effective_weights=mean_eff,
            outlier_fraction={
                "z500": round(out_z, 4),
                "mslp": round(out_p, 4),
                "t850": round(out_t, 4),
            },
            dynamic_weights_applied=dynamic_weights_applied,
            model_status=model_status or {},
        )
