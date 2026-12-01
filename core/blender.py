from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from fetchers.base_fetcher import ModelFieldData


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
    active_models: List[str]  # short labels e.g. ["IFS", "AIFS", "GFS", "ICON"]
    active_model_ids: List[str]
    skipped_model_ids: List[str]
    consensus_score: float  # 0..100
    mean_effective_weights: Dict[str, float] = field(default_factory=dict)
    outlier_fraction: Dict[str, float] = field(default_factory=dict)
    dynamic_weights_applied: bool = False
    model_status: Dict[str, str] = field(default_factory=dict)


class RegionalSuperBlender:
    """
    Smooth Gaussian 2D regional weight blending with:
      - Lead-time adaptation (AIFS weight boost after 120h)
      - Dynamic normalization when models are missing or past their max lead time
      - Grid-point outlier suppression (> 2 * std from median -> 50% weight penalty)
      - Inter-model consensus/confidence score (0-100%)
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = copy.deepcopy(config)
        self.system_name = str(config.get("system", {}).get("name", "TWF"))
        self.blend_cfg = self.config.get("blending", {})

    def _lead_multiplier(self, model_id: str, lead_hour: int) -> float:
        """Increase AIFS and GEFS Mean weights smoothly after 120h."""
        lta = self.blend_cfg.get("lead_time_adaptation", {})
        start_h = float(lta.get("boost_start_hour", lta.get("aifs_boost_start_hour", 120)))
        max_h = float(lta.get("boost_max_hour", lta.get("aifs_boost_max_hour", 240)))

        if model_id == "ecmwf_aifs":
            max_mult = float(lta.get("aifs_max_multiplier", 1.45))
        elif model_id == "gefs_mean":
            max_mult = float(lta.get("gefs_max_multiplier", 1.35))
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
        """
        Compute smooth 2D normalized weight tensor of shape (M, H, W)
        for the active models using Gaussian regional envelopes.
        """
        lon2d, lat2d = np.meshgrid(lon, lat)
        h, w = lat2d.shape
        m_count = len(active_model_ids)

        bg_weights = self.blend_cfg.get("background_weights", {})
        regions = self.blend_cfg.get("regions", {})
        bg_strength = 0.25

        # Precompute Gaussian envelope per region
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

            # Lead-time adaptation: boost AIFS and GEFS Mean after 120h
            w_map *= self._lead_multiplier(mid, lead_hour)

            raw_weights[idx] = np.maximum(w_map, 1e-6)

        # Normalize to sum to 1.0 at every grid point
        w_sum = np.sum(raw_weights, axis=0, keepdims=True)
        norm_weights = raw_weights / np.maximum(w_sum, 1e-12)
        return norm_weights

    def _blend_single_field(
        self,
        stack: np.ndarray,
        base_weights: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Blend a single variable stack (M, H, W) with grid-point outlier suppression
        and NaN-safe dynamic weight normalization.
        """
        m_count = stack.shape[0]
        weights = base_weights.copy()

        # Mask out NaN values in individual models
        valid_mask = np.isfinite(stack)
        weights = np.where(valid_mask, weights, 0.0)

        # Compute inter-model std for spread & outlier detection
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

        # Re-normalize weights to 1.0 at every grid point
        w_sum = np.sum(weights, axis=0, keepdims=True)
        norm_w = np.divide(weights, w_sum, out=np.zeros_like(weights), where=w_sum > 1e-12)

        safe_stack = np.where(valid_mask, stack, 0.0)
        blended = np.sum(safe_stack * norm_w, axis=0).astype(np.float32)
        blended = np.where(w_sum[0] > 1e-12, blended, np.nan).astype(np.float32)

        return blended, field_std, norm_w, outlier_frac

    def _compute_consensus_score(
        self,
        z500_std: np.ndarray,
        mslp_std: np.ndarray,
        t850_std: np.ndarray,
        num_models: int,
    ) -> float:
        """Compute 0-100% consensus/confidence score from inter-model spread."""
        if num_models <= 1:
            return 50.0

        c_cfg = self.blend_cfg.get("consensus", {})
        z_ref = float(c_cfg.get("z500_ref_std_dam", 9.0))
        p_ref = float(c_cfg.get("mslp_ref_std_hpa", 6.5))
        t_ref = float(c_cfg.get("t850_ref_std_c", 4.0))
        mw = c_cfg.get("metric_weights", {"z500": 0.45, "mslp": 0.30, "t850": 0.25})

        z_ratio = float(np.nanmean(z500_std)) / max(z_ref, 1e-6)
        p_ratio = float(np.nanmean(mslp_std)) / max(p_ref, 1e-6)
        t_ratio = float(np.nanmean(t850_std)) / max(t_ref, 1e-6)

        combined_ratio = (
            float(mw.get("z500", 0.45)) * z_ratio
            + float(mw.get("mslp", 0.30)) * p_ratio
            + float(mw.get("t850", 0.25)) * t_ratio
        )

        # Smooth exponential confidence score in [0, 100]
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
        skipped_ids = [
            mid for mid in (all_requested_ids or []) if mid not in active_ids
        ]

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

        consensus = self._compute_consensus_score(
            z500_std, mslp_std, t850_std, num_models=len(model_fields)
        )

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
            z500_std=z500_std,
            mslp_std=mslp_std,
            t850_std=t850_std,
            active_models=active_labels,
            active_model_ids=active_ids,
            skipped_model_ids=skipped_ids,
            consensus_score=consensus,
            mean_effective_weights=mean_eff,
            outlier_fraction={
                "z500": round(out_z, 4),
                "mslp": round(out_p, 4),
                "t850": round(out_t, 4),
            },
            dynamic_weights_applied=dynamic_weights_applied,
            model_status=model_status or {},
        )
