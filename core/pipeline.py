from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from core.blender import BlendedEnsembleResult, RegionalSuperBlender
from core.regridder import CommonGridRegridder
from core.verifier import TWFVerifier
from fetchers import FETCHER_REGISTRY, ModelFieldData

logger = logging.getLogger(__name__)


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def default_latest_run_utc(now_utc: Optional[datetime] = None) -> datetime:
    """
    Pick the latest 6-hourly synoptic run (00Z, 06Z, 12Z, 18Z) safely available
    across global models (typically published ~5 hours after cycle time).
    """
    now = now_utc or datetime.now(timezone.utc)
    candidate = now - timedelta(hours=5)
    run_hour = (candidate.hour // 6) * 6
    return datetime(candidate.year, candidate.month, candidate.day, run_hour, tzinfo=timezone.utc).replace(tzinfo=None)


class TWFEnsemblePipeline:
    """End-to-end orchestrator for the 8-model TWF Multi-Model Super-Ensemble."""

    def __init__(self, project_root: Path | str) -> None:
        self.project_root = Path(project_root)
        self.data_dir = self.project_root / "data"
        self.outputs_dir = self.project_root / "outputs"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        self.models_config = load_yaml(self.project_root / "config" / "models.yaml")
        self.styles_config = load_yaml(self.project_root / "config" / "styles.yaml")

        self.regridder = CommonGridRegridder(self.models_config["grid"])
        self.blender = RegionalSuperBlender(self.models_config)
        self.verifier = TWFVerifier(self.project_root, self.models_config)

    def _fetch_one(self, fetcher, run_time: datetime, lead_hour: int) -> Tuple[Optional[ModelFieldData], str, float]:
        if not fetcher.is_available_for(run_time, lead_hour):
            max_h = fetcher.max_lead_for_run(run_time.hour)
            return None, f"Atlandı (vade/run dışı, max={max_h}h)", 0.0
        t0 = time.monotonic()
        try:
            data = fetcher.fetch(run_time, lead_hour)
            fetcher._validate_units(data)
            return data, f"OK ({data.source_info})", time.monotonic() - t0
        except Exception as exc:
            elapsed = time.monotonic() - t0
            logger.warning(
                "[%s] Failed for %sZ +%dh (%.1fs): %s",
                fetcher.label,
                run_time.strftime("%Y-%m-%d %H"),
                lead_hour,
                elapsed,
                exc,
            )
            return None, f"Hata/Atlandı: {exc}", elapsed

    def fetch_and_blend(
        self,
        run_time: datetime,
        lead_hour: int,
        selected_models: Optional[List[str]] = None,
        custom_region_weights: Optional[Dict[str, Dict[str, float]]] = None,
        dynamic_weight_mode: bool = False,
        record_for_verification: bool = True,
        parallel: bool = True,
        step_fetch_timeout: float = 65.0,
    ) -> Tuple[BlendedEnsembleResult, Dict[str, ModelFieldData]]:
        """
        Fetch all selected models in parallel (fault-tolerant), regrid to 0.25 deg,
        optionally apply 15-day dynamic skill weights, and blend.
        """
        all_models_cfg = self.models_config.get("models", {})
        if selected_models is None:
            requested_ids = [
                mid for mid, cfg in all_models_cfg.items() if cfg.get("enabled", True)
            ]
        else:
            requested_ids = [mid for mid in selected_models if mid in FETCHER_REGISTRY]

        fetchers = {
            mid: FETCHER_REGISTRY[mid](
                data_dir=self.data_dir,
                model_config=all_models_cfg.get(mid, {}),
                grid_config=self.models_config["grid"],
            )
            for mid in requested_ids
        }

        raw_results: Dict[str, ModelFieldData] = {}
        model_status: Dict[str, str] = {}
        timings: List[str] = []

        if parallel and len(fetchers) > 1:
            pool = ThreadPoolExecutor(max_workers=len(fetchers))
            fut_map = {
                pool.submit(self._fetch_one, f, run_time, lead_hour): mid
                for mid, f in fetchers.items()
            }
            done, not_done = wait(fut_map.keys(), timeout=step_fetch_timeout)
            for fut in done:
                mid = fut_map[fut]
                res, status_msg, dt_s = fut.result()
                model_status[mid] = status_msg
                if res is not None:
                    raw_results[mid] = res
                    timings.append(f"{fetchers[mid].label}:{dt_s:.1f}s")
            if not_done:
                hung_labels = []
                for fut in not_done:
                    mid = fut_map[fut]
                    hung_labels.append(fetchers[mid].label)
                    model_status[mid] = f"Zaman aşımı (>{step_fetch_timeout:.0f}s)"
                    fut.cancel()
                logger.warning(
                    "[+%03dh] Step fetch timeout (>%.0fs); skipped hung models: %s",
                    lead_hour,
                    step_fetch_timeout,
                    ", ".join(hung_labels),
                )
                pool.shutdown(wait=False, cancel_futures=True)
            else:
                pool.shutdown(wait=True)
        else:
            for mid, f in fetchers.items():
                res, status_msg, dt_s = self._fetch_one(f, run_time, lead_hour)
                model_status[mid] = status_msg
                if res is not None:
                    raw_results[mid] = res
                    timings.append(f"{f.label}:{dt_s:.1f}s")

        if timings:
            logger.info("[+%03dh] Fetch timings: %s", lead_hour, " ".join(timings))

        regridded: Dict[str, ModelFieldData] = {}
        ordered_fields: List[ModelFieldData] = []
        for mid in requested_ids:
            if mid in raw_results:
                rg = self.regridder.regrid(raw_results[mid])
                regridded[mid] = rg
                ordered_fields.append(rg)

                if record_for_verification:
                    try:
                        if lead_hour == 0 and mid == "ecmwf_ifs":
                            self.verifier.save_analysis_t0(rg)
                        elif lead_hour > 0 and lead_hour % 24 == 0:
                            self.verifier.record_forecast_snapshot(rg)
                    except Exception as exc:
                        logger.debug("Verification archive skipped for %s: %s", mid, exc)

        if not ordered_fields:
            raise RuntimeError(
                f"No models succeeded for {run_time.strftime('%Y-%m-%d %HZ')} +{lead_hour}h."
            )

        effective_region_weights = custom_region_weights
        dynamic_applied = False
        if dynamic_weight_mode and custom_region_weights is None:
            dyn_w, applied, _ = self.verifier.get_dynamic_regional_weights(
                self.models_config["blending"]["regions"]
            )
            if applied:
                effective_region_weights = dyn_w
                dynamic_applied = True

        blended = self.blender.blend(
            model_fields=ordered_fields,
            run_time=run_time,
            lead_hour=lead_hour,
            all_requested_ids=requested_ids,
            custom_region_weights=effective_region_weights,
            dynamic_weights_applied=dynamic_applied,
            model_status=model_status,
        )
        return blended, regridded
