from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from core.pipeline import TWFEnsemblePipeline, default_latest_run_utc
from plotting.meteociel_plot import MeteocielPlotter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("TWF_PHASE2_TEST")

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    pipeline = TWFEnsemblePipeline(PROJECT_ROOT)
    sys_cfg = pipeline.models_config.get("system", {})
    plotter = MeteocielPlotter(
        styles_config=pipeline.styles_config,
        project_root=PROJECT_ROOT,
        tz_offset_hours=int(sys_cfg.get("timezone_offset_hours", 3)),
        tz_label=str(sys_cfg.get("timezone_label", "TSİ")),
    )

    run_time = default_latest_run_utc()
    run_tag = run_time.strftime("%Y%m%d_%HZ")
    logger.info("Starting TWF Phase-2 8-Model Live Test for Run %s UTC", run_time.strftime("%Y-%m-%d %H:%M"))

    for lead_hour in [120, 192]:
        logger.info("==================================================")
        logger.info("Processing +%dh (All 8 Models)", lead_hour)
        blended, _ = pipeline.fetch_and_blend(
            run_time=run_time,
            lead_hour=lead_hour,
            parallel=True,
        )

        w_sum = sum(blended.mean_effective_weights.values())
        logger.info(
            "[+%dh] Active (%d): %s | Skipped: %s | Consensus: %.1f%% | WeightSum: %.4f",
            lead_hour,
            len(blended.active_models),
            blended.active_models,
            blended.skipped_model_ids,
            blended.consensus_score,
            w_sum,
        )
        logger.info("[+%dh] Effective weights: %s", lead_hour, blended.mean_effective_weights)
        for mid, st_msg in blended.model_status.items():
            logger.info("  -> %-12s : %s", mid, st_msg)

        logger.info(
            "[+%dh] Ranges -> Z500: [%.1f, %.1f] dam | MSLP: [%.1f, %.1f] hPa | T850: [%.1f, %.1f] C",
            lead_hour,
            float(np.nanmin(blended.z500)),
            float(np.nanmax(blended.z500)),
            float(np.nanmin(blended.mslp)),
            float(np.nanmax(blended.mslp)),
            float(np.nanmin(blended.t850)),
            float(np.nanmax(blended.t850)),
        )

        # Render Z500 + MSLP
        z500_out = PROJECT_ROOT / "outputs" / f"TWF_Z500_MSLP_{run_tag}_f{lead_hour:03d}.png"
        fig1 = plotter.plot_z500_mslp(blended, output_path=z500_out, show_uncertainty=False)
        plt.close(fig1)
        logger.info("Saved %s", z500_out)

        # Render T850
        t850_out = PROJECT_ROOT / "outputs" / f"TWF_T850_{run_tag}_f{lead_hour:03d}.png"
        fig2 = plotter.plot_t850(blended, output_path=t850_out, show_uncertainty=False)
        plt.close(fig2)
        logger.info("Saved %s", t850_out)

    v_stats = pipeline.verifier.get_summary_stats()
    logger.info("SQLite Verification DB ready: %s", v_stats)
    logger.info("TWF Phase-2 Live Test completed successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
