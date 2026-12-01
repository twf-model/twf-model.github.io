from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
from PIL import Image

from core.pipeline import TWFEnsemblePipeline, default_latest_run_utc
from plotting.meteociel_plot import MeteocielPlotter, format_tr_date, format_tr_run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("TWF_SITE_GEN")

PROJECT_ROOT = Path(__file__).resolve().parent


def latest_synoptic_12h_run_utc(now_utc: datetime | None = None) -> datetime:
    """Pick the latest 00Z or 12Z synoptic run (published ~5.5h after cycle time)."""
    now = now_utc or datetime.now(timezone.utc)
    candidate = now - timedelta(hours=5, minutes=30)
    run_hour = 12 if candidate.hour >= 12 else 0
    return datetime(candidate.year, candidate.month, candidate.day, run_hour)


def optimize_png(path: Path) -> None:
    """Losslessly quantize/optimize PNG for fast GitHub Pages delivery (~60% smaller)."""
    try:
        with Image.open(path) as img:
            img_p = img.convert("P", palette=Image.ADAPTIVE, colors=256)
            img_p.save(path, format="PNG", optimize=True)
    except Exception as exc:
        logger.debug("PNG optimize skipped for %s: %s", path.name, exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate TWF live website maps (0-240h, 6h steps).")
    parser.add_argument("--max-hour", type=int, default=240, help="Maximum forecast lead hour (default: 240)")
    parser.add_argument("--step", type=int, default=6, help="Lead hour step (default: 6)")
    parser.add_argument("--hours", type=str, default="", help="Optional comma-separated explicit hours (e.g. 0,6,12)")
    parser.add_argument("--run-date", type=str, default="", help="Optional UTC run date YYYYMMDD")
    parser.add_argument("--run-hour", type=int, default=-1, help="Optional UTC run hour (0, 6, 12, 18)")
    parser.add_argument("--out-dir", type=str, default="docs/maps", help="Output directory relative to project root")
    args = parser.parse_args()

    if args.run_date and args.run_hour in (0, 6, 12, 18):
        dt = datetime.strptime(args.run_date, "%Y%m%d")
        run_time = datetime(dt.year, dt.month, dt.day, args.run_hour)
    elif args.run_hour in (0, 6, 12, 18):
        now = datetime.now(timezone.utc)
        run_time = datetime(now.year, now.month, now.day, args.run_hour)
        if run_time > now.replace(tzinfo=None):
            run_time -= timedelta(days=1)
    else:
        run_time = latest_synoptic_12h_run_utc()

    if args.hours.strip():
        hours = [int(x.strip()) for x in args.hours.split(",") if x.strip()]
    else:
        hours = list(range(0, args.max_hour + 1, args.step))

    out_root = PROJECT_ROOT / args.out_dir
    z500_dir = out_root / "z500"
    t850_dir = out_root / "t850"
    if out_root.exists():
        shutil.rmtree(out_root)
    z500_dir.mkdir(parents=True, exist_ok=True)
    t850_dir.mkdir(parents=True, exist_ok=True)

    pipeline = TWFEnsemblePipeline(PROJECT_ROOT)
    sys_cfg = pipeline.models_config.get("system", {})
    tz_offset = int(sys_cfg.get("timezone_offset_hours", 3))
    tz_label = str(sys_cfg.get("timezone_label", "TSİ"))
    plotter = MeteocielPlotter(
        styles_config=pipeline.styles_config,
        project_root=PROJECT_ROOT,
        tz_offset_hours=tz_offset,
        tz_label=tz_label,
    )

    logger.info(
        "Generating TWF site for Run %s UTC (%d steps: %dh -> %dh)",
        run_time.strftime("%Y-%m-%d %H:%M"),
        len(hours),
        hours[0],
        hours[-1],
    )

    frames_meta: List[Dict[str, Any]] = []
    for h in hours:
        try:
            blended, _ = pipeline.fetch_and_blend(
                run_time=run_time,
                lead_hour=h,
                record_for_verification=False,
                parallel=True,
            )

            z_path = z500_dir / f"f{h:03d}.png"
            fig1 = plotter.plot_z500_mslp(blended, output_path=z_path, show_uncertainty=False)
            plt.close(fig1)
            optimize_png(z_path)

            t_path = t850_dir / f"f{h:03d}.png"
            fig2 = plotter.plot_t850(blended, output_path=t_path, show_uncertainty=False)
            plt.close(fig2)
            optimize_png(t_path)

            valid_tr = run_time + timedelta(hours=h + tz_offset)
            frames_meta.append(
                {
                    "hour": h,
                    "valid_tr_date": format_tr_date(valid_tr),
                    "valid_tr_time": f"{valid_tr.strftime('%H:%M')} {tz_label}",
                    "z500_img": f"maps/z500/f{h:03d}.png",
                    "t850_img": f"maps/t850/f{h:03d}.png",
                    "active_models": blended.active_models,
                    "consensus": round(float(blended.consensus_score), 1),
                    "weights": {
                        k: round(v * 100.0, 1)
                        for k, v in blended.mean_effective_weights.items()
                    },
                }
            )
            logger.info(
                "[+%03dh] OK | Models: %s | Consensus: %.1f%%",
                h,
                "+".join(blended.active_models),
                blended.consensus_score,
            )
        except Exception as exc:
            logger.error("[+%03dh] Skipped due to error: %s", h, exc)

    if not frames_meta:
        logger.error("No frames generated!")
        return 1

    manifest = {
        "system_name": sys_cfg.get("name", "TWF"),
        "full_name": sys_cfg.get("full_name", "TWF Multi-Model Super-Ensemble"),
        "run_utc": run_time.strftime("%Y-%m-%d %H:00 UTC"),
        "run_label_tr": f"Run TWF {run_time.hour:02d}Z - {format_tr_run(run_time)}",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "step_hours": args.step,
        "max_hour": frames_meta[-1]["hour"],
        "frames": frames_meta,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Wrote manifest with %d frames -> %s", len(frames_meta), manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
