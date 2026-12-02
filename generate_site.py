from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
from PIL import Image

from core.pipeline import TWFEnsemblePipeline
from plotting.meteociel_plot import MeteocielPlotter, format_tr_date, format_tr_run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("TWF_SITE_GEN")

PROJECT_ROOT = Path(__file__).resolve().parent

# Smart per-domain layer plan to keep full 0-240h GitHub Actions builds fast (~7-8 min on 4 parallel runners)
DOMAIN_LAYERS: Dict[str, List[str]] = {
    "europe": ["z500", "t850", "t500", "precip6h", "t2m", "wind10m"],
    "europe_lcc": ["z500", "t850", "t500"],
    "nh": ["z500", "t850"],
    "turkey": ["z500", "t850", "t500", "precip6h", "t2m", "wind10m"],
}


def latest_synoptic_12h_run_utc(now_utc: datetime | None = None) -> datetime:
    """Pick the latest 00Z or 12Z synoptic run (published ~5.5h after cycle time)."""
    now = now_utc or datetime.now(timezone.utc)
    candidate = now - timedelta(hours=5, minutes=30)
    run_hour = 12 if candidate.hour >= 12 else 0
    return datetime(candidate.year, candidate.month, candidate.day, run_hour)


def optimize_png(path: Path) -> None:
    """Quantize/optimize PNG for fast GitHub Pages delivery (~70% smaller)."""
    try:
        with Image.open(path) as img:
            img_p = img.convert("P", palette=Image.ADAPTIVE, colors=256)
            img_p.save(path, format="PNG", optimize=True)
    except Exception as exc:
        logger.debug("PNG optimize skipped for %s: %s", path.name, exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate TWF v2 live website maps (0-240h, 6h steps, 4 domains, 4 layers).")
    parser.add_argument("--max-hour", type=int, default=240, help="Maximum forecast lead hour (default: 240)")
    parser.add_argument("--step", type=int, default=6, help="Lead hour step (default: 6)")
    parser.add_argument("--hours", type=str, default="", help="Optional comma-separated explicit hours (e.g. 24,120)")
    parser.add_argument("--domains", type=str, default="", help="Optional comma-separated domains")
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

    all_domains_cfg = pipeline.styles_config.get("domains", {})
    if args.domains.strip():
        domain_keys = [d.strip() for d in args.domains.split(",") if d.strip() in all_domains_cfg]
    else:
        domain_keys = list(all_domains_cfg.keys())

    out_root = PROJECT_ROOT / args.out_dir
    if out_root.exists():
        shutil.rmtree(out_root)
    for dkey in domain_keys:
        for lyr in DOMAIN_LAYERS.get(dkey, ["z500", "t850"]):
            (out_root / dkey / lyr).mkdir(parents=True, exist_ok=True)

    logger.info(
        "Generating TWF v2 site for Run %s UTC (%d steps: %dh -> %dh | domains: %s)",
        run_time.strftime("%Y-%m-%d %H:%M"),
        len(hours),
        hours[0],
        hours[-1],
        ", ".join(domain_keys),
    )

    frames_meta: List[Dict[str, Any]] = []
    for h in hours:
        t_step = time.monotonic()
        try:
            blended, _ = pipeline.fetch_and_blend(
                run_time=run_time,
                lead_hour=h,
                record_for_verification=False,
                parallel=True,
                step_fetch_timeout=65.0,
            )
            t_plot = time.monotonic()

            domain_imgs: Dict[str, Dict[str, str]] = {}
            for dkey in domain_keys:
                layers_for_d = DOMAIN_LAYERS.get(dkey, ["z500", "t850"])
                d_map: Dict[str, str] = {}

                if "z500" in layers_for_d:
                    p = out_root / dkey / "z500" / f"f{h:03d}.png"
                    fig = plotter.plot_z500_mslp(blended, output_path=p, show_uncertainty=False, domain=dkey)
                    plt.close(fig)
                    optimize_png(p)
                    d_map["z500"] = f"maps/{dkey}/z500/f{h:03d}.png"

                if "t850" in layers_for_d:
                    p = out_root / dkey / "t850" / f"f{h:03d}.png"
                    fig = plotter.plot_t850(blended, output_path=p, show_uncertainty=False, domain=dkey)
                    plt.close(fig)
                    optimize_png(p)
                    d_map["t850"] = f"maps/{dkey}/t850/f{h:03d}.png"

                if "t500" in layers_for_d and blended.t500 is not None:
                    p = out_root / dkey / "t500" / f"f{h:03d}.png"
                    fig = plotter.plot_t500(blended, output_path=p, domain=dkey)
                    plt.close(fig)
                    optimize_png(p)
                    d_map["t500"] = f"maps/{dkey}/t500/f{h:03d}.png"

                if "precip6h" in layers_for_d and blended.precip6h is not None:
                    p = out_root / dkey / "precip6h" / f"f{h:03d}.png"
                    fig = plotter.plot_precip6h(blended, output_path=p, domain=dkey)
                    plt.close(fig)
                    optimize_png(p)
                    d_map["precip6h"] = f"maps/{dkey}/precip6h/f{h:03d}.png"

                if "t2m" in layers_for_d and blended.t2m is not None:
                    p = out_root / dkey / "t2m" / f"f{h:03d}.png"
                    fig = plotter.plot_t2m(blended, output_path=p, domain=dkey)
                    plt.close(fig)
                    optimize_png(p)
                    d_map["t2m"] = f"maps/{dkey}/t2m/f{h:03d}.png"

                if "wind10m" in layers_for_d and blended.wind10m_kmh is not None:
                    p = out_root / dkey / "wind10m" / f"f{h:03d}.png"
                    fig = plotter.plot_wind10m(blended, output_path=p, domain=dkey)
                    plt.close(fig)
                    optimize_png(p)
                    d_map["wind10m"] = f"maps/{dkey}/wind10m/f{h:03d}.png"

                domain_imgs[dkey] = d_map

            valid_tr = run_time + timedelta(hours=h + tz_offset)
            frames_meta.append(
                {
                    "hour": h,
                    "run_hour": run_time.hour,
                    "run_utc": run_time.strftime("%Y-%m-%d %H:00 UTC"),
                    "is_current_run": True,
                    "valid_tr_date": format_tr_date(valid_tr),
                    "valid_tr_time": f"{valid_tr.strftime('%H:%M')} {tz_label}",
                    "images": domain_imgs,
                    "active_models": blended.active_models,
                    "precip_models": blended.precip_models,
                    "t2m_models": blended.t2m_models,
                    "wind_models": blended.wind_models,
                    "consensus": round(float(blended.consensus_score), 1),
                    "domain_consensus": {
                        k: round(float(v), 1)
                        for k, v in (blended.domain_consensus or {}).items()
                    },
                    "weights": {
                        k: round(v * 100.0, 1)
                        for k, v in blended.mean_effective_weights.items()
                    },
                }
            )
            t_done = time.monotonic()
            logger.info(
                "[+%03dh] OK (%.1fs: fetch=%.1fs plot=%.1fs) | Models(%d): %s | Precip(%d) | Consensus EU=%.1f%% TR=%.1f%%",
                h,
                t_done - t_step,
                t_plot - t_step,
                t_done - t_plot,
                len(blended.active_models),
                "+".join(blended.active_models),
                len(blended.precip_models),
                blended.domain_consensus.get("europe", blended.consensus_score),
                blended.domain_consensus.get("turkey", blended.consensus_score),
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
        "domains": [
            {
                "key": k,
                "label": all_domains_cfg[k].get("label_tr", k),
                "layers": DOMAIN_LAYERS.get(k, ["z500", "t850"]),
            }
            for k in domain_keys
        ],
        "frames": frames_meta,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Wrote manifest with %d frames x %d domains -> %s", len(frames_meta), len(domain_keys), manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
