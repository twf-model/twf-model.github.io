from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
from PIL import Image

from plotting.meteociel_plot import format_tr_date, format_tr_run
from radar.cyclone_analyzer import SEA_BOXES, TurkeyABRadarAnalyzer
from radar.data_sources import (
    fetch_aifs_50_members_mslp,
    fetch_ecmwf_50_members_mslp,
    fetch_gefs_30_members_mslp,
    fetch_gfs_dynamics,
    fetch_icon_eu_mslp,
    fetch_live_metar_stations,
    fetch_satellite_sst,
    fetch_ukmo_10km_mslp,
)
from radar.radar_plot import ABRadarPlotter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("TWF_AB_RADAR")

PROJECT_ROOT = Path(__file__).resolve().parent


def latest_synoptic_12h_run_utc() -> datetime:
    now = datetime.now(timezone.utc)
    cand = now - timedelta(hours=5, minutes=30)
    rh = 12 if cand.hour >= 12 else 0
    return datetime(cand.year, cand.month, cand.day, rh)


def optimize_png(path: Path) -> None:
    try:
        with Image.open(path) as img:
            img_p = img.convert("P", palette=Image.ADAPTIVE, colors=256)
            img_p.save(path, format="PNG", optimize=True)
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate TWF Turkey & 3 Seas Tepki AB Radar (0-144h).")
    parser.add_argument("--max-hour", type=int, default=144, help="Maximum forecast hour (default: 144)")
    parser.add_argument("--step", type=int, default=12, help="Step hours (default: 12)")
    parser.add_argument("--hours", type=str, default="", help="Optional comma-separated explicit hours")
    parser.add_argument("--run-date", type=str, default="", help="Optional UTC date YYYYMMDD")
    parser.add_argument("--run-hour", type=int, default=-1, help="Optional UTC run hour (0 or 12)")
    parser.add_argument("--out-dir", type=str, default="docs/radar", help="Output directory relative to project root")
    args = parser.parse_args()

    if args.run_date and args.run_hour in (0, 6, 12, 18):
        dt = datetime.strptime(args.run_date, "%Y%m%d")
        run_time = datetime(dt.year, dt.month, dt.day, args.run_hour)
    else:
        run_time = latest_synoptic_12h_run_utc()

    if args.hours.strip():
        hours = [int(x.strip()) for x in args.hours.split(",") if x.strip()]
    else:
        hours = list(range(0, args.max_hour + 1, args.step))

    cache_dir = PROJECT_ROOT / "data" / "radar_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    out_root = PROJECT_ROOT / args.out_dir
    if out_root.exists():
        shutil.rmtree(out_root)
    (out_root / "ab_prob").mkdir(parents=True, exist_ok=True)
    (out_root / "sea_fuel").mkdir(parents=True, exist_ok=True)

    logger.info(
        "Generating TWF Turkey & 3 Seas AB Radar for Run %s UTC (%d steps: %dh -> %dh)",
        run_time.strftime("%Y-%m-%d %H:%M"),
        len(hours),
        hours[0],
        hours[-1],
    )

    # 1. Fetch once-per-run observational & satellite datasets in parallel
    with ThreadPoolExecutor(max_workers=2) as obs_pool:
        f_sst = obs_pool.submit(fetch_satellite_sst, cache_dir)
        f_metar = obs_pool.submit(fetch_live_metar_stations)
        sst_c, sst_source = f_sst.result()
        raw_metar = f_metar.result()

    analyzer = TurkeyABRadarAnalyzer()
    plotter = ABRadarPlotter(PROJECT_ROOT, tz_offset_hours=3, tz_label="TSİ")

    frames_out: List[Dict[str, Any]] = []
    history_min_p: Dict[int, Dict[str, float]] = {}
    metar_comparison: List[Dict[str, Any]] = []

    # Pick the forecast hour closest to RIGHT NOW (UTC) for honest live METAR comparison!
    now_utc_naive = datetime.now(timezone.utc).replace(tzinfo=None)
    elapsed_since_run_h = max(0.0, (now_utc_naive - run_time).total_seconds() / 3600.0)
    metar_target_h = min(hours, key=lambda x: abs(x - elapsed_since_run_h))
    metar_matched_h = metar_target_h
    fallback_mslp_for_metar = None

    for h in hours:
        t0 = time.monotonic()
        try:
            with ThreadPoolExecutor(max_workers=6) as pool:
                f_ens = pool.submit(fetch_ecmwf_50_members_mslp, cache_dir, run_time, h)
                f_aifs = pool.submit(fetch_aifs_50_members_mslp, cache_dir, run_time, h)
                f_gefs = pool.submit(fetch_gefs_30_members_mslp, cache_dir, run_time, h)
                f_gfs = pool.submit(fetch_gfs_dynamics, cache_dir, run_time, h)
                f_icon = pool.submit(fetch_icon_eu_mslp, cache_dir, run_time, h)
                f_ukmo = pool.submit(fetch_ukmo_10km_mslp, cache_dir, run_time, h)

                ens50 = f_ens.result()
                aifs50 = f_aifs.result()
                gefs30 = f_gefs.result()
                gfs_dyn = f_gfs.result()
                icon_eu = f_icon.result()
                ukmo_mslp = f_ukmo.result()

            if ens50 is None and aifs50 is None and gefs30 is None and "mslp" not in gfs_dyn:
                logger.warning("[+%03dh] No MSLP sources succeeded, skipping.", h)
                continue

            prev24 = history_min_p.get(h - 24)
            analysis = analyzer.analyze_step(
                run_time=run_time,
                lead_hour=h,
                ens50_mslp=ens50,
                aifs50_mslp=aifs50,
                gefs30_mslp=gefs30,
                gfs_dyn=gfs_dyn,
                icon_eu_tuple=icon_eu,
                ukmo_mslp=ukmo_mslp,
                sst_c=sst_c,
                sst_source=sst_source,
                prev24_sea_min_p=prev24,
            )

            history_min_p[h] = {
                skey: float(st["basin_mean_min_hpa"]) for skey, st in analysis.sea_stats.items()
            }

            if fallback_mslp_for_metar is None:
                fallback_mslp_for_metar = (h, analysis.ens_mean_mslp)
            if h == metar_target_h and raw_metar:
                metar_comparison = analyzer.compare_metar_with_model(raw_metar, analysis.ens_mean_mslp)
                metar_matched_h = h

            # Render both AB Radar maps
            p_ab = out_root / "ab_prob" / f"f{h:03d}.png"
            fig1 = plotter.plot_ab_probability(analysis, p_ab)
            plt.close(fig1)
            optimize_png(p_ab)

            p_fuel = out_root / "sea_fuel" / f"f{h:03d}.png"
            fig2 = plotter.plot_sea_fuel(analysis, p_fuel)
            plt.close(fig2)
            optimize_png(p_fuel)

            valid_tr = run_time + timedelta(hours=h + 3)
            frames_out.append(
                {
                    "hour": h,
                    "valid_tr_date": format_tr_date(valid_tr),
                    "valid_tr_time": f"{valid_tr.strftime('%H:%M')} TSİ",
                    "ab_prob_img": f"radar/ab_prob/f{h:03d}.png",
                    "sea_fuel_img": f"radar/sea_fuel/f{h:03d}.png",
                    "total_members": analysis.total_members,
                    "ens_count": analysis.ens_count,
                    "aifs_count": analysis.aifs_count,
                    "gefs_count": analysis.gefs_count,
                    "icon_eu_available": analysis.icon_eu_available,
                    "ukmo_available": analysis.ukmo_available,
                    "overall_ab_prob": analysis.overall_ab_prob,
                    "dominant_sea": analysis.dominant_sea,
                    "dominant_location": analysis.dominant_location,
                    "seas": analysis.sea_stats,
                }
            )
            dt_s = time.monotonic() - t0
            s_ege = analysis.sea_stats["ege"]["ab_prob_pct"]
            s_akd = analysis.sea_stats["akdeniz"]["ab_prob_pct"]
            s_kar = analysis.sea_stats["karadeniz"]["ab_prob_pct"]
            logger.info(
                "[RADAR +%03dh] OK (%.1fs) | %d mem (%d IFS + %d AIFS + %d GEFS) ICON-EU=%s UKMO=%s | Ege=%.0f%% Akd=%.0f%% Kar=%.0f%%",
                h,
                dt_s,
                analysis.total_members,
                analysis.ens_count,
                analysis.aifs_count,
                analysis.gefs_count,
                "OK" if analysis.icon_eu_available else "-",
                "OK" if analysis.ukmo_available else "-",
                s_ege,
                s_akd,
                s_kar,
            )
        except Exception as exc:
            logger.error("[RADAR +%03dh] Failed: %s", h, exc)

    if not metar_comparison and raw_metar and fallback_mslp_for_metar is not None:
        metar_matched_h, fb_mslp = fallback_mslp_for_metar
        metar_comparison = analyzer.compare_metar_with_model(raw_metar, fb_mslp)

    if not frames_out:
        logger.error("No AB Radar frames generated!")
        return 1

    # Compute 0-144h Peak Summary per Sea
    peak_summary: Dict[str, Any] = {}
    for skey, box in SEA_BOXES.items():
        best_f = max(frames_out, key=lambda f: (f["seas"][skey]["ab_prob_pct"], f["seas"][skey]["fuel_score"]))
        st = best_f["seas"][skey]
        peak_summary[skey] = {
            "name_tr": box["name_tr"],
            "peak_hour": best_f["hour"],
            "peak_valid_tr": f"{best_f['valid_tr_date']} {best_f['valid_tr_time']}",
            "peak_prob_pct": st["ab_prob_pct"],
            "deep_prob_pct": st["deep_ab_prob_pct"],
            "member_hits": st["member_hits"],
            "total_members": st["total_members"],
            "mean_min_p_hpa": st["mean_min_p_hpa"],
            "deepest_p_hpa": st["deepest_p_hpa"],
            "icon_eu_confirmed": st["icon_eu_confirmed"],
            "icon_eu_min_p_hpa": st["icon_eu_min_p_hpa"],
            "location_tr": st["location_tr"],
            "sst_mean_c": st["sst_mean_c"],
            "sst_minus_t500_c": st["sst_minus_t500_c"],
            "jet300_max_kt": st["jet300_max_kt"],
            "fuel_score": st["fuel_score"],
            "risk_level": st["risk_level"],
        }

    manifest = {
        "system_name": "TWF Türkiye & 3 Deniz Tepki AB Radarı",
        "run_utc": run_time.strftime("%Y-%m-%d %H:00 UTC"),
        "run_label_tr": f"AB Radarı {run_time.hour:02d}Z - {format_tr_run(run_time)}",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "max_hour": frames_out[-1]["hour"],
        "step_hours": args.step,
        "sst_source": sst_source,
        "sources": [
            "ECMWF IFS ENS 50 Tekil Üye (0.25°)",
            "ECMWF AIFS-ENS 50 Yapay Zeka Üyesi (0.25°)",
            "NOAA GEFS 30 Tekil Üye (0.50°)",
            "DWD ICON-EU Sınırlı Alan (6.5 km)",
            "UKMO Global 10 km",
            "NOAA OISST v2.1 Uydu Deniz Sıcaklığı",
            "GFS 300 hPa Jet + 500 hPa Vortisite + CAPE",
            "15 Canlı Kıyı/Ada METAR İstasyonu",
        ],
        "metar_matched_hour": metar_matched_h,
        "peak_summary": peak_summary,
        "metar_live": metar_comparison,
        "frames": frames_out,
    }

    m_path = out_root / "radar_manifest.json"
    m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Wrote AB Radar manifest (%d steps, %d METAR stations) -> %s", len(frames_out), len(metar_comparison), m_path)

    # Also refresh Gerçek Güncelleme bundle in parallel inside build-radar's free window
    try:
        from generate_gercek import run_gercek
        run_gercek(run_time=run_time, out_dir=out_root / "gercek_bundle", manifest_name="gercek_manifest.json")
    except Exception as exc:
        logger.warning("Gerçek Güncelleme auto-refresh skipped: %s", exc)

    return 0


if __name__ == "__main__":
    sys.exit(main())
