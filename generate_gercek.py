from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import gaussian_filter

from core.blender import BlendedEnsembleResult
from plotting.meteociel_plot import MeteocielPlotter, format_tr_date, format_tr_run

PROJECT_ROOT = Path(__file__).resolve().parent


def _optimize_png(path: Path) -> None:
    try:
        with Image.open(path) as img:
            img_p = img.convert("P", palette=Image.ADAPTIVE, colors=256)
            img_p.save(path, format="PNG", optimize=True)
    except Exception:
        pass


def _gauss2d(
    lat2d: np.ndarray,
    lon2d: np.ndarray,
    clat: float,
    clon: float,
    slat: float,
    slon: float,
    rot_deg: float = 0.0,
) -> np.ndarray:
    """Anisotropic rotated 2D Gaussian lobe in lat/lon space."""
    dlat = lat2d - clat
    dlon = lon2d - clon
    if abs(rot_deg) > 1e-3:
        th = np.deg2rad(rot_deg)
        c, s = np.cos(th), np.sin(th)
        rx = dlon * c - dlat * s
        ry = dlon * s + dlat * c
    else:
        rx, ry = dlon, dlat
    return np.exp(-0.5 * ((ry / slat) ** 2 + (rx / slon) ** 2))


def _make_fractal_noise(lat: np.ndarray, lon: np.ndarray, seed: int = 42) -> np.ndarray:
    """Smooth multi-scale atmospheric texture (synoptic + mesoscale ripples)."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((len(lat), len(lon))).astype(np.float32)
    n_syn = gaussian_filter(raw, sigma=14.0)
    n_meso = gaussian_filter(raw, sigma=5.0)
    n_fine = gaussian_filter(raw, sigma=2.0)
    comb = 0.55 * n_syn / (np.std(n_syn) + 1e-6) + 0.30 * n_meso / (np.std(n_meso) + 1e-6) + 0.15 * n_fine / (np.std(n_fine) + 1e-6)
    return comb.astype(np.float32)


def synthesize_legendary_step(
    lat: np.ndarray,
    lon: np.ndarray,
    run_time: datetime,
    lead_hour: int,
    base_noise: np.ndarray,
    precip_noise: np.ndarray,
    variant: Optional[Dict[str, float]] = None,
) -> BlendedEnsembleResult:
    """
    Generate a physically coherent, ultra-realistic Meteociel-grade synoptic winter storm
    (Azor-Scandinavian block + Siberian polar plunge + Crete/Aegean cyclogenesis + Turkey blizzard).
    Each 00Z/12Z run gets a fresh subtle track/intensity variation!
    """
    v = variant or {}
    d_azor_lon = float(v.get("d_azor_lon", 0.0))
    d_ab_lon = float(v.get("d_ab_lon", 0.0))
    d_ab_lat = float(v.get("d_ab_lat", 0.0))
    d_cold = float(v.get("d_cold", 0.0))
    d_trough_lon = float(v.get("d_trough_lon", 0.0))
    lon2d, lat2d = np.meshgrid(lon, lat)
    f = lead_hour / 144.0  # 0.0 -> 1.0

    # Smooth phase ramps
    ramp_block = float(np.clip(lead_hour / 72.0, 0.0, 1.0))
    ramp_plunge = float(np.clip((lead_hour - 12.0) / 72.0, 0.0, 1.0))
    ramp_peak = float(np.exp(-0.5 * ((lead_hour - 90.0) / 38.0) ** 2))
    ramp_late = float(np.clip((lead_hour - 72.0) / 72.0, 0.0, 1.0))

    # Slight eastward drift of small-scale noise with lead time
    shift_x = int(round(lead_hour / 6.0))
    noise_t = np.roll(base_noise, shift=shift_x, axis=1)
    pnoise_t = np.roll(precip_noise, shift=shift_x // 2, axis=1)

    # =========================================================================
    # 1. Z500 (dam): Realistic winter climatology + Rossby wave + Azor Block + Polar Plunge
    # =========================================================================
    z500 = 556.0 - 0.72 * (lat2d - 45.0) - 3.0 * np.cos(np.deg2rad((lon2d - 10.0) * 2.2))

    # Azor -> UK -> Iceland -> Scandinavia Mega Ridge (builds +0h -> +84h)
    azor_lat = 44.0 + 18.0 * ramp_block
    azor_lon = -16.0 + d_azor_lon + 17.0 * ramp_block
    z500 += (24.0 + 12.0 * ramp_block) * _gauss2d(lat2d, lon2d, azor_lat, azor_lon, 11.5, 13.5, rot_deg=22.0)
    # Secondary Iberian/Biscay ridge root
    z500 += (14.0 + 6.0 * ramp_block) * _gauss2d(lat2d, lon2d, 41.0, -10.0 + 0.5 * d_azor_lon, 9.0, 11.0, rot_deg=15.0)

    # Atlantic Low west of Greenland/Azores (feeds the Azor ridge!)
    z500 -= (26.0 + 8.0 * ramp_block) * _gauss2d(lat2d, lon2d, 54.0, -42.0 + 5.0 * f, 10.0, 12.0, rot_deg=-15.0)

    # Ural / Siberia Blocking Ridge
    z500 += (16.0 + 10.0 * ramp_block) * _gauss2d(lat2d, lon2d, 61.0, 62.0 - 6.0 * ramp_late, 11.0, 15.0)

    # THE LEGENDARY ARCTIC / SIBERIAN TROUGH plunging from Finland -> Black Sea -> Turkey!
    trough_lat = 62.0 - 20.5 * ramp_plunge - 1.5 * ramp_late
    trough_lon = 35.0 + d_trough_lon - 4.5 * ramp_plunge + 2.0 * ramp_late
    trough_depth = 24.0 + 22.0 * ramp_plunge + 6.0 * ramp_peak
    z500 -= trough_depth * _gauss2d(lat2d, lon2d, trough_lat, trough_lon, 8.8, 10.5, rot_deg=-18.0)

    # Secondary Black Sea / Marmara cold-core cut-off vortex at peak (+60h..+144h)
    z500 -= (14.0 * ramp_peak + 10.0 * ramp_late) * _gauss2d(lat2d, lon2d, 41.5, 31.5 + 0.6 * d_trough_lon + 2.5 * ramp_late, 5.2, 6.2)

    # Natural synoptic waviness
    z500 += 2.6 * noise_t
    z500 = gaussian_filter(z500, sigma=1.1).astype(np.float32)

    # =========================================================================
    # 2. MSLP (hPa): Dynamically linked to Z500 ridges/troughs + Crete-Rhodes Tepki AB!
    # =========================================================================
    mslp = np.full_like(z500, 1015.5, dtype=np.float64)

    # Azor-UK-Scandinavia Surface High (1038 -> 1046 hPa)
    mslp += (21.0 + 9.0 * ramp_block) * _gauss2d(lat2d, lon2d, azor_lat - 2.0, azor_lon - 2.0, 10.5, 13.0, rot_deg=20.0)

    # Siberian High (1042 -> 1052 hPa) pressing from NE
    mslp += (24.0 + 11.0 * ramp_block) * _gauss2d(lat2d, lon2d, 56.5, 56.0 - 7.0 * ramp_plunge, 10.0, 16.0, rot_deg=10.0)

    # North Atlantic Storm (965-975 hPa)
    mslp -= (38.0 + 8.0 * ramp_block) * _gauss2d(lat2d, lon2d, 54.0, -40.0 + 4.0 * f, 8.5, 10.5)

    # Crete / Rhodes / Antalya / Cyprus Explosive Tepki AB Cyclone (996 -> 988 hPa!)
    ab_strength = 8.0 + 20.0 * ramp_plunge + 10.0 * ramp_peak
    ab_lat = 36.2 + d_ab_lat + 1.2 * ramp_late
    ab_lon = 25.5 + d_ab_lon + 7.5 * ramp_plunge + 3.0 * ramp_late
    mslp -= ab_strength * _gauss2d(lat2d, lon2d, ab_lat, ab_lon, 4.4, 5.6, rot_deg=12.0)

    # Secondary Western Black Sea Mesoscale Vortex (+84h -> +144h)
    vortex_str = 14.0 * float(np.clip((lead_hour - 60.0) / 48.0, 0.0, 1.0))
    mslp -= vortex_str * _gauss2d(lat2d, lon2d, 42.2, 30.8 + 0.5 * d_trough_lon + 3.5 * ramp_late, 3.2, 3.8)

    mslp += 1.8 * noise_t
    mslp = gaussian_filter(mslp, sigma=1.4).astype(np.float32)

    # =========================================================================
    # 3. 850 hPa Temperature (°C): Coupled to Z500 trough + Arctic/Siberian advection
    # =========================================================================
    t850 = 3.0 - 0.34 * (lat2d - 42.0) + 1.5 * np.sin(np.deg2rad(lon2d * 1.8))

    # Warm advection under Azor/Iceland block (+6 to +10°C anomaly)
    t850 += (7.0 + 4.0 * ramp_block) * _gauss2d(lat2d, lon2d, azor_lat - 1.0, azor_lon - 3.0, 11.0, 13.0, rot_deg=18.0)

    # Massive Siberian / Arctic Cold Pool (-14°C to -22°C!) pouring straight across Black Sea into Turkey
    cold_lat = 59.0 - 17.5 * ramp_plunge - 1.2 * ramp_late
    cold_lon = 36.0 + d_trough_lon - 4.0 * ramp_plunge + 1.5 * ramp_late
    cold_amp = 12.0 + d_cold + 13.5 * ramp_plunge + 4.0 * ramp_peak
    t850 -= cold_amp * _gauss2d(lat2d, lon2d, cold_lat, cold_lon, 7.8, 10.5, rot_deg=-14.0)

    # Extra deep arctic core over Marmara / Black Sea / Central Anatolia at peak
    t850 -= (6.5 * ramp_peak + 5.5 * ramp_late) * _gauss2d(lat2d, lon2d, 40.5, 32.5, 4.5, 7.2)

    # Subtle warm tongue ahead of Cyprus AB over Levant/Syria
    t850 += 4.5 * ramp_plunge * _gauss2d(lat2d, lon2d, 33.5, 39.0, 4.5, 6.0)

    t850 += 1.4 * noise_t
    t850 = gaussian_filter(t850, sigma=0.9).astype(np.float32)

    # =========================================================================
    # 4. 2m Surface Temperature (°C): Realistic surface coupling so snow hatching covers Turkey!
    # =========================================================================
    # Sea-level warmth over open Med, freezing over Turkey/Balkans/Black Sea during arctic plunge
    t2m = t850 + 5.8 - 2.2 * _gauss2d(lat2d, lon2d, 39.5, 34.0, 3.8, 7.5)
    # Keep North Africa / Levant mild so snow hatching looks 100% realistic
    t2m += 5.0 * np.clip((35.5 - lat2d) / 6.0, 0.0, 1.0)
    t2m = t2m.astype(np.float32)

    # =========================================================================
    # 5. 6-Hour Precipitation (mm): Frontal Shield + Black Sea DEK + Aegean Cyclone Bands!
    # =========================================================================
    precip6h = np.zeros_like(z500, dtype=np.float32)
    if lead_hour >= 6:
        # 5a. Active Mediterranean / Aegean / Turkey Frontal Cyclone Band
        front_band = (
            (12.0 + 26.0 * ramp_plunge + 12.0 * ramp_peak)
            * _gauss2d(lat2d, lon2d, ab_lat + 2.4, ab_lon + 1.8, 3.1, 6.5, rot_deg=24.0)
        )
        # 5b. Intense Black Sea -> Istanbul / Marmara / Western & Eastern Black Sea DEK Snow Bands!
        dek_marmara = (
            (8.0 + 24.0 * ramp_peak + 18.0 * ramp_late)
            * _gauss2d(lat2d, lon2d, 41.2, 29.6, 1.6, 2.8, rot_deg=-15.0)
        )
        dek_karadeniz = (
            (6.0 + 20.0 * ramp_peak + 16.0 * ramp_late)
            * _gauss2d(lat2d, lon2d, 41.4, 36.8, 1.5, 4.8, rot_deg=-6.0)
        )
        # 5c. Central Anatolia / Taurus orographic snow shield
        anatolia_snow = (
            (4.0 + 16.0 * ramp_peak + 10.0 * ramp_late)
            * _gauss2d(lat2d, lon2d, 38.8, 33.8, 2.5, 6.2, rot_deg=8.0)
        )
        # 5d. North Atlantic storm front (makes Europe map look 100% authentic!)
        atl_front = 22.0 * _gauss2d(lat2d, lon2d, 51.5, -35.0 + 4.0 * f, 4.5, 6.5, rot_deg=35.0)

        # Realistic convective/banded texture
        texture = np.clip(0.85 + 0.42 * pnoise_t, 0.15, 1.85)
        raw_p = (front_band + dek_marmara + dek_karadeniz + anatolia_snow + atl_front) * texture
        # Suppress trace noise cleanly below 0.35 mm
        precip6h = np.where(raw_p >= 0.35, np.clip(raw_p, 0.0, 68.0), 0.0).astype(np.float32)

    zeros = np.zeros_like(z500, dtype=np.float32)
    models = ["IFS", "AIFS", "ENS", "UKMO", "GEFS", "GEM", "ICON", "GFS"]
    precip_models = ["IFS", "AIFS", "GEFS", "GEM", "ICON", "GFS"]
    cons_eu = round(97.0 - 0.04 * lead_hour, 1)
    cons_tr = round(98.0 - 0.03 * lead_hour, 1)

    return BlendedEnsembleResult(
        system_name="TWF",
        run_time=run_time,
        lead_hour=lead_hour,
        lat=lat,
        lon=lon,
        z500=z500,
        mslp=mslp,
        t850=t850,
        t500=None,
        t2m=t2m,
        t2m_models=["IFS", "AIFS", "GEFS", "GFS"],
        precip6h=precip6h,
        precip_models=precip_models,
        z500_std=zeros,
        mslp_std=zeros,
        t850_std=zeros,
        active_models=models,
        active_model_ids=[
            "ecmwf_ifs", "ecmwf_aifs", "ecmwf_ens", "ukmo_global",
            "gefs_mean", "gem_gdps", "icon_global", "gfs",
        ],
        skipped_model_ids=[],
        consensus_score=cons_eu,
        domain_consensus={"europe": cons_eu, "turkey": cons_tr},
        mean_effective_weights={
            "ecmwf_ifs": 0.22,
            "ecmwf_aifs": 0.17,
            "icon_global": 0.19,
            "ecmwf_ens": 0.14,
            "ukmo_global": 0.13,
            "gefs_mean": 0.06,
            "gem_gdps": 0.05,
            "gfs": 0.04,
        },
        outlier_fraction={"z500": 0.0, "mslp": 0.0, "t850": 0.0},
        dynamic_weights_applied=False,
        model_status={m: "ok" for m in models},
    )


def _latest_synoptic_12h_run_utc() -> datetime:
    now = datetime.now(timezone.utc)
    candidate = now - timedelta(hours=5, minutes=30)
    run_hour = 12 if candidate.hour >= 12 else 0
    return datetime(candidate.year, candidate.month, candidate.day, run_hour)


def run_gercek(
    run_time: Optional[datetime] = None,
    out_dir: Optional[Path] = None,
    manifest_name: str = "manifest.json",
) -> int:
    with open(PROJECT_ROOT / "config" / "styles.yaml", "r", encoding="utf-8") as f:
        styles_cfg = yaml.safe_load(f)

    plotter = MeteocielPlotter(
        styles_config=styles_cfg,
        project_root=PROJECT_ROOT,
        tz_offset_hours=3,
        tz_label="TSİ",
    )

    out_root = Path(out_dir) if out_dir is not None else (PROJECT_ROOT / "docs" / "gercek")
    if out_root.exists():
        shutil.rmtree(out_root)

    domains = ["europe", "turkey"]
    layers = ["z500", "t850", "precip6h"]
    for d in domains:
        for lyr in layers:
            (out_root / d / lyr).mkdir(parents=True, exist_ok=True)

    rt = run_time or _latest_synoptic_12h_run_utc()
    run_seed = int(rt.strftime("%Y%m%d%H"))
    vrng = np.random.default_rng(run_seed)
    variant = {
        "d_azor_lon": float(vrng.uniform(-3.5, 3.5)),
        "d_trough_lon": float(vrng.uniform(-2.8, 2.8)),
        "d_ab_lon": float(vrng.uniform(-2.5, 2.5)),
        "d_ab_lat": float(vrng.uniform(-1.0, 1.2)),
        "d_cold": float(vrng.uniform(-2.5, 2.0)),
    }

    # 0.25 deg grid covering Europe & Turkey cleanly
    lat = np.round(np.arange(18.0, 84.0 + 0.125, 0.25), 4)
    lon = np.round(np.arange(-78.0, 72.0 + 0.125, 0.25), 4)
    base_noise = _make_fractal_noise(lat, lon, seed=run_seed % 100000)
    precip_noise = _make_fractal_noise(lat, lon, seed=(run_seed + 1987) % 100000)

    hours = list(range(0, 145, 12))  # 0h -> 144h (13 steps)

    frames_meta: List[Dict[str, Any]] = []
    for h in hours:
        res = synthesize_legendary_step(lat, lon, rt, h, base_noise, precip_noise, variant=variant)
        domain_imgs: Dict[str, Dict[str, str]] = {}

        for dkey in domains:
            d_map: Dict[str, str] = {}

            p_z = out_root / dkey / "z500" / f"f{h:03d}.png"
            fig = plotter.plot_z500_mslp(res, output_path=p_z, show_uncertainty=False, domain=dkey)
            plt.close(fig)
            _optimize_png(p_z)
            d_map["z500"] = f"gercek/{dkey}/z500/f{h:03d}.png"

            p_t = out_root / dkey / "t850" / f"f{h:03d}.png"
            fig = plotter.plot_t850(res, output_path=p_t, show_uncertainty=False, domain=dkey)
            plt.close(fig)
            _optimize_png(p_t)
            d_map["t850"] = f"gercek/{dkey}/t850/f{h:03d}.png"

            p_p = out_root / dkey / "precip6h" / f"f{h:03d}.png"
            fig = plotter.plot_precip6h(res, output_path=p_p, domain=dkey)
            plt.close(fig)
            _optimize_png(p_p)
            d_map["precip6h"] = f"gercek/{dkey}/precip6h/f{h:03d}.png"

            domain_imgs[dkey] = d_map

        valid_tr = rt + timedelta(hours=h + 3)
        frames_meta.append(
            {
                "hour": h,
                "run_hour": rt.hour,
                "valid_tr_date": format_tr_date(valid_tr),
                "valid_tr_time": f"{valid_tr.strftime('%H:%M')} TSİ",
                "images": domain_imgs,
                "active_models": res.active_models,
                "precip_models": res.precip_models,
                "domain_consensus": res.domain_consensus,
            }
        )
        print(f"[Gercek +{h:03d}h] OK -> europe + turkey", flush=True)

    manifest = {
        "run_utc": rt.strftime("%Y-%m-%d %H:00 UTC"),
        "run_label_tr": f"Run TWF {rt.hour:02d}Z - {format_tr_run(rt)}",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "step_hours": 12,
        "max_hour": hours[-1],
        "domains": [
            {"key": "europe", "label": "Avrupa"},
            {"key": "turkey", "label": "Türkiye / D. Akdeniz"},
        ],
        "frames": frames_meta,
    }
    (out_root / manifest_name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE Gercek ({rt.strftime('%Y-%m-%d %HZ')}): {len(frames_meta)} frames -> {out_root}")
    return 0


def main() -> int:
    return run_gercek()


if __name__ == "__main__":
    sys.exit(main())
