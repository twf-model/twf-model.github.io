from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from core.blender import BlendedEnsembleResult

matplotlib.use("Agg")

TR_DAYS = [
    "Pazartesi",
    "Salı",
    "Çarşamba",
    "Perşembe",
    "Cuma",
    "Cumartesi",
    "Pazar",
]

TR_MONTHS = [
    "",
    "Ocak",
    "Şubat",
    "Mart",
    "Nisan",
    "Mayıs",
    "Haziran",
    "Temmuz",
    "Ağustos",
    "Eylül",
    "Ekim",
    "Kasım",
    "Aralık",
]


def format_tr_date(dt: datetime) -> str:
    return f"{TR_DAYS[dt.weekday()]} {dt.day} {TR_MONTHS[dt.month]} {dt.year}"


def format_tr_run(dt_utc: datetime) -> str:
    return f"{dt_utc.day} {TR_MONTHS[dt_utc.month]} {dt_utc.year}"


class MeteocielPlotter:
    """
    Produces pixel-faithful Meteociel-style European-Atlantic synoptic maps for the
    TWF Multi-Model Super-Ensemble:
      - Map 1: Z500 (dam) + MSLP (hPa)
      - Map 2: 850 hPa Temperature (°C)
      - Optional uncertainty hatching layer for high inter-model spread zones
    """

    def __init__(
        self,
        styles_config: Dict[str, Any],
        project_root: Path | str,
        tz_offset_hours: int = 3,
        tz_label: str = "TSİ",
    ) -> None:
        self.styles = styles_config
        self.project_root = Path(project_root)
        self.tz_offset_hours = tz_offset_hours
        self.tz_label = tz_label

        # Keep Cartopy Natural Earth cache strictly inside project data/
        cartopy_cache = self.project_root / "data" / "cartopy"
        cartopy_cache.mkdir(parents=True, exist_ok=True)
        cartopy.config["data_dir"] = str(cartopy_cache)
        cartopy.config["pre_existing_data_dir"] = str(cartopy_cache)

        self.domains_cfg = self.styles.get("domains", {})
        if not self.domains_cfg:
            proj_cfg = self.styles.get("projection", {})
            self.domains_cfg = {
                "europe": {
                    "label_tr": "Avrupa",
                    "type": proj_cfg.get("type", "Stereographic"),
                    "central_longitude": float(proj_cfg.get("central_longitude", -3.0)),
                    "central_latitude": float(proj_cfg.get("central_latitude", 54.0)),
                    "extent_m": proj_cfg.get("extent_m", [-3350000, 3250000, -2450000, 1850500]),
                    "label_min_dist_m": 520000.0,
                    "mslp_interval": 5,
                }
            }

        fig_cfg = self.styles.get("figure", {})
        self.width_px = int(fig_cfg.get("width_px", 1000))
        self.height_px = int(fig_cfg.get("height_px", 720))
        self.dpi = int(fig_cfg.get("dpi", 100))
        self.strip_ratio = float(fig_cfg.get("bottom_strip_height_ratio", 0.095))

        # Pre-initialize reusable Natural Earth features (50m resolution)
        self._coastlines = cfeature.NaturalEarthFeature(
            "physical", "coastline", "50m", facecolor="none", edgecolor="#000000"
        )
        self._borders = cfeature.NaturalEarthFeature(
            "cultural", "admin_0_boundary_lines_land", "50m", facecolor="none", edgecolor="#000000"
        )

    def _get_domain_spec(self, domain: str):
        dcfg = self.domains_cfg.get(domain) or next(iter(self.domains_cfg.values()))
        ptype = str(dcfg.get("type", "Stereographic"))
        clon = float(dcfg.get("central_longitude", -3.0))
        clat = float(dcfg.get("central_latitude", 54.0))
        if ptype == "LambertConformal":
            sp = dcfg.get("standard_parallels", [40.0, 65.0])
            proj = ccrs.LambertConformal(
                central_longitude=clon,
                central_latitude=clat,
                standard_parallels=(float(sp[0]), float(sp[1])),
            )
        elif ptype == "NorthPolarStereo":
            proj = ccrs.NorthPolarStereo(central_longitude=clon)
        else:
            proj = ccrs.Stereographic(central_longitude=clon, central_latitude=clat)

        extent_m = [float(x) for x in dcfg["extent_m"]]
        return proj, extent_m, dcfg

    def _create_figure_layout(self, proj, extent_m: List[float], dcfg: Dict[str, Any]):
        w_px = int(dcfg.get("width_px", self.width_px))
        h_px = int(dcfg.get("height_px", self.height_px))
        strip_r = float(dcfg.get("bottom_strip_height_ratio", self.strip_ratio))
        fig = plt.figure(
            figsize=(w_px / self.dpi, h_px / self.dpi),
            dpi=self.dpi,
            facecolor="#ffffff",
        )
        # Main map fills full width & height above bottom white strip with ZERO margins
        ax_map = fig.add_axes(
            [0.0, strip_r, 1.0, 1.0 - strip_r],
            projection=proj,
        )
        ax_map.set_extent(extent_m, crs=proj)
        ax_map.set_aspect("auto")
        ax_map.set_facecolor("#d9f2ff")
        if "geo" in ax_map.spines:
            ax_map.spines["geo"].set_visible(False)

        # Bottom white info + discrete colorbar strip
        ax_strip = fig.add_axes([0.0, 0.0, 1.0, strip_r])
        ax_strip.set_facecolor("#ffffff")
        ax_strip.set_xlim(0.0, 1.0)
        ax_strip.set_ylim(0.0, 1.0)
        ax_strip.axis("off")

        return fig, ax_map, ax_strip

    def _draw_meteociel_contour_labels(
        self,
        ax_map,
        cs,
        proj,
        extent_m: List[float],
        min_dist_m: float = 560_000.0,
        per_segment_max: int = 3,
        fontsize: float = 8.8,
        stroke_width: float = 2.8,
        zorder: int = 12,
    ) -> None:
        """
        Place upright Meteociel-style contour labels (bold white with black outline)
        directly along every contour segment in projected coordinates.
        """
        xmin, xmax, ymin, ymax = extent_m
        dx = xmax - xmin
        dy = ymax - ymin

        sx0, sx1 = xmin + 0.045 * dx, xmax - 0.045 * dx
        sy0, sy1 = ymin + 0.055 * dy, ymax - 0.055 * dy

        tl_x, tl_y = xmin + 0.29 * dx, ymax - 0.16 * dy
        tr_x, tr_y = xmax - 0.48 * dx, ymax - 0.11 * dy

        chosen: List[Tuple[float, float]] = []

        def _is_clear(px: float, py: float) -> bool:
            if not (sx0 <= px <= sx1 and sy0 <= py <= sy1):
                return False
            if px < tl_x and py > tl_y:
                return False
            if px > tr_x and py > tr_y:
                return False
            for cx, cy in chosen:
                if ((px - cx) ** 2 + (py - cy) ** 2) < (min_dist_m ** 2):
                    return False
            return True

        min_arc = min_dist_m * 0.55
        step_arc = min_dist_m * 2.6

        for lvl, seg_list in zip(cs.levels, cs.allsegs):
            label_str = f"{int(round(float(lvl)))}"
            for seg in seg_list:
                if len(seg) < 6:
                    continue
                proj_xyz = proj.transform_points(ccrs.PlateCarree(), seg[:, 0], seg[:, 1])
                px_arr = proj_xyz[:, 0]
                py_arr = proj_xyz[:, 1]
                valid = np.isfinite(px_arr) & np.isfinite(py_arr)
                px_arr = px_arr[valid]
                py_arr = py_arr[valid]
                n = len(px_arr)
                if n < 6:
                    continue

                seg_dx = np.diff(px_arr)
                seg_dy = np.diff(py_arr)
                cum_len = np.concatenate([[0.0], np.cumsum(np.hypot(seg_dx, seg_dy))])
                total_len = float(cum_len[-1])
                if total_len < min_arc:
                    continue

                n_targets = min(per_segment_max, max(1, int(total_len // step_arc) + 1))
                fracs = np.linspace(0.22, 0.78, n_targets) if n_targets > 1 else [0.5]
                candidate_fracs = list(fracs) + [0.35, 0.65, 0.15, 0.85, 0.5]

                placed = 0
                for f in candidate_fracs:
                    idx = int(np.searchsorted(cum_len, f * total_len))
                    idx = min(max(idx, 1), n - 2)
                    px, py = float(px_arr[idx]), float(py_arr[idx])
                    if _is_clear(px, py):
                        chosen.append((px, py))
                        ax_map.text(
                            px,
                            py,
                            label_str,
                            transform=proj,
                            fontsize=fontsize,
                            fontweight="bold",
                            color="#ffffff",
                            ha="center",
                            va="center",
                            zorder=zorder,
                            clip_on=True,
                            path_effects=[
                                patheffects.withStroke(linewidth=stroke_width, foreground="#000000"),
                                patheffects.Normal(),
                            ],
                        )
                        placed += 1
                        if placed >= n_targets:
                            break

    def _draw_uncertainty_hatching(
        self,
        ax_map,
        lon2d: np.ndarray,
        lat2d: np.ndarray,
        high_spread_mask: np.ndarray,
    ) -> None:
        """Overlay very subtle diagonal hatching only where extreme inter-model spread occurs."""
        if not np.any(high_spread_mask):
            return
        mask_float = gaussian_filter(high_spread_mask.astype(np.float32), sigma=1.2)
        if float(np.nanmax(mask_float)) < 0.5:
            return
        cs_h = ax_map.contourf(
            lon2d,
            lat2d,
            mask_float,
            levels=[0.5, 1.5],
            colors="none",
            hatches=["///"],
            transform=ccrs.PlateCarree(),
            zorder=6,
        )
        for coll in getattr(cs_h, "collections", []):
            coll.set_edgecolor((0.0, 0.0, 0.0, 0.35))
            coll.set_linewidth(0.5)

    def _draw_overlays(
        self,
        ax_map,
        ax_strip,
        result: BlendedEnsembleResult,
        map_title: str,
        levels: List[float],
        colors: List[str],
        show_uncertainty: bool = False,
        domain_label: str = "",
        domain_key: str = "europe",
        models_override: Optional[List[str]] = None,
        tick_labels: Optional[List[str]] = None,
    ) -> None:
        valid_utc = result.run_time + timedelta(hours=result.lead_hour)
        valid_tr = valid_utc + timedelta(hours=self.tz_offset_hours)

        # 1. Top-left: Cyan text with dark-blue Meteociel stroke (TR local time, UTC+3)
        date_line = format_tr_date(valid_tr)
        time_line = f"{valid_tr.strftime('%H:%M')} {self.tz_label}"

        ax_map.text(
            0.012,
            0.976,
            date_line,
            transform=ax_map.transAxes,
            fontsize=14,
            fontweight="bold",
            color="#22e0ff",
            va="top",
            ha="left",
            zorder=20,
            path_effects=[
                patheffects.withStroke(linewidth=3.2, foreground="#002699"),
                patheffects.Normal(),
            ],
        )
        ax_map.text(
            0.012,
            0.924,
            time_line,
            transform=ax_map.transAxes,
            fontsize=20,
            fontweight="bold",
            color="#22e0ff",
            va="top",
            ha="left",
            zorder=20,
            path_effects=[
                patheffects.withStroke(linewidth=3.8, foreground="#002699"),
                patheffects.Normal(),
            ],
        )

        # 2. Top-right: Solid black Meteociel header box with TWF Run, active models & domain consensus
        models_list = models_override if models_override else result.active_models
        models_str = "+".join(models_list)
        dyn_tag = " [DİNAMİK]" if result.dynamic_weights_applied else ""
        dom_cons = result.domain_consensus.get(domain_key, result.consensus_score) if result.domain_consensus else result.consensus_score
        run_line = f"Run {result.system_name} {result.run_time.hour:02d}Z - {format_tr_run(result.run_time)}{dyn_tag}"
        meta_line = f"Modeller: {models_str}  |  Tutarlılık: %{int(round(dom_cons))}"

        box_text = f"  {run_line}  \n  {meta_line}  "
        ax_map.text(
            0.996,
            0.988,
            box_text,
            transform=ax_map.transAxes,
            fontsize=8.4,
            fontweight="bold",
            color="#ffffff",
            va="top",
            ha="right",
            zorder=20,
            linespacing=1.35,
            bbox=dict(
                boxstyle="square,pad=0.32",
                facecolor="#000000",
                edgecolor="none",
                alpha=0.95,
            ),
        )

        # Bottom-center brand watermark inside map
        wm_text = f"{result.system_name} Super-Ensemble"
        if show_uncertainty:
            wm_text += "  |  Tarama: Yüksek Belirsizlik"
        ax_map.text(
            0.5,
            0.014,
            wm_text,
            transform=ax_map.transAxes,
            fontsize=8.8,
            fontweight="bold",
            color="#ffffff",
            va="bottom",
            ha="center",
            zorder=20,
            path_effects=[
                patheffects.withStroke(linewidth=2.4, foreground="#000000"),
                patheffects.Normal(),
            ],
        )

        # 3. Bottom white strip: Left title + lead hour & domain
        ax_strip.text(
            0.014,
            0.66,
            f"{result.system_name} | {map_title}",
            fontsize=10.2,
            fontweight="bold",
            color="#111111",
            va="center",
            ha="left",
        )
        sub_line = f"(+ {result.lead_hour}h)  |  {domain_label}" if domain_label else f"(+ {result.lead_hour}h)  |  UTC+{self.tz_offset_hours}"
        ax_strip.text(
            0.015,
            0.27,
            sub_line,
            fontsize=9.5,
            fontweight="bold",
            color="#222222",
            va="center",
            ha="left",
        )

        # 4. Bottom white strip: Right Meteociel discrete boxed colorbar
        n_bins = len(colors)
        bar_x0 = 0.355
        bar_x1 = 0.988
        bar_y0 = 0.14
        bar_h = 0.40
        bin_w = (bar_x1 - bar_x0) / n_bins

        for i, col in enumerate(colors):
            rect = mpatches.Rectangle(
                (bar_x0 + i * bin_w, bar_y0),
                bin_w,
                bar_h,
                facecolor=col,
                edgecolor="#000000",
                linewidth=0.7,
            )
            ax_strip.add_patch(rect)

        labels_to_draw = tick_labels if tick_labels is not None else [f"{int(lvl)}" for lvl in levels]
        for j, lbl_txt in enumerate(labels_to_draw):
            x_pos = bar_x0 + j * bin_w
            ax_strip.text(
                x_pos,
                bar_y0 + bar_h + 0.08,
                lbl_txt,
                fontsize=6.4,
                fontweight="bold",
                color="#111111",
                ha="center",
                va="bottom",
            )

    @staticmethod
    def _slice_for_domain(
        domain: str,
        lat: np.ndarray,
        lon: np.ndarray,
        *arrays: np.ndarray,
    ):
        """Crop & optionally stride input fields to the domain bbox for 3-4x faster Cartopy rendering."""
        if domain == "turkey":
            lat_b, lon_b, stride = (25.0, 53.0), (12.0, 56.0), 1
        elif domain == "europe":
            lat_b, lon_b, stride = (20.0, 82.0), (-74.0, 58.0), 1
        elif domain == "europe_lcc":
            lat_b, lon_b, stride = (16.0, 88.0), (-98.0, 98.0), 2
        else:
            # nh (Northern Hemisphere): full longitudes down to 5N with 0.5 deg stride
            lat_b, lon_b, stride = (5.0, 90.0), (-180.0, 180.0), 2

        lat_idx = np.nonzero((lat >= lat_b[0]) & (lat <= lat_b[1]))[0][::stride]
        if lon_b[0] <= -179.0 and lon_b[1] >= 179.0:
            # Exclude duplicate +180 endpoint before cyclic wrapping
            lon_idx = np.nonzero(lon < 180.0 - 1e-6)[0][::stride]
        else:
            lon_idx = np.nonzero((lon >= lon_b[0]) & (lon <= lon_b[1]))[0][::stride]

        sub_lat = lat[lat_idx]
        sub_lon = lon[lon_idx]
        sub_arrays = [a[np.ix_(lat_idx, lon_idx)] for a in arrays]
        return (sub_lat, sub_lon, *sub_arrays)

    def plot_z500_mslp(
        self,
        result: BlendedEnsembleResult,
        output_path: Optional[Path | str] = None,
        show_uncertainty: bool = False,
        domain: str = "europe",
    ) -> plt.Figure:
        """Render Map 1: 500 hPa Geopotential Height (dam) + MSLP (hPa)."""
        cfg = self.styles["z500_mslp"]
        levels = [float(x) for x in cfg["levels"]]
        colors = list(cfg["colors"])
        proj, extent_m, dcfg = self._get_domain_spec(domain)

        cmap = ListedColormap(colors)
        cmap.set_under(cfg.get("under_color", colors[0]))
        cmap.set_over(cfg.get("over_color", colors[-1]))
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)

        fig, ax_map, ax_strip = self._create_figure_layout(proj, extent_m, dcfg)
        sub_lat, sub_lon, z500_sub, mslp_sub, z_std_sub, p_std_sub = self._slice_for_domain(
            domain, result.lat, result.lon, result.z500, result.mslp, result.z500_std, result.mslp_std
        )

        # Smoothed thick white MSLP isobars (wrap longitudinally for global NH so 180° has zero seam!)
        sigma = float(cfg.get("mslp_gaussian_sigma", 1.2))
        is_cyclic = domain == "nh"
        smooth_mode = ("nearest", "wrap") if is_cyclic else "nearest"
        mslp_smooth = gaussian_filter(np.nan_to_num(mslp_sub, nan=1013.25), sigma=sigma, mode=smooth_mode)

        if is_cyclic:
            z500_sub, plot_lon = add_cyclic_point(z500_sub, coord=sub_lon)
            mslp_smooth, _ = add_cyclic_point(mslp_smooth, coord=sub_lon)
            z_std_sub, _ = add_cyclic_point(z_std_sub, coord=sub_lon)
            p_std_sub, _ = add_cyclic_point(p_std_sub, coord=sub_lon)
        else:
            plot_lon = sub_lon

        lon2d, lat2d = np.meshgrid(plot_lon, sub_lat)

        # Filled Z500 contours
        ax_map.contourf(
            lon2d,
            lat2d,
            z500_sub,
            levels=levels,
            cmap=cmap,
            norm=norm,
            extend="both",
            transform=ccrs.PlateCarree(),
            zorder=2,
        )

        # Optional uncertainty stippling for parasitic low / spread zones
        if show_uncertainty and len(result.active_models) >= 2:
            z_thr = float(cfg.get("uncertainty_z500_std_threshold", 7.5))
            p_thr = float(cfg.get("uncertainty_mslp_std_threshold", 6.5))
            hi_mask = (z_std_sub >= z_thr) | (p_std_sub >= p_thr)
            self._draw_uncertainty_hatching(ax_map, lon2d, lat2d, hi_mask)

        # Crisp black coastlines and country borders
        ax_map.add_feature(self._coastlines, linewidth=float(dcfg.get("coastline_linewidth", 0.9)), zorder=5)
        ax_map.add_feature(self._borders, linewidth=float(dcfg.get("border_linewidth", 0.65)), zorder=5)
        p_step = int(dcfg.get("mslp_interval", cfg.get("mslp_interval", 5)))
        p_levels = np.arange(
            int(cfg.get("mslp_min", 935)),
            int(cfg.get("mslp_max", 1060)) + p_step,
            p_step,
        )

        cs = ax_map.contour(
            lon2d,
            lat2d,
            mslp_smooth,
            levels=p_levels,
            colors=cfg.get("mslp_color", "#ffffff"),
            linewidths=float(dcfg.get("mslp_linewidth", cfg.get("mslp_linewidth", 2.2))),
            transform=ccrs.PlateCarree(),
            zorder=8,
        )

        self._draw_meteociel_contour_labels(
            ax_map,
            cs,
            proj=proj,
            extent_m=extent_m,
            min_dist_m=float(dcfg.get("label_min_dist_m", 520_000.0)),
            per_segment_max=3,
            fontsize=8.8,
            stroke_width=2.8,
            zorder=12,
        )

        self._draw_overlays(
            ax_map=ax_map,
            ax_strip=ax_strip,
            result=result,
            map_title=cfg.get("title_tr", "Z500 Jeopotansiyel & MSLP"),
            levels=levels,
            colors=colors,
            show_uncertainty=show_uncertainty,
            domain_label=dcfg.get("label_tr", ""),
            domain_key=domain,
        )

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=self.dpi)

        return fig

    def plot_t850(
        self,
        result: BlendedEnsembleResult,
        output_path: Optional[Path | str] = None,
        show_uncertainty: bool = False,
        domain: str = "europe",
    ) -> plt.Figure:
        """Render Map 2: 850 hPa Temperature (°C) with emphasized 0, -8, -12 °C isotherms."""
        cfg = self.styles["t850"]
        levels = [float(x) for x in cfg["levels"]]
        colors = list(cfg["colors"])
        proj, extent_m, dcfg = self._get_domain_spec(domain)

        cmap = ListedColormap(colors)
        cmap.set_under(cfg.get("under_color", colors[0]))
        cmap.set_over(cfg.get("over_color", colors[-1]))
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)

        fig, ax_map, ax_strip = self._create_figure_layout(proj, extent_m, dcfg)
        sub_lat, sub_lon, t850_sub, t_std_sub = self._slice_for_domain(
            domain, result.lat, result.lon, result.t850, result.t850_std
        )
        is_cyclic = domain == "nh"
        smooth_mode = ("nearest", "wrap") if is_cyclic else "nearest"
        t850_smooth = gaussian_filter(np.nan_to_num(t850_sub, nan=0.0), sigma=0.6, mode=smooth_mode)
        if is_cyclic:
            t850_smooth, plot_lon = add_cyclic_point(t850_smooth, coord=sub_lon)
            t_std_sub, _ = add_cyclic_point(t_std_sub, coord=sub_lon)
        else:
            plot_lon = sub_lon
        lon2d, lat2d = np.meshgrid(plot_lon, sub_lat)

        ax_map.contourf(
            lon2d,
            lat2d,
            t850_smooth,
            levels=levels,
            cmap=cmap,
            norm=norm,
            extend="both",
            transform=ccrs.PlateCarree(),
            zorder=2,
        )

        if show_uncertainty and len(result.active_models) >= 2:
            t_thr = float(cfg.get("uncertainty_t850_std_threshold", 3.8))
            hi_mask = t_std_sub >= t_thr
            self._draw_uncertainty_hatching(ax_map, lon2d, lat2d, hi_mask)

        # Crisp black coastlines (linewidth=0.9) and country borders
        ax_map.add_feature(self._coastlines, linewidth=0.9, zorder=5)
        ax_map.add_feature(self._borders, linewidth=0.65, zorder=5)

        # Regular thin solid isotherms every 4°C
        iso_step = int(cfg.get("isotherm_interval", 4))
        iso_levels = [lvl for lvl in range(-32, 36, iso_step) if lvl not in (0, -8, -12)]
        cs_thin = ax_map.contour(
            lon2d,
            lat2d,
            t850_smooth,
            levels=iso_levels,
            colors="#111111",
            linewidths=0.65,
            linestyles="solid",
            transform=ccrs.PlateCarree(),
            zorder=7,
        )

        min_d = float(dcfg.get("label_min_dist_m", 520_000.0))

        # Highlighted isotherms: 0°C, -8°C, -12°C
        highlights = cfg.get("highlight_levels", {})
        for h_lvl_key, h_style in highlights.items():
            h_lvl = float(h_lvl_key)
            cs_hi = ax_map.contour(
                lon2d,
                lat2d,
                t850_smooth,
                levels=[h_lvl],
                colors=h_style.get("color", "#000000"),
                linewidths=float(h_style.get("linewidth", 1.8)),
                linestyles=h_style.get("linestyle", "-"),
                transform=ccrs.PlateCarree(),
                zorder=9,
            )
            self._draw_meteociel_contour_labels(
                ax_map,
                cs_hi,
                proj=proj,
                extent_m=extent_m,
                min_dist_m=min_d * 1.15,
                per_segment_max=3,
                fontsize=8.8,
                stroke_width=2.5,
                zorder=13,
            )

        self._draw_meteociel_contour_labels(
            ax_map,
            cs_thin,
            proj=proj,
            extent_m=extent_m,
            min_dist_m=min_d * 1.1,
            per_segment_max=2,
            fontsize=8.2,
            stroke_width=2.2,
            zorder=12,
        )

        self._draw_overlays(
            ax_map=ax_map,
            ax_strip=ax_strip,
            result=result,
            map_title=cfg.get("title_tr", "850 hPa Sıcaklık (°C)"),
            levels=levels,
            colors=colors,
            show_uncertainty=show_uncertainty,
            domain_label=dcfg.get("label_tr", ""),
            domain_key=domain,
        )

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=self.dpi)

        return fig

    def plot_t500(
        self,
        result: BlendedEnsembleResult,
        output_path: Optional[Path | str] = None,
        domain: str = "europe",
    ) -> plt.Figure:
        """Render Map 3: Meteociel 500 hPa Temperature (°C) + white 8-dam Z500 contours."""
        if result.t500 is None:
            raise ValueError("T500 field is not available in BlendedEnsembleResult.")

        cfg = self.styles["t500"]
        levels = [float(x) for x in cfg["levels"]]
        colors = list(cfg["colors"])
        proj, extent_m, dcfg = self._get_domain_spec(domain)

        cmap = ListedColormap(colors)
        cmap.set_under(cfg.get("under_color", colors[0]))
        cmap.set_over(cfg.get("over_color", colors[-1]))
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)

        fig, ax_map, ax_strip = self._create_figure_layout(proj, extent_m, dcfg)
        sub_lat, sub_lon, t500_sub, z500_sub = self._slice_for_domain(
            domain, result.lat, result.lon, result.t500, result.z500
        )
        is_cyclic = domain == "nh"
        smooth_mode = ("nearest", "wrap") if is_cyclic else "nearest"
        t500_smooth = gaussian_filter(np.nan_to_num(t500_sub, nan=-20.0), sigma=0.7, mode=smooth_mode)
        z500_smooth = gaussian_filter(np.nan_to_num(z500_sub, nan=552.0), sigma=1.0, mode=smooth_mode)

        if is_cyclic:
            t500_smooth, plot_lon = add_cyclic_point(t500_smooth, coord=sub_lon)
            z500_smooth, _ = add_cyclic_point(z500_smooth, coord=sub_lon)
        else:
            plot_lon = sub_lon
        lon2d, lat2d = np.meshgrid(plot_lon, sub_lat)

        ax_map.contourf(
            lon2d,
            lat2d,
            t500_smooth,
            levels=levels,
            cmap=cmap,
            norm=norm,
            extend="both",
            transform=ccrs.PlateCarree(),
            zorder=2,
        )

        # Coastlines and borders
        ax_map.add_feature(self._coastlines, linewidth=float(dcfg.get("coastline_linewidth", 0.9)), zorder=5)
        ax_map.add_feature(self._borders, linewidth=float(dcfg.get("border_linewidth", 0.65)), zorder=5)

        # Thin solid black isotherms every 4°C + thick -30°C line
        hi_t = float(cfg.get("highlight_temp", -30.0))
        iso_levels = [lvl for lvl in range(-54, 4, 4) if float(lvl) != hi_t]
        cs_thin = ax_map.contour(
            lon2d,
            lat2d,
            t500_smooth,
            levels=iso_levels,
            colors="#111111",
            linewidths=0.6,
            linestyles="solid",
            transform=ccrs.PlateCarree(),
            zorder=6,
        )
        cs_hi = ax_map.contour(
            lon2d,
            lat2d,
            t500_smooth,
            levels=[hi_t],
            colors="#000000",
            linewidths=2.2,
            linestyles="solid",
            transform=ccrs.PlateCarree(),
            zorder=7,
        )

        # Thick white Z500 contours every 8 dam (exact Meteociel T500 style)
        z_step = int(cfg.get("z500_interval", 8))
        z_levels = np.arange(480, 616, z_step)
        cs_z = ax_map.contour(
            lon2d,
            lat2d,
            z500_smooth,
            levels=z_levels,
            colors="#ffffff",
            linewidths=float(cfg.get("z500_linewidth", 2.0)),
            transform=ccrs.PlateCarree(),
            zorder=9,
        )

        min_d = float(dcfg.get("label_min_dist_m", 520_000.0))
        self._draw_meteociel_contour_labels(
            ax_map, cs_z, proj=proj, extent_m=extent_m, min_dist_m=min_d * 1.1, per_segment_max=2, fontsize=8.6, stroke_width=2.6, zorder=13
        )
        self._draw_meteociel_contour_labels(
            ax_map, cs_hi, proj=proj, extent_m=extent_m, min_dist_m=min_d * 1.1, per_segment_max=2, fontsize=8.4, stroke_width=2.4, zorder=12
        )
        self._draw_meteociel_contour_labels(
            ax_map, cs_thin, proj=proj, extent_m=extent_m, min_dist_m=min_d * 1.25, per_segment_max=2, fontsize=7.8, stroke_width=2.1, zorder=11
        )

        self._draw_overlays(
            ax_map=ax_map,
            ax_strip=ax_strip,
            result=result,
            map_title=cfg.get("title_tr", "500 hPa Sıcaklık & Z500"),
            levels=levels,
            colors=colors,
            domain_label=dcfg.get("label_tr", ""),
            domain_key=domain,
        )

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=self.dpi)

        return fig

    def plot_precip6h(
        self,
        result: BlendedEnsembleResult,
        output_path: Optional[Path | str] = None,
        domain: str = "europe",
    ) -> plt.Figure:
        """Render Map 4: Meteociel 6-hour PMM Precipitation (mm) + white diagonal snow risk hatching."""
        if result.precip6h is None:
            raise ValueError("6h precipitation field is not available in BlendedEnsembleResult.")

        cfg = self.styles["precip6h"]
        levels = [float(x) for x in cfg["levels"]]
        colors = list(cfg["colors"])
        proj, extent_m, dcfg = self._get_domain_spec(domain)

        cmap = ListedColormap(colors)
        cmap.set_over(cfg.get("over_color", colors[-1]))
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)

        fig, ax_map, ax_strip = self._create_figure_layout(proj, extent_m, dcfg)
        ax_map.set_facecolor("#ffffff")

        if result.t2m is not None:
            sub_lat, sub_lon, p6_sub, t850_sub, t2m_sub = self._slice_for_domain(
                domain, result.lat, result.lon, result.precip6h, result.t850, result.t2m
            )
        else:
            sub_lat, sub_lon, p6_sub, t850_sub = self._slice_for_domain(
                domain, result.lat, result.lon, result.precip6h, result.t850
            )
            t2m_sub = None
        lon2d, lat2d = np.meshgrid(sub_lon, sub_lat)

        p6_clean = np.maximum(np.nan_to_num(p6_sub, nan=0.0), 0.0)
        # Mask dry pixels (< levels[0]) and use pcolormesh (immune to Stereographic contourf inversion & 5x faster)
        p6_masked = np.ma.masked_less(p6_clean, levels[0])
        if np.ma.count(p6_masked) > 0:
            ax_map.pcolormesh(
                lon2d,
                lat2d,
                p6_masked,
                cmap=cmap,
                norm=norm,
                shading="auto",
                transform=ccrs.PlateCarree(),
                zorder=2,
            )

            # Realistic Meteociel-grade snow risk hatching (risque de neige):
            # Uses blended 2m surface temperature + 850 hPa temp so warm seas & mild coasts never get false snow!
            snow_p = float(cfg.get("snow_precip_min_mm", 0.3))
            snow_t850 = float(cfg.get("snow_t850_threshold_c", -4.5))
            if t2m_sub is not None:
                snow_t2m = float(cfg.get("snow_t2m_threshold_c", 1.8))
                snow_t2m_sleet = float(cfg.get("snow_t2m_sleet_c", 2.8))
                snow_mask = (p6_clean >= snow_p) & (
                    (t2m_sub <= snow_t2m) | ((t2m_sub <= snow_t2m_sleet) & (t850_sub <= snow_t850))
                )
            else:
                snow_mask = (p6_clean >= snow_p) & (t850_sub <= -5.5)
            if np.any(snow_mask):
                snow_f = gaussian_filter(snow_mask.astype(np.float32), sigma=0.7)
                if float(np.max(snow_f)) >= 0.45:
                    # Use plt.rcParams temporarily or hatch edgecolor white
                    with plt.rc_context({"hatch.color": "#ffffff", "hatch.linewidth": 1.1}):
                        ax_map.contourf(
                            lon2d,
                            lat2d,
                            snow_f,
                            levels=[0.45, 1.5],
                            colors="none",
                            hatches=["////"],
                            transform=ccrs.PlateCarree(),
                            zorder=4,
                        )

        # Crisp black coastlines and country borders on top
        ax_map.add_feature(self._coastlines, linewidth=float(dcfg.get("coastline_linewidth", 0.9)), zorder=6)
        ax_map.add_feature(self._borders, linewidth=float(dcfg.get("border_linewidth", 0.65)), zorder=6)

        # Format colorbar tick labels cleanly (0.1, 0.2, 0.5, 1, 2, 5, ...)
        bar_colors = ["#ffffff"] + colors
        tick_lbls = ["0"] + [f"{v:g}" for v in levels]
        self._draw_overlays(
            ax_map=ax_map,
            ax_strip=ax_strip,
            result=result,
            map_title=cfg.get("title_tr", "6 Saatlik Yağış (mm) & Kar"),
            levels=[0.0] + levels,
            colors=bar_colors,
            domain_label=dcfg.get("label_tr", ""),
            domain_key=domain,
            models_override=result.precip_models if result.precip_models else None,
            tick_labels=tick_lbls,
        )

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=self.dpi)

        return fig

    def plot_t2m(
        self,
        result: BlendedEnsembleResult,
        output_path: Optional[Path | str] = None,
        domain: str = "europe",
    ) -> plt.Figure:
        """Render Map 5: Meteociel-style 2m Surface Temperature (°C) with 0°C line and city values."""
        if result.t2m is None:
            raise ValueError("2m temperature field is not available in BlendedEnsembleResult.")

        cfg = self.styles["t2m"]
        levels = [float(x) for x in cfg["levels"]]
        colors = list(cfg["colors"])
        proj, extent_m, dcfg = self._get_domain_spec(domain)

        cmap = ListedColormap(colors)
        cmap.set_under(cfg.get("under_color", colors[0]))
        cmap.set_over(cfg.get("over_color", colors[-1]))
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)

        fig, ax_map, ax_strip = self._create_figure_layout(proj, extent_m, dcfg)
        sub_lat, sub_lon, t2m_sub = self._slice_for_domain(domain, result.lat, result.lon, result.t2m)
        t2m_smooth = gaussian_filter(np.nan_to_num(t2m_sub, nan=0.0), sigma=0.35, mode="nearest")
        lon2d, lat2d = np.meshgrid(sub_lon, sub_lat)

        ax_map.contourf(
            lon2d,
            lat2d,
            t2m_smooth,
            levels=levels,
            cmap=cmap,
            norm=norm,
            extend="both",
            transform=ccrs.PlateCarree(),
            zorder=2,
        )

        # Crisp black coastlines and country borders
        ax_map.add_feature(self._coastlines, linewidth=float(dcfg.get("coastline_linewidth", 0.9)), zorder=5)
        ax_map.add_feature(self._borders, linewidth=float(dcfg.get("border_linewidth", 0.65)), zorder=5)

        # Emphasized 0°C freezing isotherm (solid thick black)
        ax_map.contour(
            lon2d,
            lat2d,
            t2m_smooth,
            levels=[0.0],
            colors="#000000",
            linewidths=1.9,
            linestyles="solid",
            transform=ccrs.PlateCarree(),
            zorder=7,
        )

        # Stamp Meteociel-style integer °C numbers at key cities/stations
        if domain == "turkey":
            sample_pts = [
                (41.01, 28.98), (41.68, 26.56), (40.19, 29.06), (38.42, 27.14),
                (36.89, 30.71), (37.87, 32.48), (39.93, 32.86), (40.73, 31.61),
                (41.45, 31.79), (41.29, 36.33), (41.00, 39.72), (39.90, 41.27),
                (40.60, 43.10), (38.50, 43.38), (37.91, 40.23), (37.07, 37.38),
                (37.00, 35.32), (38.73, 35.49), (39.75, 37.02), (39.78, 30.52),
                (38.76, 30.54), (37.21, 28.36), (35.18, 33.38), (37.98, 23.73),
                (40.64, 22.94), (42.70, 23.32), (44.43, 26.10), (41.65, 41.64),
                (38.35, 38.31), (42.03, 35.15), (36.81, 34.64), (39.65, 27.89),
            ]
            fsize = 8.4
        else:
            sample_pts = [
                (41.01, 28.98), (39.93, 32.86), (39.90, 41.27), (36.89, 30.71),
                (37.98, 23.73), (42.70, 23.32), (44.43, 26.10), (44.80, 20.46),
                (47.50, 19.04), (48.21, 16.37), (50.08, 14.44), (52.23, 21.01),
                (52.52, 13.40), (48.14, 11.58), (47.37, 8.54), (48.86, 2.35),
                (43.30, 5.37), (51.51, -0.13), (53.35, -6.26), (55.95, -3.19),
                (40.42, -3.70), (38.72, -9.14), (41.90, 12.50), (45.46, 9.19),
                (52.37, 4.90), (55.68, 12.57), (59.91, 10.75), (59.33, 18.07),
                (60.17, 24.94), (50.45, 30.52), (55.75, 37.62), (53.90, 27.57),
                (64.15, -21.94), (36.75, 3.06), (36.80, 10.18), (33.57, -7.59),
            ]
            fsize = 7.6

        x0, x1, y0, y1 = extent_m
        pad_x = (x1 - x0) * 0.03
        pad_y = (y1 - y0) * 0.04
        for plat, plon in sample_pts:
            # Nearest-neighbor sample on raw unsmoothed 0.25 deg T2m grid
            ilat = int(np.argmin(np.abs(result.lat - plat)))
            ilon = int(np.argmin(np.abs(result.lon - plon)))
            val = float(result.t2m[ilat, ilon])
            if not np.isfinite(val):
                continue
            xy = proj.transform_point(plon, plat, ccrs.PlateCarree())
            if not (x0 + pad_x <= xy[0] <= x1 - pad_x and y0 + pad_y <= xy[1] <= y1 - pad_y):
                continue
            ax_map.text(
                xy[0],
                xy[1],
                f"{int(round(val))}",
                fontsize=fsize,
                fontweight="bold",
                color="#000000",
                ha="center",
                va="center",
                zorder=12,
                path_effects=[
                    patheffects.withStroke(linewidth=2.3, foreground="#ffffff"),
                    patheffects.Normal(),
                ],
            )

        self._draw_overlays(
            ax_map=ax_map,
            ax_strip=ax_strip,
            result=result,
            map_title=cfg.get("title_tr", "2m Yer Sıcaklığı (°C)"),
            levels=levels,
            colors=colors,
            domain_label=dcfg.get("label_tr", ""),
            domain_key=domain,
            models_override=result.t2m_models if result.t2m_models else None,
        )

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=self.dpi)

        return fig

    def plot_wind10m(
        self,
        result: BlendedEnsembleResult,
        output_path: Optional[Path | str] = None,
        domain: str = "europe",
    ) -> plt.Figure:
        """Render Map 6: Exact Meteociel-style 10m Mean Wind (km/h) with uniform-grid black direction arrows."""
        if result.wind10m_kmh is None or result.u10 is None or result.v10 is None:
            raise ValueError("10m wind fields are not available in BlendedEnsembleResult.")

        cfg = self.styles["wind10m"]
        levels = [float(x) for x in cfg["levels"]]
        colors = list(cfg["colors"])
        proj, extent_m, dcfg = self._get_domain_spec(domain)

        cmap = ListedColormap(colors)
        cmap.set_under(colors[0])
        cmap.set_over(cfg.get("over_color", colors[-1]))
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)

        fig, ax_map, ax_strip = self._create_figure_layout(proj, extent_m, dcfg)
        ax_map.set_facecolor("#ffffff")

        sub_lat, sub_lon, spd_sub, u_sub, v_sub = self._slice_for_domain(
            domain, result.lat, result.lon, result.wind10m_kmh, result.u10, result.v10
        )
        spd_clean = np.maximum(np.nan_to_num(spd_sub, nan=0.0), 0.0)
        spd_smooth = gaussian_filter(spd_clean, sigma=0.35, mode="nearest")
        lon2d, lat2d = np.meshgrid(sub_lon, sub_lat)

        ax_map.contourf(
            lon2d,
            lat2d,
            spd_smooth,
            levels=levels,
            cmap=cmap,
            norm=norm,
            extend="max",
            transform=ccrs.PlateCarree(),
            zorder=2,
        )

        # Crisp black coastlines and country borders
        ax_map.add_feature(self._coastlines, linewidth=float(dcfg.get("coastline_linewidth", 0.95)), zorder=6)
        ax_map.add_feature(self._borders, linewidth=float(dcfg.get("border_linewidth", 0.65)), zorder=6)

        # Uniform screen/projected-grid Meteociel directional black arrows (exact Jacobian rotation)
        x0, x1, y0, y1 = extent_m
        dx = x1 - x0
        dy = y1 - y0
        nx, ny = (34, 22) if domain == "turkey" else (38, 24)
        gx = np.linspace(x0 + 0.018 * dx, x1 - 0.018 * dx, nx)
        gy = np.linspace(y0 + 0.022 * dy, y1 - 0.022 * dy, ny)
        GX, GY = np.meshgrid(gx, gy)

        ll_pts = ccrs.PlateCarree().transform_points(proj, GX, GY)
        q_lon = ll_pts[:, :, 0]
        q_lat = ll_pts[:, :, 1]

        u_interp = RegularGridInterpolator(
            (sub_lat.astype(np.float64), sub_lon.astype(np.float64)),
            np.nan_to_num(u_sub, nan=0.0).astype(np.float64),
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        v_interp = RegularGridInterpolator(
            (sub_lat.astype(np.float64), sub_lon.astype(np.float64)),
            np.nan_to_num(v_sub, nan=0.0).astype(np.float64),
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        pts_flat = np.column_stack([q_lat.ravel(), q_lon.ravel()])
        uq = u_interp(pts_flat).reshape(GX.shape)
        vq = v_interp(pts_flat).reshape(GX.shape)
        spd_q = np.hypot(uq, vq)

        valid = np.isfinite(spd_q) & (spd_q >= 0.4) & np.isfinite(q_lat) & np.isfinite(q_lon)
        if np.any(valid):
            step_deg = 0.05
            cos_lat = np.maximum(np.cos(np.deg2rad(q_lat[valid])), 0.15)
            dlat = (vq[valid] / spd_q[valid]) * step_deg
            dlon = (uq[valid] / spd_q[valid]) * step_deg / cos_lat

            p2 = proj.transform_points(
                ccrs.PlateCarree(),
                q_lon[valid] + dlon,
                q_lat[valid] + dlat,
            )
            vx_scr = p2[:, 0] - GX[valid]
            vy_scr = p2[:, 1] - GY[valid]
            vnorm = np.hypot(vx_scr, vy_scr)
            ok = np.isfinite(vnorm) & (vnorm > 1e-6)
            if np.any(ok):
                ax_map.quiver(
                    GX[valid][ok],
                    GY[valid][ok],
                    vx_scr[ok] / vnorm[ok],
                    vy_scr[ok] / vnorm[ok],
                    transform=proj,
                    angles="xy",
                    scale_units="width",
                    scale=48.0 if domain != "turkey" else 42.0,
                    width=0.0017,
                    headwidth=4.2,
                    headlength=4.6,
                    headaxislength=2.8,
                    pivot="middle",
                    color="#111111",
                    zorder=8,
                )

        # Meteociel colorbar labels: 0..130 on left edge of each box (last box = 130+)
        tick_lbls = [f"{int(v)}" for v in levels[:-1]]
        self._draw_overlays(
            ax_map=ax_map,
            ax_strip=ax_strip,
            result=result,
            map_title=cfg.get("title_tr", "10m Ortalama Rüzgar (km/h)"),
            levels=levels,
            colors=colors,
            domain_label=dcfg.get("label_tr", ""),
            domain_key=domain,
            models_override=result.wind_models if result.wind_models else None,
            tick_labels=tick_lbls,
        )

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=self.dpi)

        return fig

    @staticmethod
    def save_gif(image_paths: Sequence[Path | str], output_gif: Path | str, duration_ms: int = 500) -> Path:
        """Assemble a sequence of PNG frames into an animated GIF."""
        frames = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in image_paths]
        if not frames:
            raise ValueError("No frames provided to create GIF.")
        out = Path(output_gif)
        out.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(
            out,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
        )
        return out
