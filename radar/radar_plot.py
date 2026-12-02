from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.ndimage import gaussian_filter

from plotting.meteociel_plot import format_tr_date, format_tr_run

from .cyclone_analyzer import SEA_BOXES, RadarStepAnalysis


class ABRadarPlotter:
    """
    Meteociel-pro visual renderer for the Turkey & 3 Seas Tepki AB Radar (0-144h).
    Uses the exact same LambertConformal Turkey/Eastern Med viewport (including Crete, Cyprus, Aegean, Black Sea).
    """

    def __init__(self, project_root: Path | str, tz_offset_hours: int = 3, tz_label: str = "TSİ") -> None:
        self.project_root = Path(project_root)
        self.tz_offset = tz_offset_hours
        self.tz_label = tz_label
        self.dpi = 100
        self.width_px = 1000
        self.height_px = 720
        self.strip_ratio = 0.095

        cartopy_dir = self.project_root / "data" / "cartopy"
        cartopy_dir.mkdir(parents=True, exist_ok=True)
        cartopy.config["data_dir"] = str(cartopy_dir)
        os.environ.setdefault("MPLCONFIGDIR", str(self.project_root / "data" / "mplconfig"))

        # Exact Turkey / Eastern Med projection (Crete, Rhodes, Cyprus, Aegean, Black Sea all framed!)
        self.proj = ccrs.LambertConformal(
            central_longitude=34.0,
            central_latitude=39.5,
            standard_parallels=(35.0, 45.0),
        )
        self.extent_m = (-1650000.0, 1650000.0, -1075000.0, 1075000.0)

        self._land = cfeature.NaturalEarthFeature("physical", "land", "50m")
        self._coastlines = cfeature.NaturalEarthFeature(
            "physical", "coastline", "50m", edgecolor="#000000", facecolor="none"
        )
        self._borders = cfeature.NaturalEarthFeature(
            "cultural", "admin_0_boundary_lines_land", "50m", edgecolor="#222222", facecolor="none"
        )

    def _create_layout(self) -> Tuple[plt.Figure, plt.Axes, plt.Axes]:
        fig = plt.figure(
            figsize=(self.width_px / self.dpi, self.height_px / self.dpi),
            dpi=self.dpi,
            facecolor="#ffffff",
        )
        ax_map = fig.add_axes([0.0, self.strip_ratio, 1.0, 1.0 - self.strip_ratio], projection=self.proj)
        ax_map.set_extent(self.extent_m, crs=self.proj)
        ax_map.set_aspect("auto")
        for spine in ax_map.spines.values():
            spine.set_visible(False)

        ax_strip = fig.add_axes([0.0, 0.0, 1.0, self.strip_ratio])
        ax_strip.set_xlim(0.0, 1.0)
        ax_strip.set_ylim(0.0, 1.0)
        ax_strip.set_facecolor("#ffffff")
        ax_strip.axis("off")
        return fig, ax_map, ax_strip

    def _draw_chrome(
        self,
        ax_map: plt.Axes,
        ax_strip: plt.Axes,
        analysis: RadarStepAnalysis,
        title_tr: str,
        subtitle_right: str,
        levels: List[float],
        colors: List[str],
        tick_labels: Optional[List[str]] = None,
    ) -> None:
        valid_local = analysis.run_time + timedelta(hours=analysis.lead_hour + self.tz_offset)
        date_str = format_tr_date(valid_local)
        time_str = f"{valid_local.strftime('%H:%M')} {self.tz_label}"

        ax_map.text(
            0.012,
            0.986,
            date_str,
            transform=ax_map.transAxes,
            fontsize=13.5,
            fontweight="bold",
            color="#22e0ff",
            va="top",
            ha="left",
            zorder=25,
            path_effects=[patheffects.withStroke(linewidth=3.2, foreground="#002699"), patheffects.Normal()],
        )
        ax_map.text(
            0.012,
            0.935,
            time_str,
            transform=ax_map.transAxes,
            fontsize=19.5,
            fontweight="bold",
            color="#22e0ff",
            va="top",
            ha="left",
            zorder=25,
            path_effects=[patheffects.withStroke(linewidth=3.8, foreground="#002699"), patheffects.Normal()],
        )

        run_line = f"TWF AB Radarı {analysis.run_time.hour:02d}Z - {format_tr_run(analysis.run_time)}"
        box_text = f"  {run_line}  \n  {subtitle_right}  "
        ax_map.text(
            0.996,
            0.988,
            box_text,
            transform=ax_map.transAxes,
            fontsize=8.3,
            fontweight="bold",
            color="#ffffff",
            va="top",
            ha="right",
            zorder=25,
            linespacing=1.35,
            bbox=dict(boxstyle="square,pad=0.32", facecolor="#000000", edgecolor="none", alpha=0.93),
        )

        ax_map.text(
            0.5,
            0.014,
            "TWF Türkiye & 3 Deniz Tepki AB Radarı",
            transform=ax_map.transAxes,
            fontsize=8.6,
            fontweight="bold",
            color="#ffffff",
            va="bottom",
            ha="center",
            zorder=25,
            path_effects=[patheffects.withStroke(linewidth=2.4, foreground="#000000"), patheffects.Normal()],
        )

        # Bottom white strip left text
        ax_strip.text(
            0.014,
            0.66,
            f"TWF | {title_tr}",
            fontsize=10.2,
            fontweight="bold",
            color="#111111",
            va="center",
            ha="left",
        )
        ax_strip.text(
            0.014,
            0.27,
            f"(+ {analysis.lead_hour}h)  |  Türkiye & 3 Deniz (Girit–Kıbrıs)",
            fontsize=9.0,
            fontweight="bold",
            color="#222222",
            va="center",
            ha="left",
        )

        # Bottom white strip discrete Meteociel colorbar
        n_bins = len(colors)
        bar_x0 = 0.40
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

        lbls = tick_labels if tick_labels is not None else [f"{v:g}" for v in levels]
        for j, txt in enumerate(lbls):
            ax_strip.text(
                bar_x0 + j * bin_w,
                bar_y0 + bar_h + 0.08,
                txt,
                fontsize=6.6,
                fontweight="bold",
                color="#111111",
                ha="center",
                va="bottom",
            )

    def _draw_isobar_labels(self, ax_map: plt.Axes, cs, color: str = "#ffffff", stroke: str = "#000000") -> None:
        x0, x1, y0, y1 = self.extent_m
        pad_x = (x1 - x0) * 0.04
        pad_y = (y1 - y0) * 0.06
        placed: List[Tuple[float, float]] = []
        min_d2 = 280_000.0 ** 2

        for lvl, segs in zip(cs.levels, cs.allsegs):
            lbl = f"{int(round(lvl))}"
            drawn = 0
            for seg in segs:
                if len(seg) < 6 or drawn >= 2:
                    continue
                pts = self.proj.transform_points(ccrs.PlateCarree(), seg[:, 0], seg[:, 1])
                xs, ys = pts[:, 0], pts[:, 1]
                valid = np.isfinite(xs) & np.isfinite(ys) & (xs >= x0 + pad_x) & (xs <= x1 - pad_x) & (ys >= y0 + pad_y) & (ys <= y1 - pad_y)
                idx = np.nonzero(valid)[0]
                if len(idx) < 4:
                    continue
                mid = idx[len(idx) // 2]
                px, py = float(xs[mid]), float(ys[mid])
                if any((px - ox) ** 2 + (py - oy) ** 2 < min_d2 for ox, oy in placed):
                    continue
                ax_map.text(
                    px,
                    py,
                    lbl,
                    fontsize=8.0,
                    fontweight="bold",
                    color=color,
                    ha="center",
                    va="center",
                    zorder=16,
                    path_effects=[patheffects.withStroke(linewidth=2.3, foreground=stroke), patheffects.Normal()],
                )
                placed.append((px, py))
                drawn += 1

    def plot_ab_probability(
        self,
        analysis: RadarStepAnalysis,
        output_path: Path,
        track_history: Optional[Dict[str, List[Tuple[int, float, float]]]] = None,
    ) -> plt.Figure:
        """
        Map 1: 80-Member Tepki AB Center Probability Heatmap + ICON-EU 6.5km Isobars + Cyclone Track & L/AB Marker.
        """
        fig, ax_map, ax_strip = self._create_layout()
        ax_map.set_facecolor("#cde6f7")  # Crisp light marine blue sea

        # Soft neutral land base so probability heat & isobars pop cleanly
        ax_map.add_feature(self._land, facecolor="#eceff2", edgecolor="none", zorder=1)

        lon2d, lat2d = np.meshgrid(analysis.lon, analysis.lat)

        # Probability levels (%)
        levels = [5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0]
        colors = [
            "#7be3ff",
            "#22c8ff",
            "#00e68a",
            "#7ce619",
            "#f5e600",
            "#ffaa00",
            "#ff5500",
            "#e60000",
            "#c400b8",
        ]
        cmap = ListedColormap(colors)
        cmap.set_over("#7a0080")
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)

        prob_masked = np.ma.masked_less(analysis.strike_prob_pct, levels[0])
        if np.ma.count(prob_masked) > 0:
            ax_map.contourf(
                lon2d,
                lat2d,
                prob_masked,
                levels=levels,
                cmap=cmap,
                norm=norm,
                extend="max",
                alpha=0.84,
                transform=ccrs.PlateCarree(),
                zorder=3,
            )

        # Coastlines & country borders crisp on top
        ax_map.add_feature(self._coastlines, linewidth=0.95, zorder=6)
        ax_map.add_feature(self._borders, linewidth=0.65, zorder=6)

        # Plot subtle scatter dots for all 80 individual ensemble AB centers
        if analysis.member_centers:
            ens_lons = [c.lon for c in analysis.member_centers if c.source == "ens"]
            ens_lats = [c.lat for c in analysis.member_centers if c.source == "ens"]
            gefs_lons = [c.lon for c in analysis.member_centers if c.source == "gefs"]
            gefs_lats = [c.lat for c in analysis.member_centers if c.source == "gefs"]
            if ens_lons:
                ax_map.scatter(
                    ens_lons,
                    ens_lats,
                    s=18,
                    facecolor="#0f172a",
                    edgecolor="#ffffff",
                    linewidth=0.6,
                    alpha=0.65,
                    transform=ccrs.PlateCarree(),
                    zorder=8,
                )
            if gefs_lons:
                ax_map.scatter(
                    gefs_lons,
                    gefs_lats,
                    s=16,
                    facecolor="#0284c7",
                    edgecolor="#ffffff",
                    linewidth=0.5,
                    alpha=0.65,
                    transform=ccrs.PlateCarree(),
                    zorder=8,
                )

        # Overlay ICON-EU 6.5 km MSLP isobars (0-120h) or Ensemble Mean MSLP (>120h) at 2 hPa intervals
        if analysis.icon_eu_mslp is not None and analysis.icon_eu_lat is not None and analysis.icon_eu_lon is not None:
            ic_lon2d, ic_lat2d = np.meshgrid(analysis.icon_eu_lon, analysis.icon_eu_lat)
            p_plot = gaussian_filter(analysis.icon_eu_mslp, sigma=1.8, mode="nearest")
            p_src_tag = "ICON-EU 6.5km"
            iso_lon, iso_lat = ic_lon2d, ic_lat2d
        else:
            p_plot = gaussian_filter(analysis.ens_mean_mslp, sigma=0.9, mode="nearest")
            p_src_tag = "ENS Ort."
            iso_lon, iso_lat = lon2d, lat2d

        iso_levels = np.arange(960, 1052, 2)
        cs = ax_map.contour(
            iso_lon,
            iso_lat,
            p_plot,
            levels=iso_levels,
            colors="#1e293b",
            linewidths=1.25,
            transform=ccrs.PlateCarree(),
            zorder=10,
        )
        self._draw_isobar_labels(ax_map, cs, color="#ffffff", stroke="#0f172a")

        # Draw smooth AB simulation trajectory track (previous hours -> current hour)
        if track_history:
            for skey, pts in track_history.items():
                if len(pts) >= 2:
                    t_lons = [p[2] for p in pts]
                    t_lats = [p[1] for p in pts]
                    proj_pts = self.proj.transform_points(ccrs.PlateCarree(), np.array(t_lons), np.array(t_lats))
                    pxs, pys = proj_pts[:, 0], proj_pts[:, 1]
                    ax_map.plot(
                        pxs,
                        pys,
                        color="#991b1b",
                        linewidth=2.4,
                        linestyle="-",
                        alpha=0.88,
                        zorder=18,
                        path_effects=[patheffects.withStroke(linewidth=4.2, foreground="#ffffff"), patheffects.Normal()],
                    )
                    # Small hollow dots for past track positions
                    ax_map.scatter(
                        pxs[:-1],
                        pys[:-1],
                        s=32,
                        facecolor="#ffffff",
                        edgecolor="#991b1b",
                        linewidth=1.5,
                        zorder=19,
                    )

        # Clean synoptic Meteociel-style "AB" cyclone center symbol (no bulky star/box)
        for skey, st in analysis.sea_stats.items():
            if st["ab_prob_pct"] >= 12.0 and st["center_lat"] is not None and st["center_lon"] is not None:
                xy = self.proj.transform_point(st["center_lon"], st["center_lat"], ccrs.PlateCarree())
                ax_map.text(
                    xy[0],
                    xy[1],
                    "AB",
                    fontsize=15.0,
                    fontweight="black",
                    color="#dc2626",
                    ha="center",
                    va="center",
                    zorder=22,
                    path_effects=[
                        patheffects.withStroke(linewidth=3.6, foreground="#ffffff"),
                        patheffects.Normal(),
                    ],
                )
                sub_lbl = f"{int(round(st['mean_min_p_hpa']))} hPa (%{int(round(st['ab_prob_pct']))})"
                ax_map.text(
                    xy[0],
                    xy[1] - 68_000.0,
                    sub_lbl,
                    fontsize=8.2,
                    fontweight="bold",
                    color="#991b1b",
                    ha="center",
                    va="top",
                    zorder=22,
                    path_effects=[
                        patheffects.withStroke(linewidth=2.8, foreground="#ffffff"),
                        patheffects.Normal(),
                    ],
                )

        sub_r = (
            f"{analysis.total_members} Senaryo ({analysis.ens_count} ENS + {analysis.gefs_count} GEFS) + {p_src_tag} | "
            f"Max AB: %{int(round(analysis.overall_ab_prob))}"
        )
        bar_colors = ["#ffffff"] + colors
        tick_lbls = ["0", "5", "15", "25", "35", "45", "55", "65", "75", "85", "95%"]
        self._draw_chrome(
            ax_map=ax_map,
            ax_strip=ax_strip,
            analysis=analysis,
            title_tr="Tepki AB Oluşma Olasılığı (%) & Konum",
            subtitle_right=sub_r,
            levels=[0.0] + levels,
            colors=bar_colors,
            tick_labels=tick_lbls,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=self.dpi)
        return fig

    def plot_sea_fuel(self, analysis: RadarStepAnalysis, output_path: Path) -> plt.Figure:
        """
        Map 2: Real Satellite SST - T500 Sea Cyclogenesis Fuel + 300 hPa Jet Stream + 500 hPa Vorticity.
        """
        fig, ax_map, ax_strip = self._create_layout()
        ax_map.set_facecolor("#0f172a")  # Deep dark slate ocean background

        lon2d, lat2d = np.meshgrid(analysis.lon, analysis.lat)

        levels = [24.0, 28.0, 32.0, 34.0, 36.0, 38.0, 40.0, 42.0, 44.0, 46.0, 48.0]
        colors = [
            "#1e3a8a",
            "#1d4ed8",
            "#0284c7",
            "#06b6d4",
            "#10b981",
            "#eab308",
            "#f97316",
            "#ef4444",
            "#dc2626",
            "#d946ef",
        ]
        cmap = ListedColormap(colors)
        cmap.set_under("#0f172a")
        cmap.set_over("#701a75")
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)

        if analysis.sst_minus_t500 is not None:
            st5_masked = np.ma.masked_invalid(analysis.sst_minus_t500)
            if np.ma.count(st5_masked) > 0:
                ax_map.pcolormesh(
                    lon2d,
                    lat2d,
                    st5_masked,
                    cmap=cmap,
                    norm=norm,
                    shading="auto",
                    transform=ccrs.PlateCarree(),
                    zorder=2,
                )

        # Dark clean land mask on top so the 3 seas' SST-T500 thermal fuel glows dramatically
        ax_map.add_feature(self._land, facecolor="#1e293b", edgecolor="#64748b", linewidth=0.8, zorder=4)
        ax_map.add_feature(self._borders, edgecolor="#475569", linewidth=0.6, zorder=5)

        # 300 hPa Jet Stream isotachs (>= 70 kt) + directional arrows
        if analysis.jet300_kt is not None:
            jet_s = gaussian_filter(np.nan_to_num(analysis.jet300_kt, nan=0.0), sigma=1.2, mode="nearest")
            cs_jet = ax_map.contour(
                lon2d,
                lat2d,
                jet_s,
                levels=[70, 90, 110, 130, 150],
                colors="#7dd3fc",
                linewidths=1.5,
                transform=ccrs.PlateCarree(),
                zorder=8,
            )
            self._draw_isobar_labels(ax_map, cs_jet, color="#e0f2fe", stroke="#0c4a6e")

            if analysis.u300 is not None and analysis.v300 is not None:
                step = 6
                u_s = analysis.u300[::step, ::step]
                v_s = analysis.v300[::step, ::step]
                spd_s = jet_s[::step, ::step]
                strong = spd_s >= 65.0
                if np.any(strong):
                    ax_map.quiver(
                        lon2d[::step, ::step][strong],
                        lat2d[::step, ::step][strong],
                        u_s[strong],
                        v_s[strong],
                        color="#e0f2fe",
                        scale=900,
                        width=0.0026,
                        alpha=0.82,
                        transform=ccrs.PlateCarree(),
                        zorder=9,
                    )

        # 500 hPa High Cyclonic Vorticity dashed gold contours (>= 16e-5 s^-1 = strong upper trigger)
        if analysis.absv500 is not None:
            vort_s = gaussian_filter(np.nan_to_num(analysis.absv500, nan=0.0), sigma=1.1, mode="nearest")
            if float(np.nanmax(vort_s)) >= 16.0:
                ax_map.contour(
                    lon2d,
                    lat2d,
                    vort_s,
                    levels=[16.0, 20.0, 24.0],
                    colors="#fde047",
                    linewidths=1.5,
                    linestyles="--",
                    transform=ccrs.PlateCarree(),
                    zorder=10,
                )

        # Stamp real NOAA OISST satellite water temperatures right over the 3 seas!
        sea_label_pts = {
            "karadeniz": (43.1, 34.0, "KARADENİZ"),
            "ege": (38.6, 25.0, "EGE"),
            "akdeniz": (34.4, 29.5, "DOĞU AKDENİZ"),
        }
        for skey, (slat, slon, sname) in sea_label_pts.items():
            st = analysis.sea_stats.get(skey, {})
            sst_v = st.get("sst_mean_c")
            st5_v = st.get("sst_minus_t500_c")
            if sst_v is None:
                continue
            xy = self.proj.transform_point(slon, slat, ccrs.PlateCarree())
            txt = f"{sname}\nSST: {sst_v:.1f}°C"
            if st5_v is not None:
                txt += f" | Δ500: {st5_v:.0f}°C"
            ax_map.text(
                xy[0],
                xy[1],
                txt,
                fontsize=7.8,
                fontweight="bold",
                color="#f8fafc",
                ha="center",
                va="center",
                zorder=18,
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f172a", edgecolor="#38bdf8", linewidth=1.0, alpha=0.88),
            )

        sub_r = f"Deniz Sıcaklığı ({analysis.sst_source}) + 300hPa Jet (Mavi) + 500hPa Vortisite (Sarı)"
        self._draw_chrome(
            ax_map=ax_map,
            ax_strip=ax_strip,
            analysis=analysis,
            title_tr="Deniz Sıcaklığı (SST − T500 °C) & Jet",
            subtitle_right=sub_r,
            levels=levels,
            colors=colors,
            tick_labels=[f"{int(v)}°" for v in levels],
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=self.dpi)
        return fig
