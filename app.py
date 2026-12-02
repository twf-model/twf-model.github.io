from __future__ import annotations

import io
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from core.pipeline import TWFEnsemblePipeline, default_latest_run_utc
from plotting.meteociel_plot import MeteocielPlotter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="TWF Super-Ensemble (8 Model)",
    page_icon="🌍",
    layout="wide",
)


@st.cache_resource
def get_pipeline_and_plotter():
    pipeline = TWFEnsemblePipeline(PROJECT_ROOT)
    sys_cfg = pipeline.models_config.get("system", {})
    plotter = MeteocielPlotter(
        styles_config=pipeline.styles_config,
        project_root=PROJECT_ROOT,
        tz_offset_hours=int(sys_cfg.get("timezone_offset_hours", 3)),
        tz_label=str(sys_cfg.get("timezone_label", "TSİ")),
    )
    return pipeline, plotter


pipeline, plotter = get_pipeline_and_plotter()
models_cfg = pipeline.models_config["models"]
regions_cfg = pipeline.models_config["blending"]["regions"]

st.title("🌍 TWF — 8-Model Multi-Model Super-Ensemble")
st.caption(
    "ECMWF IFS • ECMWF AIFS • UKMO 10km • GEFS Mean • GEM/GDPS • ICON • GFS • GLOBO  |  "
    "22°N–82°N, 70°W–55°E | Bölgesel Gaussian Harmanlama & Meteociel Görünümü"
)

# ---------------- Sidebar Controls ----------------
st.sidebar.header("⚙️ TWF Çalıştırma Ayarları")

default_run = default_latest_run_utc()
if "run_date" not in st.session_state:
    st.session_state["run_date"] = default_run.date()
if "run_hour" not in st.session_state:
    st.session_state["run_hour"] = default_run.hour
if "lead_hour" not in st.session_state:
    st.session_state["lead_hour"] = 24

if st.sidebar.button("🔄 En Güncel 6h Run (00/06/12/18Z)", use_container_width=True):
    latest = default_latest_run_utc()
    st.session_state["run_date"] = latest.date()
    st.session_state["run_hour"] = latest.hour
    st.rerun()

selected_date: date = st.sidebar.date_input("Run Tarihi (UTC)", key="run_date")
run_hour: int = st.sidebar.selectbox(
    "Run Saati (6 Saatlik Güncelleme)",
    options=[0, 6, 12, 18],
    key="run_hour",
    format_func=lambda h: f"{h:02d}Z",
)
run_time = datetime(selected_date.year, selected_date.month, selected_date.day, run_hour)

domains_cfg = pipeline.styles_config.get("domains", {"europe": {"label_tr": "Avrupa"}})
selected_domain: str = st.sidebar.selectbox(
    "🌍 Bölge / Kadraj",
    options=list(domains_cfg.keys()),
    index=0,
    format_func=lambda k: domains_cfg[k].get("label_tr", k),
)

map_mode = st.sidebar.radio(
    "Harita Katmanı",
    options=["Z500 + MSLP", "850 hPa Sıcaklık", "500 hPa Sıcaklık", "6h Yağış & Kar", "Z500 + T850 (Yan Yana)"],
    index=0,
)

lead_hour = st.sidebar.slider(
    "Tahmin Vadesi (6'şar Saat, 0–240h)",
    min_value=0,
    max_value=240,
    step=6,
    key="lead_hour",
    format="+%dh",
)

# Meteociel-style quick +6h / -6h navigation bar in sidebar
nav1, nav2, nav3, nav4 = st.sidebar.columns(4)
if nav1.button("⏮ 0h", use_container_width=True):
    st.session_state["lead_hour"] = 0
    st.rerun()
if nav2.button("◀ -6h", use_container_width=True):
    st.session_state["lead_hour"] = max(0, int(st.session_state["lead_hour"]) - 6)
    st.rerun()
if nav3.button("+6h ▶", use_container_width=True):
    st.session_state["lead_hour"] = min(240, int(st.session_state["lead_hour"]) + 6)
    st.rerun()
if nav4.button("240h ⏭", use_container_width=True):
    st.session_state["lead_hour"] = 240
    st.rerun()

show_uncertainty = st.sidebar.toggle(
    "🔍 Belirsizlik Katmanı (Noktalı Tarama / Hatching)",
    value=False,
    help="Modellerin en çok ayrıştığı parazit alçak basınç / belirsizlik bölgelerini noktalı tarama ile vurgular.",
)

dynamic_weight_mode = st.sidebar.toggle(
    "📈 Dinamik Ağırlık Modu (Son 15 Gün RMSE/ACC)",
    value=False,
    help="data/verification.db üzerindeki son 15 günlük bölgesel doğrulama skorlarına göre model ağırlıklarını otomatik günceller.",
)

st.sidebar.subheader("🛰️ Aktif Modeller (8 Model)")
selected_models: List[str] = []
for mid, mcfg in models_cfg.items():
    label = f"{mcfg['full_name']} ({mcfg['label']}, max {mcfg['max_lead_hours']}h)"
    if st.sidebar.checkbox(label, value=bool(mcfg.get("enabled", True)), key=f"mdl_{mid}"):
        selected_models.append(mid)

st.sidebar.subheader("🗺️ Bölgesel Ağırlık Ayarları")
use_custom_weights = st.sidebar.checkbox(
    "Özel Bölgesel Ağırlıkları Elle Ayarla",
    value=False,
    disabled=dynamic_weight_mode,
)
custom_region_weights: Dict[str, Dict[str, float]] | None = None
if use_custom_weights and not dynamic_weight_mode:
    custom_region_weights = {}
    for r_key, r_cfg in regions_cfg.items():
        with st.sidebar.expander(r_cfg.get("display_name", r_key), expanded=False):
            r_weights: Dict[str, float] = {}
            for mid, mcfg in models_cfg.items():
                default_w = float(r_cfg.get("weights", {}).get(mid, 0.1))
                r_weights[mid] = st.slider(
                    mcfg["label"],
                    min_value=0.0,
                    max_value=1.0,
                    value=default_w,
                    step=0.05,
                    key=f"rw_{r_key}_{mid}",
                )
            custom_region_weights[r_key] = r_weights

run_btn = st.sidebar.button("🚀 Seçili Saati Üret (On-Demand)", type="primary", use_container_width=True)

# ---------------- Series / GIF Builder in Sidebar ----------------
st.sidebar.divider()
st.sidebar.subheader("🎞️ Seri Üretim & GIF Oluşturucu")
gif_range = st.sidebar.slider(
    "Seri Vade Aralığı (Saat)",
    min_value=0,
    max_value=240,
    value=(0, 120),
    step=6,
)
gif_step = st.sidebar.selectbox("Seri Adımı", options=[6, 12, 24], index=0, format_func=lambda s: f"{s} saat")
gif_layer = st.sidebar.selectbox("GIF Katmanı", options=["Z500 + MSLP", "850 hPa Sıcaklık"], index=0)
gif_btn = st.sidebar.button("🎬 Seçili Aralığı Üret + GIF Yap", use_container_width=True)

if not selected_models:
    st.error("Lütfen en az bir model seçin.")
    st.stop()


def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=plotter.dpi)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


# ---------------- On-Demand Single Hour Execution ----------------
cache_key = (
    run_time.isoformat(),
    lead_hour,
    tuple(selected_models),
    dynamic_weight_mode,
    str(custom_region_weights),
)
if run_btn or st.session_state.get("last_key") != cache_key:
    with st.spinner(
        f"TWF on-demand veriler indiriliyor/önbellekten okunuyor: {run_time.strftime('%Y-%m-%d %HZ')} +{lead_hour}h..."
    ):
        try:
            blended, _ = pipeline.fetch_and_blend(
                run_time=run_time,
                lead_hour=lead_hour,
                selected_models=selected_models,
                custom_region_weights=custom_region_weights,
                dynamic_weight_mode=dynamic_weight_mode,
                parallel=True,
            )
            st.session_state["last_result"] = blended
            st.session_state["last_key"] = cache_key
        except Exception as exc:
            st.error(f"Veri işleme hatası: {exc}")
            st.stop()

result = st.session_state["last_result"]

# ---------------- Metrics Summary ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Tutarlılık Skoru", f"%{result.consensus_score:.1f}")
c2.metric("Aktif Modeller", f"{len(result.active_models)}/{len(selected_models)}")
c3.metric("Z500 Ort. Sapma", f"{float(np.nanmean(result.z500_std)):.2f} dam")
c4.metric("T850 Ort. Sapma", f"{float(np.nanmean(result.t850_std)):.2f} °C")

st.info(
    f"**Aktif:** {' + '.join(result.active_models)}"
    + (f"  |  **Atlanan (otomatik normalize):** {', '.join(result.skipped_model_ids)}" if result.skipped_model_ids else "")
    + ("  |  **Dinamik Ağırlık: AKTİF**" if result.dynamic_weights_applied else "")
)

# ---------------- Render Current Map ----------------
run_tag = result.run_time.strftime("%Y%m%d_%HZ")
if map_mode == "Z500 + MSLP":
    fig = plotter.plot_z500_mslp(result, show_uncertainty=show_uncertainty, domain=selected_domain)
    png_bytes = fig_to_png_bytes(fig)
    st.image(png_bytes, use_container_width=True)
    st.download_button(
        "💾 Z500+MSLP PNG İndir",
        data=png_bytes,
        file_name=f"TWF_{selected_domain}_Z500_{run_tag}_f{result.lead_hour:03d}.png",
        mime="image/png",
    )
elif map_mode == "850 hPa Sıcaklık":
    fig = plotter.plot_t850(result, show_uncertainty=show_uncertainty, domain=selected_domain)
    png_bytes = fig_to_png_bytes(fig)
    st.image(png_bytes, use_container_width=True)
    st.download_button(
        "💾 T850 PNG İndir",
        data=png_bytes,
        file_name=f"TWF_{selected_domain}_T850_{run_tag}_f{result.lead_hour:03d}.png",
        mime="image/png",
    )
elif map_mode == "500 hPa Sıcaklık":
    if result.t500 is not None:
        fig = plotter.plot_t500(result, domain=selected_domain)
        png_bytes = fig_to_png_bytes(fig)
        st.image(png_bytes, use_container_width=True)
        st.download_button(
            "💾 T500 PNG İndir",
            data=png_bytes,
            file_name=f"TWF_{selected_domain}_T500_{run_tag}_f{result.lead_hour:03d}.png",
            mime="image/png",
        )
    else:
        st.warning("Bu vade/run için T500 verisi bulunamadı.")
elif map_mode == "6h Yağış & Kar":
    if result.precip6h is not None:
        fig = plotter.plot_precip6h(result, domain=selected_domain)
        png_bytes = fig_to_png_bytes(fig)
        st.image(png_bytes, use_container_width=True)
        st.download_button(
            "💾 6h Yağış PNG İndir",
            data=png_bytes,
            file_name=f"TWF_{selected_domain}_PRECIP6H_{run_tag}_f{result.lead_hour:03d}.png",
            mime="image/png",
        )
    else:
        st.warning("Bu vade/run için 6 saatlik yağış verisi bulunamadı.")
else:
    col_l, col_r = st.columns(2)
    with col_l:
        fig1 = plotter.plot_z500_mslp(result, show_uncertainty=show_uncertainty, domain=selected_domain)
        png1 = fig_to_png_bytes(fig1)
        st.image(png1, use_container_width=True)
        st.download_button(
            "💾 Z500+MSLP PNG İndir",
            data=png1,
            file_name=f"TWF_{selected_domain}_Z500_{run_tag}_f{result.lead_hour:03d}.png",
            mime="image/png",
        )
    with col_r:
        fig2 = plotter.plot_t850(result, show_uncertainty=show_uncertainty, domain=selected_domain)
        png2 = fig_to_png_bytes(fig2)
        st.image(png2, use_container_width=True)
        st.download_button(
            "💾 T850 PNG İndir",
            data=png2,
            file_name=f"TWF_{selected_domain}_T850_{run_tag}_f{result.lead_hour:03d}.png",
            mime="image/png",
        )

# ---------------- GIF Batch Generation ----------------
if gif_btn:
    hours = list(range(gif_range[0], gif_range[1] + 1, gif_step))
    st.subheader(f"🎞️ TWF Seri Üretim ({gif_range[0]}h → {gif_range[1]}h, adım {gif_step}h)")
    prog = st.progress(0.0)
    frame_paths: List[Path] = []
    frames_dir = PROJECT_ROOT / "outputs" / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    tag_layer = "Z500" if gif_layer == "Z500 + MSLP" else "T850"

    for idx, h in enumerate(hours):
        prog.progress((idx + 0.1) / len(hours), text=f"İşleniyor: +{h}h ({idx + 1}/{len(hours)})")
        b_res, _ = pipeline.fetch_and_blend(
            run_time=run_time,
            lead_hour=h,
            selected_models=selected_models,
            custom_region_weights=custom_region_weights,
            dynamic_weight_mode=dynamic_weight_mode,
            parallel=True,
        )
        fpath = frames_dir / f"TWF_{tag_layer}_{run_tag}_f{h:03d}.png"
        if gif_layer == "Z500 + MSLP":
            fig_f = plotter.plot_z500_mslp(b_res, output_path=fpath, show_uncertainty=show_uncertainty)
        else:
            fig_f = plotter.plot_t850(b_res, output_path=fpath, show_uncertainty=show_uncertainty)
        plt.close(fig_f)
        frame_paths.append(fpath)
        prog.progress((idx + 1.0) / len(hours), text=f"Tamamlandı: +{h}h")

    gif_out = PROJECT_ROOT / "outputs" / f"TWF_{tag_layer}_{run_tag}_{gif_range[0]:03d}_{gif_range[1]:03d}h.gif"
    plotter.save_gif(frame_paths, gif_out, duration_ms=550)
    gif_bytes = gif_out.read_bytes()
    st.image(gif_bytes, caption=f"TWF Animasyon ({gif_out.name})", use_container_width=True)
    st.download_button(
        "💾 GIF Animasyonu İndir",
        data=gif_bytes,
        file_name=gif_out.name,
        mime="image/gif",
    )

# ---------------- Diagnostics & SQLite Verification Panel ----------------
with st.expander("📊 Model Bağlantı Durumu, Efektif Ağırlıklar & Doğrulama (SQLite)"):
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Model Bazlı Durum & Efektif Ağırlıklar**")
        for mid in selected_models:
            w_val = result.mean_effective_weights.get(mid)
            w_str = f"**%{w_val * 100:.1f}**" if w_val is not None else "*Atlandı*"
            st.write(f"- `{mid}` ({w_str}): {result.model_status.get(mid, '-')}")
    with d2:
        st.markdown("**Aykırı Değer (> 2σ) Baskılama Oranı**")
        for var_name, frac in result.outlier_fraction.items():
            st.write(f"- `{var_name}`: **%{frac * 100:.2f}**")

        st.markdown("**SQLite Doğrulama Motoru (`data/verification.db`)**")
        v_stats = pipeline.verifier.get_summary_stats()
        st.write(
            f"Arşivlenen `t=0` Analiz: **{v_stats['analyses_count']}** | "
            f"Tahmin: **{v_stats['forecasts_count']}** | "
            f"Skorlanan Kayıt: **{v_stats['scores_count']}**"
        )
        if st.button("🔄 Bekleyen Tahminleri Doğrula (RMSE/ACC Hesapla)"):
            n_scored = pipeline.verifier.evaluate_pending_forecasts()
            st.success(f"{n_scored} bölgesel doğrulama skoru güncellendi.")
