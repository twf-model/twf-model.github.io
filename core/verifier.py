from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from fetchers.base_fetcher import ModelFieldData

logger = logging.getLogger(__name__)


class TWFVerifier:
    """
    Local SQLite verification engine (data/verification.db) for TWF:
      - Archives 00Z/12Z t=0 analysis snapshots (compressed NPZ in data/verification_cache/)
      - Archives forecast snapshots and scores them against matching valid_time t=0 analyses
      - Computes region-weighted RMSE and Anomaly Correlation Coefficient (ACC) per model
      - Produces 15-day rolling skill-adjusted regional weights for Dynamic Weight Mode
    """

    def __init__(self, project_root: Path | str, models_config: Dict[str, Any]) -> None:
        self.project_root = Path(project_root)
        self.models_config = models_config
        v_cfg = models_config.get("blending", {}).get("verification", {})
        self.db_path = self.project_root / v_cfg.get("db_path", "data/verification.db")
        self.cache_dir = self.project_root / "data" / "verification_cache"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.rolling_days = int(v_cfg.get("rolling_days", 15))
        self.min_samples = int(v_cfg.get("min_samples_for_dynamic", 2))
        self.skill_alpha = float(v_cfg.get("skill_blend_alpha", 0.55))

        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    valid_time TEXT PRIMARY KEY,
                    source_model TEXT NOT NULL,
                    npz_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS forecasts (
                    run_time TEXT NOT NULL,
                    lead_hour INTEGER NOT NULL,
                    valid_time TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    npz_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (run_time, lead_hour, model_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verification_scores (
                    run_time TEXT NOT NULL,
                    lead_hour INTEGER NOT NULL,
                    valid_time TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    region_key TEXT NOT NULL,
                    rmse_z500 REAL,
                    rmse_mslp REAL,
                    rmse_t850 REAL,
                    acc_z500 REAL,
                    acc_t850 REAL,
                    skill_score REAL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (run_time, lead_hour, model_id, region_key)
                )
                """
            )
            conn.commit()

    def save_analysis_t0(self, data: ModelFieldData) -> Optional[Path]:
        """Store 00Z/12Z t=0 analysis field as ground truth reference."""
        if data.lead_hour != 0 or data.run_time.hour not in (0, 12):
            return None
        valid_iso = data.run_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        out_npz = self.cache_dir / f"analysis_{data.run_time.strftime('%Y%m%d_%HZ')}.npz"
        np.savez_compressed(
            out_npz,
            lat=data.lat,
            lon=data.lon,
            z500=data.z500,
            mslp=data.mslp,
            t850=data.t850,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses (valid_time, source_model, npz_path, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (valid_iso, data.model_id, str(out_npz), datetime.utcnow().isoformat()),
            )
            conn.commit()
        return out_npz

    def record_forecast_snapshot(self, data: ModelFieldData) -> Path:
        """Archive a regridded model forecast for future verification when t=0 arrives."""
        run_iso = data.run_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        valid_dt = data.run_time + timedelta(hours=data.lead_hour)
        valid_iso = valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        out_npz = (
            self.cache_dir
            / f"fc_{data.model_id}_{data.run_time.strftime('%Y%m%d_%HZ')}_f{data.lead_hour:03d}.npz"
        )
        if not out_npz.exists():
            np.savez_compressed(
                out_npz,
                lat=data.lat,
                lon=data.lon,
                z500=data.z500,
                mslp=data.mslp,
                t850=data.t850,
            )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO forecasts (run_time, lead_hour, valid_time, model_id, npz_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_iso, int(data.lead_hour), valid_iso, data.model_id, str(out_npz), datetime.utcnow().isoformat()),
            )
            conn.commit()
        return out_npz

    @staticmethod
    def _region_mask(lat: np.ndarray, lon: np.ndarray, r_cfg: Dict[str, Any]) -> np.ndarray:
        lon2d, lat2d = np.meshgrid(lon, lat)
        c_lat = float(r_cfg["center_lat"])
        c_lon = float(r_cfg["center_lon"])
        s_lat = max(float(r_cfg["sigma_lat"]), 1.0)
        s_lon = max(float(r_cfg["sigma_lon"]), 1.0)
        w = np.exp(-0.5 * (((lat2d - c_lat) / s_lat) ** 2 + ((lon2d - c_lon) / s_lon) ** 2))
        return w

    @staticmethod
    def _weighted_rmse(fc: np.ndarray, obs: np.ndarray, w: np.ndarray) -> float:
        valid = np.isfinite(fc) & np.isfinite(obs) & (w > 0.05)
        if not np.any(valid):
            return float("nan")
        diff2 = (fc[valid] - obs[valid]) ** 2
        ww = w[valid]
        return float(np.sqrt(np.sum(ww * diff2) / np.sum(ww)))

    @staticmethod
    def _weighted_acc(fc: np.ndarray, obs: np.ndarray, w: np.ndarray) -> float:
        """Spatial anomaly correlation coefficient (centered against regional spatial mean)."""
        valid = np.isfinite(fc) & np.isfinite(obs) & (w > 0.05)
        if not np.any(valid):
            return float("nan")
        f = fc[valid].astype(np.float64)
        o = obs[valid].astype(np.float64)
        ww = w[valid].astype(np.float64)
        w_sum = np.sum(ww)
        f_anom = f - np.sum(ww * f) / w_sum
        o_anom = o - np.sum(ww * o) / w_sum
        num = np.sum(ww * f_anom * o_anom)
        den = np.sqrt(np.sum(ww * f_anom ** 2) * np.sum(ww * o_anom ** 2))
        if den < 1e-12:
            return 0.0
        return float(np.clip(num / den, -1.0, 1.0))

    def evaluate_pending_forecasts(self) -> int:
        """Score all archived forecasts that now have a matching t=0 analysis in SQLite."""
        regions = self.models_config.get("blending", {}).get("regions", {})
        scored_count = 0

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.run_time, f.lead_hour, f.valid_time, f.model_id, f.npz_path, a.npz_path
                FROM forecasts f
                INNER JOIN analyses a ON f.valid_time = a.valid_time
                WHERE f.lead_hour > 0
                """
            ).fetchall()

            for run_iso, lead_h, valid_iso, mid, fc_path_s, an_path_s in rows:
                fc_path, an_path = Path(fc_path_s), Path(an_path_s)
                if not (fc_path.exists() and an_path.exists()):
                    continue
                fc_npz = np.load(fc_path)
                an_npz = np.load(an_path)
                if fc_npz["z500"].shape != an_npz["z500"].shape:
                    continue

                lat, lon = an_npz["lat"], an_npz["lon"]
                for r_key, r_cfg in regions.items():
                    w = self._region_mask(lat, lon, r_cfg)
                    rmse_z = self._weighted_rmse(fc_npz["z500"], an_npz["z500"], w)
                    rmse_p = self._weighted_rmse(fc_npz["mslp"], an_npz["mslp"], w)
                    rmse_t = self._weighted_rmse(fc_npz["t850"], an_npz["t850"], w)
                    acc_z = self._weighted_acc(fc_npz["z500"], an_npz["z500"], w)
                    acc_t = self._weighted_acc(fc_npz["t850"], an_npz["t850"], w)

                    # Higher skill_score is better (combines ACC and normalized inverse RMSE)
                    inv_err = (
                        0.45 / (1.0 + rmse_z / 4.0)
                        + 0.30 / (1.0 + rmse_p / 3.0)
                        + 0.25 / (1.0 + rmse_t / 2.0)
                    )
                    acc_part = 0.5 * (max(acc_z, 0.0) + max(acc_t, 0.0))
                    skill = float(0.6 * inv_err + 0.4 * acc_part)

                    conn.execute(
                        """
                        INSERT OR REPLACE INTO verification_scores
                        (run_time, lead_hour, valid_time, model_id, region_key,
                         rmse_z500, rmse_mslp, rmse_t850, acc_z500, acc_t850, skill_score, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_iso,
                            int(lead_h),
                            valid_iso,
                            mid,
                            r_key,
                            rmse_z,
                            rmse_p,
                            rmse_t,
                            acc_z,
                            acc_t,
                            skill,
                            datetime.utcnow().isoformat(),
                        ),
                    )
                    scored_count += 1
            conn.commit()

        return scored_count

    def get_dynamic_regional_weights(
        self,
        base_regions: Dict[str, Dict[str, Any]],
    ) -> Tuple[Dict[str, Dict[str, float]], bool, int]:
        """
        Compute updated regional model weights from the last `rolling_days` (15 days)
        of verification scores. Returns (weights_by_region, applied_flag, sample_count).
        """
        cutoff = (datetime.utcnow() - timedelta(days=self.rolling_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT region_key, model_id, AVG(skill_score), COUNT(*)
                FROM verification_scores
                WHERE valid_time >= ?
                GROUP BY region_key, model_id
                """,
                (cutoff,),
            ).fetchall()

        total_samples = sum(int(r[3]) for r in rows)
        if total_samples < self.min_samples:
            # Not enough historical verification samples yet; gracefully keep base weights
            default_w = {
                r_key: dict(r_cfg.get("weights", {}))
                for r_key, r_cfg in base_regions.items()
            }
            return default_w, False, total_samples

        skill_map: Dict[str, Dict[str, float]] = {}
        for r_key, mid, avg_skill, cnt in rows:
            if int(cnt) >= 1 and avg_skill is not None:
                skill_map.setdefault(r_key, {})[mid] = max(float(avg_skill), 0.05)

        updated: Dict[str, Dict[str, float]] = {}
        for r_key, r_cfg in base_regions.items():
            base_w = dict(r_cfg.get("weights", {}))
            if r_key not in skill_map or len(skill_map[r_key]) < 2:
                updated[r_key] = base_w
                continue

            r_skills = skill_map[r_key]
            mean_skill = float(np.mean(list(r_skills.values())))
            new_w: Dict[str, float] = {}
            for mid, bw in base_w.items():
                if mid in r_skills:
                    rel_skill = r_skills[mid] / max(mean_skill, 1e-6)
                    # Blend prior weight with rolling 15-day skill ratio
                    new_w[mid] = bw * ((1.0 - self.skill_alpha) + self.skill_alpha * rel_skill)
                else:
                    new_w[mid] = bw

            s = sum(new_w.values())
            updated[r_key] = {m: v / s for m, v in new_w.items()} if s > 0 else base_w

        return updated, True, total_samples

    def get_summary_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            n_an = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            n_fc = conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]
            n_sc = conn.execute("SELECT COUNT(*) FROM verification_scores").fetchone()[0]
            per_model = conn.execute(
                """
                SELECT model_id, COUNT(*), AVG(rmse_z500), AVG(acc_z500), AVG(skill_score)
                FROM verification_scores
                GROUP BY model_id
                ORDER BY AVG(skill_score) DESC
                """
            ).fetchall()
        return {
            "analyses_count": int(n_an),
            "forecasts_count": int(n_fc),
            "scores_count": int(n_sc),
            "per_model": [
                {
                    "model_id": r[0],
                    "samples": int(r[1]),
                    "rmse_z500": round(float(r[2]), 2) if r[2] is not None else None,
                    "acc_z500": round(float(r[3]), 3) if r[3] is not None else None,
                    "skill_score": round(float(r[4]), 3) if r[4] is not None else None,
                }
                for r in per_model
            ],
        }
