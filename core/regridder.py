from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from fetchers.base_fetcher import ModelFieldData


class CommonGridRegridder:
    """Regrids all model outputs onto a common regular 0.25 deg European lat/lon grid."""

    def __init__(self, grid_config: Dict[str, float]) -> None:
        self.lat_min = float(grid_config["lat_min"])
        self.lat_max = float(grid_config["lat_max"])
        self.lon_min = float(grid_config["lon_min"])
        self.lon_max = float(grid_config["lon_max"])
        self.resolution = float(grid_config["resolution"])

        self.target_lat = np.round(
            np.arange(self.lat_min, self.lat_max + self.resolution * 0.5, self.resolution),
            4,
        )
        self.target_lon = np.round(
            np.arange(self.lon_min, self.lon_max + self.resolution * 0.5, self.resolution),
            4,
        )
        lon2d, lat2d = np.meshgrid(self.target_lon, self.target_lat)
        self._query_points = np.column_stack([lat2d.ravel(), lon2d.ravel()])
        self.shape = (len(self.target_lat), len(self.target_lon))

    def _interp_2d(self, src_lat: np.ndarray, src_lon: np.ndarray, field: np.ndarray) -> np.ndarray:
        # Fast path if already on exact target grid
        if (
            src_lat.shape == self.target_lat.shape
            and src_lon.shape == self.target_lon.shape
            and np.allclose(src_lat, self.target_lat, atol=1e-3)
            and np.allclose(src_lon, self.target_lon, atol=1e-3)
        ):
            return field.astype(np.float32, copy=True)

        # Ensure strictly ascending unique lat/lon coordinates
        lat_arr, lat_idx = np.unique(src_lat.astype(np.float64), return_index=True)
        lon_arr, lon_idx = np.unique(src_lon.astype(np.float64), return_index=True)
        fld_arr = field[np.ix_(lat_idx, lon_idx)].astype(np.float64)

        # Add cyclic longitude padding if source covers global longitudes to avoid seam at +/-180
        if lon_arr[-1] - lon_arr[0] > 350.0:
            left_pad = lon_arr[-1] - 360.0
            if left_pad < lon_arr[0] - 1e-6:
                lon_arr = np.concatenate([[left_pad], lon_arr])
                fld_arr = np.concatenate([fld_arr[:, -1:], fld_arr], axis=1)
            right_pad = lon_arr[0] + 360.0
            if right_pad > lon_arr[-1] + 1e-6:
                lon_arr = np.concatenate([lon_arr, [right_pad]])
                fld_arr = np.concatenate([fld_arr, fld_arr[:, :1]], axis=1)

        interp = RegularGridInterpolator(
            (lat_arr, lon_arr),
            fld_arr,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        out = interp(self._query_points).reshape(self.shape).astype(np.float32)
        return out

    def regrid(self, data: ModelFieldData) -> ModelFieldData:
        """Interpolate ModelFieldData onto the common target grid."""
        z500 = self._interp_2d(data.lat, data.lon, data.z500)
        mslp = self._interp_2d(data.lat, data.lon, data.mslp)
        t850 = self._interp_2d(data.lat, data.lon, data.t850)
        t500 = self._interp_2d(data.lat, data.lon, data.t500) if data.t500 is not None else None
        t2m = self._interp_2d(data.lat, data.lon, data.t2m) if data.t2m is not None else None
        precip6h = (
            np.clip(self._interp_2d(data.lat, data.lon, data.precip6h), 0.0, 500.0).astype(np.float32)
            if data.precip6h is not None
            else None
        )
        u10 = self._interp_2d(data.lat, data.lon, data.u10) if data.u10 is not None else None
        v10 = self._interp_2d(data.lat, data.lon, data.v10) if data.v10 is not None else None

        return ModelFieldData(
            model_id=data.model_id,
            label=data.label,
            run_time=data.run_time,
            lead_hour=data.lead_hour,
            lat=self.target_lat.copy(),
            lon=self.target_lon.copy(),
            z500=z500,
            mslp=mslp,
            t850=t850,
            t500=t500,
            t2m=t2m,
            precip6h=precip6h,
            u10=u10,
            v10=v10,
            source_info=data.source_info,
        )
