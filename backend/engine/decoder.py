"""
In-memory ecCodes GRIB2 decoder and land-sea-masked / open-sea spatial interpolators for:
  1. Regular Lat-Lon grids (ECMWF IFS 0.1°, ECMWF IFS 0.25°, ECMWF AIFS 0.25°, NOAA GFS 0.25°)
  2. Native Unstructured Icosahedral grid (DWD ICON-EU ~6.5 km)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import eccodes
import numpy as np
from scipy.spatial import cKDTree


def split_grib_messages(buf: bytes) -> list[bytes]:
    """Splits a multi-message GRIB2 byte buffer into individual GRIB2 messages in memory."""
    msgs: list[bytes] = []
    n = len(buf)
    offset = 0
    while offset + 16 <= n:
        idx = buf.find(b"GRIB", offset)
        if idx < 0 or idx + 16 > n:
            break
        edition = buf[idx + 7]
        if edition == 2:
            total_len = int.from_bytes(buf[idx + 8 : idx + 16], "big")
        elif edition == 1:
            total_len = int.from_bytes(buf[idx + 4 : idx + 7], "big")
        else:
            offset = idx + 4
            continue
        if total_len <= 16 or idx + total_len > n:
            break
        msgs.append(buf[idx : idx + total_len])
        offset = idx + total_len
    return msgs


@dataclass
class RegularSubgridSpec:
    lat_indices: np.ndarray
    lon_indices: np.ndarray
    sub_lats: np.ndarray  # ascending 1D
    sub_lons: np.ndarray  # ascending 1D in [-180, 180]
    nj_full: int
    ni_full: int


class RegularGridInterpolatorTR:
    """
    Fast, cached Turkey bounding-box slicer & land-masked bilinear interpolator
    (+ nearest open-sea SST sampler) for regular_ll GRIB2 messages.
    """

    def __init__(self, target_lats: np.ndarray, target_lons: np.ndarray):
        self.target_lats = np.asarray(target_lats, dtype=np.float64)
        self.target_lons = np.asarray(target_lons, dtype=np.float64)
        self.n_targets = len(self.target_lats)
        self._subgrid_cache: dict[tuple, RegularSubgridSpec] = {}
        self._weights_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._sea_idx_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _grid_signature_and_subgrid(self, gid: int) -> tuple[tuple, RegularSubgridSpec]:
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        lat1 = round(float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")), 5)
        lat2 = round(float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")), 5)
        lon1 = round(float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")), 5)
        lon2 = round(float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees")), 5)
        sig = (nj, ni, lat1, lat2, lon1, lon2)

        spec = self._subgrid_cache.get(sig)
        if spec is not None:
            return sig, spec

        lats_full = np.linspace(lat1, lat2, nj)
        dlon = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
        i_neg = int(eccodes.codes_get_long(gid, "iScansNegatively"))
        step_lon = -dlon if i_neg else dlon
        lons_raw = lon1 + np.arange(ni, dtype=np.float64) * step_lon
        lons_norm = ((lons_raw + 180.0) % 360.0) - 180.0

        lat_idx = np.where((lats_full >= 34.0) & (lats_full <= 43.5))[0]
        lon_idx = np.where((lons_norm >= 24.0) & (lons_norm <= 46.2))[0]
        sub_lons = lons_norm[lon_idx]
        lon_order = np.argsort(sub_lons)
        lon_idx = lon_idx[lon_order]
        sub_lons = sub_lons[lon_order]

        sub_lats = lats_full[lat_idx]
        if len(sub_lats) > 1 and sub_lats[0] > sub_lats[-1]:
            lat_idx = lat_idx[::-1]
            sub_lats = sub_lats[::-1]

        spec = RegularSubgridSpec(
            lat_indices=lat_idx,
            lon_indices=lon_idx,
            sub_lats=sub_lats,
            sub_lons=sub_lons,
            nj_full=nj,
            ni_full=ni,
        )
        self._subgrid_cache[sig] = spec
        return sig, spec

    def extract_subgrid(self, gid: int) -> tuple[tuple, RegularSubgridSpec, np.ndarray]:
        sig, spec = self._grid_signature_and_subgrid(gid)
        missing_val = float(eccodes.codes_get(gid, "missingValue"))
        eccodes.codes_set(gid, "missingValue", np.nan)
        vals = eccodes.codes_get_values(gid).reshape((spec.nj_full, spec.ni_full))
        sub = vals[np.ix_(spec.lat_indices, spec.lon_indices)].astype(np.float64)
        if np.any(sub == missing_val):
            sub = np.where(sub == missing_val, np.nan, sub)
        return sig, spec, sub

    def build_weights(self, sig: tuple, spec: RegularSubgridSpec, lsm_sub: np.ndarray | None = None, cache_key: str = "default"):
        wkey = (sig, cache_key)
        if wkey in self._weights_cache:
            return self._weights_cache[wkey]

        slats = spec.sub_lats
        slons = spec.sub_lons
        ny, nx = len(slats), len(slons)

        iy1 = np.clip(np.searchsorted(slats, self.target_lats, side="right"), 1, ny - 1)
        iy0 = iy1 - 1
        ix1 = np.clip(np.searchsorted(slons, self.target_lons, side="right"), 1, nx - 1)
        ix0 = ix1 - 1

        ty = np.clip((self.target_lats - slats[iy0]) / np.maximum(slats[iy1] - slats[iy0], 1e-6), 0.0, 1.0)
        tx = np.clip((self.target_lons - slons[ix0]) / np.maximum(slons[ix1] - slons[ix0], 1e-6), 0.0, 1.0)

        rows = np.column_stack([iy0, iy0, iy1, iy1])
        cols = np.column_stack([ix0, ix1, ix0, ix1])
        w = np.column_stack([
            (1.0 - ty) * (1.0 - tx),
            (1.0 - ty) * tx,
            ty * (1.0 - tx),
            ty * tx,
        ])

        if lsm_sub is not None:
            lsm_corners = lsm_sub[rows, cols]
            # Keep coastal settlement cells (lsm >= 0.20) while suppressing pure open-water cells (lsm < 0.20)
            land_mult = np.where(np.isnan(lsm_corners) | (lsm_corners >= 0.20), 1.0, 0.05)
            w_adj = w * land_mult
            w_sum = w_adj.sum(axis=1, keepdims=True)
            w = np.where(w_sum > 1e-6, w_adj / np.maximum(w_sum, 1e-8), w)

        best_corner = np.argmax(w, axis=1)
        near_r = rows[np.arange(self.n_targets), best_corner]
        near_c = cols[np.arange(self.n_targets), best_corner]

        packed = (rows, cols, w, near_r, near_c)
        self._weights_cache[wkey] = packed
        return packed

    def interpolate(self, raw_msg: bytes, lsm_sub: np.ndarray | None = None, cache_key: str = "default", categorical: bool = False) -> np.ndarray:
        gid = eccodes.codes_new_from_message(raw_msg)
        try:
            sig, spec, sub = self.extract_subgrid(gid)
        finally:
            eccodes.codes_release(gid)

        rows, cols, w, near_r, near_c = self.build_weights(sig, spec, lsm_sub=lsm_sub, cache_key=cache_key)
        if categorical:
            out = sub[near_r, near_c]
            return np.nan_to_num(out, nan=0.0)

        corner_vals = sub[rows, cols]
        valid = ~np.isnan(corner_vals)
        if np.all(valid):
            return np.sum(corner_vals * w, axis=1)

        w_valid = np.where(valid, w, 0.0)
        w_sum = w_valid.sum(axis=1)
        safe_vals = np.where(valid, corner_vals, 0.0)
        res = np.sum(safe_vals * w_valid, axis=1) / np.maximum(w_sum, 1e-8)
        return np.where(w_sum > 1e-8, res, np.nan)

    def interpolate_nearest_sea(
        self,
        raw_msg: bytes,
        lsm_sub: np.ndarray | None,
        elev_sub: np.ndarray | None = None,
        cache_key: str = "sea",
    ) -> np.ndarray:
        """Samples the nearest true marine sea-level cell (lsm < 0.15 and elev < 5m, excluding Van/Sevan/Tuz lakes)."""
        gid = eccodes.codes_new_from_message(raw_msg)
        try:
            sig, spec, sub = self.extract_subgrid(gid)
        finally:
            eccodes.codes_release(gid)

        skey = (sig, cache_key)
        if skey not in self._sea_idx_cache:
            glon, glat = np.meshgrid(spec.sub_lons, spec.sub_lats)
            # Exclude Caspian/inland eastern lakes (>41.8E and <41.0N) and high-elevation lakes
            marine_box = ~((glon > 41.8) & (glat < 41.0))
            if lsm_sub is not None:
                mask = (lsm_sub < 0.15) & marine_box
            else:
                mask = marine_box
            if elev_sub is not None:
                mask = mask & (elev_sub < 8.0)
            if not np.any(mask):
                mask = (lsm_sub < 0.25) if (lsm_sub is not None and np.any(lsm_sub < 0.25)) else np.ones_like(glat, dtype=bool)

            rr, cc = np.where(mask)
            cos_ref = math.cos(math.radians(39.0))
            sea_xy = np.column_stack([glon[rr, cc] * 111.32 * cos_ref, glat[rr, cc] * 111.13])
            tree = cKDTree(sea_xy)
            loc_xy = np.column_stack([self.target_lons * 111.32 * cos_ref, self.target_lats * 111.13])
            _, q_idx = tree.query(loc_xy)
            self._sea_idx_cache[skey] = (rr[q_idx], cc[q_idx])

        sea_r, sea_c = self._sea_idx_cache[skey]
        return np.nan_to_num(sub[sea_r, sea_c], nan=286.15)


class IconEuInterpolatorTR:
    """
    Ultra-fast precomputed 4-cell land-masked interpolator (+ open-sea SST sampler)
    for DWD ICON-EU native ~6.5 km grid.
    """

    def __init__(self, weights_npz_path: Path):
        data = np.load(weights_npz_path)
        self.global_idx: np.ndarray = data["global_idx"]      # (N, 4)
        self.weights: np.ndarray = data["weights"]            # (N, 4)
        self.model_elev: np.ndarray = data["model_elev"]      # (N,)
        self.nearest_idx: np.ndarray = self.global_idx[np.arange(len(self.global_idx)), np.argmax(self.weights, axis=1)]
        self.nearest_sea_idx: np.ndarray = data["nearest_sea_idx"] if "nearest_sea_idx" in data else self.nearest_idx

    def interpolate(self, raw_msg: bytes, categorical: bool = False) -> np.ndarray:
        gid = eccodes.codes_new_from_message(raw_msg)
        try:
            eccodes.codes_set(gid, "missingValue", np.nan)
            vals = eccodes.codes_get_values(gid)
        finally:
            eccodes.codes_release(gid)

        if categorical:
            out = vals[self.nearest_idx]
            return np.nan_to_num(out, nan=0.0)

        cvals = vals[self.global_idx]
        valid = ~np.isnan(cvals)
        if np.all(valid):
            return np.sum(cvals * self.weights, axis=1)

        wv = np.where(valid, self.weights, 0.0)
        ws = wv.sum(axis=1)
        sv = np.where(valid, cvals, 0.0)
        res = np.sum(sv * wv, axis=1) / np.maximum(ws, 1e-8)
        return np.where(ws > 1e-8, res, np.nan)

    def interpolate_nearest_sea(self, raw_msg: bytes) -> np.ndarray:
        gid = eccodes.codes_new_from_message(raw_msg)
        try:
            eccodes.codes_set(gid, "missingValue", np.nan)
            vals = eccodes.codes_get_values(gid)
        finally:
            eccodes.codes_release(gid)
        return np.nan_to_num(vals[self.nearest_sea_idx], nan=285.15)
