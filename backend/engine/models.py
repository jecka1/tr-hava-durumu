"""Data structures for 4-model raw GRIB2 arrays (IFS, AIFS, ICON-EU, GFS) and ground observations (METAR + WMO SYNOP)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import numpy as np


@dataclass
class ModelForecastRaw:
    """Standardized raw interpolated arrays (shape: S steps x N locations) for one NWP/AI model."""

    model_name: str               # "ecmwf" | "aifs" | "iconeu" | "gfs"
    run_time_utc: datetime
    valid_times_utc: list[datetime]
    lead_hours: np.ndarray        # (S,) int32
    step_interval_h: np.ndarray   # (S,) float32 hours covered by precip_mm
    model_elev_m: np.ndarray      # (S, N) float32 model grid elevation at each step/res

    t2m_c: np.ndarray             # (S, N) °C instantaneous
    tmin_step_c: np.ndarray       # (S, N) °C true model minimum within step interval
    tmax_step_c: np.ndarray       # (S, N) °C true model maximum within step interval
    td2m_c: np.ndarray            # (S, N) °C
    u10_ms: np.ndarray            # (S, N) m/s
    v10_ms: np.ndarray            # (S, N) m/s
    gust_ms: np.ndarray           # (S, N) m/s
    precip_mm: np.ndarray         # (S, N) mm in [t - step_interval_h, t]

    cloud_pct: np.ndarray         # (S, N) 0..100 % total cloud
    cloud_low_pct: np.ndarray     # (S, N) 0..100 % low cloud (<2 km)
    cloud_mid_pct: np.ndarray     # (S, N) 0..100 % mid cloud (2..6 km)
    cloud_high_pct: np.ndarray    # (S, N) 0..100 % high thin cirrus (>6 km)

    snow_depth_m: np.ndarray      # (S, N) physical snow depth on ground (m)
    sst_c: np.ndarray             # (S, N) adjacent open-sea surface temperature (°C)

    mslp_hpa: np.ndarray          # (S, N) hPa
    cape_jkg: np.ndarray          # (S, N) J/kg
    ptype_code: np.ndarray        # (S, N) model native categorical precip/weather code

    # 3-Layer Lower/Mid Troposphere Profile (925 hPa ~750m, 850 hPa ~1450m, 700 hPa ~3000m)
    t925_c: np.ndarray            # (S, N) °C
    rh925_pct: np.ndarray         # (S, N) 0..100 %
    gh925_m: np.ndarray           # (S, N) m ASL

    t850_c: np.ndarray            # (S, N) °C
    t700_c: np.ndarray            # (S, N) °C
    rh850_pct: np.ndarray         # (S, N) 0..100 %
    gh850_m: np.ndarray           # (S, N) m ASL
    gh700_m: np.ndarray           # (S, N) m ASL
    u850_ms: np.ndarray           # (S, N) m/s
    v850_ms: np.ndarray           # (S, N) m/s


@dataclass
class GroundObservation:
    """Unified official live ground observation (ICAO Airport METAR or WMO 17xxx MGM Land SYNOP)."""

    station_id: str               # e.g. "METAR:LTFM" or "SYNOP:17045"
    source: str                   # "METAR" | "SYNOP"
    name: str
    lat: float
    lon: float
    elev_m: float
    obs_time_utc: datetime
    temp_c: float
    dewp_c: float | None
    wind_dir_deg: float | None
    wind_speed_ms: float | None
    wind_gust_ms: float | None
    wx_code_str: str | None       # canonical condition override if active precip/fog/TS
    cloud_pct: float | None
