"""Shared astronomical & thermodynamic helper functions used across physics and MOS modules."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import math
import numpy as np

TR_TZ = timezone(timedelta(hours=3))


def solar_elevation_deg(dt_utc: datetime, lats_deg: np.ndarray, lons_deg: np.ndarray) -> np.ndarray:
    """Computes solar elevation angle (degrees) for all locations at a UTC timestamp."""
    doy = dt_utc.timetuple().tm_yday
    hr_utc = dt_utc.hour + dt_utc.minute / 60.0
    gamma = 2.0 * math.pi / 365.0 * (doy - 1 + (hr_utc - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )
    tst = (hr_utc * 60.0 + eqtime + 4.0 * lons_deg) % 1440.0
    ha_deg = tst / 4.0 - 180.0
    lat_r = np.radians(lats_deg)
    ha_r = np.radians(ha_deg)
    sin_el = np.sin(lat_r) * math.sin(decl) + np.cos(lat_r) * math.cos(decl) * np.cos(ha_r)
    return np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0)))


def compute_sunrise_sunset_tr(local_date: date, lat: float, lon: float) -> tuple[str, str]:
    """Returns exact ('HH:MM', 'HH:MM') sunrise and sunset in Türkiye time (UTC+3)."""
    doy = local_date.timetuple().tm_yday
    gamma = 2.0 * math.pi / 365.0 * (doy - 1)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )
    lat_r = math.radians(lat)
    zenith_r = math.radians(90.833)
    cos_ha = (math.cos(zenith_r) / (math.cos(lat_r) * math.cos(decl))) - math.tan(lat_r) * math.tan(decl)
    cos_ha = max(-0.999, min(0.999, cos_ha))
    ha_deg = math.degrees(math.acos(cos_ha))

    sr_min = 720.0 - 4.0 * (lon + ha_deg) - eqtime + 180.0
    ss_min = 720.0 - 4.0 * (lon - ha_deg) - eqtime + 180.0

    def fmt_m(m: float) -> str:
        m_int = int(round(m)) % 1440
        return f"{m_int // 60:02d}:{m_int % 60:02d}"

    return fmt_m(sr_min), fmt_m(ss_min)
