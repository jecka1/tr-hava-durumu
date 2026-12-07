"""
Peak-Accuracy v3 Topographic & Microclimate Physics, 4-Model (Physics + AI) Domain
Specialization & Outlier Referee, 14-Day Rolling MOS Bias Projection, and Unified
METAR + WMO 17xxx SYNOP Ground-Truth Nowcasting for all 81 provinces & 973 districts.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import math
from typing import Any

import numpy as np

from .models import GroundObservation, ModelForecastRaw
from .mos import update_and_load_mos_biases
from .physics_helpers import TR_TZ, compute_sunrise_sunset_tr, solar_elevation_deg


# ---------------------------------------------------------------------------
# Thermodynamic Helper Functions (Vectorized NumPy)
# ---------------------------------------------------------------------------
def relative_humidity_from_t_td(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    td_clamped = np.minimum(td_c, t_c)
    es = 6.112 * np.exp((17.67 * t_c) / np.maximum(t_c + 243.5, 1.0))
    e = 6.112 * np.exp((17.67 * td_clamped) / np.maximum(td_clamped + 243.5, 1.0))
    return np.clip((e / np.maximum(es, 1e-6)) * 100.0, 2.0, 100.0)


def dewpoint_from_t_rh(t_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    rh = np.clip(rh_pct, 2.0, 100.0) / 100.0
    gamma = np.log(rh) + (17.67 * t_c) / np.maximum(t_c + 243.5, 1.0)
    td = (243.5 * gamma) / np.maximum(17.67 - gamma, 1e-4)
    return np.minimum(td, t_c)


def wet_bulb_stull(t_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    rh = np.clip(rh_pct, 5.0, 100.0)
    tw = (
        t_c * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t_c + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return np.minimum(tw, t_c)


def apparent_temperature(t_c: np.ndarray, rh_pct: np.ndarray, wspd_ms: np.ndarray) -> np.ndarray:
    v_kmh = np.maximum(0.0, wspd_ms * 3.6)
    rh = np.clip(rh_pct, 2.0, 100.0)

    v_pow = np.power(np.maximum(v_kmh, 4.8), 0.16)
    wc = 13.12 + 0.6215 * t_c - 11.37 * v_pow + 0.3965 * t_c * v_pow
    wc = np.where(v_kmh < 4.8, t_c - (v_kmh / 4.8) * (t_c - wc), wc)

    e_hpa = (rh / 100.0) * 6.105 * np.exp((17.27 * t_c) / np.maximum(237.7 + t_c, 1.0))
    at_stead = t_c + 0.33 * e_hpa - 0.70 * np.minimum(wspd_ms, 12.0) - 4.00
    at_mid = 0.65 * t_c + 0.35 * at_stead

    tf = t_c * 1.8 + 32.0
    hi_f = (
        -42.379
        + 2.04901523 * tf
        + 10.14333127 * rh
        - 0.22475541 * tf * rh
        - 0.00683783 * tf * tf
        - 0.05481717 * rh * rh
        + 0.00122874 * tf * tf * rh
        + 0.00085282 * tf * rh * rh
        - 0.00000199 * tf * tf * rh * rh
    )
    hi_c = (hi_f - 32.0) / 1.8
    hi_c = np.where(rh < 40.0, t_c + (rh / 40.0) * (hi_c - t_c), hi_c)

    w_cold = np.clip((11.0 - t_c) / 3.0, 0.0, 1.0)
    w_hot = np.clip((t_c - 25.0) / 3.0, 0.0, 1.0)
    out = w_cold * wc + (1.0 - w_cold) * at_mid
    out = (1.0 - w_hot) * out + w_hot * np.maximum(t_c, hi_c)
    return out


def compute_effective_cloud(
    total_cld: np.ndarray,
    low_cld: np.ndarray,
    mid_cld: np.ndarray,
    high_cld: np.ndarray,
) -> np.ndarray:
    """
    Computes optically weighted effective cloud cover (0..100%):
    Prevents high thin cirrus (HCC=90%, LCC=0%, MCC=0%) from falsely triggering 'Overcast'
    or blocking nocturnal infrared radiative frost cooling.
    """
    has_layers = (np.nanmax(low_cld) + np.nanmax(mid_cld) + np.nanmax(high_cld)) > 1.0
    if not has_layers:
        return np.clip(total_cld, 0.0, 100.0)

    c_opt = np.maximum(low_cld, np.maximum(0.88 * mid_cld, 0.25 * high_cld)) + 0.14 * np.minimum(low_cld + mid_cld, 100.0)
    return np.clip(c_opt, 0.0, 100.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 1: Per-Model 3-Layer Topographic, 925 hPa Inversion, Snowpack & SST Physics
# ---------------------------------------------------------------------------
def downscale_model(raw: ModelForecastRaw, loc_meta: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Physically downscales one NWP/AI model's raw grid fields onto exact ~115m SRTM settlement
    elevations using 925/850/700 hPa vertical profiles, optical cloud layers, snowpack albedo,
    and real open-sea SST DEK thermodynamics.
    """
    s_count, n_locs = raw.t2m_c.shape
    h_dist = loc_meta["elevation_m"][None, :]          # (1, N)
    valley_idx = loc_meta["valley_index"][None, :]     # (1, N)
    slope_dx = loc_meta["slope_dx"][None, :]           # (1, N) m/km
    slope_dy = loc_meta["slope_dy"][None, :]           # (1, N) m/km
    urban_f = loc_meta["urban_factor"][None, :]        # (1, N)
    is_dek_sea = loc_meta["is_dek_basin"][None, :]     # (1, N) Karadeniz or Marmara
    sea_dist = loc_meta["sea_dist_km"][None, :]        # (1, N)

    dh = h_dist - raw.model_elev_m

    # 1. Optical Effective Cloud Cover (eliminating thin high-cirrus false overcast)
    eff_cloud = compute_effective_cloud(raw.cloud_pct, raw.cloud_low_pct, raw.cloud_mid_pct, raw.cloud_high_pct)

    # 2. 3-Layer Vertical Lapse Rate & 925 hPa (~750m) Boundary-Layer Inversion Physics
    has_925 = np.nanmean(raw.gh925_m) > 200.0
    dz_850_700 = np.maximum(raw.gh700_m - raw.gh850_m, 400.0)
    gamma_850_700 = -(raw.t700_c - raw.t850_c) / dz_850_700

    if has_925:
        dz_925_850 = np.maximum(raw.gh850_m - raw.gh925_m, 250.0)
        gamma_925_850 = -(raw.t850_c - raw.t925_c) / dz_925_850

        # Use 925 hPa when model surface is low enough (<550m), 850 hPa for mid-elevation, 700 hPa for highlands
        use_925 = (raw.gh925_m - raw.model_elev_m) >= 220.0
        use_700 = (raw.gh850_m - raw.model_elev_m) < 350.0

        t_ref = np.where(use_925, raw.t925_c, np.where(use_700, raw.t700_c, raw.t850_c))
        z_ref = np.where(use_925, raw.gh925_m, np.where(use_700, raw.gh700_m, raw.gh850_m))
        gamma_pbl = -(t_ref - raw.t2m_c) / np.maximum(z_ref - raw.model_elev_m, 220.0)
        gamma_free = np.where(h_dist < 1000.0, gamma_925_850, gamma_850_700)

        # Detect boundary-layer thermal inversion lid across ALL elevation tiers:
        # 925 hPa (~800m) for lowlands, 850 hPa (~1480m) for Central Anatolia plateaus, 700 hPa (~3000m) for Eastern Anatolia highlands!
        pbl_inversion = ((z_ref - raw.model_elev_m) >= 180.0) & (t_ref >= raw.t2m_c - 0.5)
    else:
        use_700 = (raw.gh850_m - raw.model_elev_m) < 350.0
        t_ref = np.where(use_700, raw.t700_c, raw.t850_c)
        z_ref = np.where(use_700, raw.gh700_m, raw.gh850_m)
        gamma_pbl = -(t_ref - raw.t2m_c) / np.maximum(z_ref - raw.model_elev_m, 350.0)
        gamma_free = gamma_850_700
        pbl_inversion = ((z_ref - raw.model_elev_m) >= 180.0) & (t_ref >= raw.t2m_c - 0.5)

    rh_raw = relative_humidity_from_t_td(raw.t2m_c, raw.td2m_c)

    # Coastal cold-air drainage factor: a low-lying town right on the sea coast (Alanya, Finike, Mersin,
    # Fethiye, Hopa, Yalova) drains cold air out to sea and is buffered by marine thermal inertia—it is
    # NOT an enclosed inland frost basin even when steep mountains rise on its landward side!
    coastal_drain = np.where(
        h_dist < 250.0,
        np.clip((sea_dist - 4.0) / 22.0, 0.08, 1.0),
        1.0,
    )
    eff_valley_pool = valley_idx * coastal_drain

    sol_el = np.zeros((s_count, n_locs), dtype=np.float32)
    night_maturity = np.zeros((s_count, n_locs), dtype=np.float32)
    for si, vdt in enumerate(raw.valid_times_utc):
        se = solar_elevation_deg(vdt, loc_meta["lat"], loc_meta["lon"])
        sol_el[si] = se
        # Radiative frost builds gradually through the night (peaking late night/pre-dawn, NOT at 16:30 sunset!)
        local_hr = (vdt.hour + vdt.minute / 60.0 + loc_meta["lon"] / 15.0) % 24.0
        # Hours into night: ~0.15 at early dusk (17-18h), ~0.60 at 22h, ~1.0 at 01-07h pre-dawn
        hr_curve = np.where(
            local_hr <= 8.5,
            1.0,
            np.where(local_hr >= 16.5, np.clip((local_hr - 16.5) / 6.5, 0.12, 0.95), 0.15),
        )
        sun_depth = np.clip((-se - 1.0) / 14.0, 0.0, 1.0)
        night_maturity[si] = (sun_depth * hr_curve).astype(np.float32)

    is_night = sol_el < -2.0

    below_inv_lid = pbl_inversion & (h_dist <= (z_ref - 80.0))
    gamma_blend = 0.62 * gamma_pbl + 0.38 * gamma_free
    max_lapse = np.where(rh_raw > 82.0, 0.0062, 0.0086)
    min_up_lapse = np.where(below_inv_lid, -0.0040, 0.0035)
    gamma_up = np.clip(gamma_blend, min_up_lapse, max_lapse)
    # Daytime / marine coastal descent follows full dry/moist adiabatic lapse (~5.8-6.8°C/km)
    gamma_down = np.clip(gamma_blend, 0.0048, 0.0074)

    wspd_raw = np.hypot(raw.u10_ms, raw.v10_ms)
    clear_factor = np.clip((38.0 - eff_cloud) / 38.0, 0.0, 1.0)
    calm_factor = np.clip((3.0 - wspd_raw) / 2.5, 0.0, 1.0)
    rad_inv = night_maturity * clear_factor * calm_factor

    inv_pool = np.maximum(rad_inv, np.where(below_inv_lid & is_night, 0.65 * night_maturity, 0.0))
    gamma_down_eff = gamma_down * (1.0 - 0.55 * eff_valley_pool * inv_pool)
    gamma_eff = np.where(dh >= 0.0, gamma_up, gamma_down_eff)

    dh_clamped = np.clip(dh, -1200.0, 1400.0)
    t_adj = raw.t2m_c - gamma_eff * dh_clamped

    # 3. Basin Radiative Frost (Ayaz), Urban Heat Island & Ground Snowpack Albedo Effect
    safe_snow_m = np.nan_to_num(raw.snow_depth_m, nan=0.0)
    snow_factor = np.clip(safe_snow_m / 0.10, 0.0, 1.0)
    snow_night_frost = -1.65 * snow_factor * rad_inv
    snow_day_albedo = np.where(~is_night, -0.55 * snow_factor * clear_factor, 0.0)

    basin_cooling = -1.45 * eff_valley_pool * rad_inv * (1.0 - 0.65 * urban_f)
    uhi_warming = 0.70 * urban_f * rad_inv
    t_adj = t_adj + basin_cooling + uhi_warming + snow_night_frost + snow_day_albedo

    # 4. Orographic Upslope & Leeward Föhn Wind Interaction
    w850_spd = np.hypot(raw.u850_ms, raw.v850_ms)
    w_oro = (raw.u850_ms * slope_dx + raw.v850_ms * slope_dy) / 1000.0

    foehn_strength = np.where(
        (w_oro < -0.10) & (w850_spd > 7.5) & (dh < -50.0),
        np.clip((-w_oro - 0.10) / 0.45, 0.0, 1.0) * np.clip((w850_spd - 7.5) / 10.0, 0.0, 1.0),
        0.0,
    )
    t_adj = t_adj + 1.35 * foehn_strength

    # Boundary-layer inversion moisture trapping in enclosed valleys/basins below active inversion lid (925/850/700 hPa)
    inv_rh_trap = np.where(below_inv_lid & (valley_idx > 0.45), 5.0 * valley_idx, 0.0)
    rh_adj = np.clip(
        rh_raw - 9.0 * foehn_strength + inv_rh_trap + np.where(dh > 150.0, 2.5 * (dh / 500.0), 0.0),
        5.0,
        100.0,
    )
    td_adj = dewpoint_from_t_rh(t_adj, rh_adj)

    # Shift true model interval extremes (mn2t / mx2t) by the exact physical downscaling delta
    delta_t_phys = t_adj - raw.t2m_c
    tmin_adj = np.minimum(t_adj, raw.tmin_step_c + delta_t_phys)
    tmax_adj = np.maximum(t_adj, raw.tmax_step_c + delta_t_phys)

    # 5. Orographic Precipitation & Real-SST Sea-Effect Snow/Rain (DEK) Physics
    upslope_boost = np.where(
        (w_oro > 0.08) & (raw.rh850_pct > 72.0) & (raw.precip_mm > 0.04),
        1.0 + np.clip((w_oro - 0.08) * 0.45, 0.0, 0.25),
        1.0,
    )
    # Physical DEK instability: Real open-sea SST minus 850 hPa temperature >= 13.0°C (~dry adiabatic over 1450m)
    delta_sst_850 = raw.sst_c - raw.t850_c
    pbl_moist = (raw.rh850_pct >= 73.0) | (raw.rh925_pct >= 76.0)
    dek_active = (
        is_dek_sea
        & (sea_dist < 45.0)
        & (raw.v850_ms < -2.8)
        & (delta_sst_850 >= 13.0)
        & pbl_moist
    )
    dek_mult = np.where(dek_active, 1.0 + np.clip((delta_sst_850 - 12.5) * 0.055, 0.08, 0.28), 1.0)
    precip_adj = raw.precip_mm * upslope_boost * dek_mult
    eff_cloud = np.where(dek_active, np.maximum(eff_cloud, 58.0), eff_cloud)

    # 6. Topographic Wind Exposure Adjustment
    wind_scale = np.ones_like(dh, dtype=np.float32)
    wind_scale = np.where(dh > 150.0, 1.0 + np.clip((dh - 150.0) / 1500.0, 0.0, 0.22), wind_scale)
    wind_scale = np.where((dh < -150.0) & (valley_idx > 0.55), 1.0 - 0.16 * valley_idx, wind_scale)

    u10_adj = raw.u10_ms * wind_scale
    v10_adj = raw.v10_ms * wind_scale
    gust_adj = np.maximum(np.hypot(u10_adj, v10_adj), raw.gust_ms * wind_scale)

    return {
        "t2m_c": t_adj.astype(np.float32),
        "tmin_step_c": tmin_adj.astype(np.float32),
        "tmax_step_c": tmax_adj.astype(np.float32),
        "td2m_c": td_adj.astype(np.float32),
        "rh_pct": rh_adj.astype(np.float32),
        "u10_ms": u10_adj.astype(np.float32),
        "v10_ms": v10_adj.astype(np.float32),
        "gust_ms": gust_adj.astype(np.float32),
        "precip_mm": precip_adj.astype(np.float32),
        "step_interval_h": raw.step_interval_h,
        "cloud_pct": eff_cloud.astype(np.float32),
        "cloud_low_pct": raw.cloud_low_pct.astype(np.float32),
        "mslp_hpa": raw.mslp_hpa,
        "cape_jkg": raw.cape_jkg,
        "ptype_code": raw.ptype_code,
        "t925_c": raw.t925_c,
        "t850_c": raw.t850_c,
    }


# ---------------------------------------------------------------------------
# Stage 2: Temporal Resampling (with MOS Learned Diurnal Bias Application)
# ---------------------------------------------------------------------------
def _resample_model_to_target_times(
    raw: ModelForecastRaw,
    ds: dict[str, np.ndarray],
    target_epochs: np.ndarray,
    target_is_day: np.ndarray,
    now_ep: float,
    mos_bias_tuple: tuple[np.ndarray, ...] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    src_epochs = np.array([dt.timestamp() for dt in raw.valid_times_utc], dtype=np.float64)
    t_min, t_max = src_epochs[0], src_epochs[-1]
    valid_mask = (target_epochs >= t_min - 1800.0) & (target_epochs <= t_max + 1800.0)

    idx_hi = np.clip(np.searchsorted(src_epochs, target_epochs, side="right"), 1, len(src_epochs) - 1)
    idx_lo = idx_hi - 1
    dt_span = np.maximum(src_epochs[idx_hi] - src_epochs[idx_lo], 1.0)
    alpha = np.clip((target_epochs - src_epochs[idx_lo]) / dt_span, 0.0, 1.0)[:, None].astype(np.float32)

    # Backward-ending interval index `(t_k-1, t_k]` using side='left' so synoptic steps (e.g. 18Z = 21:00 TR)
    # take the bucket ending AT 18Z instead of leaking tomorrow's 00Z (03:00 TR) pre-dawn frost or shifting rain by 3-6h!
    bucket_idx = np.clip(np.searchsorted(src_epochs, target_epochs, side="left"), 1, len(src_epochs) - 1)

    def lerp(arr: np.ndarray) -> np.ndarray:
        return (1.0 - alpha) * arr[idx_lo] + alpha * arr[idx_hi]

    dt_h = np.maximum(ds["step_interval_h"], 1.0)[:, None]
    rate_src = ds["precip_mm"] / dt_h
    rate_src[0] = rate_src[1] if len(rate_src) > 1 else 0.0
    precip_rate_mmh = rate_src[bucket_idx]
    nearest_step = np.where(alpha[:, 0] < 0.5, idx_lo, idx_hi)

    t2m_res = lerp(ds["t2m_c"])
    td2m_res = lerp(ds["td2m_c"])
    # Interval true extremes mapped onto the exact backward interval `(t_k-1, t_k]` covering target_epoch
    tmin_res = np.minimum(t2m_res, ds["tmin_step_c"][bucket_idx])
    tmax_res = np.maximum(t2m_res, ds["tmax_step_c"][bucket_idx])

    # Apply learned 14-day Rolling MOS systematic bias (tapering smoothly from 100% at 0..72h to 35% at Day 8-10)
    if mos_bias_tuple is not None:
        day_b, night_b, td_b = mos_bias_tuple[:3]
        lead_h = np.maximum(0.0, (target_epochs - now_ep) / 3600.0)[:, None].astype(np.float32)
        mos_taper = np.where(lead_h <= 72.0, 1.0, np.maximum(0.35, np.exp(-(lead_h - 72.0) / 140.0)))
        diurnal_bt = np.where(target_is_day, day_b[None, :], night_b[None, :]) * mos_taper
        t2m_res = t2m_res + diurnal_bt
        tmin_res = tmin_res + night_b[None, :] * mos_taper
        tmax_res = tmax_res + day_b[None, :] * mos_taper
        td2m_res = np.minimum(t2m_res, td2m_res + td_b[None, :] * mos_taper)

    out = {
        "t2m_c": t2m_res,
        "tmin_c": tmin_res,
        "tmax_c": tmax_res,
        "td2m_c": td2m_res,
        "u10_ms": lerp(ds["u10_ms"]),
        "v10_ms": lerp(ds["v10_ms"]),
        "gust_ms": lerp(ds["gust_ms"]),
        "precip_rate_mmh": np.where(valid_mask[:, None], precip_rate_mmh, 0.0).astype(np.float32),
        "cloud_pct": np.clip(lerp(ds["cloud_pct"]), 0.0, 100.0),
        "cloud_low_pct": np.clip(lerp(ds["cloud_low_pct"]), 0.0, 100.0),
        "mslp_hpa": lerp(ds["mslp_hpa"]),
        "cape_jkg": np.maximum(0.0, lerp(ds["cape_jkg"])),
        "t850_c": lerp(ds["t850_c"]),
        "ptype_code": ds["ptype_code"][nearest_step],
    }
    return valid_mask, out


# ---------------------------------------------------------------------------
# Stage 3: 4-Model (Physics + AI) Domain Specialization & Outlier Referee
# ---------------------------------------------------------------------------
def _compute_specialized_base_weights(
    model_names: list[str],
    valid_masks: list[np.ndarray],
    lead_hours: np.ndarray,
    c_topo: np.ndarray,
    family: str,
    run_lags_h: dict[str, float] | None = None,
    model_skills: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """
    Computes 3D dynamic expertise weights W[M, T, N] combining:
      1) Domain, horizon & topographic specialization priors:
         - 'iconeu' (6.5 km 1-hourly): mesoscale terrain, coasts, straits & short-range PBL specialist
         - 'ecmwf'  (9 km HRES / IFS): synoptic airmass, frontal timing & continental specialist
         - 'aifs'   (ECMWF AI model):  medium-to-long range pattern & thermal specialist (Days 3-10 co-leader)
         - 'gfs'    (NOAA global):     convective instability (CAPE) & multi-model tie-breaker referee
      2) Live Run-Cycle Freshness (`run_lags_h`): discounts older cycles (e.g. 00Z vs 06Z/12Z) in short range
      3) Dynamic 14-Day Measured Local Station Skill (`model_skills`, proportional to 1 / MAE^1.75)
    """
    m_count = len(model_names)
    t_count = len(lead_hours)
    n_locs = len(c_topo)
    w = np.zeros((m_count, t_count, n_locs), dtype=np.float32)
    ct = c_topo[None, :]      # (1, N)
    lh = lead_hours[:, None]  # (T, 1)

    skill_horizon_taper = np.where(
        lh <= 36.0,
        1.0,
        np.exp(-np.maximum(0.0, lh - 36.0) / 68.0),
    ).astype(np.float32)
    family_skill_exp = 1.0 if family == "thermo" else (0.45 if family in ("wind", "precip") else 0.25)

    # Analytical Inter-Model Collinearity Discount:
    # ECMWF IFS and ECMWF AIFS share the exact same ECMWF 4D-Var initial atmospheric analysis (measured short-range
    # error correlation r = 0.79 across Turkey). When BOTH are active, divide each by (1 + rho(t)) so the shared
    # initial analysis is not double-counted against independent 6.5km 1-hourly ICON-EU in 0..48h, while decaying
    # smoothly to ~1.0 in Days 5-10 where physics vs. neural dynamics diverge!
    both_ecmwf_family = ("ecmwf" in model_names) and ("aifs" in model_names) and (family != "convective")
    ecmwf_collinearity_div = (
        1.0 + 0.75 * np.exp(-np.maximum(lh, 0.0) / 54.0)
    ) if both_ecmwf_family else 1.0

    for mi, mname in enumerate(model_names):
        if family == "thermo":
            if mname == "iconeu":
                wm = np.where(lh <= 48.0, 0.30 + 0.18 * ct,
                     np.where(lh <= 72.0, 0.22 + 0.14 * ct,
                     np.where(lh <= 120.0, 0.16 + 0.08 * ct, 0.0)))
            elif mname == "ecmwf":
                wm = np.where(lh <= 48.0, 0.46 - 0.12 * ct,
                     np.where(lh <= 72.0, 0.48 - 0.09 * ct,
                     np.where(lh <= 120.0, 0.46 - 0.05 * ct, 0.46 + 0.0 * ct)))
            elif mname == "aifs":
                wm = np.where(lh <= 48.0, 0.15 - 0.02 * ct,
                     np.where(lh <= 72.0, 0.20 - 0.02 * ct,
                     np.where(lh <= 120.0, 0.26 - 0.01 * ct, 0.38 + 0.0 * ct)))
            else:  # gfs
                wm = np.where(lh <= 48.0, 0.09 - 0.04 * ct,
                     np.where(lh <= 72.0, 0.10 - 0.03 * ct,
                     np.where(lh <= 120.0, 0.12 - 0.02 * ct, 0.16 + 0.0 * ct)))

        elif family == "wind":
            if mname == "iconeu":
                wm = np.where(lh <= 72.0, 0.44 + 0.16 * ct,
                     np.where(lh <= 120.0, 0.30 + 0.10 * ct, 0.0))
            elif mname == "ecmwf":
                wm = np.where(lh <= 72.0, 0.38 - 0.10 * ct,
                     np.where(lh <= 120.0, 0.44 - 0.07 * ct, 0.54 + 0.0 * ct))
            elif mname == "aifs":
                wm = np.where(lh <= 72.0, 0.12 - 0.03 * ct,
                     np.where(lh <= 120.0, 0.18 - 0.02 * ct, 0.32 + 0.0 * ct))
            else:  # gfs
                wm = np.where(lh <= 72.0, 0.06 - 0.03 * ct,
                     np.where(lh <= 120.0, 0.08 - 0.01 * ct, 0.14 + 0.0 * ct))

        elif family == "precip":
            if mname == "iconeu":
                wm = np.where(lh <= 48.0, 0.40 + 0.16 * ct,
                     np.where(lh <= 72.0, 0.30 + 0.12 * ct,
                     np.where(lh <= 120.0, 0.20 + 0.08 * ct, 0.0)))
            elif mname == "ecmwf":
                wm = np.where(lh <= 48.0, 0.38 - 0.09 * ct,
                     np.where(lh <= 72.0, 0.43 - 0.07 * ct,
                     np.where(lh <= 120.0, 0.46 - 0.05 * ct, 0.48 + 0.0 * ct)))
            elif mname == "aifs":
                wm = np.where(lh <= 48.0, 0.14 - 0.03 * ct,
                     np.where(lh <= 72.0, 0.17 - 0.02 * ct,
                     np.where(lh <= 120.0, 0.22 - 0.01 * ct, 0.34 + 0.0 * ct)))
            else:  # gfs
                wm = np.where(lh <= 48.0, 0.08 - 0.04 * ct,
                     np.where(lh <= 72.0, 0.10 - 0.03 * ct,
                     np.where(lh <= 120.0, 0.12 - 0.02 * ct, 0.18 + 0.0 * ct)))

        else:  # 'convective' (CAPE: AIFS does not emit CAPE, so zero weight for AIFS!)
            if mname == "aifs":
                wm = np.zeros_like(lh * ct)
            elif mname == "iconeu":
                wm = np.where(lh <= 72.0, 0.34 + 0.08 * ct,
                     np.where(lh <= 120.0, 0.22 + 0.06 * ct, 0.0))
            elif mname == "ecmwf":
                wm = np.where(lh <= 72.0, 0.42 - 0.04 * ct,
                     np.where(lh <= 120.0, 0.52 - 0.03 * ct, 0.70 + 0.0 * ct))
            else:  # gfs
                wm = np.where(lh <= 72.0, 0.24 - 0.04 * ct,
                     np.where(lh <= 120.0, 0.26 - 0.03 * ct, 0.30 + 0.0 * ct))

        if both_ecmwf_family and mname in ("ecmwf", "aifs"):
            wm = wm / ecmwf_collinearity_div

        # Apply live initialization cycle freshness discount to older model runs in short range
        if run_lags_h is not None and mname in run_lags_h:
            lag_h = min(max(float(run_lags_h[mname]), 0.0), 18.0)
            if lag_h > 0.0:
                fresh_mult = np.exp(-(lag_h / 14.0) * np.exp(-np.maximum(lh, 0.0) / 54.0))
                wm = wm * fresh_mult

        # Apply measured 14-day local station skill multiplier (1 / MAE^1.75), tapering smoothly with lead time
        if model_skills is not None and mname in model_skills:
            sk = np.clip(model_skills[mname][None, :], 0.38, 2.85)
            eff_exp = family_skill_exp * skill_horizon_taper
            wm = wm * np.power(sk, eff_exp)

        vm = valid_masks[mi][:, None]
        if family == "convective" and mname == "aifs":
            w[mi] = 0.0
        else:
            w[mi] = np.where(vm, np.maximum(0.01, wm), 0.0).astype(np.float32)

    w_sum = w.sum(axis=0)
    col_valid = np.where(w_sum.mean(axis=1) > 1e-6)[0]
    for ti in range(t_count):
        if np.mean(w_sum[ti]) <= 1e-6 and len(col_valid) > 0:
            nti = col_valid[int(np.argmin(np.abs(col_valid - ti)))]
            w[:, ti, :] = w[:, nti, :]
            w_sum[ti] = w_sum[nti]

    return w / np.maximum(w_sum[None, :, :], 1e-6)


def _apply_referee_outlier_penalty(
    vals_stack: np.ndarray,
    base_w: np.ndarray,
    valid_masks: list[np.ndarray],
    model_names: list[str],
    tau: float,
    sigma: float,
) -> np.ndarray:
    """
    Smooth multi-model Outlier Referee across all 10 days (4 models in 0..120h, 3 models in 121..240h):
    At each timestamp t where >=3 models have positive weight, computes the active-model median
    and smoothly damps any model deviating beyond tolerance `tau`.
    """
    w_adj = base_w.copy()
    m_count, t_count, _ = vals_stack.shape
    if m_count <= 1:
        return w_adj

    # Active mask per (m, t) considering both valid_mask and non-zero base weight (e.g. AIFS excluded on CAPE)
    eff_active = [valid_masks[mi] & (base_w[mi].mean(axis=1) > 1e-4) for mi in range(m_count)]
    active_per_t = sum(ea.astype(np.int32) for ea in eff_active)

    t_multi = np.where(active_per_t >= 3)[0]
    for ti in t_multi:
        act_m = [mi for mi in range(m_count) if eff_active[mi][ti]]
        sub_vals = vals_stack[act_m, ti, :]  # (M_act, N)
        med = np.median(sub_vals, axis=0, keepdims=True)
        excess = np.maximum(0.0, np.abs(sub_vals - med) - tau)
        penalty = (1.0 / (1.0 + (excess / max(sigma, 1e-4)) ** 2)).astype(np.float32)
        for k, mi in enumerate(act_m):
            w_adj[mi, ti, :] *= penalty[k]

    t_two = np.where(active_per_t == 2)[0]
    if len(t_two) > 0 and "ecmwf" in model_names and "gfs" in model_names:
        i_ec = model_names.index("ecmwf")
        i_gf = model_names.index("gfs")
        both_two = [ti for ti in t_two if eff_active[i_ec][ti] and eff_active[i_gf][ti]]
        if both_two:
            diff_2 = np.abs(vals_stack[i_gf, both_two, :] - vals_stack[i_ec, both_two, :])
            excess_2 = np.maximum(0.0, diff_2 - (tau * 1.8))
            gfs_damp = np.maximum(0.22, 1.0 / (1.0 + (excess_2 / max(sigma * 1.6, 1e-4)) ** 2))
            w_adj[i_gf, both_two, :] *= gfs_damp.astype(np.float32)

    w_sum = np.maximum(w_adj.sum(axis=0, keepdims=True), 1e-6)
    return w_adj / w_sum


# ---------------------------------------------------------------------------
# Condition Code & Natural Turkish Summary System
# ---------------------------------------------------------------------------
CONDITION_LABELS_TR = {
    "clear": "Açık",
    "partly_cloudy": "Parçalı Bulutlu",
    "cloudy": "Çok Bulutlu",
    "fog": "Sisli",
    "drizzle": "Hafif Yağmurlu",
    "rain": "Yağmurlu",
    "heavy_rain": "Kuvvetli Sağanak",
    "sleet": "Karla Karışık Yağmur",
    "snow": "Kar Yağışlı",
    "heavy_snow": "Yoğun Kar Yağışlı",
    "thunderstorm": "Gök Gürültülü Sağanak",
}

CODE_LIST = [
    "clear", "partly_cloudy", "cloudy", "fog",
    "drizzle", "rain", "heavy_rain", "sleet", "snow", "heavy_snow", "thunderstorm",
]


def classify_weather_codes_vectorized(
    t_c: np.ndarray,
    rh_pct: np.ndarray,
    tw_c: np.ndarray,
    t850_c: np.ndarray,
    wspd_ms: np.ndarray,
    eff_cloud_pct: np.ndarray,
    low_cloud_pct: np.ndarray,
    precip_mmh: np.ndarray,
    precip_prob: np.ndarray,
    cape_jkg: np.ndarray,
) -> np.ndarray:
    code = np.where(eff_cloud_pct >= 74.0, 2, np.where(eff_cloud_pct >= 26.0, 1, 0)).astype(np.int8)

    # Radiation / valley-inversion fog check (high surface RH, calm wind, low stratus/surface condensation)
    is_fog = (
        ((rh_pct >= 96.0) & (wspd_ms < 2.6))
        | ((rh_pct >= 93.0) & (low_cloud_pct >= 80.0) & (wspd_ms < 2.0))
    ) & (precip_mmh < 0.10)
    code = np.where(is_fog, 3, code)

    has_precip = (precip_mmh >= 0.08) & (precip_prob >= 28.0)

    is_snow = has_precip & ((tw_c <= 0.45) | ((t_c <= 1.0) & (t850_c <= -2.5)))
    is_sleet = has_precip & (~is_snow) & (tw_c <= 1.55)
    is_liquid = has_precip & (~is_snow) & (~is_sleet)

    is_thunder = is_liquid & (cape_jkg >= 380.0) & (precip_mmh >= 0.6)
    is_heavy_rain = is_liquid & (~is_thunder) & (precip_mmh >= 3.2)
    is_drizzle = is_liquid & (~is_thunder) & (precip_mmh < 0.35)
    is_mod_rain = is_liquid & (~is_thunder) & (~is_heavy_rain) & (~is_drizzle)

    is_heavy_snow = is_snow & (precip_mmh >= 1.8)
    is_mod_snow = is_snow & (~is_heavy_snow)

    code = np.where(is_drizzle, 4, code)
    code = np.where(is_mod_rain, 5, code)
    code = np.where(is_heavy_rain, 6, code)
    code = np.where(is_sleet, 7, code)
    code = np.where(is_mod_snow, 8, code)
    code = np.where(is_heavy_snow, 9, code)
    code = np.where(is_thunder, 10, code)
    return code


def wind_dir_cardinal_tr(deg: float) -> str:
    dirs = ["K", "KD", "D", "GD", "G", "GB", "B", "KB"]
    return dirs[int(round(deg / 45.0)) % 8]


def build_natural_summary_tr(
    cur_code: str,
    cur_temp: int,
    hourly_items: list[dict[str, Any]],
    today_min: int,
    today_max: int,
) -> str:
    precip_codes = {"drizzle", "rain", "heavy_rain", "sleet", "snow", "heavy_snow", "thunderstorm"}
    precip_names = {
        "drizzle": "hafif yağmur",
        "rain": "yağmur",
        "heavy_rain": "kuvvetli sağanak",
        "sleet": "karla karışık yağmur",
        "snow": "kar yağışı",
        "heavy_snow": "yoğun kar yağışı",
        "thunderstorm": "gök gürültülü sağanak",
    }

    next_24 = hourly_items[:24]
    if cur_code in precip_codes:
        stop_hr = None
        for h in next_24[1:]:
            if h["condition"] not in precip_codes:
                stop_hr = h["time_label"]
                break
        pname = precip_names.get(cur_code, "yağış")
        if stop_hr:
            return f"Şu an {pname} etkili; saat {stop_hr} civarında yağışın kesilmesi bekleniyor."
        return f"Gün boyunca aralıklarla {pname} etkisini sürdürecek."

    for h in next_24[1:19]:
        if h["condition"] in precip_codes and h["precip_prob"] >= 35:
            pname = precip_names[h["condition"]]
            return f"Şu an {CONDITION_LABELS_TR[cur_code].lower()}; saat {h['time_label']} itibarıyla {pname} bekleniyor."

    max_wind = max((h["wind_kmh"] for h in next_24[:12]), default=0)
    min_next = min((h["temp"] for h in next_24[:15]), default=today_min)
    if max_wind >= 38:
        return f"{CONDITION_LABELS_TR[cur_code]}, zaman zaman kuvvetli rüzgar ({max_wind} km/sa) etkili olacak."
    if min_next <= -3:
        return f"{CONDITION_LABELS_TR[cur_code]}; gece ve sabah saatlerinde kuvvetli ayaz ve buzlanma görülebilir."
    return f"Bugün genel olarak {CONDITION_LABELS_TR[cur_code].lower()}, en yüksek {today_max}° ve en düşük {today_min}° dolaylarında."


def build_daily_detail_summary_tr(
    rep_code: str,
    d_min: int,
    d_max: int,
    p_tot: float,
    w_max_kmh: int,
    w_dir: str,
    day_slots: list[dict[str, Any]],
) -> str:
    """Generates a clear, natural one-sentence Turkish summary specifically for a selected forecast day."""
    precip_codes = {"drizzle", "rain", "heavy_rain", "sleet", "snow", "heavy_snow", "thunderstorm"}
    precip_names = {
        "drizzle": "hafif yağmur",
        "rain": "yağmur",
        "heavy_rain": "kuvvetli sağanak",
        "sleet": "karla karışık yağmur",
        "snow": "kar yağışı",
        "heavy_snow": "yoğun kar yağışı",
        "thunderstorm": "gök gürültülü sağanak",
    }
    wet_slots = [s for s in day_slots if s["condition"] in precip_codes]
    if rep_code in precip_codes and wet_slots:
        pname = precip_names.get(rep_code, "yağış")
        t_first = wet_slots[0]["time_label"]
        t_last = wet_slots[-1]["time_label"]
        amt_txt = f" (toplam ~{p_tot} mm)" if p_tot >= 0.4 else ""
        if len(wet_slots) >= max(4, int(len(day_slots) * 0.7)):
            return f"Gün genelinde aralıklarla {pname} bekleniyor{amt_txt}."
        if t_first == "Şimdi" and t_last == "Şimdi":
            return f"Şu sıralarda {pname} geçişi bekleniyor{amt_txt}."
        if t_first == "Şimdi":
            return f"Şu andan saat {t_last} dolaylarına kadar {pname} bekleniyor{amt_txt}."
        if t_first == t_last:
            return f"Özellikle saat {t_first} civarında {pname} geçişi bekleniyor{amt_txt}."
        return f"Özellikle {t_first} – {t_last} saatleri arasında {pname} bekleniyor{amt_txt}."

    if w_max_kmh >= 36:
        return f"Gün genelinde {CONDITION_LABELS_TR[rep_code].lower()}, {w_dir} yönünden zaman zaman kuvvetli rüzgar ({w_max_kmh} km/sa) etkili olacak."
    if d_min <= -3:
        return f"{CONDITION_LABELS_TR[rep_code]}; gece ve sabah saatlerinde kuvvetli ayaz ({d_min}°) ve buzlanma görülebilir."
    return f"Gün boyunca {CONDITION_LABELS_TR[rep_code].lower()}; sıcaklık gündüz en yüksek {d_max}°, gece en düşük {d_min}° dolaylarında."


# ---------------------------------------------------------------------------
# Master 4-Model + Rolling MOS + Unified METAR/SYNOP Pipeline
# ---------------------------------------------------------------------------
def build_blended_forecasts(
    models_raw: list[ModelForecastRaw],
    live_obs: list[GroundObservation],
    locations: list[dict[str, Any]],
    now_utc: datetime | None = None,
    history_obs: list[GroundObservation] | None = None,
) -> dict[str, dict[str, Any]]:
    if not models_raw:
        raise RuntimeError("At least one raw GRIB2 model is required to build forecasts.")

    if now_utc is None:
        now_utc = datetime.now(timezone.utc)

    now_tr = now_utc.astimezone(TR_TZ)
    today_midnight_tr = now_tr.replace(hour=0, minute=0, second=0, microsecond=0)
    start_utc = today_midnight_tr.astimezone(timezone.utc)
    end_1h_utc = now_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=54)
    end_10d_tr = today_midnight_tr + timedelta(days=10)
    end_10d_utc = end_10d_tr.astimezone(timezone.utc)

    target_dts: list[datetime] = []
    cur = start_utc
    while cur <= end_1h_utc:
        target_dts.append(cur)
        cur += timedelta(hours=1)
    rem = cur.hour % 3
    if rem != 0:
        cur += timedelta(hours=(3 - rem))
    while cur <= end_10d_utc:
        target_dts.append(cur)
        cur += timedelta(hours=3)

    target_epochs = np.array([dt.timestamp() for dt in target_dts], dtype=np.float64)
    t_count = len(target_dts)
    n_locs = len(locations)

    loc_meta = {
        "lat": np.array([r["lat"] for r in locations], dtype=np.float64),
        "lon": np.array([r["lon"] for r in locations], dtype=np.float64),
        "elevation_m": np.array([r["elevation_m"] for r in locations], dtype=np.float32),
        "valley_index": np.array([r["valley_index"] for r in locations], dtype=np.float32),
        "slope_dx": np.array([r["slope_dx"] for r in locations], dtype=np.float32),
        "slope_dy": np.array([r["slope_dy"] for r in locations], dtype=np.float32),
        "urban_factor": np.array([r["urban_factor"] for r in locations], dtype=np.float32),
        "sea_dist_km": np.array([r["sea_dist_km"] for r in locations], dtype=np.float32),
        "is_dek_basin": np.array([r["sea_basin"] in ("Karadeniz", "Marmara") for r in locations], dtype=bool),
    }

    is_day_mat = np.zeros((t_count, n_locs), dtype=bool)
    for ti, dt_u in enumerate(target_dts):
        is_day_mat[ti] = solar_elevation_deg(dt_u, loc_meta["lat"], loc_meta["lon"]) >= -0.833

    # 1) Per-Model Physical Downscaling
    downscaled_per_model: dict[str, dict[str, np.ndarray]] = {}
    for mraw in models_raw:
        downscaled_per_model[mraw.model_name] = downscale_model(mraw, loc_meta)

    # 2) 14-Day Rolling MOS Learning, Diurnal Bias & Inverse-Error Skill Projection
    mos_biases: dict[str, tuple[np.ndarray, ...]] = {}
    model_skills: dict[str, np.ndarray] = {}
    obs_for_mos = history_obs if history_obs is not None else live_obs
    if obs_for_mos:
        mos_biases = update_and_load_mos_biases(
            models_raw=models_raw,
            downscaled_per_model=downscaled_per_model,
            locations=locations,
            history_obs=obs_for_mos,
            now_utc=now_utc,
        )
        for mname_k, tup in mos_biases.items():
            if len(tup) >= 4:
                model_skills[mname_k] = tup[3]

    # Compute relative cycle initialization lag (hours behind newest available NWP run)
    newest_run_ep = max(m.run_time_utc.timestamp() for m in models_raw)
    run_lags_h = {
        m.model_name: max(0.0, (newest_run_ep - m.run_time_utc.timestamp()) / 3600.0)
        for m in models_raw
    }

    # 3) Resample onto Common Timeline with Learned MOS Diurnal Adjustments
    now_ep = now_utc.timestamp()
    resampled_models: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    for mraw in models_raw:
        ds = downscaled_per_model[mraw.model_name]
        vmask, rdict = _resample_model_to_target_times(
            mraw, ds, target_epochs, is_day_mat, now_ep, mos_biases.get(mraw.model_name)
        )
        resampled_models.append((mraw.model_name, vmask, rdict))

    # 4) 4-Model Specialized Expertise Weights + Multi-Model Outlier Referee
    slope_mag = np.hypot(loc_meta["slope_dx"], loc_meta["slope_dy"])
    coastal_zone = np.clip((35.0 - loc_meta["sea_dist_km"]) / 35.0, 0.0, 1.0)
    c_topo = np.clip(
        0.45 * (slope_mag / 35.0) + 0.30 * loc_meta["valley_index"] + 0.35 * coastal_zone,
        0.0,
        1.0,
    ).astype(np.float32)

    lead_from_now_h = np.maximum(0.0, (target_epochs - now_ep) / 3600.0)
    m_names = [m[0] for m in resampled_models]
    v_masks = [m[1] for m in resampled_models]

    def stack_field(key: str) -> np.ndarray:
        return np.stack([m[2][key] for m in resampled_models], axis=0)

    base_thermo = _compute_specialized_base_weights(
        m_names, v_masks, lead_from_now_h, c_topo, "thermo", run_lags_h=run_lags_h, model_skills=model_skills
    )
    base_wind = _compute_specialized_base_weights(
        m_names, v_masks, lead_from_now_h, c_topo, "wind", run_lags_h=run_lags_h, model_skills=model_skills
    )
    base_precip = _compute_specialized_base_weights(
        m_names, v_masks, lead_from_now_h, c_topo, "precip", run_lags_h=run_lags_h, model_skills=model_skills
    )
    base_conv = _compute_specialized_base_weights(
        m_names, v_masks, lead_from_now_h, c_topo, "convective", run_lags_h=run_lags_h, model_skills=model_skills
    )

    t2m_stack = stack_field("t2m_c")
    tmin_stack = stack_field("tmin_c")
    tmax_stack = stack_field("tmax_c")
    td2m_stack = stack_field("td2m_c")
    t850_stack = stack_field("t850_c")
    mslp_stack = stack_field("mslp_hpa")
    u10_stack = stack_field("u10_ms")
    v10_stack = stack_field("v10_ms")
    gust_stack = stack_field("gust_ms")
    wspd_stack = np.hypot(u10_stack, v10_stack)
    precip_stack = stack_field("precip_rate_mmh")
    cloud_stack = stack_field("cloud_pct")
    low_cloud_stack = stack_field("cloud_low_pct")
    cape_stack = stack_field("cape_jkg")

    # If AIFS (which outputs 6-hourly instantaneous 2t without mn2t6/mx2t6) is present alongside
    # physical models that DO resolve sub-interval diurnal extremes, transfer the physical sub-step
    # diurnal excursion onto AIFS so AIFS's thermal skill doesn't flatten daily min/max!
    if "aifs" in m_names and len(m_names) >= 2:
        i_aifs = m_names.index("aifs")
        ref_i = m_names.index("ecmwf") if "ecmwf" in m_names else (m_names.index("gfs") if "gfs" in m_names else -1)
        if ref_i >= 0:
            dep_min = np.minimum(0.0, tmin_stack[ref_i] - t2m_stack[ref_i])
            exc_max = np.maximum(0.0, tmax_stack[ref_i] - t2m_stack[ref_i])
            tmin_stack[i_aifs] = t2m_stack[i_aifs] + dep_min
            tmax_stack[i_aifs] = t2m_stack[i_aifs] + exc_max

    w_t2m = _apply_referee_outlier_penalty(t2m_stack, base_thermo, v_masks, m_names, tau=1.5, sigma=1.4)
    w_tmin = _apply_referee_outlier_penalty(tmin_stack, base_thermo, v_masks, m_names, tau=1.6, sigma=1.5)
    w_tmax = _apply_referee_outlier_penalty(tmax_stack, base_thermo, v_masks, m_names, tau=1.6, sigma=1.5)
    w_td2m = _apply_referee_outlier_penalty(td2m_stack, base_thermo, v_masks, m_names, tau=1.8, sigma=1.6)
    w_t850 = _apply_referee_outlier_penalty(t850_stack, base_thermo, v_masks, m_names, tau=1.5, sigma=1.4)
    w_mslp = _apply_referee_outlier_penalty(mslp_stack, base_thermo, v_masks, m_names, tau=2.0, sigma=2.0)
    w_wind = _apply_referee_outlier_penalty(wspd_stack, base_wind, v_masks, m_names, tau=2.5, sigma=2.5)
    w_cloud = _apply_referee_outlier_penalty(cloud_stack, base_precip, v_masks, m_names, tau=22.0, sigma=22.0)
    w_cape = _apply_referee_outlier_penalty(cape_stack, base_conv, v_masks, m_names, tau=250.0, sigma=300.0)

    t2m = np.sum(w_t2m * t2m_stack, axis=0)
    tmin_blended = np.minimum(t2m, np.sum(w_tmin * tmin_stack, axis=0))
    tmax_blended = np.maximum(t2m, np.sum(w_tmax * tmax_stack, axis=0))
    td2m = np.minimum(np.sum(w_td2m * td2m_stack, axis=0), t2m)
    t850 = np.sum(w_t850 * t850_stack, axis=0)
    mslp = np.sum(w_mslp * mslp_stack, axis=0)

    # Separate scalar wind speed blending from unit direction vector consensus to prevent frontal vector cancellation!
    wspd = np.sum(w_wind * wspd_stack, axis=0)
    gust = np.maximum(wspd, np.sum(w_wind * gust_stack, axis=0))
    dir_weight = w_wind * np.maximum(wspd_stack, 0.40)
    u_dir = np.sum(dir_weight * (u10_stack / np.maximum(wspd_stack, 0.25)), axis=0)
    v_dir = np.sum(dir_weight * (v10_stack / np.maximum(wspd_stack, 0.25)), axis=0)
    wdir_deg = (np.degrees(np.arctan2(-u_dir, -v_dir)) + 360.0) % 360.0

    cloud = np.clip(np.sum(w_cloud * cloud_stack, axis=0), 0.0, 100.0)
    low_cloud = np.clip(np.sum(w_cloud * low_cloud_stack, axis=0), 0.0, 100.0)
    cape = np.sum(w_cape * cape_stack, axis=0)

    # Probability-Matched / Conditional Wet-Model Precipitation Blending:
    # Occurrence probability comes from multi-model consensus; intensity avoids diluting real rain bands by 0-mm offset models
    # while square-root conditional averaging damps single-model convective grid-point spikes.
    wet_flag = (precip_stack >= 0.06).astype(np.float32)
    wet_soft = np.clip((precip_stack - 0.03) / 0.18, 0.0, 1.0)
    wet_weight_sum = np.sum(base_precip * wet_flag, axis=0)
    wet_agreement = np.sum(base_precip * wet_soft, axis=0)

    linear_precip = np.sum(base_precip * precip_stack, axis=0)
    sqrt_cond = np.sum(
        base_precip * wet_flag * np.sqrt(np.maximum(precip_stack, 0.0)), axis=0
    ) / np.maximum(wet_weight_sum, 1e-4)
    cond_precip = sqrt_cond * sqrt_cond
    consensus_eta = np.clip((wet_weight_sum - 0.22) / 0.48, 0.0, 1.0)
    precip_mmh = (1.0 - 0.65 * consensus_eta) * linear_precip + (0.65 * consensus_eta) * cond_precip

    intensity_factor = np.clip(precip_mmh / 1.2, 0.0, 1.0)
    cloud_support = np.clip((cloud - 35.0) / 55.0, 0.0, 1.0)
    precip_prob = np.clip((0.68 * wet_agreement + 0.22 * intensity_factor + 0.10 * cloud_support) * 100.0, 0.0, 100.0)
    precip_prob = np.where(precip_mmh < 0.03, precip_prob * 0.25, precip_prob)
    precip_mmh = np.where(
        ((precip_prob < 25.0) & (precip_mmh < 0.08)) | ((wet_weight_sum < 0.18) & (precip_mmh < 0.18)),
        0.0,
        precip_mmh,
    )

    # -----------------------------------------------------------------------
    # Stage 5: Live METAR + WMO 17xxx SYNOP Ground-Truth Nowcasting Calibration
    # -----------------------------------------------------------------------
    now_ti = int(np.argmin(np.abs(target_epochs - now_ep)))
    obs_wx_override: dict[int, str] = {}

    if live_obs:
        cos_tr = math.cos(math.radians(39.0))
        st_lats = np.array([m.lat for m in live_obs], dtype=np.float64)
        st_lons = np.array([m.lon for m in live_obs], dtype=np.float64)
        st_elevs = np.array([m.elev_m for m in live_obs], dtype=np.float32)
        st_temps = np.array([m.temp_c for m in live_obs], dtype=np.float32)
        st_dewps = np.array([m.dewp_c if m.dewp_c is not None else np.nan for m in live_obs], dtype=np.float32)
        st_wspds = np.array(
            [
                (m.wind_speed_ms * (0.95 if m.source == "METAR" else 1.0))
                if m.wind_speed_ms is not None
                else np.nan
                for m in live_obs
            ],
            dtype=np.float32,
        )
        st_wdirs = np.array(
            [m.wind_dir_deg if (m.wind_dir_deg is not None and (m.wind_speed_ms or 0.0) >= 1.5) else np.nan for m in live_obs],
            dtype=np.float32,
        )
        st_gusts = np.array(
            [m.wind_gust_ms if m.wind_gust_ms is not None else np.nan for m in live_obs],
            dtype=np.float32,
        )
        st_clouds = np.array([m.cloud_pct if m.cloud_pct is not None else np.nan for m in live_obs], dtype=np.float32)

        dx_km = (loc_meta["lon"][:, None] - st_lons[None, :]) * 111.32 * cos_tr
        dy_km = (loc_meta["lat"][:, None] - st_lats[None, :]) * 111.13
        dist_km = np.hypot(dx_km, dy_km)
        dh_st = loc_meta["elevation_m"][:, None] - st_elevs[None, :]
        abs_dh = np.abs(dh_st)

        gate = (dist_km <= 85.0) & (abs_dh <= 320.0)
        # Separate relative inter-station weighting (sharp IDW^2.4 so a colocated station dominates 100:1)
        # from airmass correlation confidence (smooth exponential decay with distance to closest valid station)!
        elev_sim = np.exp(-abs_dh / 140.0)
        w_st = np.where(gate, (1.0 / (9.0 + dist_km ** 2.4)) * elev_sim, 0.0)
        w_st_sum = w_st.sum(axis=1)

        airmass_corr = np.where(gate, np.exp(-dist_km / 52.0) * elev_sim, 0.0)
        conf = np.clip(np.max(airmass_corr, axis=1), 0.0, 1.0)

        t_obs_at_loc = st_temps[None, :] - 0.006 * dh_st
        model_now_t = t2m[now_ti, :, None]
        raw_bias_t = np.sum(w_st * (t_obs_at_loc - model_now_t), axis=1) / np.maximum(w_st_sum, 1e-6)
        bias_t = np.where(w_st_sum > 1e-6, np.clip(raw_bias_t * conf, -5.0, 5.0), 0.0)

        dt_from_now_h = (target_epochs - now_ep) / 3600.0
        time_decay = np.where(
            (dt_from_now_h >= -2.0) & (dt_from_now_h <= 9.0),
            np.exp(-np.abs(dt_from_now_h) / 3.8),
            0.0,
        ).astype(np.float32)

        nowcast_shift = time_decay[:, None] * bias_t[None, :]
        t2m = t2m + nowcast_shift
        tmin_blended = np.minimum(t2m, tmin_blended + nowcast_shift)
        tmax_blended = np.maximum(t2m, tmax_blended + nowcast_shift)

        valid_td = gate & (~np.isnan(st_dewps[None, :]))
        w_td = np.where(valid_td, w_st, 0.0)
        w_td_sum = w_td.sum(axis=1)
        td_obs_safe = np.nan_to_num(st_dewps, nan=0.0)[None, :] - 0.004 * dh_st
        raw_bias_td = np.sum(w_td * (td_obs_safe - td2m[now_ti, :, None]), axis=1) / np.maximum(w_td_sum, 1e-6)
        bias_td = np.where(w_td_sum > 0.05, np.clip(raw_bias_td * np.clip(w_td_sum, 0.0, 1.0), -4.5, 4.5), 0.0)
        td2m = np.minimum(t2m, td2m + time_decay[:, None] * bias_td[None, :])

        # Short-radius (<=22 km, <=180 m, ~2.2h decay) local mesoscale assimilation of live wind & sky cover
        # Avoids contaminating sheltered neighboring valleys while capturing real local strait/valley wind & sky!
        gate_local = (dist_km <= 22.0) & (abs_dh <= 180.0)
        elev_sim_loc = np.exp(-abs_dh / 90.0)
        w_loc = np.where(gate_local, (1.0 / (4.0 + dist_km ** 2.4)) * elev_sim_loc, 0.0)
        fast_decay = np.where(
            (dt_from_now_h >= -1.5) & (dt_from_now_h <= 4.5),
            np.exp(-np.abs(dt_from_now_h) / 2.2),
            0.0,
        ).astype(np.float32)

        # (a) 10m Wind speed & gust
        valid_w = gate_local & (~np.isnan(st_wspds[None, :]))
        ww = np.where(valid_w, w_loc, 0.0)
        ww_sum = ww.sum(axis=1)
        conf_w = np.clip(np.max(np.where(valid_w, np.exp(-dist_km / 14.0) * elev_sim_loc, 0.0), axis=1), 0.0, 0.92)
        obs_w_loc = np.sum(ww * np.nan_to_num(st_wspds, nan=0.0)[None, :], axis=1) / np.maximum(ww_sum, 1e-6)
        bias_w = np.where(ww_sum > 1e-6, np.clip((obs_w_loc - wspd[now_ti]) * conf_w, -9.0, 12.0), 0.0)
        wspd = np.maximum(0.0, wspd + fast_decay[:, None] * bias_w[None, :])

        valid_g = gate_local & (~np.isnan(st_gusts[None, :]))
        wg = np.where(valid_g, w_loc, 0.0)
        wg_sum = wg.sum(axis=1)
        conf_g = np.clip(np.max(np.where(valid_g, np.exp(-dist_km / 14.0) * elev_sim_loc, 0.0), axis=1), 0.0, 0.92)
        obs_g_loc = np.sum(wg * np.nan_to_num(st_gusts, nan=0.0)[None, :], axis=1) / np.maximum(wg_sum, 1e-6)
        bias_g = np.where(wg_sum > 1e-6, np.clip((obs_g_loc - gust[now_ti]) * conf_g, -9.0, 16.0), 0.0)
        gust = np.maximum(wspd, gust + fast_decay[:, None] * np.maximum(bias_w, bias_g)[None, :])

        # (b) Circular wind direction vector assimilation (only when station wind >= 1.5 m/s)
        valid_wd = gate_local & (~np.isnan(st_wdirs[None, :]))
        wwd = np.where(valid_wd, w_loc, 0.0)
        wwd_sum = wwd.sum(axis=1)
        conf_wd = np.where(
            wwd_sum > 1e-6,
            np.clip(np.max(np.where(valid_wd, np.exp(-dist_km / 14.0) * elev_sim_loc, 0.0), axis=1), 0.0, 0.88),
            0.0,
        )
        st_rad = np.radians(np.nan_to_num(st_wdirs, nan=0.0))[None, :]
        obs_sin = np.sum(wwd * np.sin(st_rad), axis=1) / np.maximum(wwd_sum, 1e-6)
        obs_cos = np.sum(wwd * np.cos(st_rad), axis=1) / np.maximum(wwd_sum, 1e-6)
        alpha_wd = (fast_decay[:, None] * conf_wd[None, :]).astype(np.float32)
        mod_rad = np.radians(wdir_deg)
        bl_sin = (1.0 - alpha_wd) * np.sin(mod_rad) + alpha_wd * obs_sin[None, :]
        bl_cos = (1.0 - alpha_wd) * np.cos(mod_rad) + alpha_wd * obs_cos[None, :]
        wdir_deg = ((np.degrees(np.arctan2(bl_sin, bl_cos)) + 360.0) % 360.0).astype(np.float32)

        # (c) Local sky / effective cloud cover assimilation
        gate_cld = (dist_km <= 24.0) & (abs_dh <= 190.0)
        valid_c = gate_cld & (~np.isnan(st_clouds[None, :]))
        wc = np.where(valid_c, (1.0 / (5.0 + dist_km ** 2.2)) * elev_sim_loc, 0.0)
        wc_sum = wc.sum(axis=1)
        conf_c = np.clip(np.max(np.where(valid_c, np.exp(-dist_km / 15.0) * elev_sim_loc, 0.0), axis=1), 0.0, 0.82)
        obs_c_loc = np.sum(wc * np.nan_to_num(st_clouds, nan=0.0)[None, :], axis=1) / np.maximum(wc_sum, 1e-6)
        bias_c = np.where(wc_sum > 1e-6, (obs_c_loc - cloud[now_ti]) * conf_c, 0.0)
        cloud = np.clip(cloud + fast_decay[:, None] * bias_c[None, :], 0.0, 100.0)

        precip_wx_set = {"drizzle", "rain", "heavy_rain", "sleet", "snow", "heavy_snow", "thunderstorm"}
        for li in range(n_locs):
            best_j = int(np.argmax(w_st[li]))
            if dist_km[li, best_j] <= 24.0 and abs_dh[li, best_j] <= 190.0:
                wx_override = live_obs[best_j].wx_code_str
                if wx_override:
                    obs_wx_override[li] = wx_override
                    if wx_override in precip_wx_set:
                        # Synchronize live station precipitation observation with probability & rate so UI never shows
                        # e.g. 'Kar Yağışlı' alongside '%2 Yağış İhtimali / Bugün yağış beklenmiyor'!
                        min_prob = 74.0 if wx_override == "drizzle" else 86.0
                        min_rate = 0.14 if wx_override == "drizzle" else 0.32
                        precip_prob[now_ti, li] = max(float(precip_prob[now_ti, li]), min_prob)
                        precip_mmh[now_ti, li] = max(float(precip_mmh[now_ti, li]), min_rate)
                        if now_ti + 1 < t_count and (target_epochs[now_ti + 1] - target_epochs[now_ti]) <= 4000.0:
                            precip_prob[now_ti + 1, li] = max(float(precip_prob[now_ti + 1, li]), min_prob * 0.60)

    rh = relative_humidity_from_t_td(t2m, td2m)
    tw = wet_bulb_stull(t2m, rh)
    feels = apparent_temperature(t2m, rh, wspd)
    gust = np.maximum(wspd, gust)

    codes_idx = classify_weather_codes_vectorized(
        t2m, rh, tw, t850, wspd, cloud, low_cloud, precip_mmh, precip_prob, cape
    )

    slot_hours = np.ones(t_count, dtype=np.float32)
    for ti in range(1, t_count):
        slot_hours[ti] = float((target_dts[ti] - target_dts[ti - 1]).total_seconds() / 3600.0)

    local_dts = [dt.astimezone(TR_TZ) for dt in target_dts]
    local_dates = [ldt.date() for ldt in local_dts]
    today_date = now_tr.date()
    ten_dates = [today_date + timedelta(days=d) for d in range(10)]

    date_to_tis: dict[date, list[int]] = {d: [] for d in ten_dates}
    for ti, ld in enumerate(local_dates):
        if ld in date_to_tis:
            date_to_tis[ld].append(ti)

    hourly_tis = [ti for ti in range(now_ti, t_count) if (target_epochs[ti] - target_epochs[now_ti]) <= 36 * 3600][:37]
    TR_DAY_NAMES = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
    TR_MONTH_FULL = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]

    results: dict[str, dict[str, Any]] = {}
    models_used = [m.model_name.upper() for m in models_raw]

    for li, loc in enumerate(locations):
        cur_code = obs_wx_override.get(li, CODE_LIST[int(codes_idx[now_ti, li])])
        cur_temp = int(round(float(t2m[now_ti, li])))
        cur_feels = int(round(float(feels[now_ti, li])))
        cur_rh = int(round(float(rh[now_ti, li])))
        cur_wind_kmh = int(round(float(wspd[now_ti, li] * 3.6)))
        cur_gust_kmh = int(round(float(gust[now_ti, li] * 3.6)))
        cur_wdir_deg = int(round(float(wdir_deg[now_ti, li])))
        cur_mslp = int(round(float(mslp[now_ti, li])))
        cur_pprob = int(round(float(precip_prob[now_ti, li])))
        cur_is_day = bool(is_day_mat[now_ti, li])

        sunrise_str, sunset_str = compute_sunrise_sunset_tr(today_date, loc["lat"], loc["lon"])

        hourly_list: list[dict[str, Any]] = []
        for h_i, ti in enumerate(hourly_tis):
            ldt = local_dts[ti]
            c_str = cur_code if (h_i == 0 and li in obs_wx_override) else CODE_LIST[int(codes_idx[ti, li])]
            p_amt = round(float(precip_mmh[ti, li] * slot_hours[ti]), 1)
            hourly_list.append({
                "time": ldt.isoformat(),
                "time_label": "Şimdi" if h_i == 0 else ldt.strftime("%H:%M"),
                "temp": int(round(float(t2m[ti, li]))),
                "feels_like": int(round(float(feels[ti, li]))),
                "condition": c_str,
                "condition_tr": CONDITION_LABELS_TR[c_str],
                "is_day": bool(is_day_mat[ti, li]),
                "precip_prob": int(round(float(precip_prob[ti, li]))),
                "precip_mm": p_amt,
                "wind_kmh": int(round(float(wspd[ti, li] * 3.6))),
                "wind_dir": wind_dir_cardinal_tr(float(wdir_deg[ti, li])),
            })

        daily_list: list[dict[str, Any]] = []
        for d_idx, d_obj in enumerate(ten_dates):
            tis = date_to_tis.get(d_obj, [])
            if not tis:
                continue
            # Use true interval min/max (mn2t / mx2t + 1-hourly native ICON-EU) so dawn frost & afternoon peaks aren't flattened!
            d_min = int(round(float(np.min(tmin_blended[tis, li]))))
            d_max = int(round(float(np.max(tmax_blended[tis, li]))))
            if d_idx == 0:
                d_min = min(d_min, cur_temp)
                d_max = max(d_max, cur_temp)

            p_tot = round(float(np.sum(precip_mmh[tis, li] * slot_hours[tis])), 1)
            p_prob_max = int(round(float(np.max(precip_prob[tis, li]))))
            peak_w_idx = tis[int(np.argmax(wspd[tis, li]))]
            w_max_kmh = int(round(float(wspd[peak_w_idx, li] * 3.6)))
            w_gust_max_kmh = int(round(float(np.max(gust[tis, li]) * 3.6)))
            w_peak_dir = wind_dir_cardinal_tr(float(wdir_deg[peak_w_idx, li]))
            rh_mean = int(round(float(np.mean(rh[tis, li]))))
            mslp_mean = int(round(float(np.mean(mslp[tis, li]))))
            f_min = int(round(float(np.min(feels[tis, li]))))
            f_max = int(round(float(np.max(feels[tis, li]))))
            if d_idx == 0:
                f_min = min(f_min, cur_feels)
                f_max = max(f_max, cur_feels)
            d_sr, d_ss = compute_sunrise_sunset_tr(d_obj, loc["lat"], loc["lon"])

            daytime_tis = [ti for ti in tis if 7 <= local_dts[ti].hour <= 21] or tis
            c_day_slice = codes_idx[daytime_tis, li].copy()
            c_full_slice = codes_idx[tis, li].copy()
            if d_idx == 0 and li in obs_wx_override and cur_code in CODE_LIST:
                ov_idx = CODE_LIST.index(cur_code)
                c_full_slice[0] = max(int(c_full_slice[0]), ov_idx)
                if now_ti in daytime_tis:
                    c_day_slice[daytime_tis.index(now_ti)] = max(int(c_day_slice[daytime_tis.index(now_ti)]), ov_idx)
            day_max_sev = int(np.max(c_day_slice))
            full_max_sev = int(np.max(c_full_slice))
            day_p_prob = int(round(float(np.max(precip_prob[daytime_tis, li]))))

            if day_max_sev >= 4 and day_p_prob >= 28:
                rep_code = CODE_LIST[day_max_sev]
                p_prob_rep = max(day_p_prob, p_prob_max)
            elif full_max_sev >= 4 and p_prob_max >= 38 and p_tot >= 0.4:
                rep_code = CODE_LIST[full_max_sev]
                p_prob_rep = p_prob_max
            elif int(np.sum(c_day_slice == 3)) >= max(2, len(daytime_tis) // 3):
                rep_code = "fog"
                p_prob_rep = p_prob_max
            else:
                med_cloud = float(np.mean(cloud[daytime_tis, li]))
                rep_code = "cloudy" if med_cloud >= 74.0 else ("partly_cloudy" if med_cloud >= 26.0 else "clear")
                p_prob_rep = p_prob_max

            if rep_code == "drizzle" and p_tot >= 2.2:
                rep_code = "rain"

            slot_tis = ([ti for ti in tis if ti >= now_ti] or [tis[-1]]) if d_idx == 0 else tis
            day_slots: list[dict[str, Any]] = []
            for s_i, ti in enumerate(slot_tis):
                ldt_s = local_dts[ti]
                c_s = cur_code if (ti == now_ti and li in obs_wx_override) else CODE_LIST[int(codes_idx[ti, li])]
                is_now_slot = bool(d_idx == 0 and s_i == 0)
                day_slots.append({
                    "time": ldt_s.isoformat(),
                    "time_label": "Şimdi" if is_now_slot else ldt_s.strftime("%H:%M"),
                    "is_now": is_now_slot,
                    "temp": int(round(float(t2m[ti, li]))),
                    "feels_like": int(round(float(feels[ti, li]))),
                    "condition": c_s,
                    "condition_tr": CONDITION_LABELS_TR[c_s],
                    "is_day": bool(is_day_mat[ti, li]),
                    "precip_prob": int(round(float(precip_prob[ti, li]))),
                    "precip_mm": round(float(precip_mmh[ti, li] * slot_hours[ti]), 1),
                    "wind_kmh": int(round(float(wspd[ti, li] * 3.6))),
                    "wind_dir": wind_dir_cardinal_tr(float(wdir_deg[ti, li])),
                    "humidity": int(round(float(rh[ti, li]))),
                })

            day_label = "Bugün" if d_idx == 0 else ("Yarın" if d_idx == 1 else TR_DAY_NAMES[d_obj.weekday()])
            full_date_tr = f"{d_obj.day} {TR_MONTH_FULL[d_obj.month - 1]} {TR_DAY_NAMES[d_obj.weekday()]}"
            day_summary = build_daily_detail_summary_tr(
                rep_code, d_min, d_max, p_tot, w_max_kmh, w_peak_dir, day_slots
            )

            daily_list.append({
                "date": d_obj.isoformat(),
                "day_label": day_label,
                "full_date_tr": full_date_tr,
                "temp_min": d_min,
                "temp_max": d_max,
                "feels_min": f_min,
                "feels_max": f_max,
                "condition": rep_code,
                "condition_tr": CONDITION_LABELS_TR[rep_code],
                "summary": day_summary,
                "precip_prob": p_prob_rep,
                "precip_mm": p_tot,
                "wind_kmh": w_max_kmh,
                "wind_gust_kmh": w_gust_max_kmh,
                "wind_dir": w_peak_dir,
                "humidity": rh_mean,
                "pressure_hpa": mslp_mean,
                "sunrise": d_sr,
                "sunset": d_ss,
                "slots": day_slots,
            })

        today_min = daily_list[0]["temp_min"] if daily_list else cur_temp
        today_max = daily_list[0]["temp_max"] if daily_list else cur_temp
        summary_tr = build_natural_summary_tr(cur_code, cur_temp, hourly_list, today_min, today_max)

        results[loc["id"]] = {
            "location": {
                "id": loc["id"],
                "kind": loc["kind"],
                "plate": loc["plate"],
                "province": loc["province"],
                "district": loc["district"],
                "display_name": loc["display_name"],
                "subtitle": loc["subtitle"],
                "lat": loc["lat"],
                "lon": loc["lon"],
                "elevation_m": loc["elevation_m"],
            },
            "updated_at": now_tr.isoformat(),
            "models": models_used,
            "current": {
                "temp": cur_temp,
                "feels_like": cur_feels,
                "temp_min": today_min,
                "temp_max": today_max,
                "condition": cur_code,
                "condition_tr": CONDITION_LABELS_TR[cur_code],
                "is_day": cur_is_day,
                "summary": summary_tr,
                "humidity": cur_rh,
                "wind_kmh": cur_wind_kmh,
                "wind_gust_kmh": cur_gust_kmh,
                "wind_dir": wind_dir_cardinal_tr(float(cur_wdir_deg)),
                "wind_dir_deg": cur_wdir_deg,
                "pressure_hpa": cur_mslp,
                "precip_prob": cur_pprob,
                "sunrise": sunrise_str,
                "sunset": sunset_str,
            },
            "hourly": hourly_list,
            "daily": daily_list,
        }

    return results
