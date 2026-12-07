"""
14-Day Rolling MOS (Model Output Statistics) Self-Learning Bias Memory.

Tracks each model's ('iconeu', 'ecmwf', 'aifs', 'gfs') downscaled predictions at ~160 official
Turkish ground stations (WMO 17xxx MGM Land SYNOP + ICAO LT* Airport METAR), verifies them
against real hourly measurements (including immediate bootstrap verification over the past 18h),
learns separate Daytime and Nighttime systematic biases via Bayesian-shrunk Exponential Moving
Averages in SQLite, and projects learned local corrections onto airmass-matched districts.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..db import DB_PATH, get_connection
from .models import GroundObservation, ModelForecastRaw
from .physics_helpers import solar_elevation_deg

logger = logging.getLogger("hava_durumu.mos")


def init_mos_tables(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mos_predictions (
                station_id TEXT NOT NULL,
                valid_hour_utc TEXT NOT NULL,
                model_name TEXT NOT NULL,
                pred_temp_c REAL NOT NULL,
                pred_dewp_c REAL NOT NULL,
                verified INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (station_id, valid_hour_utc, model_name)
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mos_station_bias (
                station_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                is_day INTEGER NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                elev_m REAL NOT NULL,
                ema_bias_t REAL NOT NULL,
                ema_bias_td REAL NOT NULL,
                ema_mae_t REAL NOT NULL DEFAULT -1.0,
                n_samples INTEGER NOT NULL,
                updated_utc TEXT NOT NULL,
                PRIMARY KEY (station_id, model_name, is_day)
            );
            """
        )
        cols = {r[1] for r in conn.execute("PRAGMA table_info(mos_station_bias)").fetchall()}
        if "ema_mae_t" not in cols:
            conn.execute("ALTER TABLE mos_station_bias ADD COLUMN ema_mae_t REAL NOT NULL DEFAULT -1.0;")
        conn.commit()


def update_and_load_mos_biases(
    models_raw: list[ModelForecastRaw],
    downscaled_per_model: dict[str, dict[str, np.ndarray]],
    locations: list[dict[str, Any]],
    history_obs: list[GroundObservation],
    now_utc: datetime,
    db_path: Path = DB_PATH,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    1. Matches every ground observation station in `history_obs` to its nearest location index.
    2. Archives next 72h model predictions at those station coordinates into `mos_predictions`.
    3. Verifies both previously archived predictions AND current model runs' elapsed hours (t <= now)
       against actual `history_obs` hourly observations, updating `mos_station_bias` (14-day rolling EMA
       of both systematic bias and absolute error `ema_mae_t` for dynamic skill weighting).
    4. Projects each model's Bayesian-shrunk (day_bias_t[N], night_bias_t[N], bias_td[N], skill_mult[N])
       onto all 1,054 locations!
    """
    init_mos_tables(db_path)
    n_locs = len(locations)
    cos_tr = math.cos(math.radians(39.0))
    loc_lats = np.array([r["lat"] for r in locations], dtype=np.float64)
    loc_lons = np.array([r["lon"] for r in locations], dtype=np.float64)
    loc_elevs = np.array([r["elevation_m"] for r in locations], dtype=np.float32)

    # Collect unique stations seen in history_obs + existing DB stations
    unique_stations: dict[str, tuple[float, float, float]] = {}
    for ob in history_obs:
        unique_stations[ob.station_id] = (ob.lat, ob.lon, ob.elev_m)

    with get_connection(db_path) as conn:
        for sid, la, lo, el in conn.execute("SELECT DISTINCT station_id, lat, lon, elev_m FROM mos_station_bias").fetchall():
            if sid not in unique_stations:
                unique_stations[sid] = (float(la), float(lo), float(el))

    if not unique_stations:
        return {
            m.model_name: (
                np.zeros(n_locs, dtype=np.float32),
                np.zeros(n_locs, dtype=np.float32),
                np.zeros(n_locs, dtype=np.float32),
                np.ones(n_locs, dtype=np.float32),
            )
            for m in models_raw
        }

    # Map each station to its best matching district index (within 35 km and 300 m)
    station_to_loc: dict[str, tuple[int, float]] = {}
    for sid, (sla, slo, sel) in unique_stations.items():
        d_km = np.hypot((loc_lons - slo) * 111.32 * cos_tr, (loc_lats - sla) * 111.13)
        dh = np.abs(loc_elevs - sel)
        valid = np.where((d_km <= 35.0) & (dh <= 300.0))[0]
        if len(valid) == 0:
            continue
        best_i = int(valid[np.argmin(d_km[valid] + 0.08 * dh[valid])])
        elev_diff_st_minus_loc = float(sel - loc_elevs[best_i])
        station_to_loc[sid] = (best_i, elev_diff_st_minus_loc)

    # Index historical observations by (station_id, floored_hour_iso)
    obs_by_key: dict[tuple[str, str], GroundObservation] = {}
    for ob in history_obs:
        if ob.station_id not in station_to_loc:
            continue
        hr_dt = ob.obs_time_utc.replace(minute=0, second=0, microsecond=0)
        if abs((ob.obs_time_utc - hr_dt).total_seconds()) > 1800:
            hr_dt = (ob.obs_time_utc + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
        key = (ob.station_id, hr_dt.strftime("%Y-%m-%dT%H:00:00Z"))
        obs_by_key[key] = ob

    # Insert model predictions at matched stations (both elapsed hours of current cycle & next 72h!)
    pred_rows: list[tuple[str, str, str, float, float]] = []
    horizon_limit = now_utc + timedelta(hours=72)
    for mraw in models_raw:
        mname = mraw.model_name
        ds = downscaled_per_model[mname]
        for si, vdt in enumerate(mraw.valid_times_utc):
            if vdt > horizon_limit:
                break
            hr_iso = vdt.strftime("%Y-%m-%dT%H:00:00Z")
            t_arr = ds["t2m_c"][si]
            td_arr = ds["td2m_c"][si]
            for sid, (li, dh_st) in station_to_loc.items():
                # Adjust from district elevation to exact station elevation
                pt = float(t_arr[li]) - 0.006 * dh_st
                ptd = min(pt, float(td_arr[li]) - 0.004 * dh_st)
                pred_rows.append((sid, hr_iso, mname, round(pt, 2), round(ptd, 2)))

    cutoff_old = (now_utc - timedelta(days=14)).strftime("%Y-%m-%dT%H:00:00Z")
    alpha_ema = 0.20
    verified_pairs = 0

    with get_connection(db_path) as conn:
        # Prune >14d predictions
        conn.execute("DELETE FROM mos_predictions WHERE valid_hour_utc < ?", (cutoff_old,))

        # Upsert unverified predictions (do not overwrite verified=1 rows from earlier runs)
        conn.executemany(
            """
            INSERT INTO mos_predictions (station_id, valid_hour_utc, model_name, pred_temp_c, pred_dewp_c, verified)
            VALUES (?, ?, ?, ?, ?, 0)
            ON CONFLICT(station_id, valid_hour_utc, model_name) DO UPDATE SET
                pred_temp_c = CASE WHEN mos_predictions.verified = 0 THEN excluded.pred_temp_c ELSE mos_predictions.pred_temp_c END,
                pred_dewp_c = CASE WHEN mos_predictions.verified = 0 THEN excluded.pred_dewp_c ELSE mos_predictions.pred_dewp_c END;
            """,
            pred_rows,
        )

        # Load current learned bias & MAE skill state
        bias_state: dict[tuple[str, str, int], tuple[float, float, float, int]] = {}
        needs_mae_backfill = False
        for sid, mn, is_d, bt, btd, bmae, ns in conn.execute(
            "SELECT station_id, model_name, is_day, ema_bias_t, ema_bias_td, ema_mae_t, n_samples FROM mos_station_bias"
        ).fetchall():
            f_mae = float(bmae)
            if f_mae < 0.0:
                needs_mae_backfill = True
            bias_state[(sid, mn, int(is_d))] = (float(bt), float(btd), f_mae, int(ns))

        # Fetch unverified predictions up to now_utc (or all recent predictions once if migrating ema_mae_t)
        now_iso = now_utc.strftime("%Y-%m-%dT%H:59:59Z")
        if needs_mae_backfill:
            unverified = conn.execute(
                """
                SELECT station_id, valid_hour_utc, model_name, pred_temp_c, pred_dewp_c, verified
                FROM mos_predictions
                WHERE valid_hour_utc <= ?
                ORDER BY valid_hour_utc ASC
                """,
                (now_iso,),
            ).fetchall()
        else:
            unverified = conn.execute(
                """
                SELECT station_id, valid_hour_utc, model_name, pred_temp_c, pred_dewp_c, verified
                FROM mos_predictions
                WHERE verified = 0 AND valid_hour_utc <= ?
                ORDER BY valid_hour_utc ASC
                """,
                (now_iso,),
            ).fetchall()

        done_keys: list[tuple[str, str, str]] = []
        upserts_bias: dict[tuple[str, str, int], tuple[float, float, float, float, float, float, int]] = {}

        for sid, hr_iso, mn, pt, ptd, ver_flag in unverified:
            ob = obs_by_key.get((sid, hr_iso))
            if ob is None or sid not in unique_stations:
                continue
            err_t = float(np.clip(ob.temp_c - float(pt), -8.0, 8.0))
            err_td = float(np.clip((ob.dewp_c - float(ptd)) if ob.dewp_c is not None else 0.0, -8.0, 8.0))

            vdt = datetime.strptime(hr_iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            sol = float(solar_elevation_deg(vdt, np.array([ob.lat]), np.array([ob.lon]))[0])
            is_d = 1 if sol >= 0.0 else 0

            bkey = (sid, mn, is_d)
            was_verified = int(ver_flag) == 1
            if bkey in bias_state:
                old_t, old_td, old_mae, ns = bias_state[bkey]
                shrunk_old_t = old_t * (ns / (ns + 3.0))
                eff_abs_err = float(np.clip(0.55 * abs(err_t - shrunk_old_t) + 0.45 * abs(err_t), 0.15, 6.0))
                if was_verified:
                    # Only backfill missing ema_mae_t without double-counting bias or n_samples
                    new_ns = ns
                    new_t = old_t
                    new_td = old_td
                    new_mae = eff_abs_err if old_mae < 0.0 else (1.0 - alpha_ema) * old_mae + alpha_ema * eff_abs_err
                else:
                    new_ns = min(ns + 1, 140)
                    new_t = (1.0 - alpha_ema) * old_t + alpha_ema * err_t
                    new_td = (1.0 - alpha_ema) * old_td + alpha_ema * err_td if ob.dewp_c is not None else old_td
                    new_mae = eff_abs_err if old_mae < 0.0 else (1.0 - alpha_ema) * old_mae + alpha_ema * eff_abs_err
            else:
                new_ns = 1
                new_t = err_t
                new_td = err_td
                new_mae = float(np.clip(abs(err_t), 0.25, 6.0))

            bias_state[bkey] = (new_t, new_td, new_mae, new_ns)
            sla, slo, sel = unique_stations[sid]
            upserts_bias[bkey] = (sla, slo, sel, new_t, new_td, new_mae, new_ns)
            if not was_verified:
                done_keys.append((sid, hr_iso, mn))
                verified_pairs += 1

        if done_keys:
            conn.executemany(
                "UPDATE mos_predictions SET verified = 1 WHERE station_id = ? AND valid_hour_utc = ? AND model_name = ?",
                done_keys,
            )
        if upserts_bias:
            now_str = now_utc.isoformat()
            conn.executemany(
                """
                INSERT INTO mos_station_bias
                    (station_id, model_name, is_day, lat, lon, elev_m, ema_bias_t, ema_bias_td, ema_mae_t, n_samples, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_id, model_name, is_day) DO UPDATE SET
                    ema_bias_t = excluded.ema_bias_t,
                    ema_bias_td = excluded.ema_bias_td,
                    ema_mae_t = excluded.ema_mae_t,
                    n_samples = excluded.n_samples,
                    updated_utc = excluded.updated_utc;
                """,
                [
                    (sid, mn, is_d, sla, slo, sel, bt, btd, bmae, ns, now_str)
                    for (sid, mn, is_d), (sla, slo, sel, bt, btd, bmae, ns) in upserts_bias.items()
                ],
            )
        conn.commit()

        # Reload full learned bias & MAE rows for spatial projection
        all_bias_rows = conn.execute(
            "SELECT station_id, model_name, is_day, lat, lon, elev_m, ema_bias_t, ema_bias_td, ema_mae_t, n_samples FROM mos_station_bias"
        ).fetchall()

    logger.info("MOS learning verified %d new forecast-observation pairs (%d learned bias entries total).", verified_pairs, len(all_bias_rows))

    # Project learned Bayesian-shrunk biases AND inverse-error skill multipliers onto all 1,054 locations per model
    ref_mae = 1.15
    out_biases: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for mraw in models_raw:
        mn = mraw.model_name
        day_b = np.zeros(n_locs, dtype=np.float32)
        night_b = np.zeros(n_locs, dtype=np.float32)
        td_b = np.zeros(n_locs, dtype=np.float32)
        log_skill_accum = np.zeros(n_locs, dtype=np.float32)
        skill_regimes_seen = 0

        for regime_val, target_arr in ((1, day_b), (0, night_b)):
            rows_m = [r for r in all_bias_rows if r[1] == mn and int(r[2]) == regime_val]
            if not rows_m:
                continue
            s_lats = np.array([float(r[3]) for r in rows_m], dtype=np.float64)
            s_lons = np.array([float(r[4]) for r in rows_m], dtype=np.float64)
            s_elev = np.array([float(r[5]) for r in rows_m], dtype=np.float32)
            # Bayesian shrinkage n / (n + 3.0) prevents single noisy observation from over-shifting
            s_ns = np.array([float(r[9]) for r in rows_m], dtype=np.float32)
            shrink = s_ns / (s_ns + 3.0)
            s_bt = np.clip(np.array([float(r[6]) for r in rows_m], dtype=np.float32) * shrink, -3.2, 3.2)
            s_btd = np.clip(np.array([float(r[7]) for r in rows_m], dtype=np.float32) * shrink, -3.2, 3.2)

            # Inverse-error skill score per station (Bayesian-shrunk toward ref_mae = 1.15°C)
            raw_mae = np.array([float(r[8]) if float(r[8]) > 0.0 else ref_mae for r in rows_m], dtype=np.float32)
            shrink_mae = s_ns / (s_ns + 5.0)
            eff_mae = (1.0 - shrink_mae) * ref_mae + shrink_mae * raw_mae
            st_skill = np.clip((ref_mae / np.maximum(eff_mae, 0.45)) ** 1.75, 0.38, 2.85)
            st_log_skill = np.log(st_skill)

            dx = (loc_lons[:, None] - s_lons[None, :]) * 111.32 * cos_tr
            dy = (loc_lats[:, None] - s_lats[None, :]) * 111.13
            dist = np.hypot(dx, dy)
            adh = np.abs(loc_elevs[:, None] - s_elev[None, :])

            gate = (dist <= 95.0) & (adh <= 330.0)
            elev_sim = np.exp(-adh / 145.0)
            w = np.where(gate, (1.0 / (16.0 + dist ** 2.2)) * elev_sim, 0.0)
            ws = w.sum(axis=1)
            conf = np.clip(np.max(np.where(gate, np.exp(-dist / 58.0) * elev_sim, 0.0), axis=1), 0.0, 1.0)
            proj_t = np.where(ws > 1e-6, (np.sum(w * s_bt[None, :], axis=1) / np.maximum(ws, 1e-6)) * conf, 0.0)
            target_arr[:] = np.clip(proj_t, -3.2, 3.2).astype(np.float32)

            proj_log_sk = np.where(ws > 1e-6, (np.sum(w * st_log_skill[None, :], axis=1) / np.maximum(ws, 1e-6)) * conf, 0.0)
            log_skill_accum += proj_log_sk.astype(np.float32)
            skill_regimes_seen += 1

            if regime_val == 0:
                proj_td = np.where(ws > 1e-6, (np.sum(w * s_btd[None, :], axis=1) / np.maximum(ws, 1e-6)) * conf, 0.0)
                td_b[:] = np.clip(proj_td, -3.2, 3.2).astype(np.float32)

        # If only one diurnal regime (e.g. night) has been observed so far on Day 1, gently share 35% of airmass bias with day
        day_b = np.where((np.abs(day_b) < 0.05) & (np.abs(night_b) > 0.1), night_b * 0.35, day_b)
        night_b = np.where((np.abs(night_b) < 0.05) & (np.abs(day_b) > 0.1), day_b * 0.35, night_b)
        skill_mult = np.exp(log_skill_accum / max(skill_regimes_seen, 1)).astype(np.float32) if skill_regimes_seen > 0 else np.ones(n_locs, dtype=np.float32)
        skill_mult = np.clip(skill_mult, 0.38, 2.85)
        out_biases[mn] = (day_b, night_b, td_b, skill_mult)

    return out_biases
