"""
Asynchronous raw GRIB2 fetchers for 4 official global/regional NWP & AI centers +
2 official ground-truth networks (ICAO METAR + WMO 17xxx MGM Land SYNOP):
  1. ECMWF IFS Operational (0.1° HRES 0..72h + 0.25° IFS up to 240h / 10 days)
  2. ECMWF AIFS Operational (0.25° AI Forecasting System, 0..240h / 10 days)
  3. DWD ICON-EU Native ~6.5 km Regional Grid (1-hourly 0..36h, 3h 39..78h, 6h 84..120h)
  4. NOAA GFS 0.25° Turkey Bounding-Box GRIB2 Subset (0..240h / 10 days)
  5. Live Ground Truth: ICAO Airport METARs (LT*) + WMO Block 17xxx Turkish MGM SYNOPs
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
import math
from pathlib import Path
import re
from typing import Callable

import eccodes
import httpx
import numpy as np

from .decoder import IconEuInterpolatorTR, RegularGridInterpolatorTR, split_grib_messages
from .models import GroundObservation, ModelForecastRaw

logger = logging.getLogger("hava_durumu.fetchers")
G0 = 9.80665

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
WMO_STATIONS_PATH = DATA_DIR / "wmo_turkey_stations.json"

# Forecast lead-hour schedules
ECMWF_LEADS = list(range(0, 147, 3)) + list(range(150, 246, 6))                 # 65 steps (3h 0..144h + 6h 150..240h, full 0.1° HRES!)
AIFS_LEADS = list(range(0, 246, 6))                                            # 41 steps (0..240h)
ICONEU_LEADS = list(range(0, 37, 1)) + list(range(39, 81, 3)) + list(range(84, 126, 6))  # 58 steps (1h 0..36h!)
GFS_LEADS = list(range(0, 123, 3)) + list(range(126, 246, 6))                  # 61 steps (0..240h)


def _rh_from_specific_humidity(q_kgkg: np.ndarray, t_c: np.ndarray, p_hpa: float) -> np.ndarray:
    """Converts specific humidity q (kg/kg) at pressure p_hpa and temperature t_c into RH (%)."""
    q = np.maximum(q_kgkg, 1e-7)
    e_hpa = (q * p_hpa) / (0.622 + 0.378 * q)
    es_hpa = 6.112 * np.exp((17.67 * t_c) / np.maximum(t_c + 243.5, 1.0))
    return np.clip((e_hpa / np.maximum(es_hpa, 1e-6)) * 100.0, 2.0, 100.0)


async def _get_bytes_retry(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str] | None = None,
    retries: int = 3,
    allow_404: bool = False,
) -> bytes | None:
    for attempt in range(retries):
        try:
            r = await client.get(url, headers=headers)
            if r.status_code == 404 and allow_404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(1.2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.content
        except Exception as exc:
            if attempt == retries - 1:
                if allow_404:
                    logger.debug("Optional GRIB slice unavailable (%s): %s", url, exc)
                    return None
                raise
            await asyncio.sleep(0.8 * (attempt + 1))
    return None


def _get_step_range_hours(gid: int) -> tuple[int, int]:
    """Reads (startStep, endStep) in integer hours regardless of native stepUnits ('m' vs 'h')."""
    try:
        eccodes.codes_set(gid, "stepUnits", 1)
        return int(eccodes.codes_get_long(gid, "startStep")), int(eccodes.codes_get_long(gid, "endStep"))
    except Exception:
        def _parse_s(val: str) -> int:
            s = str(val).strip().lower()
            if s.endswith("m"):
                return int(float(s[:-1]) // 60)
            if s.endswith("h"):
                return int(float(s[:-1]))
            return int(float(s))
        return _parse_s(eccodes.codes_get(gid, "startStep")), _parse_s(eccodes.codes_get(gid, "endStep"))


def _deaccumulate_precip(
    cum_vals: list[tuple[int, int, np.ndarray]],
    lead_hours: list[int],
    n_locs: int,
) -> tuple[np.ndarray, np.ndarray]:
    s_count = len(lead_hours)
    precip = np.zeros((s_count, n_locs), dtype=np.float32)
    intervals = np.zeros(s_count, dtype=np.float32)

    prev_start = -1
    prev_end = 0
    prev_arr = np.zeros(n_locs, dtype=np.float64)

    for i, (st, en, arr) in enumerate(cum_vals):
        lh = lead_hours[i]
        if i == 0 or lh == 0:
            precip[i] = 0.0
            intervals[i] = 0.0
            prev_start, prev_end, prev_arr = st, en, arr
            continue

        dt = float(lh - lead_hours[i - 1])
        intervals[i] = dt
        if st == lead_hours[i - 1] and en == lh:
            p_step = np.maximum(0.0, arr)
        elif st == prev_start and en > prev_end:
            p_step = np.maximum(0.0, arr - prev_arr)
        elif en > st >= 0:
            scale = dt / max(float(en - st), 1.0)
            p_step = np.maximum(0.0, arr * scale)
        else:
            p_step = np.maximum(0.0, arr)

        precip[i] = np.nan_to_num(p_step, nan=0.0).astype(np.float32)
        prev_start, prev_end, prev_arr = st, en, arr

    return precip, intervals


def _fill_3h_knots_linear(arr: np.ndarray, leads: list[int], knot_indices: list[int]) -> None:
    """Fills intermediate 1-hourly slots in-place by linear interpolation between 3h synoptic knots."""
    knot_leads = np.array([leads[k] for k in knot_indices], dtype=np.float64)
    knot_vals = arr[knot_indices]  # (K, N)
    for si, lh in enumerate(leads):
        if si in knot_indices:
            continue
        hi = int(np.clip(np.searchsorted(knot_leads, lh, side="right"), 1, len(knot_leads) - 1))
        lo = hi - 1
        alpha = float((lh - knot_leads[lo]) / max(knot_leads[hi] - knot_leads[lo], 1.0))
        arr[si] = (1.0 - alpha) * knot_vals[lo] + alpha * knot_vals[hi]


# ---------------------------------------------------------------------------
# 1. ECMWF IFS FETCHER (6-Hourly 00Z/06Z/12Z/18Z + Full 0.1° HRES 0..240h!)
# ---------------------------------------------------------------------------
async def _find_latest_ecmwf_long_run(client: httpx.AsyncClient, before_dt: datetime) -> tuple[str, int, datetime]:
    """Finds the latest complete 00Z/12Z long-range (240h+) ECMWF IFS run at or before `before_dt`."""
    base_hr = (before_dt.hour // 12) * 12
    cand = before_dt.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for _ in range(5):
        ymd = cand.strftime("%Y%m%d")
        hh = cand.hour
        test_url = f"https://data.ecmwf.int/forecasts/{ymd}/{hh:02d}z/ifs/0p25/oper/{ymd}{hh:02d}0000-246h-oper-fc.index"
        r = await client.head(test_url)
        if r.status_code == 200:
            return ymd, hh, cand
        cand -= timedelta(hours=12)
    raise RuntimeError("No complete ECMWF IFS 00Z/12Z long-range run found.")


async def discover_latest_ecmwf_run(client: httpx.AsyncClient) -> tuple[str, int, datetime]:
    """Discovers the freshest complete 6-hourly ECMWF IFS cycle (00Z/12Z 240h or 06Z/18Z 144h + 00Z/12Z tail)."""
    now_utc = datetime.now(timezone.utc)
    base_hr = (now_utc.hour // 6) * 6
    cand = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for _ in range(8):
        ymd = cand.strftime("%Y%m%d")
        hh = cand.hour
        req_max = 240 if hh in (0, 12) else 144
        test_url = f"https://data.ecmwf.int/forecasts/{ymd}/{hh:02d}z/ifs/0p25/oper/{ymd}{hh:02d}0000-{req_max}h-oper-fc.index"
        r = await client.head(test_url)
        if r.status_code == 200:
            return ymd, hh, cand
        cand -= timedelta(hours=6)
    raise RuntimeError("No complete ECMWF IFS run found.")


async def fetch_ecmwf_ifs(
    interp: RegularGridInterpolatorTR,
    progress_cb: Callable[[str], None] | None = None,
) -> ModelForecastRaw:
    n_locs = interp.n_targets
    s_count = len(ECMWF_LEADS)

    limits = httpx.Limits(max_connections=22, max_keepalive_connections=18)
    async with httpx.AsyncClient(timeout=35.0, limits=limits, follow_redirects=True) as client:
        ymd, hh, run_dt = await discover_latest_ecmwf_run(client)
        stamp = f"{ymd}{hh:02d}0000"
        base_0p1 = f"https://data.ecmwf.int/forecasts/{ymd}/{hh:02d}z/ifs/0p1/oper"
        base_0p25 = f"https://data.ecmwf.int/forecasts/{ymd}/{hh:02d}z/ifs/0p25/oper"

        # If freshest run is 06Z or 18Z (0..144h), stitch Days 7-10 (150..240h) seamlessly from preceding 00Z/12Z run
        is_short_cycle = hh in (6, 18)
        if is_short_cycle:
            t_ymd, t_hh, t_dt = await _find_latest_ecmwf_long_run(client, run_dt - timedelta(hours=1))
            tail_delta_h = int(round((run_dt - t_dt).total_seconds() / 3600.0))
            tail_stamp = f"{t_ymd}{t_hh:02d}0000"
            tail_base_0p1 = f"https://data.ecmwf.int/forecasts/{t_ymd}/{t_hh:02d}z/ifs/0p1/oper"
            tail_base_0p25 = f"https://data.ecmwf.int/forecasts/{t_ymd}/{t_hh:02d}z/ifs/0p25/oper"
            logger.info("ECMWF IFS hybrid run selected: %s %02dz (0..144h) + %s %02dz tail (150..240h)", ymd, hh, t_ymd, t_hh)
        else:
            tail_delta_h = 0
            tail_stamp = stamp
            tail_base_0p1 = base_0p1
            tail_base_0p25 = base_0p25
            logger.info("ECMWF IFS full 240h run selected: %s %02dz", ymd, hh)

        if progress_cb:
            progress_cb(f"ECMWF IFS 0.1° HRES ({ymd} {hh:02d}Z) katman indeksleri okunuyor...")

        sem = asyncio.Semaphore(16)

        async def fetch_slice(grib_url: str, entry: dict) -> bytes:
            off = int(entry["_offset"])
            end = off + int(entry["_length"]) - 1
            async with sem:
                data = await _get_bytes_retry(client, grib_url, headers={"Range": f"bytes={off}-{end}"})
                assert data is not None
                return data

        async def get_index_lines(idx_url: str) -> list[dict]:
            async with sem:
                raw = await _get_bytes_retry(client, idx_url)
                assert raw is not None
                return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]

        def find_ent(entries: list[dict], param: str, levtype: str = "sfc", level: str | None = None) -> dict | None:
            for e in entries:
                if e.get("param") == param and e.get("levtype") == levtype:
                    if level is None or str(e.get("levelist")) == str(level):
                        return e
            return None

        idx0_0p1 = await get_index_lines(f"{base_0p1}/{stamp}-0h-oper-fc-sfc.index")
        idx0_0p25 = await get_index_lines(f"{base_0p25}/{stamp}-0h-oper-fc.index")

        z_0p1_raw, lsm_0p1_raw, z_0p25_raw, lsm_0p25_raw = await asyncio.gather(
            fetch_slice(f"{base_0p1}/{stamp}-0h-oper-fc-sfc.grib2", find_ent(idx0_0p1, "z", "sfc")),
            fetch_slice(f"{base_0p1}/{stamp}-0h-oper-fc-sfc.grib2", find_ent(idx0_0p1, "lsm", "sfc")),
            fetch_slice(f"{base_0p25}/{stamp}-0h-oper-fc.grib2", find_ent(idx0_0p25, "z", "sfc")),
            fetch_slice(f"{base_0p25}/{stamp}-0h-oper-fc.grib2", find_ent(idx0_0p25, "lsm", "sfc")),
        )

        gid_l1 = eccodes.codes_new_from_message(lsm_0p1_raw)
        _, _, lsm_sub_0p1 = interp.extract_subgrid(gid_l1)
        eccodes.codes_release(gid_l1)

        gid_l25 = eccodes.codes_new_from_message(lsm_0p25_raw)
        _, _, lsm_sub_0p25 = interp.extract_subgrid(gid_l25)
        eccodes.codes_release(gid_l25)

        gid_z25 = eccodes.codes_new_from_message(z_0p25_raw)
        _, _, z_sub_0p25 = interp.extract_subgrid(gid_z25)
        eccodes.codes_release(gid_z25)
        elev_sub_0p25 = z_sub_0p25 / G0

        elev_0p1 = np.maximum(0.0, interp.interpolate(z_0p1_raw, lsm_sub=lsm_sub_0p1, cache_key="ec0p1_land") / G0)
        elev_0p25 = np.maximum(0.0, interp.interpolate(z_0p25_raw, lsm_sub=lsm_sub_0p25, cache_key="ec0p25_land") / G0)

        model_elev_m = np.zeros((s_count, n_locs), dtype=np.float32)
        t2m_c = np.zeros((s_count, n_locs), dtype=np.float32)
        tmin_step_c = np.zeros((s_count, n_locs), dtype=np.float32)
        tmax_step_c = np.zeros((s_count, n_locs), dtype=np.float32)
        td2m_c = np.zeros((s_count, n_locs), dtype=np.float32)
        u10_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        v10_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        gust_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_low_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_mid_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_high_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        snow_depth_m = np.zeros((s_count, n_locs), dtype=np.float32)
        sst_c = np.full((s_count, n_locs), 13.0, dtype=np.float32)
        mslp_hpa = np.full((s_count, n_locs), 1013.25, dtype=np.float32)
        cape_jkg = np.zeros((s_count, n_locs), dtype=np.float32)
        ptype_code = np.zeros((s_count, n_locs), dtype=np.float32)

        t925_c = np.zeros((s_count, n_locs), dtype=np.float32)
        rh925_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        gh925_m = np.zeros((s_count, n_locs), dtype=np.float32)
        t850_c = np.zeros((s_count, n_locs), dtype=np.float32)
        t700_c = np.zeros((s_count, n_locs), dtype=np.float32)
        rh850_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        gh850_m = np.zeros((s_count, n_locs), dtype=np.float32)
        gh700_m = np.zeros((s_count, n_locs), dtype=np.float32)
        u850_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        v850_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        tp_tuples: list[tuple[int, int, np.ndarray]] = [(0, 0, np.zeros(n_locs))] * s_count

        # If stitching a 06Z/18Z run with a 00Z/12Z tail (lh >= 150), pre-fetch tail cumulative tp across [144+delta .. 240+delta]
        tail_cum_tp: dict[int, np.ndarray] = {}
        if is_short_cycle:
            tail_tp_hours = [144 + tail_delta_h] + [lh + tail_delta_h for lh in ECMWF_LEADS if lh > 144]

            async def _fetch_tail_tp(tlh: int) -> None:
                t_idx_sfc = await get_index_lines(f"{tail_base_0p1}/{tail_stamp}-{tlh}h-oper-fc-sfc.index")
                tp_e = find_ent(t_idx_sfc, "tp", "sfc")
                if tp_e is not None and int(tp_e["_length"]) > 300:
                    raw_tp = await fetch_slice(f"{tail_base_0p1}/{tail_stamp}-{tlh}h-oper-fc-sfc.grib2", tp_e)
                    tail_cum_tp[tlh] = interp.interpolate(raw_tp, lsm_sub=lsm_sub_0p1, cache_key="ec0p1_land") * 1000.0
                else:
                    tail_cum_tp[tlh] = np.zeros(n_locs)

            await asyncio.gather(*(_fetch_tail_tp(tlh) for tlh in tail_tp_hours))

        done_steps = 0

        async def process_step(si: int, lh: int):
            nonlocal done_steps
            in_tail = is_short_cycle and (lh > 144)
            eff_lh = (lh + tail_delta_h) if in_tail else lh
            cur_stamp = tail_stamp if in_tail else stamp
            cur_b01 = tail_base_0p1 if in_tail else base_0p1
            cur_b25 = tail_base_0p25 if in_tail else base_0p25

            # Full 0.1° (~9 km) HRES surface fields across ALL 0..240h!
            idx_25, idx_sfc = await asyncio.gather(
                get_index_lines(f"{cur_b25}/{cur_stamp}-{eff_lh}h-oper-fc.index"),
                get_index_lines(f"{cur_b01}/{cur_stamp}-{eff_lh}h-oper-fc-sfc.index"),
            )
            grib_25_url = f"{cur_b25}/{cur_stamp}-{eff_lh}h-oper-fc.grib2"
            sfc_url = f"{cur_b01}/{cur_stamp}-{eff_lh}h-oper-fc-sfc.grib2"
            lsm_sfc = lsm_sub_0p1
            ckey_sfc = "ec0p1_land"
            model_elev_m[si] = elev_0p1

            mn_ent = find_ent(idx_sfc, "mn2t3", "sfc") or find_ent(idx_sfc, "mn2t6", "sfc") or find_ent(idx_25, "mn2t3", "sfc") or find_ent(idx_25, "mn2t6", "sfc")
            mx_ent = find_ent(idx_sfc, "mx2t3", "sfc") or find_ent(idx_sfc, "mx2t6", "sfc") or find_ent(idx_25, "mx2t3", "sfc") or find_ent(idx_25, "mx2t6", "sfc")
            mn_in_sfc = mn_ent in idx_sfc if mn_ent else False
            mx_in_sfc = mx_ent in idx_sfc if mx_ent else False

            want_sfc = {
                "2t": find_ent(idx_sfc, "2t", "sfc"),
                "2d": find_ent(idx_sfc, "2d", "sfc"),
                "10u": find_ent(idx_sfc, "10u", "sfc"),
                "10v": find_ent(idx_sfc, "10v", "sfc"),
                "tp": find_ent(idx_sfc, "tp", "sfc"),
                "tcc": find_ent(idx_sfc, "tcc", "sfc"),
                "ptype": find_ent(idx_sfc, "ptype", "sfc"),
            }
            if mn_ent and mn_in_sfc:
                want_sfc["mn2t"] = mn_ent
            if mx_ent and mx_in_sfc:
                want_sfc["mx2t"] = mx_ent

            gust_ent = find_ent(idx_25, "10fg", "sfc") or find_ent(idx_25, "10fg3", "sfc") or find_ent(idx_25, "10fg6", "sfc")
            want_25 = {
                "lcc": find_ent(idx_25, "lcc", "sfc"),
                "mcc": find_ent(idx_25, "mcc", "sfc"),
                "hcc": find_ent(idx_25, "hcc", "sfc"),
                "sd": find_ent(idx_25, "sd", "sfc"),
                "skt": find_ent(idx_25, "skt", "sfc"),
                "msl": find_ent(idx_25, "msl", "sfc"),
                "mucape": find_ent(idx_25, "mucape", "sfc"),
                "gust": gust_ent,
                "t925": find_ent(idx_25, "t", "pl", "925"),
                "r925": find_ent(idx_25, "r", "pl", "925"),
                "gh925": find_ent(idx_25, "gh", "pl", "925"),
                "t850": find_ent(idx_25, "t", "pl", "850"),
                "t700": find_ent(idx_25, "t", "pl", "700"),
                "r850": find_ent(idx_25, "r", "pl", "850"),
                "gh850": find_ent(idx_25, "gh", "pl", "850"),
                "gh700": find_ent(idx_25, "gh", "pl", "700"),
                "u850": find_ent(idx_25, "u", "pl", "850"),
                "v850": find_ent(idx_25, "v", "pl", "850"),
            }
            if mn_ent and not mn_in_sfc:
                want_25["mn2t"] = mn_ent
            if mx_ent and not mx_in_sfc:
                want_25["mx2t"] = mx_ent

            tasks_map: dict[str, asyncio.Task] = {}
            for k, ent in want_sfc.items():
                if ent is not None and int(ent["_length"]) > 300:
                    tasks_map[k] = asyncio.create_task(fetch_slice(sfc_url, ent))
            for k, ent in want_25.items():
                if ent is not None and int(ent["_length"]) > 300:
                    tasks_map[k] = asyncio.create_task(fetch_slice(grib_25_url, ent))

            fetched: dict[str, bytes] = {k: await tsk for k, tsk in tasks_map.items()}

            t2m_c[si] = interp.interpolate(fetched["2t"], lsm_sub=lsm_sfc, cache_key=ckey_sfc) - 273.15
            td2m_c[si] = interp.interpolate(fetched["2d"], lsm_sub=lsm_sfc, cache_key=ckey_sfc) - 273.15
            u10_ms[si] = interp.interpolate(fetched["10u"], lsm_sub=lsm_sfc, cache_key=ckey_sfc)
            v10_ms[si] = interp.interpolate(fetched["10v"], lsm_sub=lsm_sfc, cache_key=ckey_sfc)

            if "mn2t" in fetched:
                lsm_m = lsm_sfc if mn_in_sfc else lsm_sub_0p25
                ck_m = ckey_sfc if mn_in_sfc else "ec0p25_land"
                tmin_step_c[si] = np.minimum(t2m_c[si], interp.interpolate(fetched["mn2t"], lsm_sub=lsm_m, cache_key=ck_m) - 273.15)
            else:
                tmin_step_c[si] = t2m_c[si]

            if "mx2t" in fetched:
                lsm_x = lsm_sfc if mx_in_sfc else lsm_sub_0p25
                ck_x = ckey_sfc if mx_in_sfc else "ec0p25_land"
                tmax_step_c[si] = np.maximum(t2m_c[si], interp.interpolate(fetched["mx2t"], lsm_sub=lsm_x, cache_key=ck_x) - 273.15)
            else:
                tmax_step_c[si] = t2m_c[si]

            if "tcc" in fetched:
                cloud_pct[si] = np.clip(interp.interpolate(fetched["tcc"], lsm_sub=lsm_sfc, cache_key=ckey_sfc) * 100.0, 0.0, 100.0)
            if "lcc" in fetched:
                cloud_low_pct[si] = np.clip(interp.interpolate(fetched["lcc"], lsm_sub=lsm_sub_0p25, cache_key="ec0p25_land") * 100.0, 0.0, 100.0)
            if "mcc" in fetched:
                cloud_mid_pct[si] = np.clip(interp.interpolate(fetched["mcc"], lsm_sub=lsm_sub_0p25, cache_key="ec0p25_land") * 100.0, 0.0, 100.0)
            if "hcc" in fetched:
                cloud_high_pct[si] = np.clip(interp.interpolate(fetched["hcc"], lsm_sub=lsm_sub_0p25, cache_key="ec0p25_land") * 100.0, 0.0, 100.0)

            if "sd" in fetched:
                snow_depth_m[si] = np.maximum(0.0, np.nan_to_num(interp.interpolate(fetched["sd"], lsm_sub=lsm_sub_0p25, cache_key="ec0p25_land"), nan=0.0) * 5.0)
            if "skt" in fetched:
                sst_c[si] = interp.interpolate_nearest_sea(
                    fetched["skt"], lsm_sub=lsm_sub_0p25, elev_sub=elev_sub_0p25, cache_key="ec0p25_sea"
                ) - 273.15

            if "ptype" in fetched:
                ptype_code[si] = interp.interpolate(fetched["ptype"], lsm_sub=lsm_sfc, cache_key=ckey_sfc, categorical=True)
            if in_tail:
                prev_lh_step = ECMWF_LEADS[si - 1]
                prev_tlh = prev_lh_step + tail_delta_h
                step_tp = np.maximum(0.0, tail_cum_tp.get(eff_lh, np.zeros(n_locs)) - tail_cum_tp.get(prev_tlh, np.zeros(n_locs)))
                tp_tuples[si] = (prev_lh_step, lh, step_tp)
            elif "tp" in fetched:
                gid_tp = eccodes.codes_new_from_message(fetched["tp"])
                st_step, en_step = _get_step_range_hours(gid_tp)
                eccodes.codes_release(gid_tp)
                tp_mm = interp.interpolate(fetched["tp"], lsm_sub=lsm_sfc, cache_key=ckey_sfc) * 1000.0
                tp_tuples[si] = (st_step, en_step, tp_mm)
            else:
                tp_tuples[si] = (0, lh, np.zeros(n_locs))

            if "msl" in fetched:
                mslp_hpa[si] = interp.interpolate(fetched["msl"], lsm_sub=lsm_sub_0p25, cache_key="ec0p25_land") / 100.0
            if "mucape" in fetched:
                cape_jkg[si] = np.maximum(0.0, interp.interpolate(fetched["mucape"], lsm_sub=lsm_sub_0p25, cache_key="ec0p25_land"))
            if "gust" in fetched:
                gust_ms[si] = interp.interpolate(fetched["gust"], lsm_sub=lsm_sub_0p25, cache_key="ec0p25_land")
            else:
                gust_ms[si] = np.hypot(u10_ms[si], v10_ms[si]) * 1.3

            t925_c[si] = interp.interpolate(fetched["t925"], cache_key="ec0p25_free") - 273.15
            rh925_pct[si] = np.clip(interp.interpolate(fetched["r925"], cache_key="ec0p25_free"), 0.0, 100.0)
            gh925_m[si] = interp.interpolate(fetched["gh925"], cache_key="ec0p25_free")
            t850_c[si] = interp.interpolate(fetched["t850"], cache_key="ec0p25_free") - 273.15
            t700_c[si] = interp.interpolate(fetched["t700"], cache_key="ec0p25_free") - 273.15
            rh850_pct[si] = np.clip(interp.interpolate(fetched["r850"], cache_key="ec0p25_free"), 0.0, 100.0)
            gh850_m[si] = interp.interpolate(fetched["gh850"], cache_key="ec0p25_free")
            gh700_m[si] = interp.interpolate(fetched["gh700"], cache_key="ec0p25_free")
            u850_ms[si] = interp.interpolate(fetched["u850"], cache_key="ec0p25_free")
            v850_ms[si] = interp.interpolate(fetched["v850"], cache_key="ec0p25_free")

            done_steps += 1
            if progress_cb and done_steps % 10 == 0:
                progress_cb(f"ECMWF IFS ham GRIB2 indiriliyor ({done_steps}/{s_count} adım)...")

        batch_sz = 8
        for b in range(0, s_count, batch_sz):
            await asyncio.gather(*(process_step(si, ECMWF_LEADS[si]) for si in range(b, min(b + batch_sz, s_count))))

        precip_mm, step_interval_h = _deaccumulate_precip(tp_tuples, ECMWF_LEADS, n_locs)
        valid_times = [run_dt + timedelta(hours=lh) for lh in ECMWF_LEADS]

        return ModelForecastRaw(
            model_name="ecmwf",
            run_time_utc=run_dt,
            valid_times_utc=valid_times,
            lead_hours=np.array(ECMWF_LEADS, dtype=np.int32),
            step_interval_h=step_interval_h,
            model_elev_m=model_elev_m,
            t2m_c=t2m_c,
            tmin_step_c=tmin_step_c,
            tmax_step_c=tmax_step_c,
            td2m_c=td2m_c,
            u10_ms=u10_ms,
            v10_ms=v10_ms,
            gust_ms=gust_ms,
            precip_mm=precip_mm,
            cloud_pct=cloud_pct,
            cloud_low_pct=cloud_low_pct,
            cloud_mid_pct=cloud_mid_pct,
            cloud_high_pct=cloud_high_pct,
            snow_depth_m=snow_depth_m,
            sst_c=sst_c,
            mslp_hpa=mslp_hpa,
            cape_jkg=cape_jkg,
            ptype_code=ptype_code,
            t925_c=t925_c,
            rh925_pct=rh925_pct,
            gh925_m=gh925_m,
            t850_c=t850_c,
            t700_c=t700_c,
            rh850_pct=rh850_pct,
            gh850_m=gh850_m,
            gh700_m=gh700_m,
            u850_ms=u850_ms,
            v850_ms=v850_ms,
        )


# ---------------------------------------------------------------------------
# 2. ECMWF AIFS FETCHER (0.25° AI Forecasting System, 0..240h)
# ---------------------------------------------------------------------------
async def discover_latest_aifs_run(client: httpx.AsyncClient) -> tuple[str, int, datetime]:
    now_utc = datetime.now(timezone.utc)
    base_hr = (now_utc.hour // 6) * 6
    cand = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for _ in range(8):
        ymd = cand.strftime("%Y%m%d")
        hh = cand.hour
        test_url = f"https://data.ecmwf.int/forecasts/{ymd}/{hh:02d}z/aifs-single/0p25/oper/{ymd}{hh:02d}0000-240h-oper-fc.index"
        r = await client.head(test_url)
        if r.status_code == 200:
            return ymd, hh, cand
        cand -= timedelta(hours=6)
    raise RuntimeError("No complete ECMWF AIFS 240h run found.")


async def fetch_ecmwf_aifs(
    interp: RegularGridInterpolatorTR,
    progress_cb: Callable[[str], None] | None = None,
) -> ModelForecastRaw:
    n_locs = interp.n_targets
    s_count = len(AIFS_LEADS)

    limits = httpx.Limits(max_connections=20, max_keepalive_connections=16)
    async with httpx.AsyncClient(timeout=35.0, limits=limits, follow_redirects=True) as client:
        ymd, hh, run_dt = await discover_latest_aifs_run(client)
        stamp = f"{ymd}{hh:02d}0000"
        base_url = f"https://data.ecmwf.int/forecasts/{ymd}/{hh:02d}z/aifs-single/0p25/oper"
        logger.info("ECMWF AIFS (AI) run selected: %s %02dz", ymd, hh)
        if progress_cb:
            progress_cb(f"ECMWF AIFS Yapay Zeka ({ymd} {hh:02d}Z) ham GRIB2 indiriliyor...")

        sem = asyncio.Semaphore(16)

        async def fetch_slice(grib_url: str, entry: dict) -> bytes:
            off = int(entry["_offset"])
            end = off + int(entry["_length"]) - 1
            async with sem:
                data = await _get_bytes_retry(client, grib_url, headers={"Range": f"bytes={off}-{end}"})
                assert data is not None
                return data

        async def get_index_lines(idx_url: str) -> list[dict]:
            async with sem:
                raw = await _get_bytes_retry(client, idx_url)
                assert raw is not None
                return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]

        def find_ent(entries: list[dict], param: str, levtype: str = "sfc", level: str | None = None) -> dict | None:
            for e in entries:
                if e.get("param") == param and e.get("levtype") == levtype:
                    if level is None or str(e.get("levelist")) == str(level):
                        return e
            return None

        idx0 = await get_index_lines(f"{base_url}/{stamp}-0h-oper-fc.index")
        z_raw, lsm_raw = await asyncio.gather(
            fetch_slice(f"{base_url}/{stamp}-0h-oper-fc.grib2", find_ent(idx0, "z", "sfc")),
            fetch_slice(f"{base_url}/{stamp}-0h-oper-fc.grib2", find_ent(idx0, "lsm", "sfc")),
        )
        gid_l = eccodes.codes_new_from_message(lsm_raw)
        _, _, lsm_sub = interp.extract_subgrid(gid_l)
        eccodes.codes_release(gid_l)

        gid_za = eccodes.codes_new_from_message(z_raw)
        _, _, z_sub_aifs = interp.extract_subgrid(gid_za)
        eccodes.codes_release(gid_za)
        elev_sub_aifs = z_sub_aifs / G0

        elev_1d = np.maximum(0.0, interp.interpolate(z_raw, lsm_sub=lsm_sub, cache_key="aifs_land") / G0)
        model_elev_m = np.broadcast_to(elev_1d.astype(np.float32)[None, :], (s_count, n_locs)).copy()

        t2m_c = np.zeros((s_count, n_locs), dtype=np.float32)
        td2m_c = np.zeros((s_count, n_locs), dtype=np.float32)
        u10_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        v10_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        gust_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_low_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_mid_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_high_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        snow_depth_m = np.zeros((s_count, n_locs), dtype=np.float32)
        sst_c = np.full((s_count, n_locs), 13.0, dtype=np.float32)
        mslp_hpa = np.full((s_count, n_locs), 1013.25, dtype=np.float32)
        cape_jkg = np.zeros((s_count, n_locs), dtype=np.float32)
        ptype_code = np.zeros((s_count, n_locs), dtype=np.float32)

        t925_c = np.zeros((s_count, n_locs), dtype=np.float32)
        rh925_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        gh925_m = np.zeros((s_count, n_locs), dtype=np.float32)
        t850_c = np.zeros((s_count, n_locs), dtype=np.float32)
        t700_c = np.zeros((s_count, n_locs), dtype=np.float32)
        rh850_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        gh850_m = np.zeros((s_count, n_locs), dtype=np.float32)
        gh700_m = np.zeros((s_count, n_locs), dtype=np.float32)
        u850_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        v850_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        tp_tuples: list[tuple[int, int, np.ndarray]] = [(0, 0, np.zeros(n_locs))] * s_count

        done_steps = 0

        async def process_step(si: int, lh: int):
            nonlocal done_steps
            idx_entries = idx0 if lh == 0 else await get_index_lines(f"{base_url}/{stamp}-{lh}h-oper-fc.index")
            grib_url = f"{base_url}/{stamp}-{lh}h-oper-fc.grib2"

            want = {
                "2t": find_ent(idx_entries, "2t", "sfc"),
                "2d": find_ent(idx_entries, "2d", "sfc"),
                "10u": find_ent(idx_entries, "10u", "sfc"),
                "10v": find_ent(idx_entries, "10v", "sfc"),
                "tp": find_ent(idx_entries, "tp", "sfc"),
                "tcc": find_ent(idx_entries, "tcc", "sfc"),
                "lcc": find_ent(idx_entries, "lcc", "sfc"),
                "mcc": find_ent(idx_entries, "mcc", "sfc"),
                "hcc": find_ent(idx_entries, "hcc", "sfc"),
                "rowe": find_ent(idx_entries, "rowe", "sfc"),
                "skt": find_ent(idx_entries, "skt", "sfc"),
                "msl": find_ent(idx_entries, "msl", "sfc"),
                "t925": find_ent(idx_entries, "t", "pl", "925"),
                "q925": find_ent(idx_entries, "q", "pl", "925"),
                "gh925": find_ent(idx_entries, "gh", "pl", "925"),
                "t850": find_ent(idx_entries, "t", "pl", "850"),
                "q850": find_ent(idx_entries, "q", "pl", "850"),
                "gh850": find_ent(idx_entries, "gh", "pl", "850"),
                "u850": find_ent(idx_entries, "u", "pl", "850"),
                "v850": find_ent(idx_entries, "v", "pl", "850"),
                "t700": find_ent(idx_entries, "t", "pl", "700"),
                "gh700": find_ent(idx_entries, "gh", "pl", "700"),
            }

            tasks_map: dict[str, asyncio.Task] = {}
            for k, ent in want.items():
                if ent is not None and int(ent["_length"]) > 300:
                    tasks_map[k] = asyncio.create_task(fetch_slice(grib_url, ent))
            fetched: dict[str, bytes] = {k: await tsk for k, tsk in tasks_map.items()}

            t2m_c[si] = interp.interpolate(fetched["2t"], lsm_sub=lsm_sub, cache_key="aifs_land") - 273.15
            td2m_c[si] = interp.interpolate(fetched["2d"], lsm_sub=lsm_sub, cache_key="aifs_land") - 273.15
            u10_ms[si] = interp.interpolate(fetched["10u"], lsm_sub=lsm_sub, cache_key="aifs_land")
            v10_ms[si] = interp.interpolate(fetched["10v"], lsm_sub=lsm_sub, cache_key="aifs_land")
            gust_ms[si] = np.hypot(u10_ms[si], v10_ms[si]) * 1.32

            # Note: AIFS cloud cover units can be % (0..100) or fraction (0..1); auto-normalize safely
            def _norm_cld(raw_b: bytes) -> np.ndarray:
                arr = interp.interpolate(raw_b, lsm_sub=lsm_sub, cache_key="aifs_land")
                if np.nanmax(arr) <= 1.05:
                    arr = arr * 100.0
                return np.clip(arr, 0.0, 100.0)

            if "tcc" in fetched:
                cloud_pct[si] = _norm_cld(fetched["tcc"])
            if "lcc" in fetched:
                cloud_low_pct[si] = _norm_cld(fetched["lcc"])
            if "mcc" in fetched:
                cloud_mid_pct[si] = _norm_cld(fetched["mcc"])
            if "hcc" in fetched:
                cloud_high_pct[si] = _norm_cld(fetched["hcc"])
            if "rowe" in fetched:
                snow_depth_m[si] = np.maximum(0.0, np.nan_to_num(interp.interpolate(fetched["rowe"], lsm_sub=lsm_sub, cache_key="aifs_land"), nan=0.0) / 200.0)
            if "skt" in fetched:
                sst_c[si] = interp.interpolate_nearest_sea(
                    fetched["skt"], lsm_sub=lsm_sub, elev_sub=elev_sub_aifs, cache_key="aifs_sea"
                ) - 273.15
            if "msl" in fetched:
                mslp_hpa[si] = interp.interpolate(fetched["msl"], lsm_sub=lsm_sub, cache_key="aifs_land") / 100.0

            if "tp" in fetched:
                gid_tp = eccodes.codes_new_from_message(fetched["tp"])
                st_step, en_step = _get_step_range_hours(gid_tp)
                tp_units = str(eccodes.codes_get(gid_tp, "units"))
                eccodes.codes_release(gid_tp)
                mult = 1000.0 if tp_units == "m" else 1.0
                tp_mm = interp.interpolate(fetched["tp"], lsm_sub=lsm_sub, cache_key="aifs_land") * mult
                tp_tuples[si] = (st_step, en_step, tp_mm)
            else:
                tp_tuples[si] = (0, lh, np.zeros(n_locs))

            t925_c[si] = interp.interpolate(fetched["t925"], cache_key="aifs_free") - 273.15
            q925 = interp.interpolate(fetched["q925"], cache_key="aifs_free")
            rh925_pct[si] = _rh_from_specific_humidity(q925, t925_c[si], 925.0)
            gh925_val = interp.interpolate(fetched["gh925"], cache_key="aifs_free")
            gh925_m[si] = gh925_val / G0 if np.nanmean(gh925_val) > 3500.0 else gh925_val

            t850_c[si] = interp.interpolate(fetched["t850"], cache_key="aifs_free") - 273.15
            q850 = interp.interpolate(fetched["q850"], cache_key="aifs_free")
            rh850_pct[si] = _rh_from_specific_humidity(q850, t850_c[si], 850.0)
            gh850_val = interp.interpolate(fetched["gh850"], cache_key="aifs_free")
            gh850_m[si] = gh850_val / G0 if np.nanmean(gh850_val) > 5000.0 else gh850_val

            t700_c[si] = interp.interpolate(fetched["t700"], cache_key="aifs_free") - 273.15
            gh700_val = interp.interpolate(fetched["gh700"], cache_key="aifs_free")
            gh700_m[si] = gh700_val / G0 if np.nanmean(gh700_val) > 9000.0 else gh700_val

            u850_ms[si] = interp.interpolate(fetched["u850"], cache_key="aifs_free")
            v850_ms[si] = interp.interpolate(fetched["v850"], cache_key="aifs_free")

            done_steps += 1
            if progress_cb and done_steps % 10 == 0:
                progress_cb(f"ECMWF AIFS Yapay Zeka GRIB2 indiriliyor ({done_steps}/{s_count} adım)...")

        batch_sz = 10
        for b in range(0, s_count, batch_sz):
            await asyncio.gather(*(process_step(si, AIFS_LEADS[si]) for si in range(b, min(b + batch_sz, s_count))))

        precip_mm, step_interval_h = _deaccumulate_precip(tp_tuples, AIFS_LEADS, n_locs)
        valid_times = [run_dt + timedelta(hours=lh) for lh in AIFS_LEADS]

        return ModelForecastRaw(
            model_name="aifs",
            run_time_utc=run_dt,
            valid_times_utc=valid_times,
            lead_hours=np.array(AIFS_LEADS, dtype=np.int32),
            step_interval_h=step_interval_h,
            model_elev_m=model_elev_m,
            t2m_c=t2m_c,
            tmin_step_c=t2m_c.copy(),
            tmax_step_c=t2m_c.copy(),
            td2m_c=td2m_c,
            u10_ms=u10_ms,
            v10_ms=v10_ms,
            gust_ms=gust_ms,
            precip_mm=precip_mm,
            cloud_pct=cloud_pct,
            cloud_low_pct=cloud_low_pct,
            cloud_mid_pct=cloud_mid_pct,
            cloud_high_pct=cloud_high_pct,
            snow_depth_m=snow_depth_m,
            sst_c=sst_c,
            mslp_hpa=mslp_hpa,
            cape_jkg=cape_jkg,
            ptype_code=ptype_code,
            t925_c=t925_c,
            rh925_pct=rh925_pct,
            gh925_m=gh925_m,
            t850_c=t850_c,
            t700_c=t700_c,
            rh850_pct=rh850_pct,
            gh850_m=gh850_m,
            gh700_m=gh700_m,
            u850_ms=u850_ms,
            v850_ms=v850_ms,
        )


# ---------------------------------------------------------------------------
# 3. DWD ICON-EU FETCHER (~6.5 km Native Grid, 1-hourly 0..36h + up to 120h)
# ---------------------------------------------------------------------------
async def discover_latest_iconeu_run(client: httpx.AsyncClient) -> tuple[str, datetime]:
    idx_url = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/T_2M/r/"
    r = await client.get(idx_url)
    r.raise_for_status()
    runs = re.findall(r'href="(20\d\d-\d\d-\d\dT\d\d%3A\d\d)/"', r.text)
    for run_enc in reversed(runs):
        test_url = f"{idx_url}{run_enc}/s/PT120H00M.grib2"
        hr = await client.head(test_url)
        if hr.status_code == 200:
            run_clean = run_enc.replace("%3A", ":")
            run_dt = datetime.strptime(run_clean, "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
            return run_enc, run_dt
    raise RuntimeError("No complete 120h DWD ICON-EU run found.")


async def fetch_dwd_iconeu(
    interp: IconEuInterpolatorTR,
    progress_cb: Callable[[str], None] | None = None,
) -> ModelForecastRaw:
    n_locs = len(interp.model_elev)
    s_count = len(ICONEU_LEADS)
    base_p = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p"

    limits = httpx.Limits(max_connections=26, max_keepalive_connections=22)
    async with httpx.AsyncClient(timeout=35.0, limits=limits) as client:
        run_enc, run_dt = await discover_latest_iconeu_run(client)
        logger.info("DWD ICON-EU run selected: %s", run_dt.isoformat())
        if progress_cb:
            progress_cb(f"DWD ICON-EU 6.5km 1-saatlik ({run_dt.strftime('%Y-%m-%d %HZ')}) ham GRIB2 indiriliyor...")

        sem = asyncio.Semaphore(20)

        async def get_sfc(param: str, lh: int, optional: bool = False) -> bytes | None:
            url = f"{base_p}/{param}/r/{run_enc}/s/PT{lh:03d}H00M.grib2"
            async with sem:
                return await _get_bytes_retry(client, url, allow_404=optional)

        async def get_pl(param: str, pa: int, lh: int) -> bytes:
            url = f"{base_p}/{param}/lvt1/100/lv1/{pa}/r/{run_enc}/s/PT{lh:03d}H00M.grib2"
            async with sem:
                data = await _get_bytes_retry(client, url)
                assert data is not None
                return data

        model_elev_m = np.broadcast_to(interp.model_elev[None, :], (s_count, n_locs)).copy()
        t2m_c = np.zeros((s_count, n_locs), dtype=np.float32)
        tmin_step_c = np.zeros((s_count, n_locs), dtype=np.float32)
        tmax_step_c = np.zeros((s_count, n_locs), dtype=np.float32)
        td2m_c = np.zeros((s_count, n_locs), dtype=np.float32)
        u10_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        v10_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        gust_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_low_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_mid_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_high_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        snow_depth_m = np.zeros((s_count, n_locs), dtype=np.float32)
        sst_c = np.full((s_count, n_locs), 13.0, dtype=np.float32)
        mslp_hpa = np.full((s_count, n_locs), 1013.25, dtype=np.float32)
        cape_jkg = np.zeros((s_count, n_locs), dtype=np.float32)
        ptype_code = np.zeros((s_count, n_locs), dtype=np.float32)

        t925_c = np.zeros((s_count, n_locs), dtype=np.float32)
        rh925_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        gh925_m = np.zeros((s_count, n_locs), dtype=np.float32)
        t850_c = np.zeros((s_count, n_locs), dtype=np.float32)
        t700_c = np.zeros((s_count, n_locs), dtype=np.float32)
        rh850_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        gh850_m = np.zeros((s_count, n_locs), dtype=np.float32)
        gh700_m = np.zeros((s_count, n_locs), dtype=np.float32)
        u850_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        v850_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        tp_tuples: list[tuple[int, int, np.ndarray]] = [(0, 0, np.zeros(n_locs))] * s_count

        knot_indices = [si for si, lh in enumerate(ICONEU_LEADS) if lh % 3 == 0]
        done_steps = 0

        async def process_step(si: int, lh: int):
            nonlocal done_steps
            is_knot = (lh % 3 == 0)

            # Fast 1-hourly surface core fields at ALL 58 steps
            sfc_coros = [
                get_sfc("T_2M", lh),
                get_sfc("TD_2M", lh),
                get_sfc("U_10M", lh),
                get_sfc("V_10M", lh),
                get_sfc("VMAX_10M", lh, optional=True),
                get_sfc("TOT_PREC", lh, optional=(lh == 0)),
                get_sfc("CLCT", lh),
                get_sfc("CLCL", lh),
                get_sfc("CLCM", lh),
                get_sfc("CLCH", lh),
                get_sfc("WW", lh, optional=True),
            ]
            if is_knot:
                sfc_coros.extend([
                    get_sfc("PMSL", lh),
                    get_sfc("CAPE_ML", lh, optional=True),
                    get_sfc("H_SNOW", lh, optional=True),
                    get_sfc("T_G", lh, optional=True),
                    get_sfc("TMIN_2M", lh, optional=True),
                    get_sfc("TMAX_2M", lh, optional=True),
                    get_pl("T", 92500, lh),
                    get_pl("RELHUM", 92500, lh),
                    get_pl("FI", 92500, lh),
                    get_pl("T", 85000, lh),
                    get_pl("T", 70000, lh),
                    get_pl("RELHUM", 85000, lh),
                    get_pl("FI", 85000, lh),
                    get_pl("FI", 70000, lh),
                    get_pl("U", 85000, lh),
                    get_pl("V", 85000, lh),
                ])

            res = await asyncio.gather(*sfc_coros)
            b_t2, b_td2, b_u10, b_v10, b_vmax, b_tp, b_clct, b_clcl, b_clcm, b_clch, b_ww = res[:11]

            t2m_c[si] = interp.interpolate(b_t2) - 273.15
            tmin_step_c[si] = t2m_c[si]
            tmax_step_c[si] = t2m_c[si]
            td2m_c[si] = interp.interpolate(b_td2) - 273.15
            u10_ms[si] = interp.interpolate(b_u10)
            v10_ms[si] = interp.interpolate(b_v10)
            gust_ms[si] = interp.interpolate(b_vmax) if b_vmax else np.hypot(u10_ms[si], v10_ms[si]) * 1.3
            cloud_pct[si] = np.clip(interp.interpolate(b_clct), 0.0, 100.0)
            cloud_low_pct[si] = np.clip(interp.interpolate(b_clcl), 0.0, 100.0)
            cloud_mid_pct[si] = np.clip(interp.interpolate(b_clcm), 0.0, 100.0)
            cloud_high_pct[si] = np.clip(interp.interpolate(b_clch), 0.0, 100.0)

            if b_ww:
                ptype_code[si] = interp.interpolate(b_ww, categorical=True)
            if b_tp:
                gid_tp = eccodes.codes_new_from_message(b_tp)
                st_step, en_step = _get_step_range_hours(gid_tp)
                eccodes.codes_release(gid_tp)
                tp_tuples[si] = (st_step, en_step, interp.interpolate(b_tp))
            else:
                tp_tuples[si] = (0, lh, np.zeros(n_locs))

            if is_knot:
                (
                    b_pmsl, b_cape, b_hsnow, b_tg, b_tmin, b_tmax,
                    b_t925, b_rh925, b_fi925, b_t850, b_t700, b_rh850, b_fi850, b_fi700, b_u850, b_v850
                ) = res[11:]
                mslp_hpa[si] = interp.interpolate(b_pmsl) / 100.0
                if b_cape:
                    cape_jkg[si] = np.maximum(0.0, interp.interpolate(b_cape))
                if b_hsnow:
                    snow_depth_m[si] = np.maximum(0.0, np.nan_to_num(interp.interpolate(b_hsnow), nan=0.0))
                if b_tg:
                    sst_c[si] = interp.interpolate_nearest_sea(b_tg) - 273.15
                if b_tmin and lh > 36:
                    tmin_step_c[si] = np.minimum(t2m_c[si], interp.interpolate(b_tmin) - 273.15)
                if b_tmax and lh > 36:
                    tmax_step_c[si] = np.maximum(t2m_c[si], interp.interpolate(b_tmax) - 273.15)

                t925_c[si] = interp.interpolate(b_t925) - 273.15
                rh925_pct[si] = np.clip(interp.interpolate(b_rh925), 0.0, 100.0)
                gh925_m[si] = interp.interpolate(b_fi925) / G0
                t850_c[si] = interp.interpolate(b_t850) - 273.15
                t700_c[si] = interp.interpolate(b_t700) - 273.15
                rh850_pct[si] = np.clip(interp.interpolate(b_rh850), 0.0, 100.0)
                gh850_m[si] = interp.interpolate(b_fi850) / G0
                gh700_m[si] = interp.interpolate(b_fi700) / G0
                u850_ms[si] = interp.interpolate(b_u850)
                v850_ms[si] = interp.interpolate(b_v850)

            done_steps += 1
            if progress_cb and done_steps % 10 == 0:
                progress_cb(f"DWD ICON-EU 6.5km ham GRIB2 indiriliyor ({done_steps}/{s_count} adım)...")

        batch_sz = 6
        for b in range(0, s_count, batch_sz):
            await asyncio.gather(*(process_step(si, ICONEU_LEADS[si]) for si in range(b, min(b + batch_sz, s_count))))

        # Smoothly fill 1-hourly slots between 3h synoptic knots for slowly varying upper-air & synoptic arrays
        for arr in (
            mslp_hpa, cape_jkg, snow_depth_m, sst_c,
            t925_c, rh925_pct, gh925_m, t850_c, t700_c, rh850_pct, gh850_m, gh700_m, u850_ms, v850_ms
        ):
            _fill_3h_knots_linear(arr, ICONEU_LEADS, knot_indices)

        precip_mm, step_interval_h = _deaccumulate_precip(tp_tuples, ICONEU_LEADS, n_locs)
        valid_times = [run_dt + timedelta(hours=lh) for lh in ICONEU_LEADS]

        return ModelForecastRaw(
            model_name="iconeu",
            run_time_utc=run_dt,
            valid_times_utc=valid_times,
            lead_hours=np.array(ICONEU_LEADS, dtype=np.int32),
            step_interval_h=step_interval_h,
            model_elev_m=model_elev_m,
            t2m_c=t2m_c,
            tmin_step_c=tmin_step_c,
            tmax_step_c=tmax_step_c,
            td2m_c=td2m_c,
            u10_ms=u10_ms,
            v10_ms=v10_ms,
            gust_ms=gust_ms,
            precip_mm=precip_mm,
            cloud_pct=cloud_pct,
            cloud_low_pct=cloud_low_pct,
            cloud_mid_pct=cloud_mid_pct,
            cloud_high_pct=cloud_high_pct,
            snow_depth_m=snow_depth_m,
            sst_c=sst_c,
            mslp_hpa=mslp_hpa,
            cape_jkg=cape_jkg,
            ptype_code=ptype_code,
            t925_c=t925_c,
            rh925_pct=rh925_pct,
            gh925_m=gh925_m,
            t850_c=t850_c,
            t700_c=t700_c,
            rh850_pct=rh850_pct,
            gh850_m=gh850_m,
            gh700_m=gh700_m,
            u850_ms=u850_ms,
            v850_ms=v850_ms,
        )


# ---------------------------------------------------------------------------
# 4. NOAA GFS 0.25° FETCHER (Turkey Bounding-Box GRIB2, 0..240h)
# ---------------------------------------------------------------------------
def _build_nomads_gfs_url(ymd: str, hh: int, fh: int) -> str:
    return (
        f"https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl?dir=%2Fgfs.{ymd}%2F{hh:02d}%2Fatmos"
        f"&file=gfs.t{hh:02d}z.pgrb2.0p25.f{fh:03d}"
        f"&var_TMP=on&var_DPT=on&var_RH=on&var_UGRD=on&var_VGRD=on&var_GUST=on&var_APCP=on&var_TCDC=on"
        f"&var_LCDC=on&var_MCDC=on&var_HCDC=on&var_SNOD=on&var_TMIN=on&var_TMAX=on"
        f"&var_CRAIN=on&var_CSNOW=on&var_CAPE=on&var_PRMSL=on&var_HGT=on&var_LAND=on"
        f"&lev_surface=on&lev_2_m_above_ground=on&lev_10_m_above_ground=on&lev_entire_atmosphere=on"
        f"&lev_low_cloud_layer=on&lev_middle_cloud_layer=on&lev_high_cloud_layer=on"
        f"&lev_mean_sea_level=on&lev_925_mb=on&lev_850_mb=on&lev_700_mb=on"
        f"&subregion=&toplat=43&leftlon=25&rightlon=46&bottomlat=35"
    )


async def discover_latest_gfs_run(client: httpx.AsyncClient) -> tuple[str, int, datetime]:
    now_utc = datetime.now(timezone.utc) - timedelta(hours=4, minutes=30)
    base_hr = (now_utc.hour // 6) * 6
    cand = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for _ in range(6):
        ymd = cand.strftime("%Y%m%d")
        hh = cand.hour
        url_240 = _build_nomads_gfs_url(ymd, hh, 240)
        r = await client.get(url_240)
        if r.status_code == 200 and r.content[:4] == b"GRIB":
            return ymd, hh, cand
        cand -= timedelta(hours=6)
    raise RuntimeError("No complete 240h NOAA GFS 0.25° run found on NOMADS.")


async def fetch_noaa_gfs(
    interp: RegularGridInterpolatorTR,
    progress_cb: Callable[[str], None] | None = None,
) -> ModelForecastRaw:
    n_locs = interp.n_targets
    s_count = len(GFS_LEADS)

    limits = httpx.Limits(max_connections=8, max_keepalive_connections=6)
    async with httpx.AsyncClient(timeout=35.0, limits=limits) as client:
        ymd, hh, run_dt = await discover_latest_gfs_run(client)
        logger.info("NOAA GFS 0.25 run selected: %s %02dz", ymd, hh)
        if progress_cb:
            progress_cb(f"NOAA GFS ({ymd} {hh:02d}Z) Türkiye GRIB2 kesitleri indiriliyor...")

        sem = asyncio.Semaphore(5)

        raw0 = await _get_bytes_retry(client, _build_nomads_gfs_url(ymd, hh, 0))
        assert raw0 is not None
        lsm_sub_gfs = None
        orog_sub_gfs = None
        orog_msg = None
        for m in split_grib_messages(raw0):
            gid = eccodes.codes_new_from_message(m)
            sn = eccodes.codes_get(gid, "shortName")
            tl = eccodes.codes_get(gid, "typeOfLevel")
            if sn == "lsm" and tl == "surface":
                _, _, lsm_sub_gfs = interp.extract_subgrid(gid)
            elif sn == "orog" and tl == "surface":
                orog_msg = m
                _, _, orog_sub_gfs = interp.extract_subgrid(gid)
            eccodes.codes_release(gid)

        if orog_msg is not None:
            gfs_elev_1d = np.maximum(0.0, interp.interpolate(orog_msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land"))
        else:
            gfs_elev_1d = np.zeros(n_locs, dtype=np.float64)

        model_elev_m = np.broadcast_to(gfs_elev_1d.astype(np.float32)[None, :], (s_count, n_locs)).copy()
        t2m_c = np.zeros((s_count, n_locs), dtype=np.float32)
        tmin_step_c = np.zeros((s_count, n_locs), dtype=np.float32)
        tmax_step_c = np.zeros((s_count, n_locs), dtype=np.float32)
        td2m_c = np.zeros((s_count, n_locs), dtype=np.float32)
        u10_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        v10_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        gust_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_low_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_mid_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        cloud_high_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        snow_depth_m = np.zeros((s_count, n_locs), dtype=np.float32)
        sst_c = np.full((s_count, n_locs), 13.0, dtype=np.float32)
        mslp_hpa = np.full((s_count, n_locs), 1013.25, dtype=np.float32)
        cape_jkg = np.zeros((s_count, n_locs), dtype=np.float32)
        ptype_code = np.zeros((s_count, n_locs), dtype=np.float32)

        t925_c = np.zeros((s_count, n_locs), dtype=np.float32)
        rh925_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        gh925_m = np.zeros((s_count, n_locs), dtype=np.float32)
        t850_c = np.zeros((s_count, n_locs), dtype=np.float32)
        t700_c = np.zeros((s_count, n_locs), dtype=np.float32)
        rh850_pct = np.zeros((s_count, n_locs), dtype=np.float32)
        gh850_m = np.zeros((s_count, n_locs), dtype=np.float32)
        gh700_m = np.zeros((s_count, n_locs), dtype=np.float32)
        u850_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        v850_ms = np.zeros((s_count, n_locs), dtype=np.float32)
        tp_tuples: list[tuple[int, int, np.ndarray]] = [(0, 0, np.zeros(n_locs))] * s_count

        done_steps = 0

        async def process_step(si: int, lh: int):
            nonlocal done_steps
            if lh == 0:
                buf = raw0
            else:
                async with sem:
                    buf = await _get_bytes_retry(client, _build_nomads_gfs_url(ymd, hh, lh))
                    assert buf is not None
                    await asyncio.sleep(0.08)

            crain = np.zeros(n_locs)
            csnow = np.zeros(n_locs)
            has_gust = False
            has_tmin = False
            has_tmax = False
            prev_lh = GFS_LEADS[si - 1] if si > 0 else 0

            for msg in split_grib_messages(buf):
                gid = eccodes.codes_new_from_message(msg)
                sn = eccodes.codes_get(gid, "shortName")
                tl = eccodes.codes_get(gid, "typeOfLevel")
                lev = int(eccodes.codes_get(gid, "level"))
                st_step, en_step = _get_step_range_hours(gid)
                eccodes.codes_release(gid)

                if sn == "2t" and tl == "heightAboveGround" and lev == 2:
                    t2m_c[si] = interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land") - 273.15
                elif sn == "tmin" and tl == "heightAboveGround" and lev == 2:
                    tmin_step_c[si] = interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land") - 273.15
                    has_tmin = True
                elif sn == "tmax" and tl == "heightAboveGround" and lev == 2:
                    tmax_step_c[si] = interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land") - 273.15
                    has_tmax = True
                elif sn == "2d" and tl == "heightAboveGround" and lev == 2:
                    td2m_c[si] = interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land") - 273.15
                elif sn == "10u" and tl == "heightAboveGround" and lev == 10:
                    u10_ms[si] = interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land")
                elif sn == "10v" and tl == "heightAboveGround" and lev == 10:
                    v10_ms[si] = interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land")
                elif sn == "gust" and tl == "surface":
                    gust_ms[si] = interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land")
                    has_gust = True
                elif sn == "prmsl":
                    mslp_hpa[si] = interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land") / 100.0
                elif sn == "cape" and tl == "surface":
                    cape_jkg[si] = np.maximum(0.0, interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land"))
                elif sn == "sde" and tl == "surface":
                    snow_depth_m[si] = np.maximum(0.0, np.nan_to_num(interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land"), nan=0.0))
                elif sn == "t" and tl == "surface":
                    sst_c[si] = interp.interpolate_nearest_sea(
                        msg, lsm_sub=lsm_sub_gfs, elev_sub=orog_sub_gfs, cache_key="gfs_sea"
                    ) - 273.15
                elif sn == "tcc" and tl == "atmosphere" and st_step == en_step:
                    cloud_pct[si] = np.clip(interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land"), 0.0, 100.0)
                elif sn == "lcc" and tl == "lowCloudLayer":
                    cloud_low_pct[si] = np.clip(interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land"), 0.0, 100.0)
                elif sn == "mcc" and tl == "middleCloudLayer":
                    cloud_mid_pct[si] = np.clip(interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land"), 0.0, 100.0)
                elif sn == "hcc" and tl == "highCloudLayer":
                    cloud_high_pct[si] = np.clip(interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land"), 0.0, 100.0)
                elif sn == "tp" and tl == "surface":
                    # Prefer exact step interval bucket (e.g. 3-6h over 0-6h) when NOMADS emits both
                    if tp_tuples[si][1] == 0 or st_step == prev_lh:
                        tp_tuples[si] = (st_step, en_step, interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land"))
                elif sn == "crain" and st_step == en_step:
                    crain = interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land", categorical=True)
                elif sn == "csnow" and st_step == en_step:
                    csnow = interp.interpolate(msg, lsm_sub=lsm_sub_gfs, cache_key="gfs_land", categorical=True)
                elif tl == "isobaricInhPa" and lev == 925:
                    if sn == "t":
                        t925_c[si] = interp.interpolate(msg, cache_key="gfs_free") - 273.15
                    elif sn == "r":
                        rh925_pct[si] = np.clip(interp.interpolate(msg, cache_key="gfs_free"), 0.0, 100.0)
                    elif sn == "gh":
                        gh925_m[si] = interp.interpolate(msg, cache_key="gfs_free")
                elif tl == "isobaricInhPa" and lev == 850:
                    if sn == "t":
                        t850_c[si] = interp.interpolate(msg, cache_key="gfs_free") - 273.15
                    elif sn == "r":
                        rh850_pct[si] = np.clip(interp.interpolate(msg, cache_key="gfs_free"), 0.0, 100.0)
                    elif sn == "gh":
                        gh850_m[si] = interp.interpolate(msg, cache_key="gfs_free")
                    elif sn == "u":
                        u850_ms[si] = interp.interpolate(msg, cache_key="gfs_free")
                    elif sn == "v":
                        v850_ms[si] = interp.interpolate(msg, cache_key="gfs_free")
                elif tl == "isobaricInhPa" and lev == 700:
                    if sn == "t":
                        t700_c[si] = interp.interpolate(msg, cache_key="gfs_free") - 273.15
                    elif sn == "gh":
                        gh700_m[si] = interp.interpolate(msg, cache_key="gfs_free")

            tmin_step_c[si] = np.minimum(t2m_c[si], tmin_step_c[si]) if has_tmin else t2m_c[si]
            tmax_step_c[si] = np.maximum(t2m_c[si], tmax_step_c[si]) if has_tmax else t2m_c[si]
            if not has_gust:
                gust_ms[si] = np.hypot(u10_ms[si], v10_ms[si]) * 1.3
            ptype_code[si] = np.where((csnow > 0.5) & (crain > 0.5), 7.0, np.where(csnow > 0.5, 5.0, np.where(crain > 0.5, 1.0, 0.0)))

            done_steps += 1
            if progress_cb and done_steps % 15 == 0:
                progress_cb(f"NOAA GFS ham GRIB2 indiriliyor ({done_steps}/{s_count} adım)...")

        await asyncio.gather(*(process_step(si, GFS_LEADS[si]) for si in range(s_count)))
        precip_mm, step_interval_h = _deaccumulate_precip(tp_tuples, GFS_LEADS, n_locs)
        valid_times = [run_dt + timedelta(hours=lh) for lh in GFS_LEADS]

        return ModelForecastRaw(
            model_name="gfs",
            run_time_utc=run_dt,
            valid_times_utc=valid_times,
            lead_hours=np.array(GFS_LEADS, dtype=np.int32),
            step_interval_h=step_interval_h,
            model_elev_m=model_elev_m,
            t2m_c=t2m_c,
            tmin_step_c=tmin_step_c,
            tmax_step_c=tmax_step_c,
            td2m_c=td2m_c,
            u10_ms=u10_ms,
            v10_ms=v10_ms,
            gust_ms=gust_ms,
            precip_mm=precip_mm,
            cloud_pct=cloud_pct,
            cloud_low_pct=cloud_low_pct,
            cloud_mid_pct=cloud_mid_pct,
            cloud_high_pct=cloud_high_pct,
            snow_depth_m=snow_depth_m,
            sst_c=sst_c,
            mslp_hpa=mslp_hpa,
            cape_jkg=cape_jkg,
            ptype_code=ptype_code,
            t925_c=t925_c,
            rh925_pct=rh925_pct,
            gh925_m=gh925_m,
            t850_c=t850_c,
            t700_c=t700_c,
            rh850_pct=rh850_pct,
            gh850_m=gh850_m,
            gh700_m=gh700_m,
            u850_ms=u850_ms,
            v850_ms=v850_ms,
        )


# ---------------------------------------------------------------------------
# 5. GROUND TRUTH OBSERVATIONS: ICAO METAR + WMO 17xxx TURKISH MGM SYNOP
# ---------------------------------------------------------------------------
_CLOUD_COVER_MAP = {
    "CLR": 0.0, "SKC": 0.0, "CAVOK": 5.0, "NSC": 8.0,
    "FEW": 20.0, "SCT": 45.0, "BKN": 75.0, "OVC": 100.0, "VV": 100.0,
}


def _map_metar_wx(wx: str | None) -> str | None:
    if not wx:
        return None
    u = wx.upper()
    if "TS" in u:
        return "thunderstorm"
    if "RASN" in u or "SNRA" in u or "PL" in u:
        return "sleet"
    if "+SN" in u:
        return "heavy_snow"
    if "SN" in u or "SG" in u:
        return "snow"
    if "+RA" in u or "+SHRA" in u:
        return "heavy_rain"
    if "RA" in u or "SHRA" in u:
        return "rain"
    if "DZ" in u:
        return "drizzle"
    if "FG" in u:
        return "fog"
    return None


def _map_wmo_ww(ww: int) -> str | None:
    """Maps WMO FM-12 Code Table 4677 present weather (00..99) to canonical weather code."""
    if ww in (95, 96, 97, 98, 99) or ww == 17 or ww == 29:
        return "thunderstorm"
    if ww in (68, 69, 83, 84, 79):
        return "sleet"
    if ww in (73, 74, 75, 86):
        return "heavy_snow"
    if 70 <= ww <= 78 or ww == 85:
        return "snow"
    if ww in (63, 64, 65, 81, 82):
        return "heavy_rain"
    if 60 <= ww <= 67 or ww == 80:
        return "rain"
    if 50 <= ww <= 59:
        return "drizzle"
    if 41 <= ww <= 49:
        return "fog"
    return None


def _parse_synop_telegram(line: str, catalog: dict[str, dict]) -> GroundObservation | None:
    """Parses one Ogimet WMO FM-12 AAXX CSV line into a GroundObservation."""
    parts = line.strip().split(",", 6)
    if len(parts) < 7:
        return None
    wmo_id = parts[0].strip()
    st_meta = catalog.get(wmo_id)
    if not st_meta:
        return None

    try:
        obs_dt = datetime(
            int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]),
            tzinfo=timezone.utc,
        )
    except Exception:
        return None

    raw = parts[6].replace("==", "").strip()
    tokens = raw.split()
    if len(tokens) < 5 or tokens[0] != "AAXX":
        return None

    # tokens[1] = YYGGiw -> iw in ('0','1') => wind in m/s; ('3','4') => wind in knots
    iw = tokens[1][-1] if len(tokens[1]) == 5 else "1"
    wind_to_ms = 0.514444 if iw in ("3", "4") else 1.0

    # tokens[2] = IIiii (17xxx), tokens[3] = iRixhVV, tokens[4] = Nddff
    nddff = tokens[4]
    cloud_pct = None
    wdir_deg = None
    wspd_ms = None
    if len(nddff) == 5:
        if nddff[0].isdigit():
            oktas = int(nddff[0])
            if 0 <= oktas <= 8:
                cloud_pct = round(oktas * 12.5, 1)
            elif oktas == 9:
                cloud_pct = 100.0
        if nddff[1:3].isdigit():
            dd = int(nddff[1:3])
            if 0 < dd <= 36:
                wdir_deg = float(dd * 10)
            elif dd == 0:
                wdir_deg = 0.0
        if nddff[3:5].isdigit():
            wspd_ms = float(int(nddff[3:5])) * wind_to_ms

    # Parse Section 1 groups only (stop before Section 3 '333' or '555')
    temp_c = None
    dewp_c = None
    wx_code = None

    for grp in tokens[5:]:
        if grp in ("333", "444", "555"):
            break
        if len(grp) != 5:
            continue
        lead = grp[0]
        if lead == "1" and grp[1] in ("0", "1") and grp[2:].isdigit():
            sign = -1.0 if grp[1] == "1" else 1.0
            temp_c = sign * (int(grp[2:]) / 10.0)
        elif lead == "2":
            if grp[1] in ("0", "1") and grp[2:].isdigit():
                sign = -1.0 if grp[1] == "1" else 1.0
                dewp_c = sign * (int(grp[2:]) / 10.0)
            elif grp[1] == "9" and grp[2:].isdigit() and temp_c is not None:
                rh = max(2.0, min(100.0, float(int(grp[2:]))))
                gamma = math.log(rh / 100.0) + (17.67 * temp_c) / max(temp_c + 243.5, 1.0)
                dewp_c = min(temp_c, (243.5 * gamma) / max(17.67 - gamma, 1e-4))
        elif lead == "7" and grp[1:3].isdigit():
            ww = int(grp[1:3])
            wx_code = _map_wmo_ww(ww)

    if temp_c is None or not (-48.0 <= temp_c <= 54.0):
        return None

    return GroundObservation(
        station_id=f"SYNOP:{wmo_id}",
        source="SYNOP",
        name=st_meta["name"],
        lat=float(st_meta["lat"]),
        lon=float(st_meta["lon"]),
        elev_m=float(st_meta["elev_m"]),
        obs_time_utc=obs_dt,
        temp_c=temp_c,
        dewp_c=dewp_c,
        wind_dir_deg=wdir_deg,
        wind_speed_ms=wspd_ms,
        wind_gust_ms=None,
        wx_code_str=wx_code,
        cloud_pct=cloud_pct,
    )


async def fetch_turkey_metar() -> list[GroundObservation]:
    url = "https://aviationweather.gov/api/data/metar?bbox=35.8,25.6,42.2,44.9&format=json"
    cache_file = DATA_DIR / "last_metar_cache.json"
    items = None
    headers = {"User-Agent": "TurkiyeHavaDurumu/3.0"}
    async with httpx.AsyncClient(timeout=20.0, headers=headers) as client:
        for attempt in range(3):
            try:
                r = await client.get(url)
                r.raise_for_status()
                items = r.json()
                cache_file.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
                break
            except Exception as exc:
                if attempt == 2:
                    logger.warning("Live METAR fetch failed after 3 attempts (%s); checking recent cache.", type(exc).__name__)
                else:
                    await asyncio.sleep(1.0 * (attempt + 1))

    if items is None:
        if cache_file.exists():
            try:
                items = json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                return []
        else:
            return []

    now_utc = datetime.now(timezone.utc)
    obs_list: list[GroundObservation] = []
    for it in items:
        icao = str(it.get("icaoId") or "")
        if not icao.startswith("LT"):
            continue
        temp = it.get("temp")
        lat = it.get("lat")
        lon = it.get("lon")
        if temp is None or lat is None or lon is None:
            continue

        rt_str = it.get("reportTime")
        try:
            obs_dt = datetime.fromisoformat(rt_str.replace("Z", "+00:00")) if rt_str else now_utc
        except Exception:
            obs_dt = now_utc

        if (now_utc - obs_dt).total_seconds() > 3 * 3600:
            continue

        wspd_kt = it.get("wspd")
        wgst_kt = it.get("wgst")
        wdir = it.get("wdir")
        wdir_val = float(wdir) if isinstance(wdir, (int, float)) else None

        clouds = it.get("clouds") or []
        c_pct = None
        if clouds:
            vals = [_CLOUD_COVER_MAP.get(str(c.get("cover", "")).upper(), 25.0) for c in clouds]
            c_pct = max(vals) if vals else None
        elif "CAVOK" in str(it.get("rawOb", "")):
            c_pct = 5.0

        obs_list.append(
            GroundObservation(
                station_id=f"METAR:{icao}",
                source="METAR",
                name=str(it.get("name") or icao),
                lat=float(lat),
                lon=float(lon),
                elev_m=float(it.get("elev") or 0.0),
                obs_time_utc=obs_dt,
                temp_c=float(temp),
                dewp_c=float(it["dewp"]) if it.get("dewp") is not None else None,
                wind_dir_deg=wdir_val,
                wind_speed_ms=float(wspd_kt) * 0.514444 if isinstance(wspd_kt, (int, float)) else None,
                wind_gust_ms=float(wgst_kt) * 0.514444 if isinstance(wgst_kt, (int, float)) else None,
                wx_code_str=_map_metar_wx(it.get("wxString")),
                cloud_pct=c_pct,
            )
        )
    return obs_list


async def fetch_turkey_synop_history(hours_back: int = 18) -> list[GroundObservation]:
    """Fetches last `hours_back` hours of official WMO 17xxx Turkish MGM SYNOP land station reports."""
    if not WMO_STATIONS_PATH.exists():
        return []
    catalog = json.loads(WMO_STATIONS_PATH.read_text(encoding="utf-8"))
    begin_dt = datetime.now(timezone.utc) - timedelta(hours=hours_back)
    begin_str = begin_dt.strftime("%Y%m%d%H00")
    url = f"https://www.ogimet.com/cgi-bin/getsynop?block=17&begin={begin_str}"
    headers = {"User-Agent": "TurkiyeHavaDurumu/3.0"}
    lines: list[str] | None = None
    async with httpx.AsyncClient(timeout=25.0, headers=headers) as client:
        for attempt in range(3):
            try:
                r = await client.get(url)
                r.raise_for_status()
                lines = r.text.splitlines()
                break
            except Exception as exc:
                if attempt == 2:
                    logger.warning("WMO SYNOP fetch skipped after 3 attempts: %s", type(exc).__name__)
                    return []
                await asyncio.sleep(1.0 * (attempt + 1))
    if not lines:
        return []

    parsed: list[GroundObservation] = []
    for line in lines:
        if line.startswith("17"):
            obs = _parse_synop_telegram(line, catalog)
            if obs is not None:
                parsed.append(obs)
    return parsed


async def fetch_all_ground_observations() -> tuple[list[GroundObservation], list[GroundObservation]]:
    """
    Returns:
      - live_obs: latest deduplicated ground observations (<3h old) combining METAR + WMO 17xxx SYNOP
      - history_obs: all hourly observations over the last 18h for instant Rolling MOS learning!
    """
    metars, synops_hist = await asyncio.gather(
        fetch_turkey_metar(),
        fetch_turkey_synop_history(hours_back=18),
    )

    now_utc = datetime.now(timezone.utc)
    # Latest observation per SYNOP station within last 3.5 hours
    latest_synop: dict[str, GroundObservation] = {}
    for obs in synops_hist:
        if (now_utc - obs.obs_time_utc).total_seconds() <= 3.5 * 3600:
            prev = latest_synop.get(obs.station_id)
            if prev is None or obs.obs_time_utc >= prev.obs_time_utc:
                latest_synop[obs.station_id] = obs

    # Combine METAR + SYNOP; if a SYNOP station is colocated (<4 km) with an active METAR airport, keep fresher
    live_obs = list(metars)
    for syn in latest_synop.values():
        colocated = False
        for m in metars:
            if abs(m.lat - syn.lat) < 0.035 and abs(m.lon - syn.lon) < 0.045:
                colocated = True
                break
        if not colocated:
            live_obs.append(syn)

    history_obs = list(synops_hist) + list(metars)
    logger.info(
        "Ground truth loaded: %d live unique stations (%d METAR + %d MGM SYNOP), %d 18h historical reports.",
        len(live_obs), len(metars), len(live_obs) - len(metars), len(history_obs),
    )
    return live_obs, history_obs
