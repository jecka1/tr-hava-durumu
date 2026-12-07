"""
Peak-Accuracy v3 End-to-End Pipeline:
  - 4 Global/Regional Models: DWD ICON-EU (6.5km 1-hourly), ECMWF IFS (0.1°/0.25°),
    ECMWF AIFS (AI 0.25°), and NOAA GFS (0.25°)
  - ~160 Official Turkish Ground Stations: ICAO Airport METARs + WMO 17xxx MGM Land SYNOPs
  - 14-Day Rolling MOS (Model Output Statistics) Self-Learning Diurnal Bias Memory
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import pickle
import time
from typing import Any, Callable

import httpx
import numpy as np

from ..db import DB_PATH, init_db, save_all_forecasts
from .decoder import IconEuInterpolatorTR, RegularGridInterpolatorTR
from .fetchers import (
    discover_latest_aifs_run,
    discover_latest_ecmwf_run,
    discover_latest_gfs_run,
    discover_latest_iconeu_run,
    fetch_all_ground_observations,
    fetch_dwd_iconeu,
    fetch_ecmwf_aifs,
    fetch_ecmwf_ifs,
    fetch_noaa_gfs,
)
from .models import ModelForecastRaw
from .physics import build_blended_forecasts

logger = logging.getLogger("hava_durumu.pipeline")

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LOCATIONS_PATH = DATA_DIR / "turkey_locations.json"
ICONEU_WEIGHTS_PATH = DATA_DIR / "iconeu_weights.npz"
RAW_CACHE_PATH = DATA_DIR / "raw_models_cache_v3.pkl"
FORECAST_SCHEMA_VERSION = "v5_1_full_obs_assimilation"


class SyncState:
    def __init__(self) -> None:
        self.is_syncing: bool = False
        self.status_message: str = "Hazır"
        self.last_error: str | None = None


SYNC_STATE = SyncState()


def load_locations() -> list[dict[str, Any]]:
    if not LOCATIONS_PATH.exists():
        raise FileNotFoundError(f"Location dataset missing at {LOCATIONS_PATH}.")
    return json.loads(LOCATIONS_PATH.read_text(encoding="utf-8"))


def _is_valid_v3_model(obj: Any, expected_steps: int | None = None) -> bool:
    if not isinstance(obj, ModelForecastRaw):
        return False
    if not hasattr(obj, "cloud_low_pct") or not hasattr(obj, "t925_c") or not hasattr(obj, "sst_c"):
        return False
    if expected_steps is not None and len(obj.lead_hours) != expected_steps:
        return False
    return True


def _load_raw_cache() -> dict[str, ModelForecastRaw]:
    if not RAW_CACHE_PATH.exists():
        return {}
    try:
        with open(RAW_CACHE_PATH, "rb") as f:
            data = pickle.load(f)
            return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Could not load raw v3 model cache: %s", exc)
        return {}


def _save_raw_cache(cache: dict[str, ModelForecastRaw]) -> None:
    try:
        tmp = RAW_CACHE_PATH.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(RAW_CACHE_PATH)
    except Exception as exc:
        logger.warning("Could not save raw v3 model cache: %s", exc)


async def run_full_sync(
    progress_cb: Callable[[str], None] | None = None,
    force_download: bool = False,
) -> dict[str, str]:
    if SYNC_STATE.is_syncing:
        logger.info("Sync already in progress; skipping duplicate trigger.")
        return {}

    SYNC_STATE.is_syncing = True
    SYNC_STATE.last_error = None
    t0 = time.perf_counter()

    def report(msg: str) -> None:
        SYNC_STATE.status_message = msg
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)

    try:
        init_db(DB_PATH)
        locations = load_locations()
        lats = np.array([r["lat"] for r in locations], dtype=np.float64)
        lons = np.array([r["lon"] for r in locations], dtype=np.float64)

        reg_ecmwf = RegularGridInterpolatorTR(lats, lons)
        reg_aifs = RegularGridInterpolatorTR(lats, lons)
        reg_gfs = RegularGridInterpolatorTR(lats, lons)
        icon_interp = IconEuInterpolatorTR(ICONEU_WEIGHTS_PATH)

        cached_models = {} if force_download else _load_raw_cache()

        report("4 merkez (ECMWF IFS, ECMWF AIFS, ICON-EU 1s, NOAA GFS) ve SYNOP/METAR istasyonları kontrol ediliyor...")

        async def fetch_or_reuse_ecmwf() -> ModelForecastRaw | None:
            try:
                async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as c:
                    _, _, latest_dt = await discover_latest_ecmwf_run(c)
                prev = cached_models.get("ecmwf")
                if _is_valid_v3_model(prev, expected_steps=65) and prev.run_time_utc == latest_dt:
                    logger.info("Reusing cached ECMWF IFS v3 run %s", latest_dt.isoformat())
                    return prev
                return await fetch_ecmwf_ifs(reg_ecmwf, progress_cb=report)
            except Exception as exc:
                logger.exception("ECMWF IFS fetch error: %s", exc)
                prev = cached_models.get("ecmwf")
                return prev if _is_valid_v3_model(prev) else None

        async def fetch_or_reuse_aifs() -> ModelForecastRaw | None:
            try:
                async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as c:
                    _, _, latest_dt = await discover_latest_aifs_run(c)
                prev = cached_models.get("aifs")
                if _is_valid_v3_model(prev, expected_steps=41) and prev.run_time_utc == latest_dt:
                    logger.info("Reusing cached ECMWF AIFS (AI) v3 run %s", latest_dt.isoformat())
                    return prev
                return await fetch_ecmwf_aifs(reg_aifs, progress_cb=report)
            except Exception as exc:
                logger.exception("ECMWF AIFS fetch error: %s", exc)
                prev = cached_models.get("aifs")
                return prev if _is_valid_v3_model(prev) else None

        async def fetch_or_reuse_iconeu() -> ModelForecastRaw | None:
            try:
                async with httpx.AsyncClient(timeout=20.0) as c:
                    _, latest_dt = await discover_latest_iconeu_run(c)
                prev = cached_models.get("iconeu")
                if _is_valid_v3_model(prev, expected_steps=58) and prev.run_time_utc == latest_dt:
                    logger.info("Reusing cached DWD ICON-EU 1h v3 run %s", latest_dt.isoformat())
                    return prev
                return await fetch_dwd_iconeu(icon_interp, progress_cb=report)
            except Exception as exc:
                logger.exception("DWD ICON-EU fetch error: %s", exc)
                prev = cached_models.get("iconeu")
                return prev if _is_valid_v3_model(prev) else None

        async def fetch_or_reuse_gfs() -> ModelForecastRaw | None:
            try:
                async with httpx.AsyncClient(timeout=20.0) as c:
                    _, _, latest_dt = await discover_latest_gfs_run(c)
                prev = cached_models.get("gfs")
                if _is_valid_v3_model(prev, expected_steps=61) and prev.run_time_utc == latest_dt:
                    logger.info("Reusing cached NOAA GFS v3 run %s", latest_dt.isoformat())
                    return prev
                return await fetch_noaa_gfs(reg_gfs, progress_cb=report)
            except Exception as exc:
                logger.exception("NOAA GFS fetch error: %s", exc)
                prev = cached_models.get("gfs")
                return prev if _is_valid_v3_model(prev) else None

        ecmwf_res, aifs_res, iconeu_res, gfs_res, (live_obs, history_obs) = await asyncio.gather(
            fetch_or_reuse_ecmwf(),
            fetch_or_reuse_aifs(),
            fetch_or_reuse_iconeu(),
            fetch_or_reuse_gfs(),
            fetch_all_ground_observations(),
        )

        new_cache: dict[str, ModelForecastRaw] = {}
        for k, v in (("iconeu", iconeu_res), ("ecmwf", ecmwf_res), ("aifs", aifs_res), ("gfs", gfs_res)):
            if v is not None:
                new_cache[k] = v
        if new_cache:
            await asyncio.to_thread(_save_raw_cache, new_cache)

        models_raw = [m for m in (iconeu_res, ecmwf_res, aifs_res, gfs_res) if m is not None]
        if not models_raw:
            raise RuntimeError("Hiçbir küresel NWP/AI modelinden veri alınamadı.")

        report("81 il ve 973 ilçe için Zirve Doğruluk v3 (4 Model + MOS + 925 hPa + Bulut/SST) harmanlaması yapılıyor...")
        now_utc = datetime.now(timezone.utc)
        forecasts_map = await asyncio.to_thread(
            build_blended_forecasts,
            models_raw,
            live_obs,
            locations,
            now_utc,
            history_obs,
        )

        elapsed = round(time.perf_counter() - t0, 1)
        meta_updates = {
            "last_sync_utc": now_utc.isoformat(),
            "sync_duration_sec": str(elapsed),
            "schema_version": FORECAST_SCHEMA_VERSION,
            "blending_engine": "peak_accuracy_v5_cov_hres_6h",
            "models_active": ",".join(m.model_name.upper() for m in models_raw),
            "ecmwf_run": ecmwf_res.run_time_utc.isoformat() if ecmwf_res else "",
            "aifs_run": aifs_res.run_time_utc.isoformat() if aifs_res else "",
            "iconeu_run": iconeu_res.run_time_utc.isoformat() if iconeu_res else "",
            "gfs_run": gfs_res.run_time_utc.isoformat() if gfs_res else "",
            "ground_station_count": str(len(live_obs)),
            "mos_history_reports": str(len(history_obs)),
            "location_count": str(len(forecasts_map)),
        }

        report("Hesaplanan tahminler veritabanına kaydediliyor...")
        await asyncio.to_thread(save_all_forecasts, forecasts_map, meta_updates, DB_PATH)
        report(f"Güncelleme tamamlandı ({len(forecasts_map)} konum, {len(live_obs)} canlı istasyon, {elapsed} sn).")
        return meta_updates

    except Exception as exc:
        SYNC_STATE.last_error = str(exc)
        SYNC_STATE.status_message = f"Hata: {exc}"
        logger.exception("Full sync failed")
        raise
    finally:
        SYNC_STATE.is_syncing = False


async def periodic_scheduler_loop(interval_hours: float = 0.5) -> None:
    while True:
        await asyncio.sleep(interval_hours * 3600.0)
        try:
            await run_full_sync()
        except Exception as exc:
            logger.error("Scheduled background sync error: %s", exc)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    meta = asyncio.run(run_full_sync())
    print("SYNC COMPLETE:", json.dumps(meta, indent=2, ensure_ascii=False))
