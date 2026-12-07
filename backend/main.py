"""
FastAPI server providing sub-millisecond access to 81 provinces & 973 districts
weather forecasts and serving the minimalist Turkish PWA frontend.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import math
from pathlib import Path
import re
import unicodedata
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .db import DB_PATH, get_forecast, get_forecast_count, get_sync_meta, init_db
from .engine.pipeline import FORECAST_SCHEMA_VERSION, SYNC_STATE, load_locations, periodic_scheduler_loop, run_full_sync

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hava_durumu.api")

ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT_DIR / "frontend"

LOCATIONS: list[dict[str, Any]] = []
LOCATIONS_BY_ID: dict[str, dict[str, Any]] = {}
SEARCHABLE_LOCATIONS: list[dict[str, Any]] = []
PROVINCES_TREE: list[dict[str, Any]] = []


def normalize_query(q: str) -> str:
    m = str.maketrans({
        "İ": "i", "I": "i", "ı": "i",
        "Ş": "s", "ş": "s",
        "Ğ": "g", "ğ": "g",
        "Ü": "u", "ü": "u",
        "Ö": "o", "ö": "o",
        "Ç": "c", "ç": "c",
        "â": "a", "Â": "a", "î": "i", "Î": "i", "û": "u", "Û": "u",
    })
    s = q.translate(m).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _prepare_location_indexes() -> None:
    global LOCATIONS, LOCATIONS_BY_ID, SEARCHABLE_LOCATIONS, PROVINCES_TREE
    LOCATIONS = load_locations()
    LOCATIONS_BY_ID = {loc["id"]: loc for loc in LOCATIONS}

    # Hide duplicate non-metropolitan "Merkez" ilce rows in search dropdown when province row already represents it,
    # while keeping all 973 districts accessible in /api/provinces and /api/forecast/{id}.
    redundant_merkez_ids = {
        loc["merkez_district_id"]
        for loc in LOCATIONS
        if loc["kind"] == "il" and loc.get("merkez_district_id")
    }

    searchable = []
    for loc in LOCATIONS:
        if loc["id"] in redundant_merkez_ids:
            continue
        item = {
            "id": loc["id"],
            "kind": loc["kind"],
            "plate": loc["plate"],
            "province": loc["province"],
            "district": loc["district"],
            "display_name": loc["display_name"],
            "subtitle": loc["subtitle"],
            "elevation_m": loc["elevation_m"],
            "population": loc["population"],
            "lat": loc["lat"],
            "lon": loc["lon"],
            "_norm_name": normalize_query(loc["display_name"]),
            "_norm_dist": normalize_query(loc["district"]),
            "_norm_prov": normalize_query(loc["province"]),
            "_search": loc["search_text"],
        }
        searchable.append(item)
    SEARCHABLE_LOCATIONS = searchable

    # Build 81 provinces -> 973 districts selector structure
    by_plate: dict[int, dict[str, Any]] = {}
    for loc in LOCATIONS:
        pl = loc["plate"]
        if loc["kind"] == "il":
            by_plate[pl] = {
                "id": loc["id"],
                "plate": pl,
                "name": loc["province"],
                "elevation_m": loc["elevation_m"],
                "districts": [],
            }
    for loc in LOCATIONS:
        if loc["kind"] == "ilce":
            by_plate[loc["plate"]]["districts"].append({
                "id": loc["id"],
                "name": loc["district"],
                "display_name": loc["display_name"],
                "elevation_m": loc["elevation_m"],
            })
    PROVINCES_TREE = [by_plate[k] for k in sorted(by_plate.keys())]


@asynccontextmanager
async def lifespan(app: FastAPI):
    from datetime import datetime, timezone

    init_db(DB_PATH)
    _prepare_location_indexes()

    meta = get_sync_meta(DB_PATH)
    needs_sync = (
        get_forecast_count(DB_PATH) < len(LOCATIONS)
        or meta.get("schema_version") != FORECAST_SCHEMA_VERSION
    )
    if not needs_sync:
        sample_fc = get_forecast("il-34", DB_PATH)
        sample_days = (sample_fc or {}).get("daily") or []
        if not sample_days or not sample_days[0].get("slots"):
            needs_sync = True
    if not needs_sync:
        last_str = meta.get("last_sync_utc", "")
        try:
            last_dt = datetime.fromisoformat(last_str)
            if (datetime.now(timezone.utc) - last_dt).total_seconds() > 25 * 60:
                needs_sync = True
        except Exception:
            needs_sync = True

    bg_tasks: list[asyncio.Task] = []
    if needs_sync:
        logger.info("Forecast DB empty, schema upgraded, or older than 25 min; starting background sync immediately...")
        bg_tasks.append(asyncio.create_task(run_full_sync()))

    bg_tasks.append(asyncio.create_task(periodic_scheduler_loop(interval_hours=0.5)))
    try:
        yield
    finally:
        for t in bg_tasks:
            t.cancel()


app = FastAPI(
    title="Türkiye Hassas Hava Durumu Sunucusu",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _public_loc_dict(it: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": it["id"],
        "kind": it["kind"],
        "plate": it["plate"],
        "province": it["province"],
        "district": it["district"],
        "display_name": it["display_name"],
        "subtitle": it["subtitle"],
        "elevation_m": it["elevation_m"],
        "lat": it["lat"],
        "lon": it["lon"],
    }


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    meta = get_sync_meta(DB_PATH)
    count = get_forecast_count(DB_PATH)
    return {
        "ok": True,
        "ready": count >= len(LOCATIONS) and len(LOCATIONS) > 0,
        "forecast_count": count,
        "total_locations": len(LOCATIONS),
        "provinces_count": 81,
        "districts_count": 973,
        "is_syncing": SYNC_STATE.is_syncing,
        "status_message": SYNC_STATE.status_message,
        "last_error": SYNC_STATE.last_error,
        "meta": meta,
    }


@app.get("/api/locations")
def api_search_locations(
    q: str = Query("", max_length=80),
    limit: int = Query(12, ge=1, le=100),
) -> list[dict[str, Any]]:
    nq = normalize_query(q)
    if not nq:
        # Default popular major cities across Turkey
        default_ids = ["il-34", "il-06", "il-35", "il-07", "il-16", "il-01", "il-61", "il-25", "il-42", "il-21", "il-55", "il-27"]
        lookup = {it["id"]: it for it in SEARCHABLE_LOCATIONS}
        return [_public_loc_dict(lookup[i]) for i in default_ids if i in lookup][:limit]

    tokens = nq.split()
    scored: list[tuple[float, dict[str, Any]]] = []
    for it in SEARCHABLE_LOCATIONS:
        hay = it["_search"]
        if not all(tok in hay for tok in tokens):
            continue

        score = 0.0
        if it["_norm_prov"] == nq and it["kind"] == "il":
            score += 1000.0
        elif it["_norm_dist"] == nq:
            score += 900.0
        elif it["_norm_name"] == nq:
            score += 880.0
        elif it["_norm_prov"].startswith(nq) and it["kind"] == "il":
            score += 750.0
        elif it["_norm_dist"].startswith(nq):
            score += 700.0
        elif it["_norm_prov"].startswith(nq):
            score += 500.0
        else:
            score += 250.0

        # Subtle tie-breaker by population
        score += min(80.0, math.log10(max(it["population"], 100)) * 10.0)
        scored.append((score, it))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [_public_loc_dict(it) for _, it in scored[:limit]]


@app.get("/api/provinces")
def api_provinces() -> list[dict[str, Any]]:
    return PROVINCES_TREE


@app.get("/api/nearest")
def api_nearest(
    lat: float = Query(..., ge=34.0, le=43.5),
    lon: float = Query(..., ge=24.5, le=46.0),
) -> dict[str, Any]:
    best_loc = None
    best_d = 1e9
    p1 = math.radians(lat)
    for loc in LOCATIONS:
        # Prefer specific districts when user shares GPS inside a city
        p2 = math.radians(loc["lat"])
        dp = math.radians(loc["lat"] - lat)
        dl = math.radians(loc["lon"] - lon)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        d_km = 2.0 * 6371.0 * math.asin(math.sqrt(a))
        if loc["kind"] == "il" and loc.get("is_metropolitan"):
            d_km += 2.5  # Slight preference for exact district (e.g. Kadıköy / Beşiktaş over generic İstanbul)
        if d_km < best_d:
            best_d = d_km
            best_loc = loc

    if not best_loc:
        raise HTTPException(status_code=404, detail="En yakın konum bulunamadı.")
    return {
        "id": best_loc["id"],
        "display_name": best_loc["display_name"],
        "distance_km": round(best_d, 1),
    }


@app.get("/api/forecast/{location_id}")
def api_get_forecast(location_id: str, response: Response) -> dict[str, Any]:
    if location_id not in LOCATIONS_BY_ID:
        raise HTTPException(status_code=404, detail="Geçersiz il veya ilçe kimliği.")
    data = get_forecast(location_id, DB_PATH)
    if data is None:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "Meteoroloji sunucusu ilk ham GRIB2 verilerini indirip işliyor, lütfen kısa süre bekleyin.",
                "status": SYNC_STATE.status_message,
            },
        )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return data


# Serve PWA static assets
if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


@app.get("/manifest.webmanifest")
def pwa_manifest():
    return FileResponse(str(FRONTEND_DIR / "manifest.webmanifest"), media_type="application/manifest+json")


@app.get("/sw.js")
def pwa_sw():
    return FileResponse(
        str(FRONTEND_DIR / "sw.js"),
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(
            str(index_file),
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )
    return {"message": "Frontend henüz oluşturulmadı."}
