"""
Static PWA + 1,054 Forecast JSON Builder & 14-Day MOS State Persistence Tool.

Designed for 0 TL/month automated GitHub Actions (16 GB RAM) + Cloudflare Pages / GitHub Pages deployment:
  1. Restores rolling 14-day MOS station learning memory (`mos_state.json.gz` or `mos_seed.json.gz`) into SQLite.
  2. Runs the full 4-model raw GRIB2 + live METAR/MGM SYNOP + MOS blending pipeline (`run_full_sync`).
  3. Saves updated 14-day MOS station learning memory back to `mos_state.json.gz` (~250 KB compressed).
  4. Validates all 1,054 forecasts (81 provinces + 973 districts) for schema & physical completeness.
  5. Exports a ready-to-deploy static CDN bundle (`dist/`) with Cloudflare Pages `_headers` and `.nojekyll`.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import gzip
import json
import logging
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.db import DB_PATH, get_connection, get_sync_meta, init_db  # noqa: E402
from backend.engine.mos import init_mos_tables  # noqa: E402
from backend.engine.pipeline import (  # noqa: E402
    DATA_DIR,
    FORECAST_SCHEMA_VERSION,
    load_locations,
    run_full_sync,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hava_durumu.static_builder")

FRONTEND_DIR = ROOT_DIR / "frontend"
MOS_STATE_PATH = DATA_DIR / "mos_state.json.gz"
MOS_SEED_PATH = DATA_DIR / "mos_seed.json.gz"


def export_mos_state(target_gz_path: Path, db_path: Path = DB_PATH) -> dict[str, int]:
    """Exports 14-day rolling `mos_station_bias` and `mos_predictions` into a compact `.json.gz` snapshot."""
    init_db(db_path)
    init_mos_tables(db_path)
    cutoff_old = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%dT%H:00:00Z")

    with get_connection(db_path) as conn:
        bias_rows = conn.execute(
            """
            SELECT station_id, model_name, is_day, lat, lon, elev_m,
                   ema_bias_t, ema_bias_td, ema_mae_t, n_samples, updated_utc
            FROM mos_station_bias
            ORDER BY station_id, model_name, is_day
            """
        ).fetchall()

        pred_rows = conn.execute(
            """
            SELECT station_id, valid_hour_utc, model_name, pred_temp_c, pred_dewp_c, verified
            FROM mos_predictions
            WHERE valid_hour_utc >= ?
            ORDER BY valid_hour_utc ASC
            """,
            (cutoff_old,),
        ).fetchall()

    payload = {
        "version": 1,
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "bias": bias_rows,
        "predictions": pred_rows,
    }
    target_gz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_gz_path.with_suffix(".tmp.gz")
    raw_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with gzip.open(tmp_path, "wb", compresslevel=6) as gz:
        gz.write(raw_bytes)
    tmp_path.replace(target_gz_path)

    size_kb = round(target_gz_path.stat().st_size / 1024.0, 1)
    logger.info(
        "Exported MOS state -> %s (%s KB; %d station-model biases, %d rolling predictions)",
        target_gz_path.name,
        size_kb,
        len(bias_rows),
        len(pred_rows),
    )
    return {"bias_count": len(bias_rows), "pred_count": len(pred_rows)}


def import_mos_state_if_needed(db_path: Path = DB_PATH) -> None:
    """Restores MOS state from `mos_state.json.gz` (or initial `mos_seed.json.gz`) into SQLite before sync."""
    init_db(db_path)
    init_mos_tables(db_path)

    source_path: Path | None = None
    if MOS_STATE_PATH.exists():
        source_path = MOS_STATE_PATH
    elif MOS_SEED_PATH.exists():
        with get_connection(db_path) as conn:
            existing_bias = int(conn.execute("SELECT COUNT(*) FROM mos_station_bias").fetchone()[0])
        if existing_bias == 0:
            source_path = MOS_SEED_PATH

    if source_path is None:
        logger.info("No external MOS snapshot needed or found; using current SQLite MOS tables.")
        return

    try:
        with gzip.open(source_path, "rb") as gz:
            payload = json.loads(gz.read().decode("utf-8"))
    except Exception as exc:
        logger.warning("Failed to read MOS snapshot %s: %s", source_path, exc)
        return

    bias_rows = payload.get("bias") or []
    pred_rows = payload.get("predictions") or []

    with get_connection(db_path) as conn:
        if bias_rows:
            conn.executemany(
                """
                INSERT INTO mos_station_bias (
                    station_id, model_name, is_day, lat, lon, elev_m,
                    ema_bias_t, ema_bias_td, ema_mae_t, n_samples, updated_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_id, model_name, is_day) DO UPDATE SET
                    lat=excluded.lat,
                    lon=excluded.lon,
                    elev_m=excluded.elev_m,
                    ema_bias_t=excluded.ema_bias_t,
                    ema_bias_td=excluded.ema_bias_td,
                    ema_mae_t=excluded.ema_mae_t,
                    n_samples=excluded.n_samples,
                    updated_utc=excluded.updated_utc
                WHERE excluded.updated_utc >= mos_station_bias.updated_utc;
                """,
                bias_rows,
            )
        if pred_rows:
            conn.executemany(
                """
                INSERT INTO mos_predictions (
                    station_id, valid_hour_utc, model_name, pred_temp_c, pred_dewp_c, verified
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_id, valid_hour_utc, model_name) DO UPDATE SET
                    verified = MAX(mos_predictions.verified, excluded.verified);
                """,
                pred_rows,
            )
        conn.commit()

    logger.info(
        "Restored MOS memory from %s (%d bias rows, %d prediction rows)",
        source_path.name,
        len(bias_rows),
        len(pred_rows),
    )


def _build_compact_locations_index(locations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for loc in locations:
        compact.append({
            "id": loc["id"],
            "kind": loc["kind"],
            "plate": loc["plate"],
            "province": loc["province"],
            "district": loc["district"],
            "display_name": loc["display_name"],
            "subtitle": loc["subtitle"],
            "elevation_m": loc["elevation_m"],
            "population": loc["population"],
            "lat": round(float(loc["lat"]), 5),
            "lon": round(float(loc["lon"]), 5),
            "is_metropolitan": bool(loc.get("is_metropolitan")),
            "merkez_district_id": loc.get("merkez_district_id"),
            "search_text": loc["search_text"],
        })
    return compact


def _validate_forecast_payload(loc_id: str, fc: dict[str, Any]) -> None:
    if not isinstance(fc, dict):
        raise ValueError(f"{loc_id}: Forecast payload is not a dict")
    cur = fc.get("current") or {}
    daily = fc.get("daily") or []
    hourly = fc.get("hourly") or []
    if "temp" not in cur or not (-45 <= int(cur["temp"]) <= 58):
        raise ValueError(f"{loc_id}: Out-of-range current.temp={cur.get('temp')}")
    if len(daily) < 10:
        raise ValueError(f"{loc_id}: Expected 10 daily entries, got {len(daily)}")
    if len(hourly) < 20:
        raise ValueError(f"{loc_id}: Expected >=20 hourly entries, got {len(hourly)}")
    today_slots = daily[0].get("slots") or []
    if not today_slots:
        raise ValueError(f"{loc_id}: daily[0].slots is empty")
    if today_slots[0].get("time_label") != "Şimdi":
        raise ValueError(f"{loc_id}: daily[0].slots[0] must start at 'Şimdi', got {today_slots[0].get('time_label')}")


def export_static_bundle(output_dir: Path, db_path: Path = DB_PATH) -> None:
    locations = load_locations()
    expected_ids = {loc["id"] for loc in locations}
    meta = get_sync_meta(db_path)

    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT location_id, payload_json FROM forecasts").fetchall()

    forecasts_by_id: dict[str, str] = {}
    sample_updated_at = meta.get("last_sync_utc") or datetime.now(timezone.utc).isoformat()

    for loc_id, raw_json in rows:
        if loc_id not in expected_ids:
            continue
        parsed = json.loads(raw_json)
        _validate_forecast_payload(loc_id, parsed)
        forecasts_by_id[loc_id] = raw_json
        if loc_id == "il-34" and parsed.get("updated_at"):
            sample_updated_at = parsed["updated_at"]

    missing = expected_ids - set(forecasts_by_id.keys())
    if missing:
        raise RuntimeError(
            f"Static build aborted: {len(missing)} locations missing from DB (e.g. {sorted(missing)[:5]})"
        )

    # Build into clean staging folder first, then replace output_dir
    staging_dir = output_dir.parent / f".{output_dir.name}_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy frontend PWA files
    shutil.copytree(FRONTEND_DIR / "assets", staging_dir / "assets")
    shutil.copy2(FRONTEND_DIR / "manifest.webmanifest", staging_dir / "manifest.webmanifest")
    shutil.copy2(FRONTEND_DIR / "sw.js", staging_dir / "sw.js")

    # Mark index.html with data-mode="static" so client never fires /api/* requests on static CDN
    index_html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    if 'data-mode="' in index_html:
        index_html = index_html.replace('data-mode="auto"', 'data-mode="static"')
    else:
        index_html = index_html.replace('<html lang="tr">', '<html lang="tr" data-mode="static">', 1)
    (staging_dir / "index.html").write_text(index_html, encoding="utf-8")

    # 2. Write Cloudflare Pages `_headers` + GitHub Pages `.nojekyll`
    headers_content = "\n".join([
        "/index.html",
        "  Cache-Control: public, max-age=0, must-revalidate",
        "/",
        "  Cache-Control: public, max-age=0, must-revalidate",
        "/sw.js",
        "  Cache-Control: no-cache, no-store, must-revalidate",
        "/data/meta.json",
        "  Cache-Control: no-cache, no-store, must-revalidate",
        "/data/forecasts/*",
        "  Cache-Control: public, max-age=0, must-revalidate",
        "/data/locations_index.json",
        "  Cache-Control: public, max-age=86400",
        "/assets/*",
        "  Cache-Control: public, max-age=86400",
        "",
    ])
    (staging_dir / "_headers").write_text(headers_content, encoding="utf-8")
    (staging_dir / ".nojekyll").write_text("", encoding="utf-8")

    # 3. Write static data files (`meta.json`, `locations_index.json`, `forecasts/{id}.json`)
    data_out = staging_dir / "data"
    fc_out = data_out / "forecasts"
    fc_out.mkdir(parents=True, exist_ok=True)

    compact_locs = _build_compact_locations_index(locations)
    (data_out / "locations_index.json").write_text(
        json.dumps(compact_locs, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    meta_payload = {
        "mode": "static",
        "updated_at": sample_updated_at,
        "schema_version": FORECAST_SCHEMA_VERSION,
        "forecast_count": len(forecasts_by_id),
        "provinces_count": 81,
        "districts_count": 973,
        "sync_meta": meta,
    }
    (data_out / "meta.json").write_text(
        json.dumps(meta_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    for loc_id, raw_json in forecasts_by_id.items():
        (fc_out / f"{loc_id}.json").write_text(raw_json, encoding="utf-8")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    staging_dir.rename(output_dir)

    logger.info(
        "Static site bundle ready at %s (%d forecast JSON files + PWA shell, updated_at=%s)",
        output_dir,
        len(forecasts_by_id),
        sample_updated_at,
    )


async def async_main(args: argparse.Namespace) -> None:
    if args.export_seed_only:
        export_mos_state(MOS_SEED_PATH, DB_PATH)
        return

    import_mos_state_if_needed(DB_PATH)

    if not args.skip_sync:
        await run_full_sync(force_download=args.force_download)

    export_mos_state(MOS_STATE_PATH, DB_PATH)
    export_static_bundle(Path(args.output).resolve(), DB_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build static PWA bundle & persist 14-day MOS state.")
    parser.add_argument("--output", default=str(ROOT_DIR / "dist"), help="Target static output directory")
    parser.add_argument("--skip-sync", action="store_true", help="Build static files from existing SQLite DB")
    parser.add_argument("--force-download", action="store_true", help="Force fresh GRIB2 download")
    parser.add_argument("--export-seed-only", action="store_true", help="Export current DB MOS tables to mos_seed.json.gz")
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
