"""
Comprehensive integrity, 4-model (Physics + AI), optical cloud, MOS learning, and
meteorological verification suite across ALL 81 provinces and ALL 973 districts of Turkey.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
import sys
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.engine.physics import compute_effective_cloud
LOCS_PATH = ROOT_DIR / "backend" / "data" / "turkey_locations.json"
DB_PATH = ROOT_DIR / "backend" / "data" / "forecasts.sqlite3"


def main() -> None:
    # 1. Optical thin-cirrus test
    c_cirrus = compute_effective_cloud(
        np.array([[92.0]], dtype=np.float32),
        np.array([[0.0]], dtype=np.float32),
        np.array([[0.0]], dtype=np.float32),
        np.array([[92.0]], dtype=np.float32),
    )
    assert float(c_cirrus[0, 0]) < 26.0, f"Thin cirrus should not trigger cloudy/overcast: got {c_cirrus[0, 0]}"
    print(f"[PASS] Optical cirrus filter verified: 92% high cirrus -> {float(c_cirrus[0,0]):.1f}% effective cloud (Açık).")

    locs = json.loads(LOCS_PATH.read_text(encoding="utf-8"))
    provs = [x for x in locs if x["kind"] == "il"]
    dists = [x for x in locs if x["kind"] == "ilce"]
    assert len(provs) == 81, f"Expected 81 provinces, got {len(provs)}"
    assert len(dists) == 973, f"Expected 973 districts, got {len(dists)}"

    conn = sqlite3.connect(str(DB_PATH))
    meta = dict(conn.execute("SELECT key, value FROM sync_meta").fetchall())
    rows = dict(conn.execute("SELECT location_id, payload_json FROM forecasts").fetchall())
    mos_count = conn.execute("SELECT COUNT(*) FROM mos_station_bias").fetchone()[0]
    mos_samples = conn.execute(
        "SELECT station_id, model_name, is_day, ROUND(ema_bias_t, 2), n_samples FROM mos_station_bias ORDER BY n_samples DESC LIMIT 8"
    ).fetchall()
    conn.close()

    print("\n=== SYNC METADATA (v3 PEAK ACCURACY) ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")

    print(f"\n=== MOS SELF-LEARNING MEMORY ===")
    print(f"  Learned station-model-regime entries: {mos_count}")
    for row in mos_samples:
        print(f"    {row[0]:14s} | model={row[1]:6s} | day={row[2]} | bias_T={row[3]:+.2f}°C | samples={row[4]}")

    assert len(rows) == 1054, f"Expected 1054 forecasts in DB, got {len(rows)}"
    assert mos_count > 100, f"Expected >100 learned MOS entries from 18h SYNOP/METAR history, got {mos_count}"

    for loc in locs:
        lid = loc["id"]
        assert lid in rows, f"Missing forecast for {lid} ({loc['display_name']})"
        fc = json.loads(rows[lid])

        cur = fc["current"]
        assert -48 <= cur["temp"] <= 55, f"Unrealistic current temp at {loc['display_name']}: {cur['temp']}"
        assert -60 <= cur["feels_like"] <= 65, f"Unrealistic feels_like at {loc['display_name']}: {cur['feels_like']}"
        assert 2 <= cur["humidity"] <= 100, f"Invalid humidity at {loc['display_name']}: {cur['humidity']}"
        assert 0 <= cur["wind_kmh"] <= 220, f"Invalid wind at {loc['display_name']}: {cur['wind_kmh']}"
        assert 950 <= cur["pressure_hpa"] <= 1065, f"Invalid pressure at {loc['display_name']}: {cur['pressure_hpa']}"
        assert cur["summary"] and len(cur["summary"]) > 10
        assert not math.isnan(cur["temp"])

        assert len(fc["hourly"]) >= 24
        assert len(fc["daily"]) == 10
        required_daily_keys = {
            "date", "day_label", "full_date_tr", "temp_min", "temp_max",
            "feels_min", "feels_max", "condition", "condition_tr", "summary",
            "precip_prob", "precip_mm", "wind_kmh", "wind_gust_kmh", "wind_dir",
            "humidity", "pressure_hpa", "sunrise", "sunset", "slots",
        }
        for d_i, d in enumerate(fc["daily"]):
            missing_k = required_daily_keys - set(d.keys())
            assert not missing_k, f"Missing daily detail keys {missing_k} on {d.get('date')} at {loc['display_name']}"
            if d_i == 0:
                assert len(d["slots"]) >= 1 and d["slots"][0]["time_label"] == "Şimdi", (
                    f"Today slots must start at Şimdi at {loc['display_name']}, got {d['slots'][:1]}"
                )
            else:
                assert len(d["slots"]) >= 8, f"Expected >=8 daily detail slots on {d['date']} at {loc['display_name']}, got {len(d['slots'])}"
            assert d["temp_min"] <= d["temp_max"], f"min > max on {d['date']} at {loc['display_name']}"
            assert 0 <= d["precip_prob"] <= 100
            assert 950 <= d["pressure_hpa"] <= 1065

    print("\n[PASS] All 81 provinces and 973 districts (1,054/1,054) passed v3 4-model + MOS + 10-day verification with ZERO errors!")

    by_name = {loc["display_name"]: json.loads(rows[loc["id"]]) for loc in locs}
    pairs = [
        ("Antalya", "Korkuteli, Antalya"),
        ("Artvin Merkez", "Hopa, Artvin"),
        ("Bartın Merkez", "Ulus, Bartın"),
        ("Fındıklı, Rize", "Çamlıhemşin, Rize"),
        ("Osmangazi, Bursa", "Keles, Bursa"),
        ("Iğdır Merkez", "Yakutiye, Erzurum"),
        ("Kadıköy, İstanbul", "Çatalca, İstanbul"),
    ]
    print("\n=== TOPOGRAPHIC, SYNOP & MICROCLIMATE CONTRAST CHECK ===")
    for a_name, b_name in pairs:
        fa = by_name[a_name]
        fb = by_name[b_name]
        print(
            f"  {a_name:20s} ({fa['location']['elevation_m']:4d}m): şu an {fa['current']['temp']:3d}°C "
            f"(Gündüz {fa['daily'][0]['temp_max']:3d}° / Gece {fa['daily'][0]['temp_min']:3d}°) | {fa['current']['condition_tr']}"
        )
        print(
            f"  {b_name:20s} ({fb['location']['elevation_m']:4d}m): şu an {fb['current']['temp']:3d}°C "
            f"(Gündüz {fb['daily'][0]['temp_max']:3d}° / Gece {fb['daily'][0]['temp_min']:3d}°) | {fb['current']['condition_tr']}"
        )
        print("  ---")


if __name__ == "__main__":
    main()
