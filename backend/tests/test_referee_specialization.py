"""Unit tests verifying Geographic/Parameter Model Specialization and 3-Model Outlier Referee."""

import numpy as np
from backend.engine.physics import _apply_referee_outlier_penalty, _compute_specialized_base_weights


def main() -> None:
    m_names = ["iconeu", "ecmwf", "gfs"]
    v_masks = [np.array([True, True]), np.array([True, True]), np.array([True, True])]
    leads = np.array([24.0, 144.0], dtype=np.float64)
    v_masks[0][1] = False  # ICON-EU ends at 120h
    # Location 0: flat continental plain (c_topo=0.05); Location 1: steep Black Sea mountain coast (c_topo=0.95)
    c_topo = np.array([0.05, 0.95], dtype=np.float32)

    w_thermo = _compute_specialized_base_weights(m_names, v_masks, leads, c_topo, "thermo")
    w_wind = _compute_specialized_base_weights(m_names, v_masks, leads, c_topo, "wind")

    print("24h Thermo Plain (Konya-like):", {m: round(float(w_thermo[i, 0, 0]), 3) for i, m in enumerate(m_names)})
    print("24h Thermo Steep Coast (Rize-like):", {m: round(float(w_thermo[i, 0, 1]), 3) for i, m in enumerate(m_names)})
    print("24h Wind Steep Coast:", {m: round(float(w_wind[i, 0, 1]), 3) for i, m in enumerate(m_names)})

    assert w_thermo[1, 0, 0] > w_thermo[0, 0, 0], "ECMWF must lead on flat continental plains!"
    assert w_thermo[0, 0, 1] > w_thermo[1, 0, 1], "ICON-EU must lead on steep coastal/mountain terrain!"
    assert w_wind[0, 0, 1] > 0.58, "ICON-EU must dominate steep coastal wind!"

    # Test 1: Borderline Snow Day (ICON-EU=1.0°C, ECMWF=1.2°C, Rogue GFS=8.0°C)
    vals = np.array([
        [[1.0, 1.0], [0.0, 0.0]],
        [[1.2, 1.2], [5.0, 5.0]],
        [[8.0, 8.0], [16.0, 16.0]],
    ], dtype=np.float32)
    w_ref = _apply_referee_outlier_penalty(vals, w_thermo, v_masks, m_names, tau=1.5, sigma=1.4)
    blended_24h = float(np.sum(w_ref[:, 0, 0] * vals[:, 0, 0]))
    naive_24h = float(np.sum(w_thermo[:, 0, 0] * vals[:, 0, 0]))
    print(f"Snow-boundary test -> Naive avg: {naive_24h:.2f}°C vs Referee avg: {blended_24h:.2f}°C (GFS weight damped to {w_ref[2,0,0]:.4f})")
    assert blended_24h < 1.30, f"Referee failed to protect snow regime: got {blended_24h}"

    # Test 2: ECMWF (1.5°C) vs ICON-EU (7.5°C) tie-broken by GFS referee (1.8°C)
    vals_tie = np.array([
        [[7.5, 7.5], [0.0, 0.0]],
        [[1.5, 1.5], [5.0, 5.0]],
        [[1.8, 1.8], [5.2, 5.2]],
    ], dtype=np.float32)
    w_tie = _apply_referee_outlier_penalty(vals_tie, w_thermo, v_masks, m_names, tau=1.5, sigma=1.4)
    blended_tie = float(np.sum(w_tie[:, 0, 1] * vals_tie[:, 0, 1]))
    print(f"GFS Referee tie-breaker (ECMWF=1.5, ICON=7.5, GFS=1.8) -> Result: {blended_tie:.2f}°C")
    assert blended_tie < 2.2, f"GFS referee failed to break tie toward 1.5-1.8°C consensus: {blended_tie}"

    # Test 3: Day 6 (144h) 2-model extreme GFS divergence (ECMWF=5.0°C vs GFS=16.0°C)
    blended_144h = float(np.sum(w_ref[:, 1, 0] * vals[:, 1, 0]))
    print(f"144h Long-range divergence (ECMWF=5.0, GFS=16.0) -> Result: {blended_144h:.2f}°C (GFS damped to {w_ref[2,1,0]:.3f})")
    assert w_ref[2, 1, 0] < 0.09

    print("[PASS] All specialization & referee unit tests passed!")


if __name__ == "__main__":
    main()
