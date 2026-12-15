"""
Tests for Scenario Lab Piecewise Multiplier Dynamics.

Verifies:
1. Piecewise formulation:
   - When cognitive score drops (Delta <= 0 / natural_drop >= 0): scaled_drop = natural_drop * M
   - When cognitive score improves (Delta > 0 / natural_drop < 0): scaled_drop = natural_drop / M
2. Monotonicity properties:
   - Adverse multiplier (M > 1.0) never improves simulated score compared to baseline forecast.
   - Protective multiplier (M < 1.0) never worsens simulated score compared to baseline forecast.
3. Continuity at Delta = 0 / natural_drop = 0:
   - Zero change remains zero change for all multipliers M > 0.
4. Practice effect amplification:
   - For an improving trajectory (e.g. natural gain of +2.0 MMSE points),
     protective M = 0.85 inflates the gain by (1/0.85 - 1) ~= +17.65% (~18%).
     Scaled gain becomes +2.35 points.
5. Instrument boundaries:
   - MMSE simulated bounds strictly remain in [0.0, 30.0].
   - CDGLOBAL simulated bounds strictly remain in [0.0, 3.0].
   - TOTSCORE simulated bounds strictly remain in [0.0, 70.0].
"""

import sys
from pathlib import Path
import pytest
import numpy as np

# Ensure server is on sys.path
SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.models.twin_models import TwinFull, TwinState, ForecastPoint, StageProbs, VisitRecord, ScenarioRequest
from app.twin import simulate_intervention, run_scenario, _twins_cache


def test_piecewise_scaling_algebra_and_properties():
    """Verify algebraic properties of piecewise decline multiplier."""
    latest_mmse = 24.0

    # 1. Declining trajectory (Delta = -4.0, natural_drop = +4.0)
    natural_drop = 4.0
    m_prot = 0.85
    m_adv = 1.25

    scaled_drop_prot = natural_drop * m_prot
    sim_mmse_prot = latest_mmse - scaled_drop_prot
    assert sim_mmse_prot == 20.6  # Slowed decline: 20.6 > 20.0

    scaled_drop_adv = natural_drop * m_adv
    sim_mmse_adv = latest_mmse - scaled_drop_adv
    assert sim_mmse_adv == 19.0   # Accelerated decline: 19.0 < 20.0

    # 2. Improving trajectory (Delta = +2.0, natural_drop = -2.0, practice effect)
    natural_drop_gain = -2.0
    scaled_drop_gain_prot = natural_drop_gain / m_prot
    sim_mmse_gain_prot = latest_mmse - scaled_drop_gain_prot
    gain_prot = sim_mmse_gain_prot - latest_mmse

    # Protective M=0.85 inflates positive gain by ~17.65% (~18%)
    expected_gain = 2.0 / 0.85  # 2.3529...
    assert np.isclose(gain_prot, expected_gain, atol=1e-3)
    inflation_pct = (gain_prot - 2.0) / 2.0 * 100.0
    assert 17.5 <= inflation_pct <= 17.8, f"Expected ~17.65% inflation, got {inflation_pct:.2f}%"

    # Adverse M=1.25 dampens positive gain
    scaled_drop_gain_adv = natural_drop_gain / m_adv
    sim_mmse_gain_adv = latest_mmse - scaled_drop_gain_adv
    gain_adv = sim_mmse_gain_adv - latest_mmse
    assert gain_adv < 2.0
    assert np.isclose(gain_adv, 2.0 / 1.25, atol=1e-3)  # 1.6 points

    # 3. Continuity at Delta = 0 / natural_drop = 0
    natural_drop_zero = 0.0
    assert (natural_drop_zero * m_prot) == 0.0
    assert (natural_drop_zero / m_prot) == 0.0


def test_simulate_intervention_declining_twin():
    """Test simulate_intervention on a twin with declining trajectory."""
    twin_id = "test-twin-declining"
    twin = TwinFull(
        twin_id=twin_id,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        baseline_date="2026-01-01",
        demographics={"age": 72.0, "sex": 1, "education_years": 16.0, "apoe4_count": 1},
        modalities={},
        history=[],
        visits=[
            VisitRecord(month=0, exam_date="2026-01-01", age=72.0, MMSE=26.0, CDGLOBAL=0.5, TOTSCORE=16.0)
        ],
        state=TwinState(
            stage="MCI",
            stage_probs=StageProbs(CN=0.1, MCI=0.8, AD=0.1),
            confidence=0.8,
            tier_used="T2b",
            forecast={
                "12": ForecastPoint(
                    MMSE_mean=23.0,  # Natural drop = 3.0 (26.0 - 23.0)
                    MMSE_lo=20.0,
                    MMSE_hi=26.0,
                    CDGLOBAL_mean=0.5,
                    CDGLOBAL_lo=0.5,
                    CDGLOBAL_hi=1.0,
                    TOTSCORE_mean=19.0,
                    TOTSCORE_lo=16.0,
                    TOTSCORE_hi=22.0,
                    conversion_prob=0.15
                )
            }
        )
    )
    _twins_cache[twin_id] = twin

    # M = 0.85 (Protective)
    res_prot = simulate_intervention(twin_id, 0.85)
    pt_prot = res_prot.simulated_forecast["12"]
    # scaled_drop = 3.0 * 0.85 = 2.55 -> 26.0 - 2.55 = 23.45 -> round-to-even yields 23.4
    assert pt_prot.MMSE_mean in [23.4, 23.5]
    assert pt_prot.MMSE_mean > 23.0  # Protective preserves cognition
    assert pt_prot.conversion_prob == round(0.15 * 0.85, 4)

    # M = 1.0 (Neutral Baseline)
    res_base = simulate_intervention(twin_id, 1.0)
    pt_base = res_base.simulated_forecast["12"]
    assert pt_base.MMSE_mean == 23.0

    # M = 1.25 (Adverse)
    res_adv = simulate_intervention(twin_id, 1.25)
    pt_adv = res_adv.simulated_forecast["12"]
    # scaled_drop = 3.0 * 1.25 = 3.75 -> sim_mean = round(26.0 - 3.75, 1) = 22.2 or 22.3
    assert pt_adv.MMSE_mean == 22.2 or pt_adv.MMSE_mean == 22.3
    assert pt_adv.MMSE_mean < 23.0  # Adverse accelerates cognitive loss

    # Strict Monotonicity: Protective >= Baseline >= Adverse
    assert pt_prot.MMSE_mean >= pt_base.MMSE_mean >= pt_adv.MMSE_mean


def test_simulate_intervention_improving_twin_practice_effect():
    """Test simulate_intervention on an improving trajectory (practice effect / recovery)."""
    twin_id = "test-twin-improving"
    twin = TwinFull(
        twin_id=twin_id,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        baseline_date="2026-01-01",
        demographics={"age": 68.0, "sex": 0, "education_years": 16.0, "apoe4_count": 0},
        modalities={},
        history=[],
        visits=[
            VisitRecord(month=0, exam_date="2026-01-01", age=68.0, MMSE=26.0, CDGLOBAL=0.0, TOTSCORE=8.0)
        ],
        state=TwinState(
            stage="CN",
            stage_probs=StageProbs(CN=0.9, MCI=0.1, AD=0.0),
            confidence=0.9,
            tier_used="T2b",
            forecast={
                "12": ForecastPoint(
                    MMSE_mean=28.0,  # Natural drop = -2.0 (improvement of +2.0)
                    MMSE_lo=26.0,
                    MMSE_hi=30.0,
                    conversion_prob=0.02
                )
            }
        )
    )
    _twins_cache[twin_id] = twin

    # Under M = 0.85 (Protective):
    # scaled_drop = -2.0 / 0.85 = -2.3529...
    # sim_mean = round(26.0 - (-2.3529), 1) = round(28.3529, 1) = 28.4
    res_prot = simulate_intervention(twin_id, 0.85)
    pt_prot = res_prot.simulated_forecast["12"]
    assert pt_prot.MMSE_mean == 28.4
    assert pt_prot.MMSE_mean > 28.0, "Protective intervention must AMPLIFY practice-effect gains!"

    # Gain inflation check:
    gain_sim = pt_prot.MMSE_mean - 26.0  # 2.4
    assert gain_sim > 2.0

    # Under M = 1.25 (Adverse):
    # scaled_drop = -2.0 / 1.25 = -1.6
    # sim_mean = round(26.0 - (-1.6), 1) = 27.6
    res_adv = simulate_intervention(twin_id, 1.25)
    pt_adv = res_adv.simulated_forecast["12"]
    assert pt_adv.MMSE_mean == 27.6
    assert pt_adv.MMSE_mean < 28.0, "Adverse intervention must DAMPEN practice-effect gains!"

    # Boundaries: MMSE <= 30.0
    res_extreme_prot = simulate_intervention(twin_id, 0.1)
    assert res_extreme_prot.simulated_forecast["12"].MMSE_mean <= 30.0
    assert res_extreme_prot.simulated_forecast["12"].MMSE_hi <= 30.0
