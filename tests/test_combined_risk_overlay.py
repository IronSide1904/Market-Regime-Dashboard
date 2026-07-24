import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from combined_risk_overlay import (  # noqa: E402
    calculate_combined_risk_overlay,
    calculate_volatility_adjustment,
    validate_core_conviction_weights,
)


def volume(score: float) -> dict:
    return {"score": score, "context": "Neutral", "timeframe_preset": "1M"}


def volatility(score: float) -> dict:
    return {"score": score, "available": True, "volatility_status": "Normal", "timeframe_preset": "1M"}


def overlay(
    mr1: float = 60,
    relative: float = 60,
    volume_score: float = 60,
    swing: float = 60,
    volatility_score: float = 50,
) -> dict:
    return calculate_combined_risk_overlay(
        mr1_score=mr1,
        mr1_regime="Neutral",
        clean_relative_trend_score=relative,
        swing_score=swing,
        volume_context=volume(volume_score),
        swing_volatility_context=volatility(volatility_score),
        benchmark_trend_status="Bullish",
    )


class CombinedRiskOverlayTests(unittest.TestCase):
    def test_core_weights_are_valid(self):
        validate_core_conviction_weights()

    def test_neutral_volatility_adjustment_is_zero(self):
        result = overlay(volatility_score=50)
        self.assertEqual(calculate_volatility_adjustment(50), 0)
        self.assertEqual(result["volatility_adjustment"], 0)
        self.assertAlmostEqual(result["overlay_score"], round(result["core_conviction_score"]))

    def test_favorable_volatility_adds_five_points(self):
        result = overlay(volatility_score=75)
        self.assertEqual(result["volatility_adjustment"], 5)
        self.assertNotIn("Swing Volatility below 25", result["active_hard_gates"])

    def test_maximum_favorable_volatility_caps_at_plus_ten(self):
        result = overlay(volatility_score=100)
        self.assertEqual(result["volatility_adjustment"], 10)

    def test_weak_volatility_at_threshold_adds_no_severe_cap(self):
        result = overlay(volatility_score=25)
        self.assertEqual(result["volatility_adjustment"], -5)
        self.assertNotIn("Swing Volatility below 25", result["active_hard_gates"])

    def test_severe_volatility_risk_caps_when_required(self):
        result = overlay(mr1=65, relative=60, volume_score=55, swing=59, volatility_score=15)
        self.assertAlmostEqual(result["core_conviction_score"], 60.1)
        self.assertEqual(result["volatility_adjustment"], -7)
        self.assertEqual(result["pre_gate_overlay"], 53.1)
        self.assertLessEqual(result["overlay_score"], 55)
        self.assertIn("Swing Volatility below 25", result["active_hard_gates"])
        self.assertEqual(result["overlay_label"], "Mixed / Watchlist")

    def test_minimum_volatility_adjustment_caps_at_minus_ten(self):
        result = overlay(volatility_score=0)
        self.assertEqual(result["volatility_adjustment"], -10)
        self.assertIn("Swing Volatility below 25", result["active_hard_gates"])

    def test_weak_mr1_caps_final_score(self):
        result = overlay(mr1=35, relative=90, volume_score=90, swing=90, volatility_score=100)
        self.assertLessEqual(result["overlay_score"], 55)
        self.assertIn("MR-1 Final Score below 40", result["active_hard_gates"])

    def test_weak_relative_trend_caps_final_score(self):
        result = overlay(mr1=90, relative=35, volume_score=90, swing=90, volatility_score=100)
        self.assertLessEqual(result["overlay_score"], 60)
        self.assertIn("Clean Relative Trend below 40", result["active_hard_gates"])

    def test_unconfirmed_volume_removes_confirmed_label_without_score_cap(self):
        result = overlay(mr1=95, relative=95, volume_score=20, swing=95, volatility_score=100)
        self.assertIn("Volume Confirmation below 35", result["active_hard_gates"])
        self.assertFalse(result["volume_confirmed"])
        self.assertEqual(result["overlay_label"], "Strong Setup - Volume Not Confirmed")
        self.assertGreater(result["overlay_score"], 70)

    def test_two_weak_core_components_prevent_above_watchlist(self):
        result = overlay(mr1=90, relative=35, volume_score=90, swing=35, volatility_score=100)
        self.assertEqual(result["weak_core_count"], 2)
        self.assertEqual(result["overlay_label"], "Mixed / Watchlist")

    def test_high_conviction_requires_eligibility_and_score(self):
        result = overlay(mr1=85, relative=80, volume_score=90, swing=70, volatility_score=75)
        self.assertTrue(result["high_conviction_eligible"])
        self.assertEqual(result["overlay_label"], "High-Conviction Setup")


if __name__ == "__main__":
    unittest.main()
