import unittest

from app.ai.chart_intelligence import _bounded, _normalise_analysis, TIMEFRAMES


class ChartIntelligenceNormalizationTests(unittest.TestCase):
    def test_all_timeframes_are_present_even_when_model_omits_one(self):
        result = _normalise_analysis({"timeframes": {"4H": {"bias": "bullish"}}})
        self.assertEqual(tuple(result["timeframes"].keys()), TIMEFRAMES)
        self.assertEqual(result["timeframes"]["4H"]["bias"], "bullish")
        self.assertEqual(result["timeframes"]["15M"]["bias"], "unclear")

    def test_feature_scores_are_clamped(self):
        result = _normalise_analysis({
            "features": {"trend_alignment": 4, "structure_quality": -2}
        })
        self.assertEqual(result["features"]["trend_alignment"], 1.0)
        self.assertEqual(result["features"]["structure_quality"], 0.0)

    def test_invalid_numbers_use_safe_default(self):
        self.assertEqual(_bounded("not-a-number", 0, 1, 0.5), 0.5)


if __name__ == "__main__":
    unittest.main()
