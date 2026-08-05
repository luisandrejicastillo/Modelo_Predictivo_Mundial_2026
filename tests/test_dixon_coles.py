import unittest

import numpy as np
import pandas as pd

from src.dixon_coles import (
    add_predictions,
    dixon_coles_tau,
    fit_dixon_coles,
    temporal_weights,
)


class TestDixonColes(unittest.TestCase):
    def test_tau_low_score_correction(self):
        home_goals = np.array([0, 0, 1, 1, 2])
        away_goals = np.array([0, 1, 0, 1, 2])
        lambda_home = np.ones(5) * 1.2
        lambda_away = np.ones(5) * 0.8
        tau = dixon_coles_tau(home_goals, away_goals, lambda_home, lambda_away, rho=-0.05)

        self.assertGreater(tau[0], 1.0)
        self.assertLess(tau[1], 1.0)
        self.assertLess(tau[2], 1.0)
        self.assertGreater(tau[3], 1.0)
        self.assertEqual(tau[4], 1.0)

    def test_temporal_weights_give_recent_matches_more_weight(self):
        dates = pd.Series(pd.to_datetime(["2020-01-01", "2021-01-01"]))
        weights = temporal_weights(dates, half_life_days=365)

        self.assertLess(weights[0], weights[1])
        self.assertAlmostEqual(weights[1], 1.0)

    def test_fit_and_predict_small_dataset(self):
        matches = pd.DataFrame(
            [
                {"date": "2020-01-01", "home_team": "A", "away_team": "B", "home_score": 2, "away_score": 0},
                {"date": "2020-02-01", "home_team": "B", "away_team": "A", "home_score": 1, "away_score": 1},
                {"date": "2020-03-01", "home_team": "A", "away_team": "C", "home_score": 3, "away_score": 1},
                {"date": "2020-04-01", "home_team": "C", "away_team": "B", "home_score": 0, "away_score": 2},
                {"date": "2020-05-01", "home_team": "B", "away_team": "C", "home_score": 2, "away_score": 1},
            ]
        )

        result = fit_dixon_coles(matches, iterations=25, learning_rate=0.02)
        predictions = add_predictions(matches, result)

        self.assertEqual(len(result.teams), 3)
        self.assertIn("weighted_negative_log_likelihood", result.metrics)
        self.assertTrue((predictions["dc_expected_home_goals"] > 0).all())
        self.assertTrue((predictions["dc_expected_away_goals"] > 0).all())


if __name__ == "__main__":
    unittest.main()
