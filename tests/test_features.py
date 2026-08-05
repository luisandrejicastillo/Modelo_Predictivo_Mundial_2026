import unittest

import pandas as pd

from src.features import add_predictive_features


class TestPredictiveFeatures(unittest.TestCase):
    def test_features_use_only_previous_matches(self):
        matches = pd.DataFrame(
            [
                {
                    "date": "2020-01-01",
                    "home_team": "A",
                    "away_team": "B",
                    "home_score": 2,
                    "away_score": 0,
                    "elo_home": 1500.0,
                    "elo_away": 1500.0,
                    "elo_home_after": 1510.0,
                    "elo_away_after": 1490.0,
                },
                {
                    "date": "2020-01-06",
                    "home_team": "B",
                    "away_team": "A",
                    "home_score": 1,
                    "away_score": 1,
                    "elo_home": 1490.0,
                    "elo_away": 1510.0,
                    "elo_home_after": 1491.0,
                    "elo_away_after": 1509.0,
                },
            ]
        )

        featured = add_predictive_features(matches)
        first = featured.iloc[0]
        second = featured.iloc[1]

        self.assertEqual(first["home_avg_goals_for_3"], 0)
        self.assertEqual(first["away_avg_goals_for_3"], 0)
        self.assertEqual(first["home_days_since_last_match"], 0)
        self.assertEqual(first["away_days_since_last_match"], 0)

        self.assertEqual(second["home_avg_goals_for_3"], 0)
        self.assertEqual(second["home_avg_goals_against_3"], 2)
        self.assertEqual(second["home_losses_3"], 1)
        self.assertEqual(second["home_avg_opponent_elo_3"], 1500)
        self.assertEqual(second["home_days_since_last_match"], 5)

        self.assertEqual(second["away_avg_goals_for_3"], 2)
        self.assertEqual(second["away_avg_goals_against_3"], 0)
        self.assertEqual(second["away_wins_3"], 1)
        self.assertEqual(second["away_clean_sheets_3"], 1)
        self.assertEqual(second["away_days_since_last_match"], 5)

        self.assertEqual(
            second["diff_avg_goals_for_3"],
            second["home_avg_goals_for_3"] - second["away_avg_goals_for_3"],
        )


if __name__ == "__main__":
    unittest.main()
