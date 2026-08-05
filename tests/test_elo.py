import math
import unittest

import pandas as pd

from src.elo import add_elo_features, actual_score, expected_score, update_ratings


class TestElo(unittest.TestCase):
    def test_expected_score_equal_ratings_is_half(self):
        self.assertEqual(expected_score(1500, 1500), 0.5)

    def test_actual_score_handles_win_draw_loss(self):
        self.assertEqual(actual_score(2, 1), 1.0)
        self.assertEqual(actual_score(1, 1), 0.5)
        self.assertEqual(actual_score(0, 1), 0.0)

    def test_update_ratings_after_home_win(self):
        new_home, new_away, expected_home, home_delta = update_ratings(
            home_rating=1500,
            away_rating=1500,
            home_score=1,
            away_score=0,
            k_factor=20,
        )

        self.assertEqual(expected_home, 0.5)
        self.assertEqual(home_delta, 10)
        self.assertEqual(new_home, 1510)
        self.assertEqual(new_away, 1490)

    def test_add_elo_features_processes_matches_chronologically(self):
        matches = pd.DataFrame(
            [
                {
                    "date": "2020-01-02",
                    "home_team": "A",
                    "away_team": "B",
                    "home_score": 0,
                    "away_score": 0,
                },
                {
                    "date": "2020-01-01",
                    "home_team": "A",
                    "away_team": "B",
                    "home_score": 1,
                    "away_score": 0,
                },
            ]
        )

        enriched = add_elo_features(matches, initial_rating=1500, k_factor=20)

        first_match = enriched.iloc[0]
        second_match = enriched.iloc[1]

        self.assertEqual(first_match["date"], pd.Timestamp("2020-01-01"))
        self.assertEqual(first_match["elo_home"], 1500)
        self.assertEqual(first_match["elo_away"], 1500)
        self.assertEqual(first_match["elo_diff"], 0)
        self.assertEqual(first_match["elo_form_5"], 0)
        self.assertEqual(first_match["elo_form_10"], 0)

        self.assertEqual(second_match["date"], pd.Timestamp("2020-01-02"))
        self.assertEqual(second_match["elo_home"], 1510)
        self.assertEqual(second_match["elo_away"], 1490)
        self.assertEqual(second_match["elo_diff"], 20)
        self.assertEqual(second_match["elo_form_5"], 20)
        self.assertEqual(second_match["elo_form_10"], 20)

    def test_draw_between_equal_ratings_does_not_change_ratings(self):
        new_home, new_away, _, home_delta = update_ratings(1500, 1500, 1, 1, 20)

        self.assertTrue(math.isclose(home_delta, 0))
        self.assertTrue(math.isclose(new_home, 1500))
        self.assertTrue(math.isclose(new_away, 1500))


if __name__ == "__main__":
    unittest.main()
