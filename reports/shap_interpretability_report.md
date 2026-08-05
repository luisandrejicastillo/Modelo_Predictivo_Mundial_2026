# SHAP Interpretability Report

## Matchup
- Home team: Germany
- Away team: Ivory Coast
- Predicted Germany goals: 1.7474
- Predicted Ivory Coast goals: 0.8166

## Global Importance - Home Goals
| target | feature | mean_abs_shap |
| --- | --- | --- |
| home_goals | elo_away_after | 0.446571 |
| home_goals | elo_home_after | 0.357509 |
| home_goals | elo_away | 0.226801 |
| home_goals | elo_home | 0.191389 |
| home_goals | elo_diff | 0.131935 |
| home_goals | away_avg_goals_against_10 | 0.124169 |
| home_goals | dc_expected_home_goals | 0.107642 |
| home_goals | has_goalscorer_data | 0.083652 |
| home_goals | dc_expected_goal_diff | 0.074157 |
| home_goals | home_avg_goals_for_10 | 0.071705 |

## Global Importance - Away Goals
| target | feature | mean_abs_shap |
| --- | --- | --- |
| away_goals | elo_home_after | 0.410884 |
| away_goals | elo_away_after | 0.336432 |
| away_goals | elo_home | 0.284915 |
| away_goals | elo_away | 0.215210 |
| away_goals | elo_diff | 0.111539 |
| away_goals | dc_expected_away_goals | 0.111537 |
| away_goals | home_avg_goals_against_10 | 0.084555 |
| away_goals | neutral | 0.074894 |
| away_goals | away_avg_goals_for_10 | 0.066587 |
| away_goals | home_defensive_form | 0.039824 |

## Local Explanation - Germany Goals
| target | feature | shap_value | abs_shap_value |
| --- | --- | --- | --- |
| home_goals | elo_home_after | 0.695443 | 0.695443 |
| home_goals | elo_away_after | -0.646456 | 0.646456 |
| home_goals | elo_home | -0.402000 | 0.402000 |
| home_goals | elo_away | 0.310295 | 0.310295 |
| home_goals | elo_diff | 0.228909 | 0.228909 |
| home_goals | home_avg_goals_for_10 | 0.218713 | 0.218713 |
| home_goals | away_avg_goals_against_10 | -0.085483 | 0.085483 |
| home_goals | has_goalscorer_data | -0.075022 | 0.075022 |
| home_goals | home_avg_opponent_rank_10 | -0.050927 | 0.050927 |
| home_goals | away_defensive_form | -0.045499 | 0.045499 |

## Local Explanation - Ivory Coast Goals
| target | feature | shap_value | abs_shap_value |
| --- | --- | --- | --- |
| away_goals | elo_home_after | -0.677887 | 0.677887 |
| away_goals | elo_home | 0.483746 | 0.483746 |
| away_goals | elo_away_after | 0.369158 | 0.369158 |
| away_goals | elo_away | -0.237315 | 0.237315 |
| away_goals | elo_diff | -0.139458 | 0.139458 |
| away_goals | away_avg_goals_for_10 | 0.076814 | 0.076814 |
| away_goals | home_avg_goals_against_10 | -0.075651 | 0.075651 |
| away_goals | dc_expected_away_goals | -0.049729 | 0.049729 |
| away_goals | home_avg_goals_for_10 | 0.048594 | 0.048594 |
| away_goals | neutral | -0.038846 | 0.038846 |

## Notes
- SHAP explains the XGBoost expected-goals component used by downstream simulations.
- The local row is a synthetic Germany-home vs Ivory-Coast-away profile built from the latest available side-specific team profiles.