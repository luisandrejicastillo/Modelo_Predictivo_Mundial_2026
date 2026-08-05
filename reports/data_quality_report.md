# Data Quality Report

## Raw Datasets
### results
- Rows: 49477
- Columns: 9
- Duplicate rows: 0
- Missing values: {'date': 0, 'home_team': 0, 'away_team': 0, 'home_score': 44, 'away_score': 44, 'tournament': 0, 'city': 0, 'country': 0, 'neutral': 0}

### goalscorers
- Rows: 47690
- Columns: 8
- Duplicate rows: 82
- Missing values: {'date': 0, 'home_team': 0, 'away_team': 0, 'team': 0, 'scorer': 48, 'minute': 256, 'own_goal': 0, 'penalty': 0}

### shootouts
- Rows: 678
- Columns: 5
- Duplicate rows: 0
- Missing values: {'date': 0, 'home_team': 0, 'away_team': 0, 'winner': 0, 'first_shooter': 422}

### former_names
- Rows: 36
- Columns: 4
- Duplicate rows: 0
- Missing values: {'current': 0, 'former': 0, 'start_date': 0, 'end_date': 0}

## Master Dataset
- Rows: 49433
- Columns: 28
- Date range: 1872-11-30 to 2026-06-18
- Duplicate rows: 0
- Target distribution: {'home_win': 24227, 'away_win': 13963, 'draw': 11243}
- Shootout matches: 677
- Matches with goalscorer data: 15467
- Missing values: {'date': 0, 'home_team': 0, 'away_team': 0, 'home_score': 0, 'away_score': 0, 'score_diff': 0, 'total_goals': 0, 'result_label': 0, 'home_win': 0, 'draw': 0, 'away_win': 0, 'tournament': 0, 'city': 0, 'country': 0, 'neutral': 0, 'has_goalscorer_data': 0, 'goal_event_count': 0, 'home_goal_events': 0, 'away_goal_events': 0, 'own_goal_events': 0, 'penalty_goal_events': 0, 'missing_scorer_events': 0, 'missing_minute_events': 0, 'has_shootout': 0, 'shootout_winner': 48756, 'first_shooter': 49177, 'home_shootout_win': 0, 'away_shootout_win': 0}
