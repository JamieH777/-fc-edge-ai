
#!/usr/bin/env python3
"""
FC EDGE AI — Independent eSoccer prediction engine.
Includes overall, recommended-pick and competition-level backtesting.
Bookmaker odds are never used in V2 probability calculations.
"""

import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

MIN_PLAYER_MATCHES = 5
MIN_CONFIDENCE = 0.56
MIN_PROBABILITY_GAP = 0.07

ELO_K = 12
COMP_K = 20
FORM_WINDOW = 20
MAX_H2H_ADJUSTMENT = 35


def read_json(filename, default):
    try:
        with open(os.path.join(DATA, filename), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(filename, data):
    path = os.path.join(DATA, filename)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(temp, path)


def parse_score(value):
    match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(value or ""))
    return (
        (int(match.group(1)), int(match.group(2)))
        if match else None
    )


def player_name(team):
    match = re.search(r"\(([^()]*)\)\s*$", str(team or ""))
    return match.group(1).strip() if match else str(team or "").strip()


def parse_time(value):
    if not value:
        return None
    try:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)
        return result
    except (TypeError, ValueError):
        return None


def expected(diff):
    diff = max(-800, min(800, diff))
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def result_name(home_goals, away_goals):
    if home_goals > away_goals:
        return "home"
    if home_goals < away_goals:
        return "away"
    return "draw"


class PredictionModel:
    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.competition_elo = defaultdict(lambda: 1500.0)
        self.form = defaultdict(list)
        self.goal_history = defaultdict(list)
        self.player_draws = defaultdict(lambda: [0, 0])
        self.competition_draws = defaultdict(lambda: [0, 0])
        self.h2h = defaultdict(lambda: [0, 0, 0])

        self.venue = defaultdict(
            lambda: {
                "played": 0,
                "wins": 0,
                "draws": 0,
                "goals_for": 0,
                "goals_against": 0,
            }
        )

    def matches_played(self, player):
        return len(self.form[player])

    def recent_form_score(self, player):
        history = self.form[player][-FORM_WINDOW:]
        if not history:
            return 0.0

        weights = [
            0.90 ** (len(history) - 1 - i)
            for i in range(len(history))
        ]

        points = [
            1.0 if result == "W"
            else 0.5 if result == "D"
            else 0.0
            for result in history
        ]

        rate = sum(
            weight * point
            for weight, point in zip(weights, points)
        ) / sum(weights)

        return (rate - 0.5) * 145.0

    def goal_strength(self, player):
        history = self.goal_history[player][-FORM_WINDOW:]
        if not history:
            return 0.0

        weights = [
            0.90 ** (len(history) - 1 - i)
            for i in range(len(history))
        ]

        average = sum(
            weight * difference
            for weight, difference in zip(weights, history)
        ) / sum(weights)

        return max(-65.0, min(65.0, average * 13.0))

    def venue_strength(self, player, venue):
        record = self.venue[(player, venue)]
        played = record["played"]

        if played < 3:
            return 0.0

        points = (
            record["wins"] + 0.5 * record["draws"]
        ) / played

        return (points - 0.5) * 75.0

    def draw_rate(self, player):
        played, draws = self.player_draws[player]
        return (draws + 2.0) / (played + 8.0)

    def probabilities(self, home, away, league):
        overall_difference = self.elo[home] - self.elo[away]

        competition_difference = (
            self.competition_elo[(home, league)]
            - self.competition_elo[(away, league)]
        )

        competition_weight = (
            0.22
            if min(
                self.matches_played(home),
                self.matches_played(away)
            ) >= 15
            else 0.10
        )

        goal_difference = (
            self.goal_strength(home)
            - self.goal_strength(away)
        )

        venue_difference = (
            self.venue_strength(home, "home")
            - self.venue_strength(away, "away")
        )

        rating_difference = (
            0.70 * overall_difference
            + competition_weight * competition_difference
            + 0.70 * goal_difference
            + 0.10 * venue_difference
        )

        pair_key = tuple(sorted((home, away)))
        home_wins, away_wins, h2h_draws = self.h2h[pair_key]
        h2h_total = home_wins + away_wins + h2h_draws

        if h2h_total >= 4:
            if home == pair_key[0]:
                correct_home_wins = home_wins
                correct_away_wins = away_wins
            else:
                correct_home_wins = away_wins
                correct_away_wins = home_wins

            h2h_rate = (
                (correct_home_wins + 2.0)
                / (correct_home_wins + correct_away_wins + 4.0)
            )

            adjustment = (h2h_rate - 0.5) * 75.0

            rating_difference += max(
                -MAX_H2H_ADJUSTMENT,
                min(MAX_H2H_ADJUSTMENT, adjustment)
            )

        home_strength = expected(rating_difference)

        league_played, league_draws = self.competition_draws[league]
        league_rate = (
            (league_draws + 2.0) / (league_played + 8.0)
        )

        home_draw_rate = self.draw_rate(home)
        away_draw_rate = self.draw_rate(away)

        draw_probability = (
            home_draw_rate + away_draw_rate + 2 * league_rate
        ) / 4.0

        draw_probability = max(0.10, min(0.38, draw_probability))

        balance = 1.0 - min(
            1.0,
            abs(home_strength - 0.5) * 2.0
        )

        draw_probability *= 0.85 + 0.15 * balance
        draw_probability = max(0.08, min(0.40, draw_probability))

        probabilities = {
            "home": home_strength * (1.0 - draw_probability),
            "draw": draw_probability,
            "away": (1.0 - home_strength) * (1.0 - draw_probability),
        }

        total = sum(probabilities.values())

        return {
            key: value / total
            for key, value in probabilities.items()
        }

    def update(self, home, away, league, home_goals, away_goals):
        actual_home = (
            1.0 if home_goals > away_goals
            else 0.0 if home_goals < away_goals
            else 0.5
        )

        actual_away = 1.0 - actual_home

        old_home = self.elo[home]
        old_away = self.elo[away]
        expected_home = expected(old_home - old_away)

        self.elo[home] = (
            old_home + ELO_K * (actual_home - expected_home)
        )

        self.elo[away] = (
            old_away + ELO_K * (actual_away - (1 - expected_home))
        )

        home_key = (home, league)
        away_key = (away, league)

        comp_home = self.competition_elo[home_key]
        comp_away = self.competition_elo[away_key]
        expected_comp_home = expected(comp_home - comp_away)

        self.competition_elo[home_key] = (
            comp_home + COMP_K * (actual_home - expected_comp_home)
        )

        self.competition_elo[away_key] = (
            comp_away + COMP_K * (
                actual_away - (1 - expected_comp_home)
            )
        )

        home_result = (
            "W" if home_goals > away_goals
            else "D" if home_goals == away_goals
            else "L"
        )

        away_result = (
            "W" if away_goals > home_goals
            else "D" if away_goals == home_goals
            else "L"
        )

        self.form[home].append(home_result)
        self.form[away].append(away_result)

        self.goal_history[home].append(home_goals - away_goals)
        self.goal_history[away].append(away_goals - home_goals)

        for player in (home, away):
            self.player_draws[player][0] += 1
            self.player_draws[player][1] += int(
                home_goals == away_goals
            )

        self.competition_draws[league][0] += 1
        self.competition_draws[league][1] += int(
            home_goals == away_goals
        )

        self.update_venue(home, "home", home_goals, away_goals)
        self.update_venue(away, "away", away_goals, home_goals)

        pair_key = tuple(sorted((home, away)))

        if home_goals == away_goals:
            self.h2h[pair_key][2] += 1
        elif (
            home_goals > away_goals and home == pair_key[0]
        ) or (
            away_goals > home_goals and away == pair_key[0]
        ):
            self.h2h[pair_key][0] += 1
        else:
            self.h2h[pair_key][1] += 1

    def update_venue(self, player, venue, goals_for, goals_against):
        record = self.venue[(player, venue)]
        record["played"] += 1
        record["wins"] += int(goals_for > goals_against)
        record["draws"] += int(goals_for == goals_against)
        record["goals_for"] += goals_for
        record["goals_against"] += goals_against


def calculate_metrics(rows):
    if not rows:
        return {
            "count": 0,
            "accuracy": None,
            "log_loss": None,
            "brier_score": None,
        }

    correct = 0
    log_loss = 0.0
    brier = 0.0

    for row in rows:
        probabilities = row["probabilities"]
        actual = row["actual"]

        predicted = max(probabilities, key=probabilities.get)
        correct += int(predicted == actual)

        log_loss -= math.log(
            max(1e-12, probabilities[actual])
        )

        brier += sum(
            (
                probabilities[key]
                - (1.0 if key == actual else 0.0)
            ) ** 2
            for key in ("home", "draw", "away")
        )

    count = len(rows)

    return {
        "count": count,
        "accuracy": round(100 * correct / count, 2),
        "log_loss": round(log_loss / count, 5),
        "brier_score": round(brier / count, 5),
    }


def main():
    os.makedirs(DATA, exist_ok=True)

    archive = read_json("esoccer-results.json", {"results": []})
    live = read_json("esoccer.json", {"matches": []})

    results = []

    for match in archive.get("results") or []:
        score = parse_score(match.get("final_score"))

        home = str(
            match.get("home_player")
            or player_name(match.get("home"))
        ).strip()

        away = str(
            match.get("away_player")
            or player_name(match.get("away"))
        ).strip()

        finished = parse_time(match.get("finished_at"))

        if score and home and away and home != away and finished:
            results.append((finished, match, home, away, score))

    results.sort(key=lambda item: item[0])

    model = PredictionModel()
    backtest = []
    recommended_backtest = []
    recommended_by_competition = defaultdict(list)

    # Walk-forward testing: predict before updating with each result.
    for finished, match, home, away, score in results:
        home_goals, away_goals = score
        league = str(match.get("league") or "Unknown")

        if min(
            model.matches_played(home),
            model.matches_played(away)
        ) >= MIN_PLAYER_MATCHES:

            probabilities = model.probabilities(home, away, league)
            actual = result_name(home_goals, away_goals)

            backtest.append({
                "actual": actual,
                "probabilities": probabilities,
            })

            ranked = sorted(
                probabilities.items(),
                key=lambda item: item[1],
                reverse=True
            )

            best_outcome, confidence = ranked[0]
            probability_gap = confidence - ranked[1][1]

            if (
                confidence >= MIN_CONFIDENCE
                and probability_gap >= MIN_PROBABILITY_GAP
            ):
                row = {
                    "actual": actual,
                    "probabilities": probabilities,
                    "recommended_pick": best_outcome,
                    "confidence": confidence,
                    "probability_gap": probability_gap,
                    "league": league,
                }

                recommended_backtest.append(row)
                recommended_by_competition[league].append(row)

        # Only update the model after making the historical prediction.
        model.update(home, away, league, home_goals, away_goals)

    predictions = []
    skipped = 0
    now = datetime.now(timezone.utc)

    for match in live.get("matches") or []:
        if match.get("in_play"):
            continue

        home = player_name(match.get("home"))
        away = player_name(match.get("away"))

        if not home or not away or home == away:
            continue

        home_matches = model.matches_played(home)
        away_matches = model.matches_played(away)

        if min(home_matches, away_matches) < MIN_PLAYER_MATCHES:
            skipped += 1
            continue

        league = str(match.get("league") or "Unknown")
        probabilities = model.probabilities(home, away, league)

        ranked = sorted(
            probabilities.items(),
            key=lambda item: item[1],
            reverse=True
        )

        best_outcome, confidence = ranked[0]
        second_probability = ranked[1][1]
        probability_gap = confidence - second_probability

        reasons = []

        if confidence < MIN_CONFIDENCE:
            reasons.append("AI confidence below selection threshold")

        if probability_gap < MIN_PROBABILITY_GAP:
            reasons.append("Small difference between top outcomes")

        recommended = not reasons

        predictions.append({
            "fixture_id": str(match.get("id") or ""),
            "league": league,
            "home_player": home,
            "away_player": away,
            "kickoff_utc": match.get("kickoff_utc"),
            "home_probability": round(probabilities["home"] * 100, 1),
            "draw_probability": round(probabilities["draw"] * 100, 1),
            "away_probability": round(probabilities["away"] * 100, 1),
            "top_probability": round(confidence * 100, 1),
            "edge_percentage_points": round(probability_gap * 100, 1),
            "best_outcome": best_outcome.upper(),
            "recommended_pick": (
                best_outcome.upper() if recommended else "NO BET"
            ),
            "no_bet_reason": (
                "; ".join(reasons) if reasons else None
            ),
            "best_outcome_odds": None,
            "bookmaker_implied_probability": None,
            "fair_market_probability": None,
            "value_edge_percentage_points": None,
            "expected_value_percent": None,
            "expected_profit_per_10": None,
            "kelly_stake_percentage": None,
            "stake_per_10_bankroll": None,
            "market_included": False,
            "home_matches_used": home_matches,
            "away_matches_used": away_matches,
            "model": "FC EDGE AI Independent Performance Model",
            "status": "pending",
        })

    metrics = calculate_metrics(backtest)
    recommended_metrics = calculate_metrics(recommended_backtest)

    competition_metrics = {
        league: calculate_metrics(rows)
        for league, rows in sorted(recommended_by_competition.items())
    }

    recommended_count = sum(
        p["recommended_pick"] != "NO BET"
        for p in predictions
    )

    output = {
        "updated_at": now.isoformat(),
        "model": "FC EDGE AI Independent Performance Model",
        "method": (
            "Chronological walk-forward model using player Elo, "
            "competition Elo, goal difference, home and away performance, "
            "draw tendencies and head-to-head. No bookmaker odds are used."
        ),
        "historical_results_available": len(results),
        "walk_forward_predictions": len(backtest),

        "backtest_metrics": metrics,

        "recommended_backtest_metrics": recommended_metrics,

        "recommended_accuracy_by_competition": competition_metrics,

        "recommended_backtest_filters": {
            "minimum_player_matches": MIN_PLAYER_MATCHES,
            "minimum_confidence": MIN_CONFIDENCE,
            "minimum_probability_gap": MIN_PROBABILITY_GAP,
            "description": (
                "Historical predictions passing the same "
                "confidence and probability-gap filters as live picks."
            ),
        },

        "minimum_player_matches": MIN_PLAYER_MATCHES,
        "minimum_confidence": MIN_CONFIDENCE,
        "minimum_probability_gap": MIN_PROBABILITY_GAP,
        "current_fixture_count": len(live.get("matches") or []),
        "eligible_fixture_count": len(predictions),
        "recommended_pick_count": recommended_count,
        "skipped_low_history_count": skipped,
        "predictions": predictions,
    }

    write_json("predictions-v2.json", {
        "updated_at": now.isoformat(),
        "model": output["model"],
        "prediction_count": len(predictions),
        "recommended_pick_count": recommended_count,
        "predictions": predictions,
    })

    write_json("v2-backtest.json", output)

    print("FC EDGE AI independent model complete")
    print("Historical results:", len(results))
    print("Walk-forward predictions:", len(backtest))
    print("Overall accuracy:", metrics["accuracy"])
    print("Recommended historical picks:", recommended_metrics["count"])
    print("Recommended-pick accuracy:", recommended_metrics["accuracy"])
    print("Competition accuracy:")

    for league, result in competition_metrics.items():
        print(
            league,
            "| picks:", result["count"],
            "| accuracy:", result["accuracy"],
            "| log loss:", result["log_loss"],
            "| Brier:", result["brier_score"]
        )

    print("Current eligible fixtures:", len(predictions))
    print("Current recommended picks:", recommended_count)
    print("Skipped for insufficient history:", skipped)
    print("Bookmaker odds used in AI probabilities: NO")


if __name__ == "__main__":
    main()
