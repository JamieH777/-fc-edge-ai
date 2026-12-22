
#!/usr/bin/env python3
"""
FC EDGE SKILL GAP
Separate league-specific Elo model.
Does not alter or depend on V2 predictions or bookmaker odds.
"""

import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

MIN_PLAYER_MATCHES = 30
MIN_ELO_GAP = 300
ELO_K = 20
INITIAL_ELO = 1500.0
HOLDOUT_SHARE = 0.30
THRESHOLDS = [150, 200, 250, 300, 350]


def read_json(filename):
    path = os.path.join(DATA, filename)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(filename, value):
    path = os.path.join(DATA, filename)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(temp, path)


def parse_score(value):
    match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(value or ""))
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def player_from_team(value):
    match = re.search(r"\(([^()]*)\)\s*$", str(value or ""))
    return match.group(1).strip() if match else str(value or "").strip()


def player_key(value):
    return str(value or "").strip().casefold()


def parse_time(value):
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (TypeError, ValueError):
        return None


def expected_score(diff):
    diff = max(-800.0, min(800.0, diff))
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def update_ratings(ratings, league, home, away, home_goals, away_goals):
    hk = (league, player_key(home))
    ak = (league, player_key(away))

    home_rating = ratings[hk]
    away_rating = ratings[ak]
    expected_home = expected_score(home_rating - away_rating)

    actual_home = (
        1.0 if home_goals > away_goals
        else 0.0 if home_goals < away_goals
        else 0.5
    )
    actual_away = 1.0 - actual_home

    ratings[hk] = home_rating + ELO_K * (actual_home - expected_home)
    ratings[ak] = away_rating + ELO_K * (actual_away - (1.0 - expected_home))


def wilson_interval(wins, count):
    if count <= 0:
        return None, None
    z = 1.96
    p = wins / count
    denominator = 1 + z * z / count
    centre = (p + z * z / (2 * count)) / denominator
    margin = (
        z * math.sqrt((p * (1 - p) / count) + z * z / (4 * count * count))
        / denominator
    )
    return round((centre - margin) * 100, 2), round((centre + margin) * 100, 2)


def main():
    results_data = read_json("esoccer-results.json")
    fixtures_data = read_json("esoccer.json")

    results = []
    for row in results_data.get("results", []):
        score = parse_score(row.get("final_score"))
        finished = parse_time(row.get("finished_at"))
        league = str(row.get("league") or "").strip()
        home = str(row.get("home_player") or "").strip()
        away = str(row.get("away_player") or "").strip()

        if not score or not finished or not league or not home or not away:
            continue

        results.append({
            "time": finished,
            "league": league,
            "home": home,
            "away": away,
            "home_goals": score[0],
            "away_goals": score[1],
        })

    results.sort(key=lambda row: row["time"])

    ratings = defaultdict(lambda: INITIAL_ELO)
    played = defaultdict(int)
    historical_rows = []

    for row in results:
        league = row["league"]
        home = row["home"]
        away = row["away"]

        home_key = (league, player_key(home))
        away_key = (league, player_key(away))

        home_count = played[home_key]
        away_count = played[away_key]

        if home_count >= MIN_PLAYER_MATCHES and away_count >= MIN_PLAYER_MATCHES:
            difference = ratings[home_key] - ratings[away_key]

            if difference >= 0:
                favourite = "HOME"
                gap = difference
                favourite_won = row["home_goals"] > row["away_goals"]
            else:
                favourite = "AWAY"
                gap = abs(difference)
                favourite_won = row["away_goals"] > row["home_goals"]

            historical_rows.append({
                "time": row["time"],
                "league": league,
                "gap": gap,
                "favourite": favourite,
                "favourite_won": bool(favourite_won),
            })

        update_ratings(
            ratings, league, home, away,
            row["home_goals"], row["away_goals"]
        )
        played[home_key] += 1
        played[away_key] += 1

    split = int(len(historical_rows) * (1.0 - HOLDOUT_SHARE))
    holdout = historical_rows[split:]

    threshold_metrics = {}
    for threshold in THRESHOLDS:
        selected = [r for r in holdout if r["gap"] >= threshold]
        wins = sum(1 for r in selected if r["favourite_won"])
        count = len(selected)
        low, high = wilson_interval(wins, count)

        threshold_metrics[str(threshold)] = {
            "matches": count,
            "outright_wins": wins,
            "outright_win_rate": round(100 * wins / count, 2) if count else None,
            "draws_and_losses": count - wins,
            "wilson_95_low": low,
            "wilson_95_high": high,
        }

    by_competition = {}
    selected_300 = [r for r in holdout if r["gap"] >= MIN_ELO_GAP]

    for league in sorted(set(r["league"] for r in selected_300)):
        rows = [r for r in selected_300 if r["league"] == league]
        wins = sum(1 for r in rows if r["favourite_won"])
        count = len(rows)
        low, high = wilson_interval(wins, count)

        by_competition[league] = {
            "matches": count,
            "outright_wins": wins,
            "outright_win_rate": round(100 * wins / count, 2) if count else None,
            "wilson_95_low": low,
            "wilson_95_high": high,
        }

    predictions = []
    skipped = defaultdict(int)

    for fixture in fixtures_data.get("matches", []):
        if fixture.get("in_play"):
            skipped["live"] += 1
            continue

        league = str(fixture.get("league") or "").strip()
        home = player_from_team(fixture.get("home"))
        away = player_from_team(fixture.get("away"))

        if not league or not home or not away:
            skipped["missing_player_or_league"] += 1
            continue

        home_key = (league, player_key(home))
        away_key = (league, player_key(away))

        home_count = played[home_key]
        away_count = played[away_key]

        if home_count < MIN_PLAYER_MATCHES or away_count < MIN_PLAYER_MATCHES:
            skipped["insufficient_history"] += 1
            continue

        difference = ratings[home_key] - ratings[away_key]
        gap = abs(difference)

        if gap < MIN_ELO_GAP:
            skipped["gap_below_threshold"] += 1
            continue

        favourite = "HOME" if difference > 0 else "AWAY"
        favourite_player = home if favourite == "HOME" else away
        underdog_player = away if favourite == "HOME" else home

        predictions.append({
            "fixture_id": str(fixture.get("id") or ""),
            "league": league,
            "home_player": home,
            "away_player": away,
            "favourite": favourite,
            "favourite_player": favourite_player,
            "underdog_player": underdog_player,
            "home_elo": round(ratings[home_key], 1),
            "away_elo": round(ratings[away_key], 1),
            "elo_gap": round(gap, 1),
            "home_matches": home_count,
            "away_matches": away_count,
            "kickoff_utc": fixture.get("kickoff_utc"),
            "status": "pending",
            "model": "FC EDGE Skill Gap Elo",
        })

    predictions.sort(key=lambda row: row["elo_gap"], reverse=True)

    output = {
        "model": "FC EDGE Skill Gap Elo",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "minimum_player_matches": MIN_PLAYER_MATCHES,
            "minimum_elo_gap": MIN_ELO_GAP,
            "elo_k": ELO_K,
            "initial_elo": INITIAL_ELO,
            "holdout_share": HOLDOUT_SHARE,
        },
        "historical_test": {
            "historical_eligible_matches": len(historical_rows),
            "holdout_matches_before_threshold": len(holdout),
            "holdout_start": (
                holdout[0]["time"].isoformat() if holdout else None
            ),
            "thresholds": threshold_metrics,
            "by_competition_at_300": by_competition,
            "method": (
                "Chronological Elo walk-forward. Ratings are updated only "
                "after each completed match. The final 30% of eligible "
                "historical matches form the holdout. A draw counts as "
                "a non-win for the outright favourite."
            ),
        },
        "prediction_count": len(predictions),
        "skipped_counts": dict(skipped),
        "predictions": predictions,
        "warning": (
            "Historical favourite win rates are not guaranteed future "
            "probabilities. Elo gap is a rating difference, not a calibrated "
            "match probability. Check available prematch prices separately."
        ),
    }

    write_json("skill-gap.json", output)

    print("SKILL GAP BUILD COMPLETE")
    print("Historical eligible:", len(historical_rows))
    print("Holdout:", len(holdout))
    print("300+ holdout:", threshold_metrics["300"])
    print("Upcoming qualifying matches:", len(predictions))


if __name__ == "__main__":
    main()
