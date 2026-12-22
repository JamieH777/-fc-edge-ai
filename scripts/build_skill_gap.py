
#!/usr/bin/env python3
"""
FC EDGE SKILL GAP
Independent league-specific Elo model with verified prematch odds.

Important:
- Elo gap is NOT a calibrated probability.
- No estimated value or positive stake is produced without
  a validated probability model.
- Missing, stale or incomplete odds result in NO BET.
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

MAX_ODDS_AGE_SECONDS = 300


def read_json(filename, default=None):
    path = os.path.join(DATA, filename)
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default if default is not None else {}


def write_json(filename, value):
    path = os.path.join(DATA, filename)
    temp = path + ".tmp"

    with open(temp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, separators=(",", ":"))

    os.replace(temp, path)


def parse_score(value):
    match = re.fullmatch(
        r"\s*(\d+)\s*-\s*(\d+)\s*",
        str(value or "")
    )

    if not match:
        return None

    return int(match.group(1)), int(match.group(2))


def player_from_team(value):
    match = re.search(r"\(([^()]*)\)\s*$", str(value or ""))
    return match.group(1).strip() if match else str(value or "").strip()


def player_key(value):
    return str(value or "").strip().casefold()


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())


def parse_time(value):
    try:
        dt = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt.astimezone(timezone.utc)

    except (TypeError, ValueError):
        return None


def valid_price(value):
    try:
        price = float(value)

        if math.isfinite(price) and price > 1:
            return price

    except (TypeError, ValueError):
        pass

    return None


def expected_score(diff):
    diff = max(-800.0, min(800.0, diff))
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def update_ratings(
    ratings, league, home, away, home_goals, away_goals
):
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

    ratings[hk] = (
        home_rating + ELO_K * (actual_home - expected_home)
    )

    ratings[ak] = (
        away_rating + ELO_K * (
            actual_away - (1.0 - expected_home)
        )
    )


def wilson_interval(wins, count):
    if count <= 0:
        return None, None

    z = 1.96
    p = wins / count
    denominator = 1 + z * z / count

    centre = (
        p + z * z / (2 * count)
    ) / denominator

    margin = (
        z * math.sqrt(
            (p * (1 - p) / count)
            + (z * z / (4 * count * count))
        )
        / denominator
    )

    return (
        round((centre - margin) * 100, 2),
        round((centre + margin) * 100, 2)
    )


def quote_outcome(quote, fixture):
    """
    Identify a full-time result quote using its selection label
    or standard 1/X/2 outcome code.
    """

    label = norm(quote.get("label"))
    code = norm(quote.get("n2"))

    home_name = norm(fixture.get("home"))
    away_name = norm(fixture.get("away"))

    home_player = norm(player_from_team(fixture.get("home")))
    away_player = norm(player_from_team(fixture.get("away")))

    if label == "draw" or code == "x":
        return "draw"

    if code == "1":
        return "home"

    if code == "2":
        return "away"

    if label and (
        label == home_name
        or label == home_player
    ):
        return "home"

    if label and (
        label == away_name
        or label == away_player
    ):
        return "away"

    return None


def get_primary_odds(fixture, now):
    """
    Only accept full-time-result quotes with a timestamp.
    Ignore explicitly in-play quotes.
    """

    found = {}

    for quote in fixture.get("quotes") or []:
        if not isinstance(quote, dict):
            continue

        group = norm(quote.get("group_name"))

        if group not in ("fulltimeresult", "matchresult"):
            continue

        phase = norm(quote.get("phase"))

        if phase and phase not in ("prematch", "pre"):
            continue

        outcome = quote_outcome(quote, fixture)

        if not outcome:
            continue

        price = valid_price(quote.get("odds_dec"))
        timestamp = parse_time(quote.get("ts"))

        if not price or not timestamp:
            continue

        age = (now - timestamp).total_seconds()

        if age < -60 or age > MAX_ODDS_AGE_SECONDS:
            continue

        current = found.get(outcome)

        if current is None or timestamp > current["timestamp"]:
            found[outcome] = {
                "price": price,
                "timestamp": timestamp,
                "source": quote.get("source") or "MoviOdds",
            }

    return found


def get_secondary_odds(fixture_id, secondary, now):
    """
    Secondary feed only supplies a valid market when it has
    all three outcomes and a recent timestamp.
    """

    row = (
        (secondary.get("matches") or {})
        .get(str(fixture_id))
    )

    if not isinstance(row, dict):
        return {}

    prices = row.get("prices") or {}
    timestamp = parse_time(row.get("as_of"))

    if not timestamp:
        return {}

    age = (now - timestamp).total_seconds()

    if age < -60 or age > MAX_ODDS_AGE_SECONDS:
        return {}

    result = {}

    for outcome in ("home", "draw", "away"):
        price = valid_price(prices.get(outcome))

        if not price:
            return {}

        result[outcome] = {
            "price": price,
            "timestamp": timestamp,
            "source": "Esports Odds",
        }

    return result


def verified_market(fixture, secondary, favourite, now):
    """
    Prefer the best available fresh price for each outcome.
    All three outcomes must be available before a market is
    marked complete. A favourite price alone is not enough
    to assess the full 1X2 market.
    """

    primary = get_primary_odds(fixture, now)

    secondary_prices = get_secondary_odds(
        fixture.get("id"), secondary, now
    )

    merged = {}

    for outcome in ("home", "draw", "away"):
        candidates = []

        if outcome in primary:
            candidates.append(primary[outcome])

        if outcome in secondary_prices:
            candidates.append(secondary_prices[outcome])

        if candidates:
            # Highest fresh price for the same outcome.
            merged[outcome] = max(
                candidates,
                key=lambda item: item["price"]
            )

    kickoff = parse_time(fixture.get("kickoff_utc"))

    if kickoff and kickoff <= now:
        return {
            "odds_status": "NO BET — MATCH STARTED",
            "odds_fresh": False,
            "odds_complete": False,
            "home_odds": None,
            "draw_odds": None,
            "away_odds": None,
            "favourite_odds": None,
            "odds_source": None,
            "odds_timestamp": None,
            "odds_age_seconds": None,
        }

    if len(merged) != 3:
        return {
            "odds_status": "NO BET — FULL-TIME ODDS UNAVAILABLE",
            "odds_fresh": False,
            "odds_complete": False,
            "home_odds": merged.get("home", {}).get("price"),
            "draw_odds": merged.get("draw", {}).get("price"),
            "away_odds": merged.get("away", {}).get("price"),
            "favourite_odds": (
                merged.get(
                    "home" if favourite == "HOME" else "away", {}
                ).get("price")
            ),
            "odds_source": None,
            "odds_timestamp": None,
            "odds_age_seconds": None,
        }

    timestamps = [
        item["timestamp"] for item in merged.values()
    ]

    oldest = min(timestamps)
    age = (now - oldest).total_seconds()

    if age < -60 or age > MAX_ODDS_AGE_SECONDS:
        return {
            "odds_status": "NO BET — ODDS STALE",
            "odds_fresh": False,
            "odds_complete": False,
            "home_odds": None,
            "draw_odds": None,
            "away_odds": None,
            "favourite_odds": None,
            "odds_source": None,
            "odds_timestamp": oldest.isoformat(),
            "odds_age_seconds": round(age),
        }

    sources = sorted(set(
        item["source"] for item in merged.values()
    ))

    favourite_key = "home" if favourite == "HOME" else "away"

    return {
        "odds_status": "ODDS VERIFIED — VALUE NOT YET CALCULATED",
        "odds_fresh": True,
        "odds_complete": True,
        "home_odds": merged["home"]["price"],
        "draw_odds": merged["draw"]["price"],
        "away_odds": merged["away"]["price"],
        "favourite_odds": merged[favourite_key]["price"],
        "odds_source": ", ".join(sources),
        "odds_timestamp": oldest.isoformat(),
        "odds_age_seconds": round(age),
    }


def main():
    now = datetime.now(timezone.utc)

    results_data = read_json("esoccer-results.json", {"results": []})
    fixtures_data = read_json("esoccer.json", {"matches": []})
    secondary = read_json("esports-odds.json", {"matches": {}})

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

        if (
            home_count >= MIN_PLAYER_MATCHES
            and away_count >= MIN_PLAYER_MATCHES
        ):
            difference = ratings[home_key] - ratings[away_key]

            if difference >= 0:
                gap = difference
                favourite_won = row["home_goals"] > row["away_goals"]
            else:
                gap = abs(difference)
                favourite_won = row["away_goals"] > row["home_goals"]

            historical_rows.append({
                "time": row["time"],
                "league": league,
                "gap": gap,
                "favourite_won": bool(favourite_won),
            })

        update_ratings(
            ratings,
            league,
            home,
            away,
            row["home_goals"],
            row["away_goals"]
        )

        played[home_key] += 1
        played[away_key] += 1

    split = int(len(historical_rows) * (1.0 - HOLDOUT_SHARE))
    holdout = historical_rows[split:]

    threshold_metrics = {}

    for threshold in THRESHOLDS:
        selected = [
            row for row in holdout
            if row["gap"] >= threshold
        ]

        wins = sum(1 for row in selected if row["favourite_won"])
        count = len(selected)
        low, high = wilson_interval(wins, count)

        threshold_metrics[str(threshold)] = {
            "matches": count,
            "outright_wins": wins,
            "outright_win_rate": (
                round(100 * wins / count, 2) if count else None
            ),
            "draws_and_losses": count - wins,
            "wilson_95_low": low,
            "wilson_95_high": high,
        }

    by_competition = {}

    selected_300 = [
        row for row in holdout
        if row["gap"] >= MIN_ELO_GAP
    ]

    for league in sorted(set(row["league"] for row in selected_300)):
        rows = [
            row for row in selected_300
            if row["league"] == league
        ]

        wins = sum(1 for row in rows if row["favourite_won"])
        count = len(rows)
        low, high = wilson_interval(wins, count)

        by_competition[league] = {
            "matches": count,
            "outright_wins": wins,
            "outright_win_rate": (
                round(100 * wins / count, 2) if count else None
            ),
            "wilson_95_low": low,
            "wilson_95_high": high,
        }

    predictions = []
    skipped = defaultdict(int)

    fixture_map = {
        str(fixture.get("id")): fixture
        for fixture in fixtures_data.get("matches", [])
        if fixture.get("id") is not None
    }

    for fixture in fixtures_data.get("matches", []):
        if fixture.get("in_play"):
            skipped["live"] += 1
            continue

        kickoff = parse_time(fixture.get("kickoff_utc"))

        if kickoff and kickoff <= now:
            skipped["started_or_expired"] += 1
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

        if (
            home_count < MIN_PLAYER_MATCHES
            or away_count < MIN_PLAYER_MATCHES
        ):
            skipped["insufficient_history"] += 1
            continue

        difference = ratings[home_key] - ratings[away_key]
        gap = abs(difference)

        if gap < MIN_ELO_GAP:
            skipped["gap_below_threshold"] += 1
            continue

        favourite = "HOME" if difference > 0 else "AWAY"

        favourite_player = (
            home if favourite == "HOME" else away
        )

        underdog_player = (
            away if favourite == "HOME" else home
        )

        odds = verified_market(
            fixture,
            secondary,
            favourite,
            now
        )

        prediction = {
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

            **odds,

            # Deliberately disabled until a separately validated
            # probability model is available.
            "estimated_probability": None,
            "estimated_value_percentage": None,
            "value_status": "NOT CALCULATED — PROBABILITY NOT VALIDATED",
            "stake_per_10": 0,
            "suggested_stake": 0,
            "stake_status": "NO BET — NOT VALIDATED",
        }

        predictions.append(prediction)

    predictions.sort(
        key=lambda row: row["elo_gap"],
        reverse=True
    )

    output = {
        "model": "FC EDGE Skill Gap Elo",
        "updated_at": now.isoformat(),
        "settings": {
            "minimum_player_matches": MIN_PLAYER_MATCHES,
            "minimum_elo_gap": MIN_ELO_GAP,
            "elo_k": ELO_K,
            "initial_elo": INITIAL_ELO,
            "holdout_share": HOLDOUT_SHARE,
            "maximum_odds_age_seconds": MAX_ODDS_AGE_SECONDS,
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
                "Chronological Elo walk-forward. Ratings are updated "
                "only after each completed match. The final 30% of "
                "eligible historical matches form the holdout. A draw "
                "counts as a non-win for the outright favourite."
            ),
        },
        "prediction_count": len(predictions),
        "skipped_counts": dict(skipped),
        "predictions": predictions,
        "odds_summary": {
            "complete_fresh_markets": sum(
                1 for row in predictions if row["odds_complete"]
            ),
            "markets_missing_or_stale": sum(
                1 for row in predictions if not row["odds_complete"]
            ),
        },
        "warning": (
            "Elo gap is a rating difference, not a calibrated match "
            "probability. Historical win rates are not guaranteed "
            "future probabilities. Value and staking are disabled "
            "until probabilities are independently validated. "
            "Missing or stale odds mean NO BET."
        ),
    }

    write_json("skill-gap.json", output)

    print("SKILL GAP BUILD COMPLETE")
    print("Historical eligible:", len(historical_rows))
    print("Holdout:", len(holdout))
    print("300+ holdout:", threshold_metrics["300"])
    print("Upcoming qualifying matches:", len(predictions))
    print(
        "Fresh complete odds:",
        output["odds_summary"]["complete_fresh_markets"]
    )


if __name__ == "__main__":
    main()
