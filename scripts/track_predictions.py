
#!/usr/bin/env python3
"""Track AI picks and simulate the same Quarter-Kelly staking strategy."""

import json
import os
import re
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MAX_PRICE_AGE_SECONDS = 600


def read_json(name, default):
    try:
        with open(os.path.join(DATA, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(name, data):
    path = os.path.join(DATA, name)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(temp, path)


def parse_score(value):
    try:
        home, away = str(value).strip().split("-", 1)
        return int(home.strip()), int(away.strip())
    except (TypeError, ValueError):
        return None


def actual_outcome(score):
    home, away = score
    return "HOME" if home > away else "AWAY" if away > home else "DRAW"


def valid_price(value):
    try:
        price = float(value)
        return price if price > 1 else None
    except (TypeError, ValueError):
        return None


def parse_time(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def fresh_timestamp(value, now):
    dt = parse_time(value)
    if not dt:
        return None
    age = (now - dt).total_seconds()
    if age < 0 or age > MAX_PRICE_AGE_SECONDS:
        return None
    return dt.isoformat()


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def quarter_kelly(probability_pct, odds):
    """Return the fraction of bankroll suggested by Quarter-Kelly."""
    try:
        p = float(probability_pct) / 100
        o = float(odds)
    except (TypeError, ValueError):
        return None, None

    if not (0 < p < 1 and o > 1):
        return None, None

    expected_value = p * o - 1

    if expected_value <= 0:
        return expected_value, 0.0

    full_kelly = expected_value / (o - 1)
    fraction = full_kelly * 0.25

    return expected_value, fraction


def moviodds_price(
    fixture_id, home_player, away_player, feed_matches, now
):
    match = next(
        (
            m for m in feed_matches
            if str(m.get("id") or m.get("fixture_id") or "")
            == str(fixture_id)
        ),
        None
    )

    if not match or match.get("in_play"):
        return None

    prices = {}
    timestamps = {}

    for quote in match.get("quotes") or []:
        group = str(quote.get("group_name") or "")

        if not re.search(
            r"full\s*time\s*result|fulltime\s*result", group, re.I
        ):
            continue

        if quote.get("suspended"):
            continue

        if str(quote.get("phase") or "").lower() == "inplay":
            continue

        price = valid_price(quote.get("odds_dec"))
        if price is None:
            continue

        side = str(quote.get("n2") or "").upper()
        label = norm(quote.get("label"))

        if side in ("1", "X", "2"):
            outcome = {"1": "HOME", "X": "DRAW", "2": "AWAY"}[side]
        elif label == "draw":
            outcome = "DRAW"
        elif label in (norm(match.get("home")), norm(home_player)):
            outcome = "HOME"
        elif label in (norm(match.get("away")), norm(away_player)):
            outcome = "AWAY"
        else:
            continue

        timestamp = fresh_timestamp(
            quote.get("ts")
            or match.get("polled_at"),
            now
        )

        if not timestamp:
            continue

        if (
            outcome not in prices
            or timestamp > timestamps[outcome]
        ):
            prices[outcome] = price
            timestamps[outcome] = timestamp

    if not prices:
        return None

    return {
        "prices": prices,
        "timestamps": timestamps,
        "source": "MoviOdds"
    }


def main():
    os.makedirs(DATA, exist_ok=True)

    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()

    predictions = read_json(
        "predictions-v2.json", {}
    ).get("predictions", [])

    odds_data = read_json("esports-odds.json", {})
    odds_matches = odds_data.get("matches") or {}

    feed_data = read_json("esoccer.json", {})
    feed_matches = feed_data.get("matches") or []

    results = read_json(
        "esoccer-results.json", {}
    ).get("results", [])

    tracker = read_json("prediction-tracker.json", {
        "picks": [],
        "source_model": "FC EDGE AI Independent Performance Model"
    })

    picks = tracker.get("picks", [])

    by_fixture = {
        str(p["fixture_id"]): p
        for p in picks
        if p.get("fixture_id") is not None
    }

    added = 0
    odds_added = 0
    settled_now = 0

    # Record every AI recommendation once.
    for prediction in predictions:
        selection = str(
            prediction.get("recommended_pick") or ""
        ).upper()

        if selection not in ("HOME", "DRAW", "AWAY"):
            continue

        fixture_id = str(prediction.get("fixture_id") or "")
        if not fixture_id:
            continue

        probability = prediction.get(
            selection.lower() + "_probability"
        )

        pick = by_fixture.get(fixture_id)

        if pick is None:
            pick = {
                "fixture_id": fixture_id,
                "recorded_at": now,
                "league": prediction.get("league"),
                "home_player": prediction.get("home_player"),
                "away_player": prediction.get("away_player"),
                "kickoff_utc": prediction.get("kickoff_utc"),
                "selection": selection,
                "home_probability": prediction.get("home_probability"),
                "draw_probability": prediction.get("draw_probability"),
                "away_probability": prediction.get("away_probability"),
                "selected_probability": probability,
                "model": prediction.get("model"),
                "status": "pending",
                "odds_decimal": None,
                "odds_source": None,
                "odds_recorded_at": None,
                "expected_value": None,
                "quarter_kelly_fraction": None,
                "stake_eligible": False,
                "actual_outcome": None,
                "correct": None,
                "profit_per_1_unit": None
            }

            picks.append(pick)
            by_fixture[fixture_id] = pick
            added += 1

        # Preserve the original prediction and captured price.
        if pick.get("odds_decimal") is None:
            side = pick["selection"].lower()

            odds_record = odds_matches.get(fixture_id, {})
            prices = odds_record.get("prices", {})

            price = valid_price(prices.get(side))
            source = odds_data.get("source") or "Esports Odds"

            timestamp = fresh_timestamp(
                odds_record.get("as_of") or odds_data.get("updated_at"),
                now_dt
            )

            # Reject missing or stale prices.
            if price is not None and not timestamp:
                price = None

            # Fall back to a fresh MoviOdds quote.
            if price is None:
                fallback = moviodds_price(
                    fixture_id,
                    pick.get("home_player"),
                    pick.get("away_player"),
                    feed_matches,
                    now_dt
                )

                if fallback:
                    price = valid_price(
                        fallback["prices"].get(pick["selection"])
                    )

                    if price is not None:
                        source = fallback["source"]
                        timestamp = fallback["timestamps"].get(
                            pick["selection"]
                        )

            if price is not None and timestamp:
                pick["odds_decimal"] = price
                pick["odds_source"] = source
                pick["odds_recorded_at"] = timestamp
                odds_added += 1

        # Calculate the same Quarter-Kelly fraction used by the website.
        price = valid_price(pick.get("odds_decimal"))
        probability = pick.get("selected_probability")

        if price is not None:
            ev, fraction = quarter_kelly(probability, price)

            pick["expected_value"] = (
                round(ev, 6) if ev is not None else None
            )

            pick["quarter_kelly_fraction"] = (
                round(fraction, 8) if fraction is not None else None
            )

            pick["stake_eligible"] = bool(
                ev is not None and ev > 0
                and fraction is not None and fraction > 0
            )

            pick["profit_per_1_unit"] = (
                round(price - 1, 4)
                if fraction is not None and fraction > 0
                else None
            )

    # Settle picks against completed results.
    result_map = {
        str(r.get("fixture_id")): r
        for r in results
        if r.get("fixture_id") is not None
    }

    for pick in picks:
        if pick.get("status") == "settled":
            continue

        result = result_map.get(str(pick.get("fixture_id")))
        if not result:
            continue

        score = parse_score(result.get("final_score"))
        if score is None:
            continue

        actual = actual_outcome(score)
        correct = pick["selection"] == actual

        pick["actual_outcome"] = actual
        pick["final_score"] = result.get("final_score")
        pick["finished_at"] = result.get("finished_at")
        pick["correct"] = correct
        pick["status"] = "settled"
        settled_now += 1

    settled = [
        p for p in picks
        if p.get("status") == "settled"
    ]

    eligible = [
        p for p in settled
        if p.get("stake_eligible") is True
        and valid_price(p.get("odds_decimal")) is not None
        and p.get("quarter_kelly_fraction") is not None
    ]

    wins = sum(p.get("correct") is True for p in settled)
    losses = sum(p.get("correct") is False for p in settled)

    eligible_wins = sum(p.get("correct") is True for p in eligible)
    eligible_losses = sum(p.get("correct") is False for p in eligible)

    # These are per-unit-bankroll returns. The website applies the
    # bankroll entered by the user to calculate simulated euro amounts.
    profit_per_unit_bankroll = 0.0
    total_fraction_staked = 0.0

    for pick in eligible:
        fraction = float(pick["quarter_kelly_fraction"])
        odds = float(pick["odds_decimal"])

        stake_return = (
            fraction * (odds - 1)
            if pick.get("correct") is True
            else -fraction
        )

        profit_per_unit_bankroll += stake_return
        total_fraction_staked += fraction

    excluded_no_odds = sum(
        p.get("status") == "settled"
        and valid_price(p.get("odds_decimal")) is None
        for p in picks
    )

    excluded_no_value = sum(
        p.get("status") == "settled"
        and valid_price(p.get("odds_decimal")) is not None
        and p.get("stake_eligible") is not True
        for p in picks
    )

    tracker.update({
        "updated_at": now,
        "source_model": "FC EDGE AI Independent Performance Model",
        "staking_method": "Quarter-Kelly",
        "total_recorded": len(picks),
        "pending_count": sum(
            p.get("status") == "pending" for p in picks
        ),
        "settled_count": len(settled),
        "wins": wins,
        "losses": losses,
        "accuracy_percent": (
            round(100 * wins / len(settled), 2)
            if settled else None
        ),
        "settled_with_odds_count": sum(
            valid_price(p.get("odds_decimal")) is not None
            for p in settled
        ),
        "quarter_kelly_eligible_count": len(eligible),
        "quarter_kelly_eligible_wins": eligible_wins,
        "quarter_kelly_eligible_losses": eligible_losses,
        "quarter_kelly_accuracy_percent": (
            round(100 * eligible_wins / len(eligible), 2)
            if eligible else None
        ),
        "excluded_no_odds": excluded_no_odds,
        "excluded_no_positive_value": excluded_no_value,
        "quarter_kelly_profit_per_unit_bankroll": round(
            profit_per_unit_bankroll, 8
        ),
        "quarter_kelly_total_fraction_staked": round(
            total_fraction_staked, 8
        ),
        "picks": picks
    })

    write_json("prediction-tracker.json", tracker)

    print("New recommendations:", added)
    print("New odds captured:", odds_added)
    print("New results settled:", settled_now)
    print("Total tracked:", len(picks))
    print("All settled:", len(settled))
    print("All wins/losses:", wins, losses)
    print("Quarter-Kelly eligible:", len(eligible))
    print("Quarter-Kelly wins/losses:", eligible_wins, eligible_losses)
    print("Excluded without odds:", excluded_no_odds)
    print("Excluded without positive value:", excluded_no_value)
    print("Quarter-Kelly profit per unit bankroll:", round(
        profit_per_unit_bankroll, 6
    ))


if __name__ == "__main__":
    main()
