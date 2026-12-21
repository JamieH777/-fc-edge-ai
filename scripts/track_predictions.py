
#!/usr/bin/env python3
"""Record FC EDGE AI picks, capture available odds and settle results."""

import json
import os
import re
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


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


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def moviodds_prices(fixture_id, home_player, away_player, feed_matches):
    match = next(
        (
            m for m in feed_matches
            if str(m.get("id") or m.get("fixture_id") or "") == str(fixture_id)
        ),
        None
    )

    if not match:
        return None

    prices = {}
    timestamps = {}

    for quote in match.get("quotes") or []:
        group = str(quote.get("group_name") or "")

        if not re.search(r"full\s*time\s*result|fulltime\s*result", group, re.I):
            continue

        if quote.get("suspended") or str(quote.get("phase") or "").lower() == "inplay":
            continue

        price = valid_price(quote.get("odds_dec"))
        if price is None:
            continue

        label = norm(quote.get("label"))
        side = str(quote.get("n2") or "").upper()

        if side in ("1", "X", "2"):
            outcome = {"1": "home", "X": "draw", "2": "away"}[side]
        elif label == "draw":
            outcome = "draw"
        elif label == norm(match.get("home")) or label == norm(home_player):
            outcome = "home"
        elif label == norm(match.get("away")) or label == norm(away_player):
            outcome = "away"
        else:
            continue

        timestamp = str(quote.get("ts") or "")

        if outcome not in prices or timestamp >= timestamps.get(outcome, ""):
            prices[outcome] = price
            timestamps[outcome] = timestamp

    if not prices:
        return None

    selected_timestamps = [v for v in timestamps.values() if v]
    return {
        "prices": prices,
        "timestamps": timestamps,
        "as_of": max(selected_timestamps) if selected_timestamps else None,
        "source": "MoviOdds"
    }


def main():
    os.makedirs(DATA, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()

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
        for p in picks if p.get("fixture_id") is not None
    }

    added = 0
    odds_added = 0
    settled_now = 0

    # Record every recommended pick once, preserving its original probabilities.
    for prediction in predictions:
        selection = str(
            prediction.get("recommended_pick") or ""
        ).upper()

        if selection not in ("HOME", "DRAW", "AWAY"):
            continue

        fixture_id = str(prediction.get("fixture_id") or "")
        if not fixture_id:
            continue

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
                "selected_probability": prediction.get(
                    selection.lower() + "_probability"
                ),
                "model": prediction.get("model"),
                "status": "pending",
                "odds_decimal": None,
                "odds_source": None,
                "odds_recorded_at": None,
                "all_outcome_odds": {},
                "actual_outcome": None,
                "correct": None,
                "profit_per_1_unit": None
            }

            picks.append(pick)
            by_fixture[fixture_id] = pick
            added += 1

        # Do not overwrite an already captured opening price.
        if pick.get("odds_decimal") is None:
            price_key = {
                "HOME": "home",
                "DRAW": "draw",
                "AWAY": "away"
            }[pick["selection"]]

            odds_record = odds_matches.get(fixture_id, {})
            prices = odds_record.get("prices", {})

            price = valid_price(prices.get(price_key))
            source = odds_data.get("source") or "Esports Odds"
            recorded_at = (
                odds_record.get("as_of")
                or odds_data.get("updated_at")
                or now
            )

            # Fall back to the full-time prices already in the MoviOdds feed.
            if price is None:
                fallback = moviodds_prices(
                    fixture_id,
                    pick.get("home_player"),
                    pick.get("away_player"),
                    feed_matches
                )

                if fallback:
                    prices = fallback["prices"]
                    price = valid_price(prices.get(price_key))
                    source = fallback["source"]
                    recorded_at = (
                        fallback["timestamps"].get(price_key)
                        or fallback.get("as_of")
                        or now
                    )

            if price is not None:
                pick["odds_decimal"] = price
                pick["odds_source"] = source
                pick["odds_recorded_at"] = recorded_at
                pick["all_outcome_odds"] = {
                    key: valid_price(value)
                    for key, value in prices.items()
                    if valid_price(value) is not None
                }
                odds_added += 1

    # Settle picks against completed results.
    result_map = {
        str(r.get("fixture_id")): r
        for r in results if r.get("fixture_id") is not None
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

        price = valid_price(pick.get("odds_decimal"))

        if price is not None:
            pick["profit_per_1_unit"] = (
                round(price - 1, 4) if correct else -1.0
            )

        settled_now += 1

    settled = [
        p for p in picks if p.get("status") == "settled"
    ]

    wins = sum(p.get("correct") is True for p in settled)
    losses = sum(p.get("correct") is False for p in settled)

    priced = [
        p for p in settled
        if p.get("profit_per_1_unit") is not None
    ]

    profit = round(
        sum(p["profit_per_1_unit"] for p in priced), 4
    )

    tracker.update({
        "updated_at": now,
        "source_model": "FC EDGE AI Independent Performance Model",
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
        "settled_with_odds_count": len(priced),
        "profit_per_1_unit_stake": profit if priced else None,
        "roi_percent_on_priced_picks": (
            round(100 * profit / len(priced), 2)
            if priced else None
        ),
        "picks": picks
    })

    write_json("prediction-tracker.json", tracker)

    print("New recommendations:", added)
    print("New odds captured:", odds_added)
    print("New results settled:", settled_now)
    print("Total tracked:", len(picks))
    print("Settled:", len(settled))
    print("Wins:", wins)
    print("Losses:", losses)
    print("Picks with odds:", len([
        p for p in picks if valid_price(p.get("odds_decimal")) is not None
    ]))
    print("Accuracy:", tracker["accuracy_percent"])
    print("Profit per 1 unit:", tracker["profit_per_1_unit_stake"])


if __name__ == "__main__":
    main()
