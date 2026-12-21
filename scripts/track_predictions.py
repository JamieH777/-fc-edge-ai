#!/usr/bin/env python3
"""Automatically record and settle FC EDGE AI recommended picks."""

import json
import os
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


def main():
    os.makedirs(DATA, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()

    predictions = read_json("predictions-v2.json", {}).get("predictions", [])
    odds_data = read_json("esports-odds.json", {})
    odds_matches = odds_data.get("matches") or {}
    results = read_json("esoccer-results.json", {}).get("results", [])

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

    # Record each recommended fixture only once.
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
                "actual_outcome": None,
                "correct": None,
                "profit_per_1_unit": None
            }

            picks.append(pick)
            by_fixture[fixture_id] = pick
            added += 1

        # Capture the first available price for the selected outcome.
        if pick.get("odds_decimal") is None:
            odds_record = odds_matches.get(fixture_id, {})
            prices = odds_record.get("prices", {})

            price_key = {
                "HOME": "home",
                "DRAW": "draw",
                "AWAY": "away"
            }[pick["selection"]]

            price = valid_price(prices.get(price_key))

            if price is not None:
                pick["odds_decimal"] = price
                pick["odds_source"] = (
                    odds_data.get("source") or "Unknown"
                )
                pick["odds_recorded_at"] = (
                    odds_record.get("as_of")
                    or odds_data.get("updated_at")
                    or now
                )
                odds_added += 1

    # Match recorded predictions against completed results.
    result_map = {
        str(r.get("fixture_id")): r
        for r in results if r.get("fixture_id") is not None
    }

    settled_now = 0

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
    print("Accuracy:", tracker["accuracy_percent"])
    print("Profit per 1 unit:", tracker["profit_per_1_unit_stake"])


if __name__ == "__main__":
    main()
