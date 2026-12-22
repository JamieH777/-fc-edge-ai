
#!/usr/bin/env python3
"""FC EDGE AI: immutable prediction ledger and verified odds tracker."""

import json
import os
import re
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

MAX_PRICE_AGE_SECONDS = 300
MAX_KICKOFF_PRICE_AGE_SECONDS = 600
SNAPSHOT_LOOKAHEAD_SECONDS = 1800
MAX_SNAPSHOTS = 20


def read_json(name, default):
    try:
        with open(os.path.join(DATA, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(name, data):
    path = os.path.join(DATA, name)
    tmp = path + ".tmp"

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    os.replace(tmp, path)


def parse_time(value):
    if not value:
        return None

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
        return price if 1.001 <= price <= 1000 else None
    except (TypeError, ValueError):
        return None


def norm(value):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value or "").lower()
    )


def parse_score(value):
    match = re.fullmatch(
        r"\s*(\d+)\s*-\s*(\d+)\s*",
        str(value or "")
    )

    if not match:
        return None

    return int(match.group(1)), int(match.group(2))


def actual_outcome(score):
    home, away = score

    if home > away:
        return "HOME"
    if away > home:
        return "AWAY"
    return "DRAW"


def quarter_kelly(probability_pct, odds):
    try:
        p = float(probability_pct) / 100
        o = float(odds)
    except (TypeError, ValueError):
        return None, None

    if not (0 < p < 1 and o > 1):
        return None, None

    ev = p * o - 1

    if ev <= 0:
        return ev, 0.0

    fraction = 0.25 * ev / (o - 1)

    return ev, fraction


def snapshot_is_valid(timestamp, kickoff, now):
    price_time = parse_time(timestamp)

    if not price_time or not kickoff:
        return False

    age = (now - price_time).total_seconds()
    before_kickoff = (kickoff - price_time).total_seconds()

    return (
        0 <= age <= MAX_PRICE_AGE_SECONDS
        and 0 <= before_kickoff <= MAX_KICKOFF_PRICE_AGE_SECONDS
    )


def add_snapshot(pick, source, price, timestamp, now, kickoff):
    price = valid_price(price)

    if price is None:
        return False

    if not snapshot_is_valid(timestamp, kickoff, now):
        return False

    snapshots = pick.setdefault("odds_snapshots", [])

    timestamp_dt = parse_time(timestamp)

    if timestamp_dt is None:
        return False

    timestamp_iso = timestamp_dt.isoformat()

    for old in snapshots:
        if (
            old.get("source") == source
            and old.get("price_timestamp") == timestamp_iso
            and abs(float(old.get("odds_decimal", 0)) - price) < 0.00001
        ):
            return False

    snapshots.append({
        "source": source,
        "odds_decimal": price,
        "price_timestamp": timestamp_iso,
        "captured_at": now.isoformat(),
    })

    snapshots.sort(
        key=lambda x: x.get("price_timestamp") or ""
    )

    pick["odds_snapshots"] = snapshots[-MAX_SNAPSHOTS:]

    return True


def selected_side_from_quote(quote, match, pick):
    side = str(quote.get("n2") or "").upper()

    if side in ("1", "X", "2"):
        return {
            "1": "HOME",
            "X": "DRAW",
            "2": "AWAY",
        }[side]

    label = norm(quote.get("label"))

    if label in ("draw", "x"):
        return "DRAW"

    home_names = {
        norm(match.get("home")),
        norm(pick.get("home_player")),
    }

    away_names = {
        norm(match.get("away")),
        norm(pick.get("away_player")),
    }

    if label and label in home_names:
        return "HOME"

    if label and label in away_names:
        return "AWAY"

    return None


def collect_odds_snapshots(pick, odds_data, feed_data, now):
    kickoff = parse_time(pick.get("kickoff_utc"))

    if not kickoff or kickoff <= now:
        return 0

    seconds_until_kickoff = (kickoff - now).total_seconds()

    if seconds_until_kickoff > SNAPSHOT_LOOKAHEAD_SECONDS:
        return 0

    added = 0
    fixture_id = str(pick.get("fixture_id"))
    side = pick["selection"].lower()

    # Independent secondary odds provider.
    odds_matches = odds_data.get("matches") or {}

    if isinstance(odds_matches, dict):
        record = odds_matches.get(fixture_id)

        if isinstance(record, dict):
            prices = record.get("prices") or {}

            price = valid_price(prices.get(side))
            timestamp = record.get("as_of")

            if price and add_snapshot(
                pick,
                odds_data.get("source") or "Esports Odds",
                price,
                timestamp,
                now,
                kickoff,
            ):
                added += 1

    # Primary MoviOdds full-time result market.
    for match in feed_data.get("matches") or []:
        mid = str(match.get("id") or match.get("fixture_id") or "")

        if mid != fixture_id or match.get("in_play"):
            continue

        for quote in match.get("quotes") or []:
            group = str(quote.get("group_name") or "")

            if not re.search(
                r"full\s*time\s*result|fulltime\s*result|match\s*result",
                group,
                re.I,
            ):
                continue

            if quote.get("suspended"):
                continue

            if str(quote.get("phase") or "").lower() == "inplay":
                continue

            outcome = selected_side_from_quote(
                quote, match, pick
            )

            if outcome != pick["selection"]:
                continue

            timestamp = (
                quote.get("ts")
                or (match.get("group_status") or {})
                .get(str(quote.get("group_id")), {})
                .get("polled_at")
                or match.get("polled_at")
            )

            if add_snapshot(
                pick,
                quote.get("source") or "MoviOdds",
                quote.get("odds_dec"),
                timestamp,
                now,
                kickoff,
            ):
                added += 1

    return added


def migrate_legacy_price(pick):
    """Retain old prices, but do not falsely classify stale prices as verified."""

    if pick.get("price_verified"):
        return

    if not valid_price(pick.get("odds_decimal")):
        return

    old_price = pick.get("odds_decimal")
    old_source = pick.get("odds_source") or "Legacy"
    old_timestamp = pick.get("odds_recorded_at")
    kickoff = parse_time(pick.get("kickoff_utc"))
    price_time = parse_time(old_timestamp)

    if (
        kickoff
        and price_time
        and 0 <= (kickoff - price_time).total_seconds()
        <= MAX_KICKOFF_PRICE_AGE_SECONDS
    ):
        pick.setdefault("odds_snapshots", []).append({
            "source": old_source,
            "odds_decimal": float(old_price),
            "price_timestamp": price_time.isoformat(),
            "captured_at": pick.get("recorded_at"),
        })
    else:
        pick["legacy_odds_decimal"] = old_price
        pick["legacy_odds_source"] = old_source
        pick["legacy_odds_recorded_at"] = old_timestamp

    pick["odds_decimal"] = None
    pick["odds_source"] = None
    pick["odds_recorded_at"] = None
    pick["price_verified"] = False
    pick["stake_eligible"] = False


def lock_best_price(pick, now):
    if pick.get("price_verified"):
        return False

    kickoff = parse_time(pick.get("kickoff_utc"))

    if not kickoff or now < kickoff:
        return False

    candidates = []

    for snapshot in pick.get("odds_snapshots") or []:
        price = valid_price(snapshot.get("odds_decimal"))
        timestamp = parse_time(snapshot.get("price_timestamp"))

        if not price or not timestamp:
            continue

        age = (kickoff - timestamp).total_seconds()

        if not (0 <= age <= MAX_KICKOFF_PRICE_AGE_SECONDS):
            continue

        candidates.append((age, price, snapshot))

    if not candidates:
        return False

    # The closest valid pre-match price to kick-off wins.
    candidates.sort(
        key=lambda x: (x[0], -x[1])
    )

    age, price, snapshot = candidates[0]

    pick["odds_decimal"] = price
    pick["odds_source"] = snapshot["source"]
    pick["odds_recorded_at"] = snapshot["price_timestamp"]
    pick["price_verified"] = True
    pick["price_window_seconds"] = int(age)
    pick["price_locked_at"] = now.isoformat()

    return True


def recalculate_pick(pick):
    price = valid_price(pick.get("odds_decimal"))
    probability = pick.get("selected_probability")

    if probability is None:
        probability = pick.get(
            str(pick.get("selection", "")).lower() + "_probability"
        )

    ev, fraction = (
        quarter_kelly(probability, price)
        if price else (None, None)
    )

    verified = (
        pick.get("price_verified") is True
        and price is not None
        and pick.get("status") == "settled"
    )

    eligible = bool(
        verified
        and ev is not None
        and ev > 0
        and fraction is not None
        and fraction > 0
    )

    pick["expected_value"] = (
        round(ev, 6) if ev is not None else None
    )

    pick["quarter_kelly_fraction"] = (
        round(fraction, 8)
        if fraction is not None else None
    )

    pick["stake_eligible"] = eligible

    pick["profit_per_1_unit"] = (
        round(price - 1, 4)
        if eligible and pick.get("correct") is True
        else -1.0 if eligible and pick.get("correct") is False
        else None
    )


def main():
    os.makedirs(DATA, exist_ok=True)

    now_dt = datetime.now(timezone.utc)
    now = now_dt
    now_iso = now.isoformat()

    predictions_data = read_json("predictions-v2.json", {})
    predictions = predictions_data.get("predictions") or []

    odds_data = read_json("esports-odds.json", {})
    feed_data = read_json("esoccer.json", {})
    results_data = read_json("esoccer-results.json", {})

    tracker = read_json("prediction-tracker.json", {
        "picks": [],
    })

    picks = tracker.get("picks") or []

    by_fixture = {
        str(p.get("fixture_id")): p
        for p in picks
        if p.get("fixture_id") is not None
    }

    added = 0
    snapshots_added = 0
    prices_locked = 0
    settled_now = 0

    # Record a recommendation once. Never rewrite its original probability.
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
            probability = prediction.get(
                selection.lower() + "_probability"
            )

            if probability is None:
                continue

            pick = {
                "fixture_id": fixture_id,
                "recorded_at": now_iso,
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
                "odds_snapshots": [],
                "price_verified": False,
                "stake_eligible": False,
                "expected_value": None,
                "quarter_kelly_fraction": None,
                "actual_outcome": None,
                "correct": None,
            }

            picks.append(pick)
            by_fixture[fixture_id] = pick
            added += 1

        migrate_legacy_price(pick)

        # Keep the original prediction immutable, but collect price snapshots.
        snapshots_added += collect_odds_snapshots(
            pick,
            odds_data,
            feed_data,
            now,
        )

    result_map = {
        str(r.get("fixture_id")): r
        for r in results_data.get("results") or []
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

        pick["actual_outcome"] = actual
        pick["final_score"] = result.get("final_score")
        pick["finished_at"] = result.get("finished_at")
        pick["correct"] = pick.get("selection") == actual
        pick["status"] = "settled"

        settled_now += 1

    # Lock the best recorded prematch price once kick-off has passed.
    for pick in picks:
        if not pick.get("price_verified"):
            if lock_best_price(pick, now):
                prices_locked += 1

        recalculate_pick(pick)

    settled = [
        p for p in picks
        if p.get("status") == "settled"
    ]

    eligible = [
        p for p in settled
        if p.get("stake_eligible") is True
    ]

    wins = sum(p.get("correct") is True for p in settled)
    losses = sum(p.get("correct") is False for p in settled)

    eligible_wins = sum(
        p.get("correct") is True for p in eligible
    )

    eligible_losses = sum(
        p.get("correct") is False for p in eligible
    )

    no_verified_odds = sum(
        p.get("status") == "settled"
        and p.get("price_verified") is not True
        for p in picks
    )

    no_positive_value = sum(
        p.get("status") == "settled"
        and p.get("price_verified") is True
        and p.get("stake_eligible") is not True
        for p in picks
    )

    profit_per_unit_bankroll = 0.0
    total_fraction_staked = 0.0

    for pick in eligible:
        fraction = float(pick["quarter_kelly_fraction"])
        odds = float(pick["odds_decimal"])

        profit_per_unit_bankroll += (
            fraction * (odds - 1)
            if pick.get("correct") is True
            else -fraction
        )

        total_fraction_staked += fraction

    tracker.update({
        "updated_at": now_iso,
        "source_model": "FC EDGE AI Independent Performance Model",
        "staking_method": "Quarter-Kelly",
        "price_verification": {
            "maximum_quote_age_seconds": MAX_PRICE_AGE_SECONDS,
            "maximum_minutes_before_kickoff": 10,
            "post_kickoff_prices_allowed": False,
            "selection": "Closest verified prematch snapshot to kick-off",
        },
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
            p.get("price_verified") is True
            for p in settled
        ),
        "quarter_kelly_eligible_count": len(eligible),
        "quarter_kelly_eligible_wins": eligible_wins,
        "quarter_kelly_eligible_losses": eligible_losses,
        "quarter_kelly_accuracy_percent": (
            round(100 * eligible_wins / len(eligible), 2)
            if eligible else None
        ),
        "excluded_no_odds": no_verified_odds,
        "excluded_no_positive_value": no_positive_value,
        "quarter_kelly_profit_per_unit_bankroll": round(
            profit_per_unit_bankroll, 8
        ),
        "quarter_kelly_total_fraction_staked": round(
            total_fraction_staked, 8
        ),
        "picks": picks,
    })

    write_json("prediction-tracker.json", tracker)

    print("FC EDGE AI TRACKER")
    print("New predictions:", added)
    print("Fresh price snapshots:", snapshots_added)
    print("Prices locked:", prices_locked)
    print("New results settled:", settled_now)
    print("Total recorded:", len(picks))
    print("Settled:", len(settled))
    print("All wins/losses:", wins, losses)
    print("Verified prices:", tracker["settled_with_odds_count"])
    print("Quarter-Kelly eligible:", len(eligible))
    print("Eligible wins/losses:", eligible_wins, eligible_losses)
    print("Excluded without verified prices:", no_verified_odds)
    print("Excluded without positive value:", no_positive_value)
    print("Profit per unit bankroll:", round(
        profit_per_unit_bankroll, 6
    ))


if __name__ == "__main__":
    main()
