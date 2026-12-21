
#!/usr/bin/env python3
"""FC EDGE AI V2: independent model probabilities, value and Kelly staking."""

import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

MIN_PLAYER_MATCHES = 12
PICK_THRESHOLD = 0.60
MIN_EDGE = 0.10
MIN_VALUE_EDGE = 0.02
MIN_EXPECTED_VALUE = 0.03

# Kelly staking settings
KELLY_FRACTION = 1.0
MAX_KELLY_STAKE = 0.10

MAX_H2H_ADJUSTMENT = 35.0
ELO_K = 24.0
COMP_K = 18.0
FORM_WINDOW = 20


def read_json(name, default):
    try:
        with open(os.path.join(DATA, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(name, value):
    path = os.path.join(DATA, name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, separators=(",", ":"), ensure_ascii=False)
    os.replace(tmp, path)


def parse_score(value):
    m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(value or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def player_name(team):
    m = re.search(r"\(([^()]*)\)\s*$", str(team or ""))
    return m.group(1).strip() if m else str(team or "").strip()


def parse_time(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def outcome(hs, aws):
    return "home" if hs > aws else "away" if hs < aws else "draw"


def expected(diff):
    return 1.0 / (1.0 + 10.0 ** (-max(-800.0, min(800.0, diff)) / 400.0))


class Model:
    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.comp_elo = defaultdict(lambda: 1500.0)
        self.form = defaultdict(list)
        self.draws = defaultdict(lambda: [0, 0])
        self.h2h = defaultdict(lambda: [0, 0, 0])
        self.league_draws = defaultdict(lambda: [0, 0])

    def player_matches(self, name):
        return len(self.form[name])

    def probabilities(self, home, away, league):
        overall_diff = self.elo[home] - self.elo[away]
        comp_diff = self.comp_elo[(home, league)] - self.comp_elo[(away, league)]

        comp_weight = (
            0.20
            if min(self.player_matches(home), self.player_matches(away)) >= 20
            else 0.08
        )

        def recent_score(name):
            seq = self.form[name][-FORM_WINDOW:]
            if not seq:
                return 0.0
            weights = [0.88 ** (len(seq) - 1 - i) for i in range(len(seq))]
            points = [
                1.0 if x == "W" else 0.5 if x == "D" else 0.0
                for x in seq
            ]
            rate = sum(w * p for w, p in zip(weights, points)) / sum(weights)
            return (rate - 0.5) * 150.0

        form_diff = recent_score(home) - recent_score(away)
        diff = 0.72 * overall_diff + comp_weight * comp_diff + 0.18 * form_diff

        key = tuple(sorted((home, away)))
        h, a, d = self.h2h[key]

        if h + a + d >= 5:
            home_wins, away_wins = (h, a) if home == key[0] else (a, h)
            h2h_rate = (home_wins + 2.0) / (home_wins + away_wins + 4.0)
            diff += max(
                -MAX_H2H_ADJUSTMENT,
                min(MAX_H2H_ADJUSTMENT, (h2h_rate - 0.5) * 90.0),
            )

        league_n, league_d = self.league_draws[league]
        league_rate = (league_d + 2.0) / (league_n + 8.0)

        def player_draw_rate(name):
            n, d = self.draws[name]
            return (d + 8.0 * league_rate) / (n + 8.0)

        draw_rate = (
            player_draw_rate(home) + player_draw_rate(away) + 2.0 * league_rate
        ) / 4.0
        draw_rate = max(0.10, min(0.38, draw_rate))

        decisive_home = expected(diff)
        balance = 1.0 - min(1.0, abs(decisive_home - 0.5) * 2.0)
        draw_prob = draw_rate * (0.78 + 0.22 * balance)
        draw_prob = max(0.08, min(0.40, draw_prob))

        probs = {
            "home": decisive_home * (1.0 - draw_prob),
            "draw": draw_prob,
            "away": (1.0 - decisive_home) * (1.0 - draw_prob),
        }

        total = sum(probs.values())
        return {k: v / total for k, v in probs.items()}

    def update(self, home, away, league, hs, aws):
        actual_home = 1.0 if hs > aws else 0.0 if hs < aws else 0.5
        actual_away = 1.0 - actual_home

        old_h, old_a = self.elo[home], self.elo[away]
        exp_h = expected(old_h - old_a)

        self.elo[home] = old_h + ELO_K * (actual_home - exp_h)
        self.elo[away] = old_a + ELO_K * (actual_away - (1.0 - exp_h))

        key_h, key_a = (home, league), (away, league)
        ch, ca = self.comp_elo[key_h], self.comp_elo[key_a]
        exp_ch = expected(ch - ca)

        self.comp_elo[key_h] = ch + COMP_K * (actual_home - exp_ch)
        self.comp_elo[key_a] = ca + COMP_K * (actual_away - (1.0 - exp_ch))

        result_h = "W" if hs > aws else "D" if hs == aws else "L"
        result_a = "W" if aws > hs else "D" if hs == aws else "L"

        self.form[home].append(result_h)
        self.form[away].append(result_a)

        for name, is_draw in ((home, hs == aws), (away, hs == aws)):
            self.draws[name][0] += 1
            self.draws[name][1] += int(is_draw)

        self.league_draws[league][0] += 1
        self.league_draws[league][1] += int(hs == aws)

        key = tuple(sorted((home, away)))

        if hs == aws:
            self.h2h[key][2] += 1
        elif (hs > aws and home == key[0]) or (aws > hs and away == key[0]):
            self.h2h[key][0] += 1
        else:
            self.h2h[key][1] += 1


def market_odds(match):
    """Return complete decimal 1X2 odds without blending them into model probabilities."""
    quotes = match.get("quotes") or []

    found = {}
    home = str(match.get("home") or "").lower()
    away = str(match.get("away") or "").lower()

    for q in quotes:
        group = str(q.get("group_name") or "")

        if not re.search(
            r"full\s*time\s*result|fulltime\s*result|match\s*result",
            group,
            re.I,
        ):
            continue

        if q.get("suspended"):
            continue

        try:
            odds_value = float(q.get("odds_dec") or 0)
        except (TypeError, ValueError):
            continue

        if odds_value <= 1.0:
            continue

        label = re.sub(
            r"\s+",
            " ",
            str(q.get("label") or q.get("side") or "").strip().lower(),
        )

        key = None

        if label in ("draw", "x", "tie"):
            key = "draw"
        elif label in ("1", "home", "home win") or (label and label in home):
            key = "home"
        elif label in ("2", "away", "away win") or (label and label in away):
            key = "away"

        if key and key not in found:
            found[key] = odds_value

    if set(found) != {"home", "draw", "away"}:
        return None

    return found


def calculate_kelly(probability, odds):
    """Calculate positive Kelly stake, capped at the configured maximum."""
    if not odds or odds <= 1.0:
        return 0.0

    b = odds - 1.0
    raw_kelly = (b * probability - (1.0 - probability)) / b

    return min(
        MAX_KELLY_STAKE,
        max(0.0, raw_kelly * KELLY_FRACTION),
    )


def metrics(rows):
    if not rows:
        return {
            "count": 0,
            "accuracy": None,
            "log_loss": None,
            "brier": None,
            "top_pick_count": 0,
        }

    correct = 0
    logloss = 0.0
    brier = 0.0

    for row in rows:
        p = row["probabilities"]
        actual = row["actual"]
        best = max(p, key=p.get)

        correct += int(best == actual)
        logloss -= math.log(max(1e-12, p[actual]))
        brier += sum(
            (p[k] - (1.0 if k == actual else 0.0)) ** 2
            for k in ("home", "draw", "away")
        )

    n = len(rows)

    return {
        "count": n,
        "accuracy": round(100.0 * correct / n, 2),
        "log_loss": round(logloss / n, 5),
        "brier": round(brier / n, 5),
        "top_pick_count": n,
    }


def main():
    os.makedirs(DATA, exist_ok=True)

    archive = read_json("esoccer-results.json", {"results": []})
    live = read_json("esoccer.json", {"matches": []})
    raw = archive.get("results") or []

    valid = []

    for r in raw:
        score = parse_score(r.get("final_score"))
        h = str(r.get("home_player") or player_name(r.get("home"))).strip()
        a = str(r.get("away_player") or player_name(r.get("away"))).strip()
        dt = parse_time(r.get("finished_at"))

        if score and h and a and h != a and dt:
            valid.append((dt, r, h, a, score))

    valid.sort(key=lambda x: x[0])

    model = Model()
    tested = []

    for dt, r, home, away, (hs, aws) in valid:
        league = str(r.get("league") or "Unknown")

        if min(model.player_matches(home), model.player_matches(away)) >= MIN_PLAYER_MATCHES:
            probs = model.probabilities(home, away, league)

            tested.append({
                "fixture_id": str(r.get("fixture_id") or ""),
                "league": league,
                "home_player": home,
                "away_player": away,
                "actual": outcome(hs, aws),
                "probabilities": probs,
                "finished_at": dt.isoformat(),
            })

        model.update(home, away, league, hs, aws)

    eligible = []
    skipped = 0
    now = datetime.now(timezone.utc)

    for match in live.get("matches") or []:
        if match.get("in_play"):
            continue

        home = player_name(match.get("home"))
        away = player_name(match.get("away"))

        if not home or not away or home == away:
            continue

        if min(model.player_matches(home), model.player_matches(away)) < MIN_PLAYER_MATCHES:
            skipped += 1
            continue

        league = str(match.get("league") or "Unknown")
        probs = model.probabilities(home, away, league)

        ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        best_outcome, confidence = ranked[0]
        second_probability = ranked[1][1]
        probability_gap = confidence - second_probability

        odds = market_odds(match)

        bookmaker_implied = None
        fair_market_probability = None
        value_edge = None
        expected_value = None
        expected_profit_per_10 = None
        best_odds = None

        if odds:
            best_odds = odds[best_outcome]
            bookmaker_implied = 1.0 / best_odds

            implied = {k: 1.0 / v for k, v in odds.items()}
            implied_total = sum(implied.values())

            fair_market_probability = implied[best_outcome] / implied_total
            value_edge = confidence - fair_market_probability
            expected_value = confidence * best_odds - 1.0
            expected_profit_per_10 = 10.0 * expected_value

        reasons = []

        if confidence < PICK_THRESHOLD:
            reasons.append("Model confidence below threshold")

        if probability_gap < MIN_EDGE:
            reasons.append("Model probability gap too small")

        if not odds:
            reasons.append("Complete bookmaker 1X2 odds unavailable")
        else:
            if value_edge < MIN_VALUE_EDGE:
                reasons.append("Insufficient value edge")

            if expected_value < MIN_EXPECTED_VALUE:
                reasons.append("Expected value below minimum")

        recommended = not reasons

        # Only calculate a stake for an actual recommended pick.
        kelly_fraction = 0.0

        if recommended and best_odds:
            kelly_fraction = calculate_kelly(confidence, best_odds)

        stake_per_10_bankroll = 10.0 * kelly_fraction

        eligible.append({
            "fixture_id": str(match.get("id") or ""),
            "league": league,
            "home_player": home,
            "away_player": away,
            "kickoff_utc": match.get("kickoff_utc"),

            "home_probability": round(probs["home"] * 100, 1),
            "draw_probability": round(probs["draw"] * 100, 1),
            "away_probability": round(probs["away"] * 100, 1),

            "top_probability": round(confidence * 100, 1),
            "edge_percentage_points": round(probability_gap * 100, 1),

            "best_outcome": best_outcome.upper(),
            "best_outcome_odds": round(best_odds, 3) if best_odds else None,

            "bookmaker_implied_probability": (
                round(bookmaker_implied * 100, 2)
                if bookmaker_implied is not None else None
            ),
            "fair_market_probability": (
                round(fair_market_probability * 100, 2)
                if fair_market_probability is not None else None
            ),
            "value_edge_percentage_points": (
                round(value_edge * 100, 2)
                if value_edge is not None else None
            ),
            "expected_value_percent": (
                round(expected_value * 100, 2)
                if expected_value is not None else None
            ),
            "expected_profit_per_10": (
                round(expected_profit_per_10, 2)
                if expected_profit_per_10 is not None else None
            ),

            "kelly_stake_percentage": round(kelly_fraction * 100, 2),
            "stake_per_10_bankroll": round(stake_per_10_bankroll, 2),
            "kelly_method": "Full Kelly capped at 10% of bankroll",

            "recommended_pick": best_outcome.upper() if recommended else "NO BET",
            "no_bet_reason": "; ".join(reasons) if reasons else None,
            "market_included": bool(odds),
            "model": "FC EDGE V2 independent probability + value + Kelly",
            "status": "pending",
        })

    all_metrics = metrics(tested)

    pick_rows = []

    for row in tested:
        best, second = sorted(
            row["probabilities"].items(),
            key=lambda x: x[1],
            reverse=True,
        )[:2]

        if best[1] >= PICK_THRESHOLD and best[1] - second[1] >= MIN_EDGE:
            pick_rows.append(row)

    pick_metrics = metrics(pick_rows)

    buckets = []

    for low, high in (
        (0.50, 0.55),
        (0.55, 0.60),
        (0.60, 0.65),
        (0.65, 0.70),
        (0.70, 0.75),
        (0.75, 1.01),
    ):
        group = []

        for row in tested:
            best = max(row["probabilities"], key=row["probabilities"].get)
            conf = row["probabilities"][best]

            if low <= conf < high:
                group.append(row)

        m = metrics(group)
        buckets.append({
            "range": f"{int(low * 100)}-{min(100, int(high * 100))}%",
            **m,
        })

    output = {
        "updated_at": now.isoformat(),
        "model": "FC EDGE V2 independent probability + value + Kelly",
        "method": (
            "Chronological walk-forward validation. "
            "Bookmaker prices are not blended into model probabilities."
        ),
        "historical_results_available": len(valid),
        "walk_forward_predictions": len(tested),
        "all_prediction_metrics": all_metrics,
        "selective_pick_rule": {
            "minimum_top_probability": PICK_THRESHOLD,
            "minimum_gap_to_second_choice": MIN_EDGE,
            "minimum_value_edge": MIN_VALUE_EDGE,
            "minimum_expected_value": MIN_EXPECTED_VALUE,
            "kelly_fraction": KELLY_FRACTION,
            "maximum_kelly_stake": MAX_KELLY_STAKE,
            "note": (
                "Value and Kelly stakes depend on model probability estimates "
                "and are not guarantees. Historical ROI cannot be calculated "
                "without archived pre-match bookmaker odds."
            ),
        },
        "historical_selective_pick_metrics": pick_metrics,
        "confidence_buckets": buckets,
        "current_fixture_count": len(live.get("matches") or []),
        "eligible_fixture_count": len(eligible),
        "recommended_pick_count": sum(
            p["recommended_pick"] != "NO BET" for p in eligible
        ),
        "skipped_low_history_count": skipped,
        "predictions": eligible,
    }

    write_json("predictions-v2.json", {
        "updated_at": now.isoformat(),
        "model": output["model"],
        "prediction_count": len(eligible),
        "recommended_pick_count": sum(
            p["recommended_pick"] != "NO BET" for p in eligible
        ),
        "predictions": eligible,
    })

    write_json("v2-backtest.json", output)

    print("FC EDGE V2 complete")
    print("Historical results:", len(valid))
    print("Walk-forward predictions:", len(tested))
    print("All-match accuracy:", all_metrics["accuracy"])
    print("Selective historical picks:", pick_metrics["count"])
    print("Selective pick accuracy:", pick_metrics["accuracy"])
    print("Current eligible fixtures:", len(eligible))
    print(
        "Current recommended picks:",
        sum(p["recommended_pick"] != "NO BET" for p in eligible),
    )


if __name__ == "__main__":
    main()
