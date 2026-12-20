#!/usr/bin/env python3
"""FC EDGE AI V2: chronological eSoccer model and walk-forward backtest.

Reads:
  data/esoccer-results.json
  data/esoccer.json

Writes:
  data/predictions-v2.json
  data/v2-backtest.json

No external Python packages are required.
"""
import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MIN_PLAYER_MATCHES = 12
PICK_THRESHOLD = 0.66
MIN_EDGE = 0.18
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


def softmax(values):
    top = max(values)
    exps = [math.exp(max(-40.0, min(40.0, x - top))) for x in values]
    total = sum(exps)
    return [x / total for x in exps]


class Model:
    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.comp_elo = defaultdict(lambda: 1500.0)
        self.form = defaultdict(list)
        self.draws = defaultdict(lambda: [0, 0])
        self.comp_draws = defaultdict(lambda: [0, 0])
        self.h2h = defaultdict(lambda: [0, 0, 0])
        self.league_draws = defaultdict(lambda: [0, 0])

    def player_matches(self, name):
        return len(self.form[name])

    def probabilities(self, home, away, league):
        # The components are deliberately shrunk toward the overall rating.
        overall_diff = self.elo[home] - self.elo[away]
        comp_diff = self.comp_elo[(home, league)] - self.comp_elo[(away, league)]
        comp_weight = 0.20 if min(self.player_matches(home), self.player_matches(away)) >= 20 else 0.08

        def recent_score(name):
            seq = self.form[name][-FORM_WINDOW:]
            if not seq:
                return 0.0
            weights = [0.88 ** (len(seq) - 1 - i) for i in range(len(seq))]
            points = [1.0 if x == "W" else 0.5 if x == "D" else 0.0 for x in seq]
            rate = sum(w * p for w, p in zip(weights, points)) / sum(weights)
            return (rate - 0.5) * 150.0

        form_diff = recent_score(home) - recent_score(away)
        diff = 0.72 * overall_diff + comp_weight * comp_diff + 0.18 * form_diff

        key = tuple(sorted((home, away)))
        h, a, d = self.h2h[key]
        if h + a + d >= 5:
            home_wins, away_wins = (h, a) if home == key[0] else (a, h)
            # Bayesian shrinkage prevents a tiny H2H sample dominating.
            h2h_rate = (home_wins + 2.0) / (home_wins + away_wins + 4.0)
            diff += max(-MAX_H2H_ADJUSTMENT, min(MAX_H2H_ADJUSTMENT, (h2h_rate - 0.5) * 90.0))

        # Estimate draw likelihood with league and player rates, shrunk to league average.
        league_n, league_d = self.league_draws[league]
        league_rate = (league_d + 2.0) / (league_n + 8.0)
        def player_draw_rate(name):
            n, d = self.draws[name]
            return (d + 8.0 * league_rate) / (n + 8.0)
        draw_rate = (player_draw_rate(home) + player_draw_rate(away) + 2.0 * league_rate) / 4.0
        draw_rate = max(0.10, min(0.38, draw_rate))

        decisive_home = expected(diff)
        # Convert the decisive result estimate into a coherent 3-way distribution.
        # Draw share is increased for evenly matched players.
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
        self.comp_draws[league][0] += 1
        self.comp_draws[league][1] += int(hs == aws)
        self.league_draws[league][0] += 1
        self.league_draws[league][1] += int(hs == aws)

        key = tuple(sorted((home, away)))
        if hs == aws:
            self.h2h[key][2] += 1
        elif (hs > aws and home == key[0]) or (aws > hs and away == key[0]):
            self.h2h[key][0] += 1
        else:
            self.h2h[key][1] += 1


def market_probabilities(match):
    """Only use a complete, unambiguous 1X2 market; otherwise ignore it."""
    quotes = match.get("quotes") or []
    found = {}
    home = str(match.get("home") or "").lower()
    away = str(match.get("away") or "").lower()
    for q in quotes:
        group = str(q.get("group_name") or "")
        if not re.search(r"full\s*time\s*result|fulltime\s*result|match\s*result", group, re.I):
            continue
        if q.get("suspended"):
            continue
        try:
            odds = float(q.get("odds_dec") or 0)
        except (TypeError, ValueError):
            continue
        if odds <= 1.0:
            continue
        label = re.sub(r"\s+", " ", str(q.get("label") or q.get("side") or "").strip().lower())
        key = None
        if label in ("draw", "x", "tie"):
            key = "draw"
        elif label in ("1", "home", "home win") or (label and label in home):
            key = "home"
        elif label in ("2", "away", "away win") or (label and label in away):
            key = "away"
        if key and key not in found:
            found[key] = 1.0 / odds
    if set(found) != {"home", "draw", "away"}:
        return None
    total = sum(found.values())
    if total <= 0:
        return None
    return {k: v / total for k, v in found.items()}


def metrics(rows):
    if not rows:
        return {"count": 0, "accuracy": None, "log_loss": None, "brier": None, "top_pick_count": 0}
    correct = 0
    logloss = 0.0
    brier = 0.0
    for row in rows:
        p = row["probabilities"]
        actual = row["actual"]
        best = max(p, key=p.get)
        correct += int(best == actual)
        logloss -= math.log(max(1e-12, p[actual]))
        brier += sum((p[k] - (1.0 if k == actual else 0.0)) ** 2 for k in ("home", "draw", "away"))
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
        # Walk-forward: predict BEFORE adding this match to any rating/history.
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
        probs = model.probabilities(home, away, str(match.get("league") or "Unknown"))
        market = market_probabilities(match)
        # Keep the market as a small corroborating signal, never as the main model.
        if market:
            probs = {k: 0.90 * probs[k] + 0.10 * market[k] for k in probs}
            total = sum(probs.values())
            probs = {k: v / total for k, v in probs.items()}
        ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        confidence = ranked[0][1]
        edge = ranked[0][1] - ranked[1][1]
        pick = ranked[0][0] if confidence >= PICK_THRESHOLD and edge >= MIN_EDGE else None
        eligible.append({
            "fixture_id": str(match.get("id") or ""),
            "league": match.get("league") or "Unknown",
            "home_player": home,
            "away_player": away,
            "kickoff_utc": match.get("kickoff_utc"),
            "home_probability": round(probs["home"] * 100, 1),
            "draw_probability": round(probs["draw"] * 100, 1),
            "away_probability": round(probs["away"] * 100, 1),
            "top_probability": round(confidence * 100, 1),
            "edge_percentage_points": round(edge * 100, 1),
            "recommended_pick": pick.upper() if pick else "NO BET",
            "market_included": bool(market),
            "model": "FC EDGE V2 walk-forward ensemble",
            "status": "pending",
        })

    all_metrics = metrics(tested)
    pick_rows = []
    for row in tested:
        best, second = sorted(row["probabilities"].items(), key=lambda x: x[1], reverse=True)[:2]
        if best[1] >= PICK_THRESHOLD and best[1] - second[1] >= MIN_EDGE:
            pick_rows.append(row)
    pick_metrics = metrics(pick_rows)

    # Confidence reliability table: useful for deciding whether the cutoff is trustworthy.
    buckets = []
    for low, high in ((0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 1.01)):
        group = []
        for row in tested:
            best = max(row["probabilities"], key=row["probabilities"].get)
            conf = row["probabilities"][best]
            if low <= conf < high:
                group.append(row)
        m = metrics(group)
        buckets.append({"range": f"{int(low*100)}-{min(100,int(high*100))}%", **m})

    output = {
        "updated_at": now.isoformat(),
        "model": "FC EDGE V2 walk-forward ensemble",
        "method": "Chronological walk-forward validation; each result is predicted before it updates ratings or form.",
        "historical_results_available": len(valid),
        "walk_forward_predictions": len(tested),
        "all_prediction_metrics": all_metrics,
        "selective_pick_rule": {
            "minimum_top_probability": PICK_THRESHOLD,
            "minimum_gap_to_second_choice": MIN_EDGE,
            "note": "These are screening thresholds, not guarantees. Validate performance by confidence bucket."
        },
        "historical_selective_pick_metrics": pick_metrics,
        "confidence_buckets": buckets,
        "current_fixture_count": len(live.get("matches") or []),
        "eligible_fixture_count": len(eligible),
        "skipped_low_history_count": skipped,
        "predictions": eligible,
    }
    write_json("predictions-v2.json", {
        "updated_at": now.isoformat(),
        "model": output["model"],
        "prediction_count": len(eligible),
        "recommended_pick_count": sum(p["recommended_pick"] != "NO BET" for p in eligible),
        "predictions": eligible,
    })
    write_json("v2-backtest.json", output)

    print("FC EDGE V2 complete")
    print("Historical results:", len(valid))
    print("Walk-forward predictions:", len(tested))
    print("All-match accuracy:", all_metrics["accuracy"])
    print("All-match log loss:", all_metrics["log_loss"])
    print("All-match Brier score:", all_metrics["brier"])
    print("Selective historical picks:", pick_metrics["count"])
    print("Selective pick accuracy:", pick_metrics["accuracy"])
    print("Current eligible fixtures:", len(eligible))
    print("Current NO BET count:", sum(p["recommended_pick"] == "NO BET" for p in eligible))


if __name__ == "__main__":
    main()
