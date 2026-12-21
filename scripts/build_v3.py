#!/usr/bin/env python3
"""FC EDGE AI experimental CatBoost challenger. Odds are never features."""
import json, math, os, sys
from datetime import datetime, timezone
from collections import defaultdict

try:
    from catboost import CatBoostClassifier
    import pandas as pd
except Exception as exc:
    print(f"CatBoost unavailable; keeping V2 predictions: {exc}")
    sys.exit(0)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import build_v2 as v2

CLASSES = ["home", "draw", "away"]
LABELS = {name: i for i, name in enumerate(CLASSES)}
MIN_PLAYER_MATCHES = v2.MIN_PLAYER_MATCHES


def read_json(name, default):
    try:
        with open(os.path.join(DATA, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def player_features(model, player, league, side):
    form = model.form[player][-v2.FORM_WINDOW:]
    goals = model.goal_history[player][-v2.FORM_WINDOW:]
    venue = model.venue[(player, side)]
    played, draws = model.player_draws[player]
    vplayed = venue["played"]
    return {
        "elo": model.elo[player],
        "competition_elo": model.competition_elo[(player, league)],
        "matches": model.matches_played(player),
        "form_score": model.recent_form_score(player),
        "goal_strength": model.goal_strength(player),
        "goals_for_avg": (venue["goals_for"] / vplayed) if vplayed else 0.0,
        "goals_against_avg": (venue["goals_against"] / vplayed) if vplayed else 0.0,
        "player_draw_rate": (draws + 2.0) / (played + 8.0),
        "venue_played": vplayed,
        "venue_points_rate": ((venue["wins"] + 0.5 * venue["draws"]) / vplayed) if vplayed else 0.5,
        "recent_win_rate": (sum(x == "W" for x in form) / len(form)) if form else 0.5,
        "recent_draw_rate": (sum(x == "D" for x in form) / len(form)) if form else 0.2,
        "recent_goal_diff": (sum(goals) / len(goals)) if goals else 0.0,
    }


def make_features(model, home, away, league):
    h = player_features(model, home, league, "home")
    a = player_features(model, away, league, "away")
    pair = tuple(sorted((home, away)))
    hw, aw, hd = model.h2h[pair]
    total = hw + aw + hd
    if home == pair[0]:
        home_h2h_wins, away_h2h_wins = hw, aw
    else:
        home_h2h_wins, away_h2h_wins = aw, hw
    lp, ld = model.competition_draws[league]
    row = {"league": str(league), "home_player": str(home), "away_player": str(away)}
    for key, value in h.items(): row["home_" + key] = float(value)
    for key, value in a.items(): row["away_" + key] = float(value)
    for key in h:
        row["diff_" + key] = float(h[key] - a[key])
    row.update({
        "h2h_total": total,
        "h2h_home_win_rate": (home_h2h_wins + 1.0) / (home_h2h_wins + away_h2h_wins + 2.0),
        "h2h_draw_rate": (hd + 1.0) / (total + 3.0),
        "league_draw_rate": (ld + 2.0) / (lp + 8.0),
    })
    return row


def metrics(rows):
    if not rows: return {"count": 0, "accuracy": None, "log_loss": None, "brier_score": None}
    correct, ll, bs = 0, 0.0, 0.0
    for actual, probs in rows:
        pred = CLASSES[max(range(3), key=lambda i: probs[i])]
        correct += pred == actual
        ll -= math.log(max(1e-12, probs[LABELS[actual]]))
        bs += sum((probs[i] - (1.0 if i == LABELS[actual] else 0.0)) ** 2 for i in range(3))
    n = len(rows)
    return {"count": n, "accuracy": round(100 * correct / n, 2), "log_loss": round(ll / n, 5), "brier_score": round(bs / n, 5)}


def main():
    archive = read_json("esoccer-results.json", {"results": []})
    live = read_json("esoccer.json", {"matches": []})
    clean = []
    for match in archive.get("results") or []:
        score = v2.parse_score(match.get("final_score"))
        home = str(match.get("home_player") or v2.player_name(match.get("home"))).strip()
        away = str(match.get("away_player") or v2.player_name(match.get("away"))).strip()
        finished = v2.parse_time(match.get("finished_at"))
        if score and home and away and home != away and finished:
            clean.append((finished, match, home, away, score))
    clean.sort(key=lambda x: x[0])

    model = v2.PredictionModel()
    X, y, baseline, row_times = [], [], [], []
    for _, match, home, away, (hg, ag) in clean:
        league = str(match.get("league") or "Unknown")
        if min(model.matches_played(home), model.matches_played(away)) >= MIN_PLAYER_MATCHES:
            X.append(make_features(model, home, away, league))
            row_times.append(_.isoformat())
            actual = v2.result_name(hg, ag)
            y.append(LABELS[actual])
            bp = model.probabilities(home, away, league)
            baseline.append((actual, [bp[k] for k in CLASSES]))
        model.update(home, away, league, hg, ag)

    report_path = os.path.join(DATA, "v3-model-report.json")
    if len(X) < 1000:
        print("Not enough chronological training rows; V2 remains active")
        return

    split = int(len(X) * 0.80)
    categories = ["league", "home_player", "away_player"]
    frame = pd.DataFrame(X).fillna(0)
    train_x, test_x = frame.iloc[:split], frame.iloc[split:]
    train_y, test_y = y[:split], y[split:]
    test_actual = [CLASSES[i] for i in test_y]
    baseline_test = baseline[split:]

    challenger = CatBoostClassifier(
        loss_function="MultiClass", eval_metric="MultiClass",
        iterations=450, depth=6, learning_rate=0.045,
        l2_leaf_reg=5, random_seed=42, verbose=False,
        allow_writing_files=False, thread_count=2,
        auto_class_weights="Balanced"
    )
    challenger.fit(train_x, train_y, cat_features=categories, verbose=False)
    raw = challenger.predict_proba(test_x)
    challenger_test = [(actual, [float(p[i]) for i in range(3)]) for actual, p in zip(test_actual, raw)]
    base_metrics = metrics(baseline_test)
    cat_metrics = metrics(challenger_test)
    # Require a meaningful log-loss improvement and no accuracy regression.
    approved = (
        cat_metrics["count"] >= 1000
        and cat_metrics["log_loss"] is not None
        and base_metrics["log_loss"] is not None
        and cat_metrics["log_loss"] <= base_metrics["log_loss"] - 0.005
        and cat_metrics["accuracy"] >= base_metrics["accuracy"]
    )

    report = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "challenger": "CatBoost multiclass performance model",
        "features": "Chronological player/competition form, Elo, goals, venue, draw and head-to-head history; no odds",
        "training_rows": split,
        "holdout_rows": len(X) - split,
        "holdout_start": row_times[split] if split < len(row_times) else None,
        "baseline_v2_holdout": base_metrics,
        "catboost_holdout": cat_metrics,
        "approved_for_live_predictions": bool(approved),
        "approval_rule": "CatBoost log loss at least 0.005 lower and accuracy no lower than V2 on the same chronological holdout",
    }

    if approved:
        final_model = CatBoostClassifier(
            loss_function="MultiClass", eval_metric="MultiClass",
            iterations=450, depth=6, learning_rate=0.045,
            l2_leaf_reg=5, random_seed=42, verbose=False,
            allow_writing_files=False, thread_count=2,
            auto_class_weights="Balanced"
        )
        final_model.fit(frame, y, cat_features=categories, verbose=False)
        pred_file = read_json("predictions-v2.json", {"predictions": []})
        replacements = {}
        for match in live.get("matches") or []:
            if match.get("in_play"): continue
            home, away = v2.player_name(match.get("home")), v2.player_name(match.get("away"))
            if not home or not away or home == away: continue
            if min(model.matches_played(home), model.matches_played(away)) < MIN_PLAYER_MATCHES: continue
            league = str(match.get("league") or "Unknown")
            feat = pd.DataFrame([make_features(model, home, away, league)]).reindex(columns=frame.columns).fillna(0)
            probs = final_model.predict_proba(feat)[0]
            replacements[str(match.get("id") or "")] = probs
        for p in pred_file.get("predictions", []):
            probs = replacements.get(str(p.get("fixture_id") or ""))
            if probs is None: continue
            d = {CLASSES[i]: float(probs[i]) for i in range(3)}
            ranked = sorted(d.items(), key=lambda item: item[1], reverse=True)
            best, confidence = ranked[0]
            gap = confidence - ranked[1][1]
            reasons = []
            if confidence < v2.MIN_CONFIDENCE: reasons.append("AI confidence below selection threshold")
            if gap < v2.MIN_PROBABILITY_GAP: reasons.append("Small difference between top outcomes")
            p.update({
                "home_probability": round(d["home"] * 100, 1),
                "draw_probability": round(d["draw"] * 100, 1),
                "away_probability": round(d["away"] * 100, 1),
                "top_probability": round(confidence * 100, 1),
                "edge_percentage_points": round(gap * 100, 1),
                "best_outcome": best.upper(),
                "recommended_pick": best.upper() if not reasons else "NO BET",
                "no_bet_reason": "; ".join(reasons) if reasons else None,
                "model": "FC EDGE AI CatBoost Performance Model",
            })
        pred_file.update({
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "model": "FC EDGE AI CatBoost Performance Model",
            "recommended_pick_count": sum(p.get("recommended_pick") != "NO BET" for p in pred_file.get("predictions", [])),
        })
        tmp = os.path.join(DATA, "predictions-v2.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f: json.dump(pred_file, f, separators=(",", ":"))
        os.replace(tmp, os.path.join(DATA, "predictions-v2.json"))
        report["live_fixtures_scored"] = len(replacements)
        print("CatBoost APPROVED and applied to live predictions")
    else:
        print("CatBoost did not beat V2 by the required margin; V2 remains active")

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, separators=(",", ":"))
    print("V2 holdout:", base_metrics)
    print("CatBoost holdout:", cat_metrics)

if __name__ == "__main__":
    main()
