
#!/usr/bin/env python3
"""FC EDGE AI: reliable fixture, result and statistics collector."""

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
API = "https://moviodds.com"
KEY = os.environ.get("MOVIODDS_API_KEY", "").strip()


def read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(name, data):
    path = os.path.join(DATA, name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def api_get(url):
    request = urllib.request.Request(
        url,
        headers={
            "X-API-Key": KEY,
            "Accept": "application/json",
            "User-Agent": "FC-EDGE-AI/2.0",
        },
    )

    last_error = None

    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = json.loads(response.read().decode("utf-8"))

            if not isinstance(data, dict):
                raise ValueError("Unexpected API response.")

            return data

        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(2 * (attempt + 1))

    raise RuntimeError(f"API request failed: {last_error}")


def is_esoccer(match):
    league = str(match.get("league") or "")
    return bool(re.search(
        r"e[\s-]?soccer|fifa|ea[\s-]?sports[\s-]?fc|fc\s?26",
        league,
        re.I,
    ))


def player_name(team):
    match = re.search(r"\(([^()]*)\)\s*$", str(team or ""))
    return match.group(1).strip() if match else str(team or "").strip()


def parse_score(value):
    match = re.fullmatch(
        r"\s*(\d+)\s*-\s*(\d+)\s*",
        str(value or ""),
    )
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def parse_time(value):
    if not value:
        return None
    try:
        result = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )
        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)
        return result.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def collect_fixtures(now):
    payload = api_get(API + "/odds?sport=soccer")

    if not isinstance(payload.get("matches"), list):
        raise ValueError("Odds API did not return a matches list.")

    matches = [
        match for match in payload["matches"]
        if isinstance(match, dict) and is_esoccer(match)
    ]

    write_json("esoccer.json", {
        "source": "MoviOdds",
        "updated_at": now.isoformat(),
        "status": "live" if matches else "no_matching_fixtures",
        "match_count": len(matches),
        "matches": matches,
    })

    print("Current eSoccer fixtures:", len(matches))


def collect_results(now):
    payload = api_get(API + "/results?sport=soccer")

    if not isinstance(payload.get("results"), list):
        raise ValueError("Results API did not return a results list.")

    archive = read_json(
        os.path.join(DATA, "esoccer-results.json"),
        {"results": []},
    )

    old_results = archive.get("results") or []

    # Deduplicate the existing archive before adding new results.
    result_map = {}

    for item in old_results:
        fid = str(item.get("fixture_id") or "")
        if fid:
            result_map[fid] = item

    added = 0
    corrected = 0

    for item in payload["results"]:
        if not isinstance(item, dict):
            continue

        if str(item.get("status", "")).lower() != "finished":
            continue

        if not is_esoccer(item):
            continue

        fid = str(item.get("fixture_id") or item.get("id") or "")
        score = parse_score(item.get("final_score"))

        if not fid or score is None:
            continue

        finished = item.get("finished_at")
        if not parse_time(finished):
            continue

        record = {
            "fixture_id": fid,
            "league": item.get("league"),
            "home": item.get("home"),
            "away": item.get("away"),
            "home_player": (
                item.get("home_player")
                or player_name(item.get("home"))
            ),
            "away_player": (
                item.get("away_player")
                or player_name(item.get("away"))
            ),
            "final_score": item.get("final_score"),
            "finished_at": finished,
            "status": "finished",
        }

        previous = result_map.get(fid)

        if previous is None:
            added += 1
        elif previous.get("final_score") != record["final_score"]:
            corrected += 1

        # Update existing records if the provider corrects a result.
        result_map[fid] = record

    results = list(result_map.values())

    results.sort(
        key=lambda x: (
            parse_time(x.get("finished_at"))
            or datetime.min.replace(tzinfo=timezone.utc),
            str(x.get("fixture_id") or ""),
        )
    )

    write_json("esoccer-results.json", {
        "source": "MoviOdds completed eSoccer results",
        "updated_at": now.isoformat(),
        "match_count": len(results),
        "results": results,
    })

    print("New results:", added)
    print("Corrected results:", corrected)
    print("Total archived results:", len(results))

    return results


def build_statistics(results, now):
    players = defaultdict(lambda: {
        "played": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "form": [],
        "elo": 1500.0,
        "competitions": {},
    })

    h2h = {}
    K = 32

    for match in results:
        score = parse_score(match.get("final_score"))
        if score is None:
            continue

        home = (
            match.get("home_player")
            or player_name(match.get("home"))
        )
        away = (
            match.get("away_player")
            or player_name(match.get("away"))
        )

        if not home or not away or home == away:
            continue

        league = str(match.get("league") or "Unknown")
        hg, ag = score

        h = players[home]
        a = players[away]

        expected_home = 1 / (
            1 + 10 ** ((a["elo"] - h["elo"]) / 400)
        )

        actual_home = (
            1 if hg > ag
            else 0 if hg < ag
            else 0.5
        )

        h["elo"] += K * (actual_home - expected_home)
        a["elo"] += K * (
            (1 - actual_home) - (1 - expected_home)
        )

        for name, won, drawn, lost in [
            (home, hg > ag, hg == ag, hg < ag),
            (away, ag > hg, hg == ag, ag < hg),
        ]:
            p = players[name]

            p["played"] += 1
            p["wins"] += int(won)
            p["draws"] += int(drawn)
            p["losses"] += int(lost)

            p["form"].append(
                "W" if won else "D" if drawn else "L"
            )

            comp = p["competitions"].setdefault(
                league,
                {
                    "played": 0,
                    "wins": 0,
                    "draws": 0,
                    "losses": 0,
                },
            )

            comp["played"] += 1
            comp["wins"] += int(won)
            comp["draws"] += int(drawn)
            comp["losses"] += int(lost)

        key = "|".join(sorted((home, away)))

        pair = h2h.setdefault(key, {
            "player_1": min(home, away),
            "player_2": max(home, away),
            "played": 0,
            "player_1_wins": 0,
            "player_2_wins": 0,
            "draws": 0,
        })

        pair["played"] += 1

        if hg == ag:
            pair["draws"] += 1
        elif (
            (hg > ag and home == pair["player_1"])
            or (ag > hg and away == pair["player_1"])
        ):
            pair["player_1_wins"] += 1
        else:
            pair["player_2_wins"] += 1

    output = {}

    for name, p in players.items():
        n = p["played"]

        output[name] = {
            "played": n,
            "wins": p["wins"],
            "draws": p["draws"],
            "losses": p["losses"],
            "win_rate": round(100 * p["wins"] / n, 1),
            "elo": round(p["elo"], 1),
            "last_5": p["form"][-5:],
            "last_10": p["form"][-10:],
            "last_20": p["form"][-20:],
            "competitions": p["competitions"],
        }

    write_json("player-stats.json", {
        "updated_at": now.isoformat(),
        "source": "Completed eSoccer results",
        "player_count": len(output),
        "match_count": len(results),
        "players": output,
    })

    write_json("head-to-head.json", {
        "updated_at": now.isoformat(),
        "pair_count": len(h2h),
        "pairs": h2h,
    })

    print("Players rebuilt:", len(output))
    print("Head-to-head pairs:", len(h2h))


def main():
    if not KEY:
        raise RuntimeError("MOVIODDS_API_KEY secret is missing.")

    os.makedirs(DATA, exist_ok=True)
    now = datetime.now(timezone.utc)

    collect_fixtures(now)
    results = collect_results(now)
    build_statistics(results, now)

    print("FC EDGE data collection completed successfully.")


if __name__ == "__main__":
    main()
