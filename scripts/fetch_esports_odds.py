
import json
import os
import re
import urllib.parse
import urllib.request
import urllib.error
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
API = "https://api.esports-odds.com/v1"
KEY = os.environ.get("ESPORTS_ODDS_API_KEY", "").strip()
MAX_REQUESTS = 25


def read(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def parts(value):
    value = str(value or "").strip()
    m = re.fullmatch(r"(.+?)\s*\(([^()]*)\)\s*", value)
    if m:
        return norm(m.group(1)), norm(m.group(2))
    return norm(value), ""


def parse_time(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def api_get(path):
    request = urllib.request.Request(
        API + path,
        headers={
            "X-API-Key": KEY,
            "Accept": "application/json",
            "User-Agent": "FC-EDGE-AI/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        return json.loads(response.read().decode("utf-8"))


def same_team(local, provider):
    la, lb = parts(local)
    pa, pb = parts(provider)

    # Supports both CLUB (PLAYER) and PLAYER (CLUB).
    return (
        la == pa or
        (bool(lb) and la == pb) or
        (bool(pb) and lb == pa) or
        (bool(lb) and lb == pb)
    )


def same_fixture(local, provider):
    direct = (
        same_team(local.get("home"), (provider.get("team1") or {}).get("name"))
        and same_team(local.get("away"), (provider.get("team2") or {}).get("name"))
    )

    reverse = (
        same_team(local.get("home"), (provider.get("team2") or {}).get("name"))
        and same_team(local.get("away"), (provider.get("team1") or {}).get("name"))
    )

    return direct, reverse


def get_winner_market(match_id):
    data = api_get(f"/matches/{match_id}/odds?phase=prematch")

    for market in data.get("markets", []):
        if (
            market.get("market_type") == "winner"
            and market.get("period") == "match"
            and market.get("phase") == "prematch"
            and market.get("line") is None
        ):
            best = market.get("best") or {}
            prices = {}

            for outcome in ("team1", "team2", "draw"):
                item = best.get(outcome)
                if not isinstance(item, dict):
                    continue

                try:
                    price = float(item.get("price") or 0)
                except (TypeError, ValueError):
                    continue

                if price > 1:
                    prices[outcome] = price

            return prices, data.get("as_of")

    return {}, data.get("as_of")


def main():
    os.makedirs(DATA, exist_ok=True)

    feed_path = os.path.join(DATA, "esoccer.json")
    output_path = os.path.join(DATA, "esports-odds.json")

    feed = read(feed_path, {"matches": []})
    local_matches = [
        m for m in feed.get("matches", [])
        if not m.get("in_play")
    ]

    if not KEY:
        print("Missing ESPORTS_ODDS_API_KEY secret.")
        return

    provider_matches = api_get(
        "/matches?" + urllib.parse.urlencode({
            "game": "ea-fc",
            "limit": 500,
        })
    )

    if not isinstance(provider_matches, list):
        raise ValueError("Unexpected provider match response.")

    matched = {}
    diagnostics = {
        "local_upcoming": len(local_matches),
        "provider_fixtures": len(provider_matches),
        "team_matches": 0,
        "time_matches": 0,
        "complete_three_way": 0,
        "two_way_only": 0,
        "no_odds": 0,
        "examples": [],
    }

    requests_used = 1

    for local in local_matches:
        local_time = parse_time(local.get("kickoff_utc"))
        if not local_time:
            continue

        possible = []

        for provider in provider_matches:
            if provider.get("status") != "scheduled":
                continue

            direct, reverse = same_fixture(local, provider)
            if not direct and not reverse:
                continue

            diagnostics["team_matches"] += 1

            provider_time = parse_time(provider.get("scheduled_at"))
            if not provider_time:
                continue

            difference = abs(
                (local_time - provider_time).total_seconds()
            )

            if difference <= 30 * 60:
                diagnostics["time_matches"] += 1
                possible.append((difference, provider, direct))

        if not possible:
            if len(diagnostics["examples"]) < 5:
                diagnostics["examples"].append({
                    "home": local.get("home"),
                    "away": local.get("away"),
                    "kickoff": local.get("kickoff_utc"),
                    "reason": "No matching provider fixture within 30 minutes",
                })
            continue

        _, provider, direct = min(possible, key=lambda x: x[0])

        if requests_used >= MAX_REQUESTS:
            break

        try:
            prices, as_of = get_winner_market(provider["id"])
            requests_used += 1
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            ValueError,
        ) as error:
            diagnostics["no_odds"] += 1
            print("Odds request failed:", type(error).__name__)
            continue

        if "team1" not in prices or "team2" not in prices:
            diagnostics["no_odds"] += 1
            continue

        if "draw" not in prices:
            diagnostics["two_way_only"] += 1
            continue

        diagnostics["complete_three_way"] += 1

        if direct:
            home_price = prices["team1"]
            away_price = prices["team2"]
        else:
            home_price = prices["team2"]
            away_price = prices["team1"]

        home_name = str(local.get("home") or "")
        away_name = str(local.get("away") or "")

        # These labels are deliberately compatible with FC EDGE V2.
        external_quotes = [
            {
                "group_name": "Fulltime Result",
                "label": home_name,
                "odds_dec": home_price,
                "source": "Esports Odds",
            },
            {
                "group_name": "Fulltime Result",
                "label": "Draw",
                "odds_dec": prices["draw"],
                "source": "Esports Odds",
            },
            {
                "group_name": "Fulltime Result",
                "label": away_name,
                "odds_dec": away_price,
                "source": "Esports Odds",
            },
        ]

        old_quotes = [
            q for q in (local.get("quotes") or [])
            if q.get("source") != "Esports Odds"
        ]

        local["quotes"] = external_quotes + old_quotes

        matched[str(local.get("id"))] = {
            "provider_match_id": provider["id"],
            "prices": {
                "home": home_price,
                "draw": prices["draw"],
                "away": away_price,
            },
            "as_of": as_of,
            "independent_sources": provider.get("independent_sources"),
        }

    write(feed_path, feed)

    write(output_path, {
        "source": "Esports Odds",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "matched_fixture_count": len(matched),
        "requests_used": requests_used,
        "diagnostics": diagnostics,
        "matches": matched,
    })

    print("ESPORTS ODDS DIAGNOSTICS")
    for key, value in diagnostics.items():
        print(key + ":", value)

    print("Matched fixtures:", len(matched))
    print("API requests used:", requests_used)


if __name__ == "__main__":
    main()
