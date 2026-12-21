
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

# Stay within the existing API request allowance.
MAX_REQUESTS = 25
TIME_WINDOW_SECONDS = 30 * 60


def read(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def parts(value):
    value = str(value or "").strip()
    match = re.fullmatch(r"(.+?)\s*\(([^()]*)\)\s*", value)
    if match:
        return norm(match.group(1)), norm(match.group(2))
    return norm(value), ""


def parse_time(value):
    try:
        result = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )
        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)
        return result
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

    if not la or not pa:
        return False

    return (
        la == pa
        or (bool(lb) and la == pb)
        or (bool(pb) and lb == pa)
        or (bool(lb) and lb == pb)
    )


def same_fixture(local, provider):
    team1 = (provider.get("team1") or {}).get("name")
    team2 = (provider.get("team2") or {}).get("name")

    direct = (
        same_team(local.get("home"), team1)
        and same_team(local.get("away"), team2)
    )

    reverse = (
        same_team(local.get("home"), team2)
        and same_team(local.get("away"), team1)
    )

    return direct, reverse


def get_price(item):
    if isinstance(item, (int, float, str)):
        try:
            price = float(item)
            return price if price > 1 else None
        except (TypeError, ValueError):
            return None

    if not isinstance(item, dict):
        return None

    for key in (
        "price",
        "odds",
        "decimal_odds",
        "odds_decimal",
        "decimal",
        "value",
    ):
        value = item.get(key)
        try:
            price = float(value)
            if price > 1:
                return price
        except (TypeError, ValueError):
            pass

    return None


def outcome_key(value):
    value = norm(value)

    aliases = {
        "team1": "team1",
        "home": "team1",
        "homewin": "team1",
        "participant1": "team1",
        "player1": "team1",
        "1": "team1",
        "team2": "team2",
        "away": "team2",
        "awaywin": "team2",
        "participant2": "team2",
        "player2": "team2",
        "2": "team2",
        "draw": "draw",
        "tie": "draw",
        "x": "draw",
    }

    return aliases.get(value)


def extract_market_prices(market):
    prices = {}

    # Format 1: best prices grouped by outcome.
    best = market.get("best")

    if isinstance(best, dict):
        for name, item in best.items():
            key = outcome_key(name)
            price = get_price(item)

            if key and price:
                prices[key] = price

    # Format 2: outcomes/selections stored as a list.
    for field in ("outcomes", "selections", "runners", "prices"):
        items = market.get(field)

        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue

                name = (
                    item.get("outcome")
                    or item.get("name")
                    or item.get("label")
                    or item.get("participant")
                    or item.get("selection")
                    or item.get("team")
                )

                key = outcome_key(name)
                price = get_price(item)

                if key and price:
                    prices[key] = price

        elif isinstance(items, dict):
            for name, item in items.items():
                key = outcome_key(name)
                price = get_price(item)

                if key and price:
                    prices[key] = price

    return prices


def is_winner_market(market):
    market_type = norm(
        market.get("market_type")
        or market.get("type")
        or market.get("name")
        or market.get("market")
    )

    # Avoid accepting unrelated markets such as totals or handicaps.
    if market_type not in (
        "winner",
        "matchwinner",
        "matchresult",
        "fulltimeresult",
        "1x2",
        "threeway",
    ):
        return False

    period = norm(market.get("period"))
    if period and period not in ("match", "fulltime", "regular"):
        return False

    phase = norm(market.get("phase"))
    if phase and phase not in ("prematch", "pre", "upcoming"):
        return False

    line = market.get("line")
    if line not in (None, ""):
        return False

    return True


def get_winner_market(match_id):
    data = api_get(
        "/matches/" + urllib.parse.quote(str(match_id), safe="") + "/odds"
    )

    if not isinstance(data, dict):
        return {}, None, data

    markets = data.get("markets") or []

    if isinstance(markets, dict):
        markets = list(markets.values())

    if not isinstance(markets, list):
        return {}, data.get("as_of"), data

    for market in markets:
        if not isinstance(market, dict):
            continue

        if not is_winner_market(market):
            continue

        prices = extract_market_prices(market)

        if "team1" in prices and "team2" in prices:
            return prices, data.get("as_of"), data

    return {}, data.get("as_of"), data


def main():
    os.makedirs(DATA, exist_ok=True)

    feed_path = os.path.join(DATA, "esoccer.json")
    output_path = os.path.join(DATA, "esports-odds.json")

    feed = read(feed_path, {"matches": []})
    local_matches = [
        match for match in feed.get("matches", [])
        if not match.get("in_play")
    ]

    if not KEY:
        raise RuntimeError(
            "Missing ESPORTS_ODDS_API_KEY GitHub Actions secret."
        )

    provider_matches = api_get(
        "/matches?" + urllib.parse.urlencode({
            "game": "ea-fc",
            "limit": 500,
        })
    )

    if not isinstance(provider_matches, list):
        raise ValueError("Unexpected Esports Odds matches response.")

    diagnostics = {
        "local_upcoming": len(local_matches),
        "provider_fixtures": len(provider_matches),
        "team_matches": 0,
        "time_matches": 0,
        "odds_requests": 0,
        "complete_three_way": 0,
        "two_way_only": 0,
        "no_odds": 0,
        "request_errors": 0,
        "examples": [],
    }

    matched = {}
    raw_sample = None
    requests_used = 1

    # Remove old Esports Odds quotes before adding refreshed ones.
    for local in local_matches:
        local["quotes"] = [
            quote for quote in (local.get("quotes") or [])
            if quote.get("source") != "Esports Odds"
        ]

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

            if difference <= TIME_WINDOW_SECONDS:
                diagnostics["time_matches"] += 1
                possible.append((difference, provider, direct))

        if not possible:
            if len(diagnostics["examples"]) < 8:
                diagnostics["examples"].append({
                    "home": local.get("home"),
                    "away": local.get("away"),
                    "kickoff": local.get("kickoff_utc"),
                    "reason": "No matching provider fixture within 30 minutes",
                })
            continue

        _, provider, direct = min(
            possible,
            key=lambda item: item[0]
        )

        if requests_used >= MAX_REQUESTS:
            break

        requests_used += 1
        diagnostics["odds_requests"] += 1

        try:
            prices, as_of, response_data = get_winner_market(
                provider["id"]
            )

            # Keep one real response for diagnosis, even if parsing fails.
            if raw_sample is None:
                raw_sample = {
                    "provider_match_id": provider["id"],
                    "response": response_data,
                }

        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            ValueError,
            KeyError,
        ) as error:
            diagnostics["request_errors"] += 1

            print(
                "Odds request failed:",
                type(error).__name__,
                str(error)[:300],
            )
            continue

        if "team1" not in prices or "team2" not in prices:
            diagnostics["no_odds"] += 1
            continue

        if "draw" not in prices:
            diagnostics["two_way_only"] += 1
            continue

        if direct:
            home_price = prices["team1"]
            away_price = prices["team2"]
        else:
            home_price = prices["team2"]
            away_price = prices["team1"]

        draw_price = prices["draw"]

        local["quotes"].extend([
            {
                "group_name": "Fulltime Result",
                "label": str(local.get("home") or ""),
                "odds_dec": home_price,
                "source": "Esports Odds",
            },
            {
                "group_name": "Fulltime Result",
                "label": "Draw",
                "odds_dec": draw_price,
                "source": "Esports Odds",
            },
            {
                "group_name": "Fulltime Result",
                "label": str(local.get("away") or ""),
                "odds_dec": away_price,
                "source": "Esports Odds",
            },
        ])

        matched[str(local.get("id"))] = {
            "provider_match_id": provider["id"],
            "prices": {
                "home": home_price,
                "draw": draw_price,
                "away": away_price,
            },
            "as_of": as_of,
        }

        diagnostics["complete_three_way"] += 1

    write(feed_path, feed)

    output = {
        "source": "Esports Odds",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "matched_fixture_count": len(matched),
        "requests_used": requests_used,
        "diagnostics": diagnostics,
        "matches": matched,
        "raw_response_sample": raw_sample,
    }

    write(output_path, output)

    print("ESPORTS ODDS DIAGNOSTICS")
    print(json.dumps(diagnostics, indent=2))
    print("Matched fixtures:", len(matched))
    print("API requests used:", requests_used)
    print("Raw response sample saved:", raw_sample is not None)


if __name__ == "__main__":
    main()
