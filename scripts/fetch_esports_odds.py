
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


def valid_price(value):
    try:
        price = float(value)
        return price if price > 1 else None
    except (TypeError, ValueError):
        return None


def independent_count(value):
    """
    API documentation defines independent_sources as a count.
    This also handles unexpected list/object formats safely.
    """
    if isinstance(value, (int, float)):
        return max(0, int(value))

    if isinstance(value, list):
        return len(value)

    if isinstance(value, dict):
        return len(value)

    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def extract_outcome_prices(market):
    """
    Read the documented structure:

    market.best.team1.price
    market.best.team2.price
    market.best.draw.price

    If best is incomplete, inspect individual bookmaker outcomes.
    """

    prices = {}

    best = market.get("best")

    if isinstance(best, dict):
        for outcome in ("team1", "team2", "draw"):
            item = best.get(outcome)

            if isinstance(item, dict):
                price = valid_price(item.get("price"))
            else:
                price = valid_price(item)

            if price:
                prices[outcome] = price

    # Individual bookmaker prices are nested under market.bookmakers.
    books = market.get("bookmakers") or []

    if isinstance(books, dict):
        books = list(books.values())

    for book in books:
        if not isinstance(book, dict):
            continue

        outcomes = book.get("outcomes") or {}

        if not isinstance(outcomes, dict):
            continue

        book_prices = {}

        for outcome in ("team1", "team2", "draw"):
            item = outcomes.get(outcome)

            if not isinstance(item, dict):
                continue

            if item.get("is_suspended"):
                continue

            price = valid_price(item.get("price"))

            if price:
                book_prices[outcome] = price

        # Use the best available price for each outcome.
        for outcome, price in book_prices.items():
            prices[outcome] = max(
                price,
                prices.get(outcome, 0)
            )

    return prices


def find_winner_market(data):
    if not isinstance(data, dict):
        return {}, None, data, "unexpected_response"

    markets = data.get("markets") or []

    if isinstance(markets, dict):
        markets = list(markets.values())

    if not isinstance(markets, list):
        return {}, data.get("as_of"), data, "markets_not_list"

    winner_count = 0
    two_way_count = 0

    for market in markets:
        if not isinstance(market, dict):
            continue

        if norm(market.get("market_type")) != "winner":
            continue

        if norm(market.get("period")) not in ("match", ""):
            continue

        if norm(market.get("phase")) not in ("prematch", ""):
            continue

        if market.get("line") not in (None, ""):
            continue

        winner_count += 1

        prices = extract_outcome_prices(market)

        if "team1" in prices and "team2" in prices:
            if "draw" in prices:
                return (
                    prices,
                    data.get("as_of"),
                    data,
                    "complete_three_way"
                )

            two_way_count += 1

    if two_way_count:
        return {}, data.get("as_of"), data, "two_way_only"

    if winner_count:
        return (
            {},
            data.get("as_of"),
            data,
            "winner_market_without_prices"
        )

    return {}, data.get("as_of"), data, "no_prematch_winner_market"


def get_winner_market(match_id):
    path = (
        "/matches/"
        + urllib.parse.quote(str(match_id), safe="")
        + "/odds?phase=prematch"
    )

    data = api_get(path)
    return find_winner_market(data)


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
        raise ValueError("Unexpected provider matches response.")

    diagnostics = {
        "local_upcoming": len(local_matches),
        "provider_fixtures": len(provider_matches),
        "team_matches": 0,
        "time_matches": 0,
        "fixtures_with_bookmakers": 0,
        "fixtures_with_independent_sources": 0,
        "fixtures_without_independent_sources": 0,
        "odds_requests": 0,
        "complete_three_way": 0,
        "two_way_only": 0,
        "no_winner_market": 0,
        "winner_market_without_prices": 0,
        "request_errors": 0,
        "skipped_without_bookmakers": 0,
        "examples": [],
    }

    matched = {}
    raw_samples = []
    requests_used = 1
    candidates = []

    # Remove only this provider's previous quotes.
    for local in local_matches:
        local["quotes"] = [
            q for q in (local.get("quotes") or [])
            if q.get("source") != "Esports Odds"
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

            provider_time = parse_time(
                provider.get("scheduled_at")
            )

            if not provider_time:
                continue

            difference = abs(
                (local_time - provider_time).total_seconds()
            )

            if difference > TIME_WINDOW_SECONDS:
                continue

            diagnostics["time_matches"] += 1

            possible.append((
                difference,
                provider,
                direct
            ))

        if not possible:
            continue

        # Prefer the closest kickoff match.
        difference, provider, direct = min(
            possible,
            key=lambda item: item[0]
        )

        bookmakers = provider.get("bookmakers") or []

        if isinstance(bookmakers, dict):
            bookmakers = list(bookmakers.keys())

        independent = independent_count(
            provider.get("independent_sources")
        )

        if bookmakers:
            diagnostics["fixtures_with_bookmakers"] += 1
        else:
            diagnostics["skipped_without_bookmakers"] += 1

        if independent > 0:
            diagnostics["fixtures_with_independent_sources"] += 1
        else:
            diagnostics["fixtures_without_independent_sources"] += 1

        candidates.append({
            "difference": difference,
            "local": local,
            "provider": provider,
            "direct": direct,
            "independent_sources": independent,
            "bookmakers": bookmakers,
        })

    # Prioritise matches with independent prices.
    # Still inspect bookmaker-listed matches with zero independent
    # sources so the diagnostics can reveal the actual API response.
    candidates.sort(
        key=lambda item: (
            -item["independent_sources"],
            -len(item["bookmakers"]),
            item["difference"],
        )
    )

    for candidate in candidates:
        if requests_used >= MAX_REQUESTS:
            break

        local = candidate["local"]
        provider = candidate["provider"]
        direct = candidate["direct"]

        if not candidate["bookmakers"]:
            continue

        requests_used += 1
        diagnostics["odds_requests"] += 1

        try:
            prices, as_of, response_data, reason = (
                get_winner_market(provider["id"])
            )

            if len(raw_samples) < 8:
                raw_samples.append({
                    "provider_match_id": provider["id"],
                    "local_fixture_id": local.get("id"),
                    "independent_sources": (
                        candidate["independent_sources"]
                    ),
                    "bookmakers": candidate["bookmakers"],
                    "response": response_data,
                    "result": reason,
                })

        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            ValueError,
            KeyError,
        ) as error:
            diagnostics["request_errors"] += 1

            if len(diagnostics["examples"]) < 10:
                diagnostics["examples"].append({
                    "fixture": (
                        str(local.get("home"))
                        + " v "
                        + str(local.get("away"))
                    ),
                    "provider_match_id": provider.get("id"),
                    "error": type(error).__name__,
                    "detail": str(error)[:300],
                })

            continue

        if reason == "two_way_only":
            diagnostics["two_way_only"] += 1
            continue

        if reason == "no_prematch_winner_market":
            diagnostics["no_winner_market"] += 1
            continue

        if reason == "winner_market_without_prices":
            diagnostics["winner_market_without_prices"] += 1
            continue

        if reason != "complete_three_way":
            continue

        # Convert provider team1/team2 order into local home/away.
        if direct:
            home_price = prices["team1"]
            away_price = prices["team2"]
        else:
            home_price = prices["team2"]
            away_price = prices["team1"]

        draw_price = prices["draw"]

        if not as_of:
            # Do not publish a price without a timestamp.
            continue

        local["quotes"].extend([
            {
                "group_name": "Fulltime Result",
                "label": str(local.get("home") or ""),
                "odds_dec": home_price,
                "source": "Esports Odds",
                "ts": as_of,
            },
            {
                "group_name": "Fulltime Result",
                "label": "Draw",
                "odds_dec": draw_price,
                "source": "Esports Odds",
                "ts": as_of,
            },
            {
                "group_name": "Fulltime Result",
                "label": str(local.get("away") or ""),
                "odds_dec": away_price,
                "source": "Esports Odds",
                "ts": as_of,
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
            "independent_sources": (
                candidate["independent_sources"]
            ),
            "bookmakers": candidate["bookmakers"],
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
        "raw_response_samples": raw_samples,
    }

    write(output_path, output)

    print("ESPORTS ODDS DIAGNOSTICS")
    print(json.dumps(diagnostics, indent=2))
    print("Matched fixtures:", len(matched))
    print("API requests used:", requests_used)
    print("Raw samples saved:", len(raw_samples))


if __name__ == "__main__":
    main()
