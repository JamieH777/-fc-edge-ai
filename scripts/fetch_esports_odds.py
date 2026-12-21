
#!/usr/bin/env python3
"""Add Esports Odds prices to the existing MoviOdds eSoccer feed."""

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

API = "https://api.esports-odds.com/v1"
API_KEY = os.environ.get("ESPORTS_ODDS_API_KEY", "").strip()

# Maximum number of individual odds requests per workflow run.
MAX_ODDS_REQUESTS = 25


def read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, value):
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(temp, path)


def normalise(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def player_name(value):
    match = re.search(r"\(([^()]*)\)\s*$", str(value or ""))
    return match.group(1).strip() if match else str(value or "").strip()


def parse_time(value):
    try:
        return datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )
    except (TypeError, ValueError):
        return None


def api_get(path):
    request = urllib.request.Request(
        API + path,
        headers={
            "X-API-Key": API_KEY,
            "Accept": "application/json",
            "User-Agent": "FC-EDGE-AI/1.0",
        },
    )

    with urllib.request.urlopen(request, timeout=25) as response:
        return json.loads(response.read().decode("utf-8"))


def get_market_prices(match_id):
    data = api_get(
        f"/matches/{match_id}/odds?phase=prematch"
    )

    for market in data.get("markets", []):
        if (
            market.get("market_type") != "winner"
            or market.get("period") != "match"
            or market.get("phase") != "prematch"
            or market.get("line") is not None
        ):
            continue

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

        # Only accept a complete 1X2 market.
        if set(prices) == {"team1", "team2", "draw"}:
            return prices, data.get("as_of")

    return None, data.get("as_of")


def main():
    os.makedirs(DATA, exist_ok=True)

    feed_path = os.path.join(DATA, "esoccer.json")
    metadata_path = os.path.join(DATA, "esports-odds.json")

    feed = read_json(feed_path, {"matches": []})
    matches = feed.get("matches") or []

    if not API_KEY:
        print("Esports Odds skipped: API secret is missing.")
        return

    local_matches = []

    for match in matches:
        if match.get("in_play"):
            continue

        kickoff = parse_time(match.get("kickoff_utc"))
        home = normalise(player_name(match.get("home")))
        away = normalise(player_name(match.get("away")))

        if not kickoff or not home or not away:
            continue

        local_matches.append({
            "match": match,
            "kickoff": kickoff,
            "home": home,
            "away": away,
        })

    if not local_matches:
        print("No upcoming MoviOdds eSoccer fixtures to match.")
        return

    try:
        provider_matches = api_get(
            "/matches?" + urllib.parse.urlencode({
                "game": "ea-fc",
                "limit": 500,
            })
        )

        if not isinstance(provider_matches, list):
            raise ValueError("Unexpected match-list response.")

        candidates = []

        for item in provider_matches:
            if item.get("status") != "scheduled":
                continue

            team1 = normalise(
                player_name((item.get("team1") or {}).get("name"))
            )
            team2 = normalise(
                player_name((item.get("team2") or {}).get("name"))
            )
            kickoff = parse_time(item.get("scheduled_at"))

            if team1 and team2 and kickoff:
                candidates.append({
                    "item": item,
                    "team1": team1,
                    "team2": team2,
                    "kickoff": kickoff,
                })

        matched = 0
        requests_used = 1
        metadata = {}

        for local in local_matches:
            if requests_used >= MAX_ODDS_REQUESTS + 1:
                break

            possible = []

            for candidate in candidates:
                same_order = (
                    local["home"] == candidate["team1"]
                    and local["away"] == candidate["team2"]
                )

                reverse_order = (
                    local["home"] == candidate["team2"]
                    and local["away"] == candidate["team1"]
                )

                if not (same_order or reverse_order):
                    continue

                difference = abs(
                    (
                        local["kickoff"] - candidate["kickoff"]
                    ).total_seconds()
                )

                # Avoid matching unrelated games with similar names.
                if difference <= 20 * 60:
                    possible.append((
                        difference,
                        candidate,
                        same_order,
                    ))

            if not possible:
                continue

            _, selected, same_order = min(
                possible, key=lambda x: x[0]
            )

            provider_id = selected["item"].get("id")

            if provider_id is None:
                continue

            try:
                prices, as_of = get_market_prices(provider_id)
                requests_used += 1

            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                ValueError,
            ) as error:
                print(
                    "Odds request failed:",
                    type(error).__name__,
                )
                continue

            if not prices:
                continue

            if same_order:
                home_price = prices["team1"]
                away_price = prices["team2"]
            else:
                home_price = prices["team2"]
                away_price = prices["team1"]

            # Insert provider prices BEFORE MoviOdds quotes.
            # V2 reads the first available quote for each outcome.
            external_quotes = [
                {
                    "group_name": "Full Time Result",
                    "label": "home",
                    "odds_dec": home_price,
                    "source": "Esports Odds",
                },
                {
                    "group_name": "Full Time Result",
                    "label": "draw",
                    "odds_dec": prices["draw"],
                    "source": "Esports Odds",
                },
                {
                    "group_name": "Full Time Result",
                    "label": "away",
                    "odds_dec": away_price,
                    "source": "Esports Odds",
                },
            ]

            match = local["match"]
            existing_quotes = match.get("quotes") or []

            # Remove old copies from this provider before refreshing.
            existing_quotes = [
                q for q in existing_quotes
                if q.get("source") != "Esports Odds"
            ]

            match["quotes"] = external_quotes + existing_quotes

            metadata[str(match.get("id"))] = {
                "provider_match_id": provider_id,
                "prices": {
                    "home": home_price,
                    "draw": prices["draw"],
                    "away": away_price,
                },
                "as_of": as_of,
                "independent_sources": selected["item"].get(
                    "independent_sources"
                ),
            }

            matched += 1

        # Save the enriched existing feed.
        write_json(feed_path, feed)

        write_json(metadata_path, {
            "source": "Esports Odds",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "status": "ok",
            "provider_fixture_count": len(provider_matches),
            "matched_fixture_count": matched,
            "requests_used": requests_used,
            "matches": metadata,
        })

        print("Esports Odds integration complete.")
        print("Provider fixtures:", len(provider_matches))
        print("Matched fixtures:", matched)
        print("API requests used:", requests_used)

    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        ValueError,
    ) as error:
        # Never stop the existing MoviOdds prediction engine.
        print(
            "Esports Odds unavailable; keeping MoviOdds feed:",
            type(error).__name__,
        )


if __name__ == "__main__":
    main()
