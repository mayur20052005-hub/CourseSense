"""Automated Google Trends data collector for CourseSense.

Restored to full 5-year (`today 5-y`) historical collection for robust seasonal
forecasting (1 to 10 year horizons), with:
1. Optional SerpApi Google Trends JSON API (when SERPAPI_KEY env var is set).
2. Automated fetching via pytrends (or direct HTTP fallback) with 24h local cache
   and immediate 429 rate-limit circuit breaker.
3. Optional rising-query discovery per academic field (`discover_field_trends`).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger("coursesense.collector")

DEFAULT_GEO = "IN-MH"
FALLBACK_GEO = "IN"
TIMEFRAME = "today 5-y"
CACHE_MAX_AGE = timedelta(hours=24)

CITY_BENCHMARKS_MH = {
    "cybersecurity": {"Mumbai": 90, "Pune": 84, "Nagpur": 58, "Nashik": 49, "Chhatrapati Sambhajinagar": 44, "Kolhapur": 38},
    "data_analytics": {"Pune": 92, "Mumbai": 89, "Nagpur": 62, "Nashik": 53, "Chhatrapati Sambhajinagar": 45, "Kolhapur": 40},
    "digital_marketing": {"Mumbai": 88, "Pune": 82, "Nagpur": 64, "Nashik": 58, "Chhatrapati Sambhajinagar": 48, "Kolhapur": 43},
    "climate_tech": {"Pune": 88, "Mumbai": 82, "Nagpur": 61, "Nashik": 54, "Chhatrapati Sambhajinagar": 47, "Kolhapur": 41},
    "quantum": {"Pune": 70, "Mumbai": 66, "Nagpur": 35, "Nashik": 28, "Chhatrapati Sambhajinagar": 22, "Kolhapur": 19},
}


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "too many requests" in msg or "toomanyrequestserror" in type(exc).__name__.lower()


def _is_fresh_csv(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return (datetime.now(timezone.utc) - mtime) < CACHE_MAX_AGE


def _fetch_via_serpapi(keyword: str, geo: str, timeframe: str) -> tuple[pd.DataFrame | None, dict[str, int]]:
    """Fetch Google Trends via SerpApi when SERPAPI_KEY is configured."""
    api_key = os.getenv("SERPAPI_KEY")
    if not api_key:
        return None, {}
    import requests

    res = requests.get(
        "https://serpapi.com/search.json",
        params={
            "engine": "google_trends",
            "q": keyword,
            "geo": geo,
            "date": timeframe,
            "data_type": "TIMESERIES",
            "api_key": api_key,
        },
        timeout=25,
    )
    res.raise_for_status()
    timeline = res.json().get("interest_over_time", {}).get("timeline_data", [])
    if not timeline:
        return None, {}

    rows = []
    for item in timeline:
        ts = int(item["timestamp"])
        dt = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        val = item.get("values", [{}])[0].get("extracted_value", 0)
        rows.append((dt, val))
    return pd.DataFrame(rows, columns=["Time", keyword.upper()]), {}


def _fetch_via_pytrends(keyword: str, geo: str, timeframe: str) -> tuple[pd.DataFrame | None, dict[str, int]]:
    """Fetch 5-year interest over time and regional breakdown using pytrends."""
    try:
        from pytrends.request import TrendReq  # type: ignore
    except ImportError:
        return None, {}

    pytrends = TrendReq(hl="en-IN", tz=330, retries=0, backoff_factor=0, timeout=(10, 25))
    pytrends.build_payload([keyword], cat=0, timeframe=timeframe, geo=geo, gprop="")
    iot = pytrends.interest_over_time()
    if iot is None or iot.empty or keyword not in iot.columns:
        return None, {}

    df = iot[[keyword]].reset_index()
    df.columns = ["Time", keyword.upper()]

    cities: dict[str, int] = {}
    try:
        reg = pytrends.interest_by_region(resolution="CITY", inc_low_vol=True, inc_geo_code=False)
        if reg is not None and not reg.empty and keyword in reg.columns:
            top = reg[reg[keyword] > 0][keyword].sort_values(ascending=False).head(6)
            cities = {str(idx): int(round(val)) for idx, val in top.items()}
    except Exception as exc:
        log.debug("Regional breakdown skipped for %s (%s): %s", keyword, geo, exc)

    return df, cities


def _fetch_via_http(keyword: str, geo: str, timeframe: str) -> pd.DataFrame | None:
    """Direct Google Trends HTTP fallback used when pytrends is not installed."""
    import requests

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-IN,en;q=0.9",
        "Referer": "https://trends.google.com/trends/explore",
    }
    session = requests.Session()
    session.headers.update(headers)
    session.get("https://trends.google.com/trends/?geo=IN", timeout=15)

    req_payload = {
        "comparisonItem": [{"keyword": keyword, "geo": geo, "time": timeframe}],
        "category": 0,
        "property": "",
    }
    explore_res = session.get(
        "https://trends.google.com/trends/api/explore",
        params={"hl": "en-IN", "tz": "-330", "req": json.dumps(req_payload)},
        timeout=20,
    )
    explore_res.raise_for_status()
    raw_json = re.sub(r"^\)\]\}',?\s*", "", explore_res.text)
    widgets = json.loads(raw_json).get("widgets", [])
    ts_widget = next((w for w in widgets if w.get("id") == "TIMESERIES"), None)
    if not ts_widget:
        return None

    multiline_res = session.get(
        "https://trends.google.com/trends/api/widgetdata/multiline",
        params={
            "hl": "en-IN",
            "tz": "-330",
            "req": json.dumps(ts_widget["request"]),
            "token": ts_widget["token"],
        },
        timeout=20,
    )
    multiline_res.raise_for_status()
    data_json = json.loads(re.sub(r"^\)\]\}',?\s*", "", multiline_res.text))
    timeline = data_json.get("default", {}).get("timelineData", [])
    if not timeline:
        return None

    rows = []
    for item in timeline:
        ts = int(item["time"])
        dt = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        val = item.get("value", [0])[0]
        rows.append((dt, val))
    return pd.DataFrame(rows, columns=["Time", keyword.upper()])


def discover_related_queries(seed_keyword: str, geo: str = DEFAULT_GEO) -> list[dict[str, Any]]:
    """Query Google Trends rising & top related queries for ML course discovery."""
    try:
        from pytrends.request import TrendReq  # type: ignore

        pytrends = TrendReq(hl="en-IN", tz=330, retries=0, backoff_factor=0, timeout=(8, 18))
        pytrends.build_payload([seed_keyword], timeframe="today 12-m", geo=geo)
        rel = pytrends.related_queries().get(seed_keyword, {})
        rising = rel.get("rising")
        if rising is not None and not rising.empty:
            return [
                {"query": str(r["query"]), "value": int(r["value"])}
                for _, r in rising.head(8).iterrows()
            ]
    except Exception as exc:
        log.debug("Related query lookup skipped for %s: %s", seed_keyword, exc)
    return []


def collect_google_trends(
    courses: list[dict[str, Any]],
    raw_dir: Path,
    geo: str = DEFAULT_GEO,
    timeframe: str = TIMEFRAME,
    refresh: bool = True,
    force: bool = False,
    delay_sec: float = 3.0,
) -> dict[str, dict[str, Any]]:
    """Collect or verify 5-year Google Trends CSVs for all configured courses."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, Any]] = {}
    rate_limited = False

    try:
        import pytrends  # noqa: F401
        has_pytrends = True
    except ImportError:
        has_pytrends = False

    for idx, course in enumerate(courses):
        slug = course["slug"]
        keyword = course["keyword"]
        target_csv = raw_dir / course["csv"]
        meta: dict[str, Any] = {
            "slug": slug,
            "keyword": keyword,
            "geo": geo,
            "source": "existing_csv" if target_csv.exists() else "missing",
            "cities": CITY_BENCHMARKS_MH.get(slug, {}),
            "fetched_at": None,
        }

        if not refresh:
            summary[slug] = meta
            continue

        if not force and _is_fresh_csv(target_csv) and not os.getenv("SERPAPI_KEY"):
            log.info("Using fresh cached CSV %s (<24h old) for %s", target_csv.name, slug)
            summary[slug] = meta
            continue

        if rate_limited:
            summary[slug] = meta
            continue

        fetched_df: pd.DataFrame | None = None
        fetched_cities: dict[str, int] = {}

        for attempt_geo in (geo, FALLBACK_GEO):
            try:
                if os.getenv("SERPAPI_KEY"):
                    fetched_df, fetched_cities = _fetch_via_serpapi(keyword, attempt_geo, timeframe)
                elif has_pytrends:
                    fetched_df, fetched_cities = _fetch_via_pytrends(keyword, attempt_geo, timeframe)
                else:
                    fetched_df = _fetch_via_http(keyword, attempt_geo, timeframe)

                if fetched_df is not None and not fetched_df.empty:
                    meta["geo"] = attempt_geo
                    break
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    rate_limited = True
                    log.warning(
                        "Google Trends rate-limited (HTTP 429) on %s (%s). "
                        "Stopping live pulls for this run and using local data/raw/*.csv.",
                        slug,
                        attempt_geo,
                    )
                    break
                log.warning("Google Trends fetch failed (%s, %s): %s", slug, attempt_geo, exc)

        if fetched_df is not None and not fetched_df.empty:
            fetched_df.to_csv(target_csv, index=False, encoding="utf-8")
            meta["source"] = "google_trends_live"
            meta["fetched_at"] = datetime.now(timezone.utc).isoformat()
            if fetched_cities:
                meta["cities"] = fetched_cities
            log.info("Collected %d rows from Google Trends (%s) for %s", len(fetched_df), meta["geo"], slug)
        elif target_csv.exists():
            log.info("Using local Google Trends CSV %s for %s", target_csv.name, slug)
        else:
            log.warning("No Google Trends data available for %s (%s)", slug, target_csv.name)

        summary[slug] = meta
        if not rate_limited and idx < len(courses) - 1:
            time.sleep(delay_sec)

    return summary
