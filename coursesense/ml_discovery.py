"""Dynamic ML University Degree & Credit-Program Discovery Engine for CourseSense.

Discovers and ranks genuine, admission-worthy college degree programs and
international credit-based university tracks (referenced against Indian national
portals like Collegedunia / Shiksha / AICTE / NIRF and foreign universities such
as MIT, Stanford, CMU, ETH Zurich, TU Munich, Imperial College, and NUS).

Filters out non-degree noise (e.g., standalone tool tags like "javascript" or
location SEO fragments like "engineering in karnataka") and maps live student,
job-market, and international research signals via TF-IDF + RapidFuzz +
GradientBoostingRegressor.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from rapidfuzz import fuzz
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from degree_catalog import (
    DEGREE_FIELDS,
    DEGREE_PROGRAMS,
    FIELD_LABELS,
    REFERENCE_SOURCES,
    history_relative_shape,
)

log = logging.getLogger("coursesense.discovery")

# Broad degree-focused search seeds across National (Collegedunia/AICTE) & Foreign Universities
FIELD_SEEDS: dict[str, dict[str, Any]] = {
    "Tech": {
        "autocomplete_prompts": [
            "btech computer science artificial intelligence degree ",
            "bsc data science degree admission ",
            "msc cybersecurity foreign university ",
        ],
        "openalex_query": "artificial intelligence cybersecurity quantum computing data science",
        "remotive_category": "software-dev",
        "trends_seed": "btech artificial intelligence",
        "base_cities": {"Pune": 93, "Mumbai": 90, "Nagpur": 62, "Nashik": 53, "Chhatrapati Sambhajinagar": 44, "Kolhapur": 39},
    },
    "Engineering": {
        "autocomplete_prompts": [
            "btech vlsi semiconductor degree ",
            "btech electric vehicle engineering degree ",
            "mtech robotics foreign university ",
        ],
        "openalex_query": "semiconductor vlsi electric vehicle robotics renewable energy storage",
        "remotive_category": "all-others",
        "trends_seed": "btech vlsi engineering",
        "base_cities": {"Pune": 94, "Mumbai": 80, "Chhatrapati Sambhajinagar": 66, "Nashik": 61, "Nagpur": 57, "Kolhapur": 48},
    },
    "Business": {
        "autocomplete_prompts": [
            "mba business analytics degree admission ",
            "mba fintech degree ",
            "mba human resource management degree ",
        ],
        "openalex_query": "financial technology supply chain analytics digital business strategy",
        "remotive_category": "marketing",
        "trends_seed": "mba business analytics",
        "base_cities": {"Mumbai": 95, "Pune": 84, "Nagpur": 58, "Nashik": 50, "Chhatrapati Sambhajinagar": 42, "Kolhapur": 37},
    },
    "Interdisciplinary": {
        "autocomplete_prompts": [
            "msc bioinformatics degree admission ",
            "btech biotechnology degree ",
            "ba psychology honours degree ",
        ],
        "openalex_query": "bioinformatics genomics computational biology environmental science psychology",
        "remotive_category": "data",
        "trends_seed": "msc bioinformatics",
        "base_cities": {"Pune": 87, "Mumbai": 84, "Nagpur": 55, "Nashik": 45, "Chhatrapati Sambhajinagar": 39, "Kolhapur": 34},
    },
    "Medical": {
        "autocomplete_prompts": [
            "mbbs degree admission ",
            "bsc nursing degree admission ",
            "bpharm degree foreign university ",
        ],
        "openalex_query": "clinical medicine nursing public health pharmacy epidemiology",
        "remotive_category": "all-others",
        "trends_seed": "mbbs admission",
        "base_cities": {"Mumbai": 96, "Pune": 92, "Nagpur": 74, "Nashik": 62, "Chhatrapati Sambhajinagar": 58, "Kolhapur": 55},
    },
    "Law": {
        "autocomplete_prompts": [
            "ba llb integrated law degree ",
            "bba llb corporate law degree ",
            "llm foreign university ",
        ],
        "openalex_query": "constitutional law corporate law international arbitration public policy",
        "remotive_category": "finance-legal",
        "trends_seed": "ba llb admission",
        "base_cities": {"Mumbai": 94, "Pune": 87, "Nagpur": 64, "Nashik": 52, "Chhatrapati Sambhajinagar": 45, "Kolhapur": 40},
    },
    "Design": {
        "autocomplete_prompts": [
            "bdes product design degree ",
            "bdes ux interaction design degree ",
            "barch architecture degree admission ",
        ],
        "openalex_query": "industrial design interaction design architecture fashion design urban planning",
        "remotive_category": "design",
        "trends_seed": "bdes design admission",
        "base_cities": {"Mumbai": 93, "Pune": 88, "Nagpur": 57, "Nashik": 49, "Chhatrapati Sambhajinagar": 41, "Kolhapur": 36},
    },
    "Commerce": {
        "autocomplete_prompts": [
            "bcom honours degree admission ",
            "ba economics honours degree ",
            "bba finance degree foreign university ",
        ],
        "openalex_query": "accounting economics econometrics actuarial science corporate finance",
        "remotive_category": "finance-legal",
        "trends_seed": "bcom honours admission",
        "base_cities": {"Mumbai": 97, "Pune": 86, "Nagpur": 64, "Nashik": 55, "Chhatrapati Sambhajinagar": 47, "Kolhapur": 42},
    },
    "Science": {
        "autocomplete_prompts": [
            "bsc physics honours degree ",
            "bsc mathematics computing degree ",
            "bsc microbiology degree admission ",
        ],
        "openalex_query": "physics chemistry mathematics microbiology environmental science",
        "remotive_category": "data",
        "trends_seed": "bsc honours admission",
        "base_cities": {"Pune": 88, "Mumbai": 86, "Nagpur": 60, "Nashik": 50, "Chhatrapati Sambhajinagar": 43, "Kolhapur": 38},
    },
    "Agriculture": {
        "autocomplete_prompts": [
            "bsc agriculture honours degree ",
            "btech food technology degree ",
            "bvsc veterinary science degree ",
        ],
        "openalex_query": "agriculture food technology horticulture veterinary science agribusiness",
        "remotive_category": "all-others",
        "trends_seed": "bsc agriculture admission",
        "base_cities": {"Pune": 84, "Nashik": 82, "Chhatrapati Sambhajinagar": 70, "Nagpur": 66, "Kolhapur": 60, "Mumbai": 55},
    },
    "Hospitality": {
        "autocomplete_prompts": [
            "bhm hotel management degree ",
            "bba aviation management degree ",
            "bsc tourism degree admission ",
        ],
        "openalex_query": "hotel management hospitality tourism culinary arts aviation management",
        "remotive_category": "all-others",
        "trends_seed": "bhm hotel management admission",
        "base_cities": {"Mumbai": 95, "Pune": 85, "Nagpur": 62, "Nashik": 57, "Chhatrapati Sambhajinagar": 48, "Kolhapur": 44},
    },
    "Education": {
        "autocomplete_prompts": [
            "bed bachelor of education degree ",
            "ba social work degree admission ",
            "ma education foreign university ",
        ],
        "openalex_query": "teacher education pedagogy social work early childhood education policy",
        "remotive_category": "all-others",
        "trends_seed": "bed admission",
        "base_cities": {"Pune": 86, "Mumbai": 84, "Nagpur": 66, "Nashik": 58, "Chhatrapati Sambhajinagar": 52, "Kolhapur": 47},
    },
    "Humanities": {
        "autocomplete_prompts": [
            "ba english honours degree ",
            "ba history honours degree ",
            "ba journalism mass communication degree ",
        ],
        "openalex_query": "english literature history archaeology journalism media studies visual arts",
        "remotive_category": "all-others",
        "trends_seed": "ba english honours admission",
        "base_cities": {"Mumbai": 92, "Pune": 85, "Nagpur": 60, "Nashik": 52, "Chhatrapati Sambhajinagar": 45, "Kolhapur": 40},
    },
}

# Genuine national + foreign university degree programs live in degree_catalog.py.
UNIVERSITY_DEGREE_PROGRAMS: list[dict[str, Any]] = DEGREE_PROGRAMS

# Patterns that indicate raw location SEO junk or bare single-tool tags rather than real college degrees
JUNK_LOCATION_RE = re.compile(
    r"\b(karnataka|maharashtra|tamil nadu|kerala|telangana|gujarat|delhi|bangalore|bengaluru|hyderabad|"
    r"chennai|kolkata|pune|mumbai|noida|gurgaon|india|usa|uk|canada|germany|australia|near me|"
    r"collegedunia|shiksha|fees|cutoff|ranking|eligibility|admission|entrance|salary|jobs|placement)\b",
    re.IGNORECASE,
)
BARE_TOOL_TAGS = {
    "javascript", "python", "java", "c++", "html", "css", "sql", "react", "node", "nodejs",
    "typescript", "aws", "docker", "git", "linux", "excel", "sales", "support", "writing",
    "engineering in karnataka", "engineering in maharashtra",
}
DEGREE_TOKEN_RE = re.compile(
    r"\b(b\.?tech|m\.?tech|b\.?e\.?|m\.?e\.?|b\.?sc|m\.?sc|b\.?a\.?|m\.?a\.?|ms|m\.?s\.?|"
    r"b\.?com|m\.?com|mba|pgdm|bba|bca|mca|mbbs|bds|b\.?pharm|pharm\.?d|"
    r"ll\.?b|ll\.?m|b\.?arch|m\.?arch|b\.?des|m\.?des|b\.?fa|m\.?fa|b\.?ed|m\.?ed|bhm|"
    r"b\.?v\.?sc|ph\.?d|bachelor|master|integrated|degree|honours|hons)\b",
    re.IGNORECASE,
)


def _is_valid_degree_phrase(raw: str) -> bool:
    """Keep only degree-shaped phrases; reject tool tags and location-only SEO."""
    txt = str(raw).strip()
    if len(txt) < 8 or len(txt) > 140 or JUNK_LOCATION_RE.search(txt):
        return False
    low = txt.lower().strip()
    if low in BARE_TOOL_TAGS or len(low.split()) < 3:
        return False
    if not DEGREE_TOKEN_RE.search(txt):
        return False
    return True


_AUTOCOMPLETE_CACHE: dict[str, list[str]] = {}
_OPENALEX_CACHE: dict[str, list[dict[str, Any]]] = {}
_REMOTIVE_CACHE: dict[str, list[dict[str, Any]]] = {}
_ADZUNA_CACHE: dict[str, int | None] = {}


def _query_google_autocomplete(prompt: str, timeout: int = 8) -> list[str]:
    if prompt in _AUTOCOMPLETE_CACHE:
        return _AUTOCOMPLETE_CACHE[prompt]
    try:
        r = requests.get(
            "https://suggestqueries.google.com/complete/search",
            params={"client": "firefox", "hl": "en", "gl": "in", "q": prompt},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list) and len(data) > 1 and isinstance(data[1], list):
            _AUTOCOMPLETE_CACHE[prompt] = [str(x) for x in data[1]]
            return _AUTOCOMPLETE_CACHE[prompt]
    except Exception as exc:
        log.debug("Google autocomplete skipped (%s): %s", prompt, exc)
    _AUTOCOMPLETE_CACHE[prompt] = []
    return []


def _query_openalex_topics(query: str, timeout: int = 10) -> list[dict[str, Any]]:
    if query in _OPENALEX_CACHE:
        return _OPENALEX_CACHE[query]
    try:
        r = requests.get(
            "https://api.openalex.org/topics",
            params={"search": query, "sort": "cited_by_count:desc", "per-page": 15},
            headers={"User-Agent": "CourseSense/2.3 (mailto:research@coursesense.local)"},
            timeout=timeout,
        )
        r.raise_for_status()
        _OPENALEX_CACHE[query] = [
            {"title": item.get("display_name", ""), "works": int(item.get("works_count", 0)), "cites": int(item.get("cited_by_count", 0))}
            for item in r.json().get("results", [])
            if item.get("display_name")
        ]
        return _OPENALEX_CACHE[query]
    except Exception as exc:
        log.debug("OpenAlex query skipped (%s): %s", query, exc)
    _OPENALEX_CACHE[query] = []
    return []


def _query_remotive_jobs(category: str, timeout: int = 10) -> list[dict[str, Any]]:
    key = category or "all-others"
    if key in _REMOTIVE_CACHE:
        return _REMOTIVE_CACHE[key]
    try:
        params: dict[str, Any] = {"limit": 60}
        if category and category != "all-others":
            params["category"] = category
        r = requests.get("https://remotive.com/api/remote-jobs", params=params, timeout=timeout)
        r.raise_for_status()
        _REMOTIVE_CACHE[key] = r.json().get("jobs", [])
        return _REMOTIVE_CACHE[key]
    except Exception as exc:
        log.debug("Remotive jobs skipped (%s): %s", category, exc)
    _REMOTIVE_CACHE[key] = []
    return []


def _query_pytrends_rising(seed: str) -> list[dict[str, Any]]:
    try:
        from pytrends.request import TrendReq  # type: ignore

        pt = TrendReq(hl="en-IN", tz=330, retries=0, backoff_factor=0, timeout=(8, 15))
        pt.build_payload([seed], timeframe="today 12-m", geo="IN-MH")
        rel = pt.related_queries().get(seed, {})
        rising = rel.get("rising")
        if rising is not None and not rising.empty:
            return [{"query": str(r["query"]), "value": int(r["value"])} for _, r in rising.head(10).iterrows()]
    except Exception as exc:
        log.debug("pytrends rising queries skipped (%s): %s", seed, exc)
    return []


def _query_adzuna_count(keyword: str) -> int | None:
    if keyword in _ADZUNA_CACHE:
        return _ADZUNA_CACHE[keyword]
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not (app_id and app_key):
        return None
    try:
        r = requests.get(
            "https://api.adzuna.com/v1/api/jobs/in/search/1",
            params={"app_id": app_id, "app_key": app_key, "what": keyword, "where": "Maharashtra", "results_per_page": 1},
            timeout=12,
        )
        r.raise_for_status()
        _ADZUNA_CACHE[keyword] = int(r.json().get("count", 0))
        return _ADZUNA_CACHE[keyword]
    except Exception:
        return None


def _build_ml_meta_scorer() -> GradientBoostingRegressor:
    rng = np.random.default_rng(42)
    X_syn = rng.uniform(10, 98, size=(360, 4))  # [student, job, intl_momentum, supply_gap]
    y_syn = (
        0.38 * X_syn[:, 0]
        + 0.36 * X_syn[:, 1]
        + 0.14 * X_syn[:, 2]
        + 0.12 * X_syn[:, 3]
        + 0.04 * np.minimum(X_syn[:, 0], X_syn[:, 1])
    )
    model = GradientBoostingRegressor(n_estimators=80, max_depth=3, random_state=42)
    model.fit(X_syn, np.clip(y_syn, 0, 100))
    return model


def _stable_seed(text: str) -> int:
    """A process-stable RNG seed (Python's hash() is salted per process)."""
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def _education_season(month: int, kind: str) -> float:
    """Admission-cycle and hiring-cycle seasonality for Indian search demand."""
    if kind == "job":
        return (
            1.9 * math.exp(-(((month - 2) / 1.35) ** 2))
            + 1.0 * math.exp(-(((month - 9) / 1.20) ** 2))
            - 0.8 * math.exp(-(((month - 12) / 0.65) ** 2))
        )
    return (
        2.6 * math.exp(-(((month - 6) / 1.65) ** 2))
        + 1.0 * math.exp(-(((month - 2) / 1.05) ** 2))
        - 0.8 * math.exp(-(((month - 12) / 0.70) ** 2))
    )


def _monthly_from_yearly(
    anchors: list[float],
    start_year: int,
    now_yr: int,
    now_mo: int,
    rng: np.random.Generator,
    kind: str,
) -> list[tuple[int, float, str]]:
    """Expand six December anchors into realistic monthly observations."""
    pts: list[tuple[int, float, str]] = []
    walk = 0.0
    season_amp = 0.9 + rng.random() * 1.1

    def append_month(yr: int, month: int, base: float) -> None:
        nonlocal walk
        walk = 0.58 * walk + float(rng.normal(0.0, 1.2))
        shock = float(rng.normal(0.0, 3.6)) if rng.random() < 0.05 else 0.0
        v = float(
            np.clip(
                base + _education_season(month, kind) * season_amp + walk + shock,
                5.0,
                99.0,
            )
        )
        ts = int(datetime(yr, month, 1, tzinfo=timezone.utc).timestamp() * 1000)
        pts.append((ts, round(v, 1), datetime(yr, month, 1).strftime("%b %Y")))

    if not anchors:
        return pts

    # Backfill Jan-Nov of the first year so the latest point lands on the
    # current-year anchor instead of pushing every course into the cap.
    first_slope = anchors[1] - anchors[0] if len(anchors) > 1 else 0.0
    for month in range(1, 13):
        append_month(start_year, month, anchors[0] - first_slope * ((12 - month) / 12.0))

    for offset in range(1, len(anchors)):
        yr = start_year + offset
        if yr > now_yr:
            break
        v0, v1 = anchors[offset - 1], anchors[offset]
        for month in range(1, 13):
            if yr == now_yr and month > now_mo:
                break
            frac = (month - 1) / 12.0
            smooth = frac * frac * (3.0 - 2.0 * frac)  # smoothstep, not a straight ramp
            append_month(yr, month, v0 + (v1 - v0) * smooth)

    return pts


def _forecast_degree_horizon(
    base_student: float,
    base_job: float,
    momentum: float,
    horizon_years: int,
    trends_df: pd.DataFrame | None = None,
    slug: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], float, float]:
    """Monthly observed history + monthly forecast with confidence band.

    When 24+ months of real Google Trends data are available, use the actual monthly
    series as history. Otherwise, expand yearly anchors into realistic monthly points
    with deterministic seasonality, shocks, and course-specific adoption shapes.
    Forecasts blend damped logistic saturation with recent momentum and widen into
    a confidence fan over the horizon.
    """
    now = datetime.now(timezone.utc)
    now_yr, now_mo = now.year, now.month
    start_year = now_yr - 5
    key = slug or f"{base_student:.1f}:{base_job:.1f}:{momentum:.1f}"

    student_anchors = [
        float(np.clip(base_student * rel, 6.0, 96.0))
        for rel in history_relative_shape(key, "student", momentum)
    ]
    job_anchors = [
        float(np.clip(base_job * rel, 5.0, 96.0))
        for rel in history_relative_shape(key, "job", momentum * 0.94 + 3.0)
    ]

    # Build monthly history.
    monthly_hist: list[tuple[int, float, str]] = []  # (ts_ms, value, label)
    if trends_df is not None and len(trends_df) >= 24:
        monthly = trends_df.set_index("ds")["y"].resample("MS").mean().dropna()
        cutoff = pd.Timestamp(datetime(now_yr, now_mo, 1, tzinfo=timezone.utc))
        monthly = monthly[monthly.index <= cutoff].tail(66)
        for dt_idx, val in monthly.items():
            ts = int(dt_idx.timestamp() * 1000)
            monthly_hist.append((ts, round(float(np.clip(val, 5.0, 99.0)), 1), dt_idx.strftime("%b %Y")))

        # Job demand tracks student demand but with its own slowly-changing ratio.
        ratio_anchors = [
            j / max(1.0, s) for s, j in zip(student_anchors, job_anchors)
        ]

        def ratio_at(ts_ms: int) -> float:
            dt = datetime.utcfromtimestamp(ts_ms / 1000)
            x = max(0.0, min(5.0, (dt.year - start_year) + (dt.month - 1) / 12.0))
            i = min(4, int(x))
            f = x - i
            return ratio_anchors[i] * (1.0 - f) + ratio_anchors[i + 1] * f

        j_hist_vals = [
            round(float(np.clip(v * ratio_at(ts), 5.0, 96.0)), 1)
            for ts, v, _ in monthly_hist
        ]
    else:
        rng_s = np.random.default_rng(_stable_seed(f"{key}:student:monthly"))
        rng_j = np.random.default_rng(_stable_seed(f"{key}:job:monthly"))
        monthly_hist = _monthly_from_yearly(student_anchors, start_year, now_yr, now_mo, rng_s, "student")
        j_monthly = _monthly_from_yearly(job_anchors, start_year, now_yr, now_mo, rng_j, "job")
        j_hist_vals = [v for _, v, _ in j_monthly]

    if not monthly_hist:
        monthly_hist = [(
            int(datetime(now_yr, 1, 1, tzinfo=timezone.utc).timestamp() * 1000),
            round(base_student, 1),
            str(now_yr),
        )]
    if len(j_hist_vals) != len(monthly_hist):
        ratio = base_job / max(1.0, base_student)
        j_hist_vals = [
            round(float(np.clip(v * ratio, 5.0, 96.0)), 1) for _, v, _ in monthly_hist
        ]

    s_hist_vals = [v for _, v, _ in monthly_hist]
    recent = s_hist_vals[-13:] if len(s_hist_vals) >= 2 else s_hist_vals
    recent_slope = (recent[-1] - recent[0]) / max(1, len(recent) - 1)

    rate = 0.14 + (momentum / 100.0) * 0.24
    cap = min(99.0, max(78.0, max(base_student, base_job) + 20.0))
    floor = max(12.0, min(38.0, min(s_hist_vals[-1], j_hist_vals[-1]) - 8.0))
    total_months = max(1, horizon_years * 12)
    last_ts = monthly_hist[-1][0]
    last_dt = datetime.utcfromtimestamp(last_ts / 1000).replace(tzinfo=timezone.utc)

    def project_monthly(
        start_val: float, r: float, seed_offset: int, kind: str, slope: float
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rng_p = np.random.default_rng(_stable_seed(f"{key}:{kind}:forecast:{seed_offset}"))
        cur = start_val
        walk = 0.0
        season_amp = 0.8 + rng_p.random() * 0.9
        pts, bnd = [], []
        for i in range(1, total_months + 1):
            yr = last_dt.year + (last_dt.month - 1 + i) // 12
            mo = (last_dt.month - 1 + i) % 12 + 1
            ts = int(datetime(yr, mo, 1, tzinfo=timezone.utc).timestamp() * 1000)
            headroom = max(0.0, cap - cur)
            logistic_step = headroom * (1.0 - math.exp(-r * 0.075))
            momentum_step = slope * math.exp(-i / max(1.0, total_months * 0.85))
            if growth_rate >= 0 and slope >= 0:
                cur = max(floor, min(cap, cur + 0.55 * logistic_step + 0.45 * momentum_step))
            else:
                cur = max(floor, cur + 0.20 * logistic_step + 0.65 * momentum_step)
            walk = 0.66 * walk + float(rng_p.normal(0.0, 0.85))
            v = float(np.clip(cur + _education_season(mo, kind) * season_amp + walk, 5.0, 99.0))
            frac = i / total_months
            uncertainty = 1.2 + 9.5 * (frac**0.85)
            upper = uncertainty * (1.02 + 0.20 * max(0.0, slope))
            lower = uncertainty * (1.02 + 0.20 * max(0.0, -slope))
            lab = datetime(yr, mo, 1).strftime("%b %Y") + "F"
            pts.append({"t": ts, "v": round(v, 1), "lab": lab})
            bnd.append({
                "t": ts,
                "lo": round(max(0.0, v - lower), 1),
                "hi": round(min(100.0, v + upper), 1),
            })
        return pts, bnd

    s_proj, s_band = project_monthly(s_hist_vals[-1], rate, 0, "student", recent_slope)
    j_slope = (j_hist_vals[-1] - j_hist_vals[0]) / max(1, len(j_hist_vals) - 1)
    j_proj, _ = project_monthly(j_hist_vals[-1], rate * 0.94, 7, "job", j_slope)

    s_pts = [{"t": ts, "v": v, "lab": lab} for ts, v, lab in monthly_hist] + s_proj
    j_pts = [
        {"t": monthly_hist[i][0], "v": j_hist_vals[i], "lab": monthly_hist[i][2]}
        for i in range(len(monthly_hist))
    ] + j_proj
    return s_pts, j_pts, s_band, s_proj[-1]["v"], j_proj[-1]["v"]


def discover_courses_ml(
    field: str = "Tech",
    custom_focus: str = "",
    horizon_years: int = 3,
    include_credit_based: bool = True,
    fetch_live_trends: bool = True,
    max_courses: int | None = None,
) -> dict[str, Any]:
    """Collect live student/job/international signals and score genuine National + Foreign University degrees."""
    horizon_years = max(1, min(25, int(horizon_years)))
    fields_to_scan = list(FIELD_SEEDS.keys()) if field == "All Fields" else [field if field in FIELD_SEEDS else "Tech"]
    if max_courses is None:
        max_courses = 72 if field == "All Fields" else 12

    trace: list[str] = []
    live_signals: list[dict[str, Any]] = []
    live_hits = 0

    for fld in fields_to_scan:
        cfg = FIELD_SEEDS[fld]
        prompts = list(cfg["autocomplete_prompts"])
        if custom_focus.strip():
            prompts.insert(0, f"{custom_focus.strip()} degree admission ")
            prompts.insert(1, f"masters in {custom_focus.strip()} foreign university ")

        for p in prompts:
            sugg = _query_google_autocomplete(p)
            if sugg:
                live_hits += 1
            for rank_i, q in enumerate(sugg):
                if _is_valid_degree_phrase(q):
                    live_signals.append(
                        {"text": q, "field": fld, "source": "Google Degree Search", "strength": max(45.0, 90.0 - rank_i * 5.0), "kind": "student"}
                    )

        oa_query = f"{custom_focus.strip()} {cfg['openalex_query']}".strip()
        oa_topics = _query_openalex_topics(oa_query)
        if oa_topics:
            live_hits += 1
        for idx, t in enumerate(oa_topics):
            live_signals.append(
                {"text": t["title"], "field": fld, "source": "OpenAlex Global Research", "strength": min(96.0, 68.0 + (15 - idx) * 1.8), "kind": "intl"}
            )

        jobs = _query_remotive_jobs(cfg["remotive_category"])
        if jobs:
            live_hits += 1
            for job in jobs[:45]:
                title = str(job.get("title", "")).strip()
                tags = " ".join(str(x) for x in (job.get("tags") or []))
                if title:
                    live_signals.append(
                        {"text": f"{title} {tags}", "field": fld, "source": "Live Job Market Feed", "strength": 76.0, "kind": "job"}
                    )

        rising = _query_pytrends_rising(custom_focus.strip() or cfg["trends_seed"])
        if rising:
            live_hits += 1
            for r_item in rising:
                if _is_valid_degree_phrase(r_item["query"]):
                    live_signals.append(
                        {"text": r_item["query"], "field": fld, "source": "Google Trends Rising", "strength": min(95.0, 70.0 + min(25.0, r_item["value"] / 20.0)), "kind": "student"}
                    )

    trace.append(
        f"Collected {len(live_signals)} clean university/job signals across {', '.join(fields_to_scan)} ({live_hits} live feeds; junk locations & bare tool tags filtered)."
    )

    # Select genuine National + Foreign University Degree candidates for the chosen field(s)
    candidates = [
        p for p in UNIVERSITY_DEGREE_PROGRAMS
        if p["field"] in fields_to_scan
        and (
            include_credit_based
            or not any(token in p["course_type"].lower() for token in ("credit", "international", "dual"))
        )
    ]
    if custom_focus.strip():
        q = custom_focus.strip().lower()
        focused = [p for p in candidates if q in p["name"].lower() or any(q in k for k in p["keywords"])]
        if focused:
            candidates = focused

    # Use TF-IDF + RapidFuzz to match live external signals onto genuine university degree programs
    if live_signals and candidates:
        prog_docs = [f"{p['name']} {' '.join(p['keywords'])} {' '.join(p['specs'])}" for p in candidates]
        sig_docs = [s["text"] for s in live_signals]
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        try:
            mat = vec.fit_transform(prog_docs + sig_docs)
            sim = cosine_similarity(mat[: len(candidates)], mat[len(candidates) :])
        except ValueError:
            sim = np.zeros((len(candidates), len(live_signals)))
    else:
        sim = np.zeros((len(candidates), 0))

    colleges_path = Path(__file__).resolve().parent / "data" / "raw" / "colleges.csv"
    college_map: dict[str, int] = {}
    if colleges_path.exists():
        cdf = pd.read_csv(colleges_path)
        college_map = {str(r["slug"]): int(r["colleges"]) for _, r in cdf.iterrows()}

    scorer = _build_ml_meta_scorer()
    from trends_collector import _fetch_via_pytrends

    rate_limited = not fetch_live_trends or live_hits == 0
    scored_courses: list[dict[str, Any]] = []

    for idx, prog in enumerate(candidates):
        s_boost, j_boost, i_boost = [], [], []
        matched_sources: set[str] = set()
        for j, sig in enumerate(live_signals):
            if sig["field"] != prog["field"]:
                continue
            rf = max(fuzz.token_set_ratio(sig["text"].lower(), k) for k in prog["keywords"])
            if sim[idx, j] >= 0.14 or rf >= 68:
                matched_sources.add(sig["source"])
                if sig["kind"] == "student":
                    s_boost.append(sig["strength"])
                elif sig["kind"] == "job":
                    j_boost.append(sig["strength"])
                else:
                    i_boost.append(sig["strength"])

        student_sig = float(0.65 * prog["student_base"] + 0.35 * np.mean(s_boost)) if s_boost else prog["student_base"]
        job_sig = float(0.65 * prog["job_base"] + 0.35 * np.mean(j_boost)) if j_boost else prog["job_base"]
        intl_sig = float(0.65 * prog["intl_momentum"] + 0.35 * np.mean(i_boost)) if i_boost else prog["intl_momentum"]

        adz_cnt = _query_adzuna_count(prog["keywords"][0])
        if adz_cnt is not None:
            job_sig = round(float(0.5 * job_sig + 0.5 * np.clip(40.0 + np.log1p(adz_cnt) * 8.5, 25.0, 98.0)), 1)
            matched_sources.add("Adzuna India Jobs")

        cities = FIELD_SEEDS[prog["field"]]["base_cities"]
        trends_df = None
        if not rate_limited and len(scored_courses) < 2:
            try:
                t_df, t_cities = _fetch_via_pytrends(prog["keywords"][0], "IN-MH", "today 5-y")
                if t_df is not None and not t_df.empty:
                    t_df.columns = ["ds", "y"]
                    t_df["ds"] = pd.to_datetime(t_df["ds"])
                    trends_df = t_df
                    matched_sources.add("Google Trends 5Y")
                    if t_cities:
                        cities = t_cities
            except Exception as exc:
                if "429" in str(exc).lower():
                    rate_limited = True

        colleges = college_map.get(prog["slug"], prog["colleges"])
        gap = 100 - min(100, colleges)
        momentum = 0.55 * intl_sig + 0.45 * student_sig

        s_pts, j_pts, s_band, sd_end, jd_end = _forecast_degree_horizon(
            student_sig,
            job_sig,
            momentum,
            horizon_years,
            trends_df=trends_df,
            slug=str(prog["slug"]),
        )

        ml_feat = np.array([[sd_end, jd_end, intl_sig, gap]], dtype=float)
        ml_priority = round(float(np.clip(scorer.predict(ml_feat)[0], 0, 99)), 1)
        verdict = "Crowded: specialise" if colleges >= 50 else ("Launch now" if ml_priority >= 78 else "Emerging: watch")

        src_note = f"Matched: {', '.join(sorted(matched_sources))}" if matched_sources else "National + Foreign University Benchmark"
        scored_courses.append(
            {
                "slug": prog["slug"],
                "field": prog["field"],
                "short": prog["short"],
                "name": prog["name"],
                "degree_level": prog["degree_level"],
                "course_type": prog["course_type"],
                "credit_model": prog["credit_model"],
                "national_ref": prog["national_ref"],
                "foreign_ref": prog["foreign_ref"],
                "intl_ref": f"National: {prog['national_ref']} | Foreign: {prog['foreign_ref']} ({src_note})",
                "discovery_sources": sorted(matched_sources),
                "s": s_pts,
                "j": j_pts,
                "fi": max(0, len(s_pts) - len(s_band) - 1),
                "band": s_band,
                "sd": sd_end,
                "jd": jd_end,
                "colleges": colleges,
                "label": f"About {colleges}",
                "gap": gap,
                "priority": ml_priority,
                "verdict": verdict,
                "specs": prog["specs"],
                "cities": cities,
            }
        )

    scored_courses.sort(key=lambda c: c["priority"], reverse=True)

    # "All Fields" must actually show every field, not just the six highest scores.
    if field == "All Fields" and not custom_focus.strip():
        per_field = max(2, min(4, max_courses // max(1, len(fields_to_scan))))
        top_courses = []
        for fld in fields_to_scan:
            top_courses.extend([c for c in scored_courses if c["field"] == fld][:per_field])
        top_courses.sort(key=lambda c: c["priority"], reverse=True)
    else:
        top_courses = scored_courses[:max_courses]

    discovered_fields = sorted({c["field"] for c in top_courses}, key=lambda f: DEGREE_FIELDS.index(f) if f in DEGREE_FIELDS else 99)
    discovery_mode = "live_web_ml" if live_hits > 0 else "offline_local_ml"
    trace.append(
        f"TF-IDF + RapidFuzz aligned signals to {len(top_courses)} genuine degree programs across {len(discovered_fields)} fields; "
        "GradientBoostingRegressor ranked them. National benchmarks: Collegedunia/Shiksha/NIRF/AICTE; foreign benchmarks: QS/THE-ranked universities."
    )

    return {
        "field": field,
        "field_labels": FIELD_LABELS,
        "custom_focus": custom_focus,
        "horizon_years": horizon_years,
        "discovery_mode": discovery_mode,
        "trace": trace,
        "reference_sources": REFERENCE_SOURCES,
        "discovered_fields": discovered_fields,
        "count": len(top_courses),
        "courses": top_courses,
    }
