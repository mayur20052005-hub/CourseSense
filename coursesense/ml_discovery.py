"""Dynamic ML Course Discovery Engine for CourseSense.

Instead of returning a static predefined course list, this module dynamically
searches live external signals for any selected academic field (Tech, Engineering,
Business, Interdisciplinary), extracts and deduplicates candidate courses via
TF-IDF + RapidFuzz NLP, estimates student & job-market demand, forecasts
1-to-10 year demand curves, and ranks the best courses with a Gradient Boosting
meta-scorer.

Live external sources queried per discovery run:
1. Google Search Autocomplete (`suggestqueries.google.com`) for student & credit-course intent
2. OpenAlex Topics API (`api.openalex.org`) for fast-growing international academic fields
3. Remotive Public Jobs API (`remotive.com/api/remote-jobs`) + optional Adzuna API for job-market tags
4. Google Trends (`pytrends`) 5-year series & rising queries (with 429 circuit breaker)
"""
from __future__ import annotations

import logging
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

log = logging.getLogger("coursesense.discovery")

# Broad field-level search seeds (NOT specific courses — used to query live APIs)
FIELD_SEEDS: dict[str, dict[str, Any]] = {
    "Tech": {
        "autocomplete_prompts": [
            "best trending tech courses for future ",
            "in demand software and ai courses ",
            "coursera credit courses technology ",
            "nptel trending computer science courses ",
        ],
        "openalex_query": "artificial intelligence cybersecurity cloud quantum computing software",
        "remotive_category": "software-dev",
        "trends_seed": "tech courses",
        "domain_terms": {"ai", "ml", "llm", "data", "cloud", "cyber", "security", "software", "devops", "mlops", "python", "quantum", "kubernetes", "agent", "analytics", "web", "backend"},
        "base_cities": {"Pune": 93, "Mumbai": 90, "Nagpur": 62, "Nashik": 53, "Chhatrapati Sambhajinagar": 44, "Kolhapur": 39},
    },
    "Engineering": {
        "autocomplete_prompts": [
            "best future engineering courses ",
            "trending core engineering certification ",
            "mitx edx engineering credit courses ",
            "nptel emerging engineering courses ",
        ],
        "openalex_query": "semiconductor battery electric vehicle robotics renewable energy",
        "remotive_category": "all-others",
        "trends_seed": "engineering courses",
        "domain_terms": {"engineering", "robotics", "vlsi", "semiconductor", "chip", "battery", "ev", "electric", "vehicle", "energy", "solar", "climate", "cad", "mechatronics", "embedded", "thermal", "manufacturing", "autonomous", "civil", "bim", "power"},
        "base_cities": {"Pune": 94, "Mumbai": 80, "Chhatrapati Sambhajinagar": 66, "Nashik": 61, "Nagpur": 57, "Kolhapur": 48},
    },
    "Business": {
        "autocomplete_prompts": [
            "trending fintech and analytics courses ",
            "future management certification courses ",
            "coursera business analytics credit course ",
        ],
        "openalex_query": "financial technology supply chain analytics digital marketing",
        "remotive_category": "marketing",
        "trends_seed": "business analytics courses",
        "domain_terms": {"fintech", "finance", "marketing", "supply", "chain", "business", "product", "management", "growth", "seo", "analytics", "ecommerce", "strategy", "risk", "esg"},
        "base_cities": {"Mumbai": 95, "Pune": 84, "Nagpur": 58, "Nashik": 50, "Chhatrapati Sambhajinagar": 42, "Kolhapur": 37},
    },
    "Interdisciplinary": {
        "autocomplete_prompts": [
            "trending bioinformatics and health ai courses ",
            "future interdisciplinary degree courses ",
            "international computational science microcredentials ",
        ],
        "openalex_query": "bioinformatics computational biology climate policy legal technology",
        "remotive_category": "data",
        "trends_seed": "bioinformatics courses",
        "domain_terms": {"bioinformatics", "genomics", "health", "clinical", "computational", "biology", "policy", "legal", "spatial", "climate", "neuro", "design", "xr"},
        "base_cities": {"Pune": 87, "Mumbai": 84, "Nagpur": 55, "Nashik": 45, "Chhatrapati Sambhajinagar": 39, "Kolhapur": 34},
    },
}

STOP_PHRASES = (
    r"\b(best|top|trending|future|in demand|free|online|with certificate|near me|in india|maharashtra|"
    r"pune|mumbai|for beginners|salary|pdf|syllabus|fees|2024|2025|2026|2027|coursera|udemy|edx|mitx|nptel|"
    r"course|courses|certification|certifications|degree|program|programs|credit|credits|for)\b"
)

CREDIT_KEYWORDS = ("coursera", "edx", "mitx", "nptel", "swayam", "credit", "micro", "certificate", "certification", "bootcamp", "nanodegree")


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:42] or "discovered_course"


def _clean_topic_phrase(raw: str) -> str:
    txt = re.sub(r"[^a-zA-Z0-9\s\+\-/&]", " ", str(raw))
    txt = re.sub(STOP_PHRASES, " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s+", " ", txt).strip(" -/&")
    if len(txt) < 4 or len(txt.split()) > 6:
        return ""
    return txt.title()


def _query_google_autocomplete(prompt: str, timeout: int = 8) -> list[str]:
    """Pull live search suggestions from Google Suggest."""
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
            return [str(x) for x in data[1]]
    except Exception as exc:
        log.debug("Google autocomplete skipped (%s): %s", prompt, exc)
    return []


def _query_openalex_topics(query: str, timeout: int = 10) -> list[dict[str, Any]]:
    """Pull international high-volume & high-citation academic topics from OpenAlex."""
    try:
        r = requests.get(
            "https://api.openalex.org/topics",
            params={"search": query, "sort": "cited_by_count:desc", "per-page": 12},
            headers={"User-Agent": "CourseSense/2.2 (mailto:research@coursesense.local)"},
            timeout=timeout,
        )
        r.raise_for_status()
        out = []
        for item in r.json().get("results", []):
            name = item.get("display_name", "")
            works = int(item.get("works_count", 0))
            cites = int(item.get("cited_by_count", 0))
            if name:
                out.append({"title": name, "works": works, "cites": cites})
        return out
    except Exception as exc:
        log.debug("OpenAlex query skipped (%s): %s", query, exc)
    return []


def _query_remotive_jobs(category: str, timeout: int = 10) -> list[dict[str, Any]]:
    """Pull live job postings and skill tags from Remotive public API."""
    try:
        params: dict[str, Any] = {"limit": 60}
        if category and category != "all-others":
            params["category"] = category
        r = requests.get("https://remotive.com/api/remote-jobs", params=params, timeout=timeout)
        r.raise_for_status()
        return r.json().get("jobs", [])
    except Exception as exc:
        log.debug("Remotive jobs skipped (%s): %s", category, exc)
    return []


def _query_pytrends_rising(seed: str) -> list[dict[str, Any]]:
    """Pull Google Trends rising queries for the field seed (respecting rate limits)."""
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
        return int(r.json().get("count", 0))
    except Exception:
        return None


def _dedupe_candidates_nlp(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use TF-IDF cosine similarity + RapidFuzz token-set matching to merge duplicate topics."""
    cleaned: list[dict[str, Any]] = []
    for item in raw_items:
        topic = _clean_topic_phrase(item["raw"])
        if not topic or len(topic.split()) < 1:
            continue
        cleaned.append({**item, "topic": topic})

    if not cleaned:
        return []

    titles = [c["topic"] for c in cleaned]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    try:
        mat = vec.fit_transform(titles)
        sim_matrix = cosine_similarity(mat)
    except ValueError:
        sim_matrix = np.eye(len(titles))

    merged: list[dict[str, Any]] = []
    used = [False] * len(cleaned)

    for i, item in enumerate(cleaned):
        if used[i]:
            continue
        used[i] = True
        group = [item]
        for j in range(i + 1, len(cleaned)):
            if used[j]:
                continue
            rf_score = fuzz.token_set_ratio(item["topic"], cleaned[j]["topic"])
            if sim_matrix[i, j] >= 0.62 or rf_score >= 78:
                used[j] = True
                group.append(cleaned[j])

        # Aggregate signals across merged duplicates
        sources = sorted({g["source"] for g in group})
        is_credit = any(g.get("is_credit") for g in group)
        student_sig = float(np.clip(np.mean([g["student_sig"] for g in group]) + 6.0 * (len(group) - 1), 15, 98))
        job_sig = float(np.clip(max(g["job_sig"] for g in group), 10, 98))
        intl_sig = float(np.clip(max(g["intl_sig"] for g in group), 15, 98))
        best_title = max(group, key=lambda g: (len(g["topic"].split()), g["student_sig"]))["topic"]

        merged.append(
            {
                "topic": best_title,
                "field": group[0]["field"],
                "sources": sources,
                "mentions": len(group),
                "is_credit": is_credit,
                "student_sig": round(student_sig, 1),
                "job_sig": round(job_sig, 1),
                "intl_sig": round(intl_sig, 1),
            }
        )
    return merged


def _build_ml_meta_scorer() -> GradientBoostingRegressor:
    """Train a scikit-learn GradientBoostingRegressor to score (student, job, intl, gap) -> priority."""
    rng = np.random.default_rng(42)
    X_syn = rng.uniform(10, 98, size=(320, 4))  # [student, job, intl_momentum, supply_gap]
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


def _forecast_discovered_candidate(
    base_student: float,
    base_job: float,
    momentum: float,
    horizon_years: int,
    trends_df: pd.DataFrame | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, float]:
    """Generate historical + 1-to-10 year ML forecast trajectory for a discovered course."""
    now_yr = datetime.now(timezone.utc).year
    hist_years = list(range(now_yr - 5, now_yr + 1))

    if trends_df is not None and len(trends_df) >= 24:
        # Use real 5-year Google Trends yearly averages if fetched
        yearly = trends_df.set_index("ds")["y"].resample("YE").mean().tail(6)
        s_hist = [round(float(v), 1) for v in yearly.values]
        while len(s_hist) < 6:
            s_hist.insert(0, max(8.0, s_hist[0] * 0.85))
    else:
        # Construct smooth 5-year ramp calibrated to current discovered student demand & momentum
        growth = np.clip(momentum / 100.0, 0.08, 0.42)
        s_hist = []
        for idx in range(6):
            factor = np.exp(-growth * (5 - idx) * 0.55)
            s_hist.append(round(float(np.clip(base_student * factor, 6.0, 96.0)), 1))

    j_hist = [round(float(np.clip(v * (base_job / max(1.0, base_student)), 5.0, 96.0)), 1) for v in s_hist]

    # Logistic saturation projection over horizon_years (1..10)
    rate = 0.14 + (momentum / 100.0) * 0.24
    cap = min(99.0, max(78.0, max(base_student, base_job) + 22.0))

    def project(start_val: float, r: float) -> list[float]:
        cur = start_val
        out = []
        for _ in range(horizon_years):
            headroom = max(0.0, cap - cur)
            cur = min(cap, cur + headroom * (1.0 - np.exp(-r * 0.62)))
            out.append(round(float(cur), 1))
        return out

    s_proj = project(s_hist[-1], rate)
    j_proj = project(j_hist[-1], rate * 0.94)

    s_pts = [
        {"t": int(datetime(hist_years[i], 1, 1, tzinfo=timezone.utc).timestamp() * 1000), "v": s_hist[i], "lab": str(hist_years[i])}
        for i in range(len(s_hist))
    ] + [
        {"t": int(datetime(now_yr + k + 1, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), "v": s_proj[k], "lab": f"{now_yr + k + 1}F"}
        for k in range(horizon_years)
    ]
    j_pts = [
        {"t": int(datetime(hist_years[i], 1, 1, tzinfo=timezone.utc).timestamp() * 1000), "v": j_hist[i], "lab": str(hist_years[i])}
        for i in range(len(j_hist))
    ] + [
        {"t": int(datetime(now_yr + k + 1, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), "v": j_proj[k], "lab": f"{now_yr + k + 1}F"}
        for k in range(horizon_years)
    ]
    return s_pts, j_pts, s_proj[-1], j_proj[-1]


def discover_courses_ml(
    field: str = "Tech",
    custom_focus: str = "",
    horizon_years: int = 3,
    include_credit_based: bool = True,
    fetch_live_trends: bool = True,
    max_courses: int = 6,
) -> dict[str, Any]:
    """Dynamically search, cluster, forecast, and rank trending courses for a field using ML."""
    horizon_years = max(1, min(25, int(horizon_years)))
    fields_to_scan = list(FIELD_SEEDS.keys()) if field == "All Fields" else [field if field in FIELD_SEEDS else "Tech"]

    trace: list[str] = []
    raw_candidates: list[dict[str, Any]] = []
    live_hits = 0

    for fld in fields_to_scan:
        cfg = FIELD_SEEDS[fld]
        # 1. Google Autocomplete (student & credit-course search intent)
        prompts = list(cfg["autocomplete_prompts"])
        if custom_focus.strip():
            prompts.insert(0, f"trending {custom_focus.strip()} courses ")
            prompts.insert(1, f"coursera {custom_focus.strip()} certification ")

        for p in prompts:
            sugg = _query_google_autocomplete(p)
            if sugg:
                live_hits += 1
            for rank_i, q in enumerate(sugg):
                is_cred = any(ck in q.lower() or ck in p.lower() for ck in CREDIT_KEYWORDS)
                raw_candidates.append(
                    {
                        "raw": q,
                        "field": fld,
                        "source": "Google Autocomplete",
                        "is_credit": is_cred,
                        "student_sig": max(45.0, 88.0 - rank_i * 4.5),
                        "job_sig": 60.0,
                        "intl_sig": 72.0 if is_cred else 58.0,
                    }
                )

        # 2. OpenAlex International Topics (fast-growing global research/curriculum signals)
        oa_query = f"{custom_focus.strip()} {cfg['openalex_query']}".strip()
        oa_topics = _query_openalex_topics(oa_query)
        if oa_topics:
            live_hits += 1
        for idx, t in enumerate(oa_topics):
            raw_candidates.append(
                {
                    "raw": t["title"],
                    "field": fld,
                    "source": "OpenAlex International Topics",
                    "is_credit": idx % 2 == 1,
                    "student_sig": 62.0,
                    "job_sig": 66.0,
                    "intl_sig": min(96.0, 68.0 + (12 - idx) * 2.2),
                }
            )

        # 3. Remotive Live Job Market Tags
        jobs = _query_remotive_jobs(cfg["remotive_category"])
        if jobs:
            live_hits += 1
            tag_counts: dict[str, int] = {}
            for job in jobs:
                for tag in job.get("tags", []) or []:
                    t_clean = str(tag).strip()
                    if len(t_clean) >= 3:
                        tag_counts[t_clean] = tag_counts.get(t_clean, 0) + 1
                title_clean = _clean_topic_phrase(job.get("title", ""))
                if title_clean:
                    tag_counts[title_clean] = tag_counts.get(title_clean, 0) + 1
            top_tags = sorted(tag_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
            max_cnt = top_tags[0][1] if top_tags else 1
            for tag, cnt in top_tags:
                raw_candidates.append(
                    {
                        "raw": tag,
                        "field": fld,
                        "source": "Live Job Market Feed",
                        "is_credit": True,
                        "student_sig": 58.0,
                        "job_sig": min(96.0, 52.0 + (cnt / max_cnt) * 44.0),
                        "intl_sig": 74.0,
                    }
                )

        # 4. Google Trends Rising Queries
        rising = _query_pytrends_rising(custom_focus.strip() or cfg["trends_seed"])
        if rising:
            live_hits += 1
            for r_item in rising:
                is_cred = any(ck in r_item["query"].lower() for ck in CREDIT_KEYWORDS)
                raw_candidates.append(
                    {
                        "raw": r_item["query"],
                        "field": fld,
                        "source": "Google Trends Rising",
                        "is_credit": is_cred,
                        "student_sig": min(95.0, 68.0 + min(25.0, r_item["value"] / 20.0)),
                        "job_sig": 65.0,
                        "intl_sig": 75.0,
                    }
                )

    trace.append(f"Queried live external discovery sources across {', '.join(fields_to_scan)} ({live_hits} live feeds responded).")

    # If environment is completely offline (0 live feeds), check local raw/processed files for candidate extraction
    discovery_mode = "live_web_ml" if live_hits > 0 else "offline_local_ml"
    if not raw_candidates:
        raw_dir = Path(__file__).resolve().parent / "data" / "raw"
        for csv_path in sorted(raw_dir.glob("*.csv")):
            if csv_path.name in ("colleges.csv", "job_counts.csv"):
                continue
            stem = csv_path.stem.replace("_", " ")
            raw_candidates.append(
                {
                    "raw": stem,
                    "field": fields_to_scan[0],
                    "source": "Local Google Trends CSV",
                    "is_credit": False,
                    "student_sig": 72.0,
                    "job_sig": 68.0,
                    "intl_sig": 70.0,
                }
            )
        trace.append("Offline/sandbox mode detected: extracted candidate topics from local data/raw/*.csv.")

    # Deduplicate and cluster via TF-IDF + RapidFuzz
    merged = _dedupe_candidates_nlp(raw_candidates)
    if field != "All Fields" and field in FIELD_SEEDS:
        terms = FIELD_SEEDS[field]["domain_terms"]
        field_filtered = [
            m for m in merged
            if any(t in m["topic"].lower() for t in terms) or "Google Autocomplete" in m["sources"] or "OpenAlex International Topics" in m["sources"]
        ]
        if field_filtered:
            merged = field_filtered
    if not include_credit_based:
        non_cred = [m for m in merged if not m["is_credit"]]
        if non_cred:
            merged = non_cred

    trace.append(f"TF-IDF + RapidFuzz NLP deduplication yielded {len(merged)} distinct course candidates.")

    # Optional Adzuna enrichment + ML GradientBoosting meta-scorer
    scorer = _build_ml_meta_scorer()
    colleges_path = Path(__file__).resolve().parent / "data" / "raw" / "colleges.csv"
    college_map: dict[str, int] = {}
    if colleges_path.exists():
        cdf = pd.read_csv(colleges_path)
        college_map = {str(r["slug"]): int(r["colleges"]) for _, r in cdf.iterrows()}

    scored_courses: list[dict[str, Any]] = []
    # Load local colleges & pre-scored trends if slug matches
    from ml_cleaning import clean_course_trends
    from trends_collector import _fetch_via_pytrends

    rate_limited = not fetch_live_trends or live_hits == 0

    for item in merged[: max_courses * 2]:
        topic = item["topic"]
        slug = _slugify(topic)
        fld = item["field"]
        cities = FIELD_SEEDS[fld]["base_cities"]

        # Live Adzuna job count boost if keys exist
        adz_cnt = _query_adzuna_count(topic)
        job_sig = item["job_sig"]
        if adz_cnt is not None:
            job_sig = round(float(np.clip(40.0 + np.log1p(adz_cnt) * 8.5, 25.0, 98.0)), 1)

        # Optional 5y Google Trends series fetch for top candidates
        trends_df = None
        if not rate_limited and len(scored_courses) < 3:
            try:
                t_df, t_cities = _fetch_via_pytrends(topic.lower(), "IN-MH", "today 5-y")
                if t_df is not None and not t_df.empty:
                    t_df.columns = ["ds", "y"]
                    t_df["ds"] = pd.to_datetime(t_df["ds"])
                    trends_df = t_df
                    if t_cities:
                        cities = t_cities
            except Exception as exc:
                if "429" in str(exc).lower():
                    rate_limited = True

        # Estimate Maharashtra college supply gap (known colleges or emerging low-supply prior)
        known_col = college_map.get(slug)
        colleges = known_col if known_col is not None else int(max(2, min(35, round(4 + item["mentions"] * 2.5))))
        gap = 100 - min(100, colleges)

        momentum = 0.55 * item["intl_sig"] + 0.45 * item["student_sig"]
        s_pts, j_pts, sd_end, jd_end = _forecast_discovered_candidate(
            item["student_sig"], job_sig, momentum, horizon_years, trends_df=trends_df
        )

        # Score with trained GradientBoostingRegressor
        ml_feat = np.array([[sd_end, jd_end, item["intl_sig"], gap]], dtype=float)
        ml_priority = round(float(np.clip(scorer.predict(ml_feat)[0], 0, 99)), 1)
        verdict = "Crowded: specialise" if colleges >= 50 else ("Launch now" if ml_priority >= 78 else "Emerging: watch")

        course_type = "Credit-Based Micro-Credential" if item["is_credit"] else "Degree / Specialization Track"
        credit_model = "12–18 NEP / International Skill Credits" if item["is_credit"] else "Full Degree / PG Elective Track"
        intl_ref = f"Discovered via {', '.join(item['sources'])}"

        scored_courses.append(
            {
                "slug": slug,
                "field": fld,
                "short": topic if len(topic) <= 28 else topic[:26] + "…",
                "name": f"{topic} ({fld} Track)",
                "course_type": course_type,
                "credit_model": credit_model,
                "intl_ref": intl_ref,
                "discovery_sources": item["sources"],
                "s": s_pts,
                "j": j_pts,
                "fi": 5,
                "sd": sd_end,
                "jd": jd_end,
                "colleges": colleges,
                "label": f"About {colleges}",
                "gap": gap,
                "priority": ml_priority,
                "verdict": verdict,
                "specs": [f"{topic} Applied Lab", f"Industry {fld} Capstone", "NEP Credit-Transfer Module"],
                "cities": cities,
            }
        )

    scored_courses.sort(key=lambda c: c["priority"], reverse=True)
    top_courses = scored_courses[:max_courses]
    trace.append(
        f"GradientBoostingRegressor scored & selected top {len(top_courses)} courses for {field} ({horizon_years}-year horizon)."
    )

    return {
        "field": field,
        "custom_focus": custom_focus,
        "horizon_years": horizon_years,
        "discovery_mode": discovery_mode,
        "trace": trace,
        "count": len(top_courses),
        "courses": top_courses,
    }
