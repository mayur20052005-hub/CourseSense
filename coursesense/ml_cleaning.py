"""ML-powered data cleaning, entity normalization, anomaly detection, and imputation.

Implements the CourseSense automated cleaning pipeline on 5-year monthly datasets:
- RapidFuzz (or difflib fallback) fuzzy course-name normalization
- Google Trends header/value parsing (<1, percentages, BOM, irregular intervals)
- KNNImputer (or seasonal interpolation fallback) missing-month imputation
- IsolationForest (or Robust MAD fallback) anomaly detection & soft winsorization
- Automated quality audit report per course
"""
from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger("coursesense.cleaning")

try:
    from rapidfuzz import fuzz, process  # type: ignore
    HAS_RAPIDFUZZ = True
except ImportError:
    HAS_RAPIDFUZZ = False

try:
    from sklearn.ensemble import IsolationForest  # type: ignore
    from sklearn.impute import KNNImputer  # type: ignore
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


COURSE_ALIASES = {
    "cybersecurity": ["cyber security", "cybersecurity", "digital forensics", "ai security", "infosec"],
    "data_analytics": ["data analytics", "data science", "business analytics", "data analyst"],
    "digital_marketing": ["digital marketing", "seo", "performance marketing", "social media marketing"],
    "climate_tech": ["climate tech", "climate technology", "energy storage", "carbon management", "green energy"],
    "quantum": ["quantum computing", "quantum information", "quantum cryptography", "post-quantum"],
    "genai_mlops": ["generative ai", "llm engineering", "mlops", "ai engineering"],
    "ev_mobility": ["electric vehicles", "ev engineering", "battery management", "autonomous mobility"],
    "robotics_mechatronics": ["robotics", "industrial automation", "mechatronics"],
    "semiconductor_vlsi": ["vlsi design", "semiconductor", "chip design", "embedded systems"],
}


def normalize_course_name(raw_name: str, canonical_courses: list[dict[str, Any]]) -> dict[str, Any]:
    """Match a noisy course label to the closest canonical course using fuzzy ML similarity."""
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", str(raw_name).lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    candidates: list[tuple[str, str, str]] = []
    for c in canonical_courses:
        slug = c["slug"]
        candidates.append((slug, c["name"], c["name"].lower()))
        candidates.append((slug, c["name"], c["keyword"].lower()))
        for alias in COURSE_ALIASES.get(slug, []):
            candidates.append((slug, c["name"], alias))

    best_slug, best_name, best_score = None, raw_name, 0.0
    if HAS_RAPIDFUZZ and candidates:
        choices = [x[2] for x in candidates]
        match = process.extractOne(cleaned, choices, scorer=fuzz.token_set_ratio)
        if match:
            _, score, idx = match
            best_slug, best_name, _ = candidates[idx]
            best_score = float(score)
    else:
        for slug, cname, target in candidates:
            score = SequenceMatcher(None, cleaned, target).ratio() * 100.0
            if set(cleaned.split()) & set(target.split()):
                score = max(score, 75.0)
            if score > best_score:
                best_slug, best_name, best_score = slug, cname, score

    return {
        "raw": raw_name,
        "normalized_slug": best_slug,
        "normalized_name": best_name,
        "confidence": round(best_score, 1),
        "engine": "rapidfuzz" if HAS_RAPIDFUZZ else "difflib_tokens",
    }


def _parse_trends_csv(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse raw Google Trends CSVs regardless of preamble lines, <1 strings, or column names."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if line.split(",")[0].strip('"').strip().lower() in ("week", "month", "day", "time", "date", "ds")
        ),
        0,
    )
    df = pd.read_csv(path, skiprows=start, encoding="utf-8-sig")
    if df.shape[1] < 2:
        raise ValueError(f"{path.name}: expected at least 2 columns (date, value)")

    raw_col = str(df.columns[1])
    df = df.iloc[:, :2].copy()
    df.columns = ["ds", "y"]

    raw_rows = len(df)
    low_vol_count = int(df["y"].astype(str).str.contains("<1", na=False).sum())

    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    cleaned_vals = (
        df["y"]
        .astype(str)
        .str.strip()
        .str.replace("<1", "0.5", regex=False)
        .str.replace("%", "", regex=False)
    )
    df["y"] = pd.to_numeric(cleaned_vals, errors="coerce")

    invalid_rows = int(df["ds"].isna().sum() + df["y"].isna().sum())
    df = df.dropna(subset=["ds", "y"]).sort_values("ds").reset_index(drop=True)

    dup_count = int(df.duplicated(subset=["ds"]).sum())
    if dup_count:
        df = df.groupby("ds", as_index=False)["y"].mean()

    df["y"] = df["y"].clip(0.0, 100.0)

    stats = {
        "raw_column": raw_col,
        "raw_rows": raw_rows,
        "low_volume_parsed": low_vol_count,
        "invalid_rows_dropped": invalid_rows,
        "duplicate_dates_merged": dup_count,
    }
    return df, stats


def _impute_missing_periods(series: pd.DataFrame, freq: str = "MS") -> tuple[pd.DataFrame, int, str]:
    """Reindex to continuous grid (`MS` or `W-MON`) and impute missing points via ML KNNImputer or seasonal fallback."""
    full_idx = pd.date_range(series["ds"].min(), series["ds"].max(), freq=freq)
    grid = pd.DataFrame({"ds": full_idx}).merge(series, on="ds", how="left")
    missing_count = int(grid["y"].isna().sum())
    if missing_count == 0:
        return grid, 0, "none_needed"

    months = grid["ds"].dt.month.to_numpy()
    t_idx = np.arange(len(grid), dtype=float)
    features = np.column_stack(
        [
            t_idx / max(1.0, len(grid)),
            np.sin(2 * np.pi * months / 12.0),
            np.cos(2 * np.pi * months / 12.0),
            grid["y"].to_numpy(dtype=float),
        ]
    )

    if HAS_SKLEARN and len(grid) >= 6:
        imputer = KNNImputer(n_neighbors=min(4, max(2, len(grid) - missing_count)), weights="distance")
        imputed = imputer.fit_transform(features)
        grid["y"] = np.clip(imputed[:, 3], 0.0, 100.0)
        engine = "sklearn_knn_imputer"
    else:
        s = grid["y"].interpolate(method="linear", limit_direction="both")
        seasonal = grid.groupby(grid["ds"].dt.month)["y"].transform("median")
        grid["y"] = np.where(grid["y"].isna() & seasonal.notna(), 0.6 * s + 0.4 * seasonal, s)
        grid["y"] = grid["y"].clip(0.0, 100.0)
        engine = "seasonal_interpolation"

    return grid, missing_count, engine


def _detect_and_smooth_anomalies(grid: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]], str]:
    """Detect transient viral/bot outliers using IsolationForest (or Robust MAD fallback) and softly clamp them."""
    y = grid["y"].to_numpy(dtype=float)
    n = len(y)
    if n < 12:
        return grid, [], "skipped_short_series"

    rolling_med = pd.Series(y).rolling(window=5, center=True, min_periods=1).median().to_numpy()
    residual = y - rolling_med
    diff = np.diff(y, prepend=y[0])
    X = np.column_stack([y, residual, diff])

    if HAS_SKLEARN:
        iso = IsolationForest(contamination=0.05, random_state=42)
        flags = iso.fit_predict(X) == -1
        engine = "sklearn_isolation_forest"
    else:
        med = np.median(residual)
        mad = np.median(np.abs(residual - med)) or 1.0
        robust_z = 0.6745 * (residual - med) / mad
        flags = np.abs(robust_z) > 3.5
        engine = "robust_mad_residual"

    anomalies: list[dict[str, Any]] = []
    smoothed = y.copy()
    mad_scale = max(12.0, float(np.median(np.abs(residual - np.median(residual))) * 3.8))

    for i in range(1, n - 1):
        if flags[i] and abs(y[i] - rolling_med[i]) > mad_scale:
            neighbor_avg = 0.5 * (y[i - 1] + y[i + 1])
            if abs(y[i] - neighbor_avg) > mad_scale:
                new_val = float(np.clip(0.5 * rolling_med[i] + 0.5 * neighbor_avg, 0.0, 100.0))
                anomalies.append(
                    {
                        "date": str(grid.loc[i, "ds"].date()),
                        "original": round(float(y[i]), 2),
                        "cleaned": round(new_val, 2),
                    }
                )
                smoothed[i] = new_val

    out = grid.copy()
    out["y"] = np.round(smoothed, 2)
    return out, anomalies, engine


def clean_course_trends(path: Path, course: dict[str, Any], canonical_courses: list[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full automated ML cleaning pipeline on a raw Google Trends CSV."""
    raw_df, parse_stats = _parse_trends_csv(path)
    norm = normalize_course_name(parse_stats["raw_column"], canonical_courses)

    span_days = int((raw_df["ds"].max() - raw_df["ds"].min()).days) if len(raw_df) > 1 else 0
    if span_days <= 370 and len(raw_df) >= 10:
        freq = "W-MON"
        granularity = "weekly"
        series = raw_df.set_index("ds")["y"].resample(freq).mean().dropna().reset_index()
    else:
        freq = "MS"
        granularity = "monthly"
        series = raw_df.set_index("ds")["y"].resample(freq).mean().reset_index()
        this_month = pd.Timestamp.today().to_period("M").to_timestamp()
        series = series[series["ds"] < this_month].reset_index(drop=True)

    if series.empty:
        raise ValueError(f"{path.name}: no complete {granularity} observations found")

    series, imputed_count, impute_engine = _impute_missing_periods(series, freq=freq)
    series, anomalies, anomaly_engine = _detect_and_smooth_anomalies(series)

    penalties = min(
        35.0,
        parse_stats["invalid_rows_dropped"] * 2.0
        + imputed_count * 3.0
        + len(anomalies) * 2.5
        + parse_stats["duplicate_dates_merged"] * 1.0,
    )
    quality_score = round(max(65.0, 100.0 - penalties * 0.4), 1)

    report = {
        "slug": course["slug"],
        "file": path.name,
        "granularity": granularity,
        "name_normalization": norm,
        **parse_stats,
        "monthly_observations": len(series),
        "missing_months_imputed": imputed_count,
        "imputation_engine": impute_engine,
        "anomalies_smoothed": len(anomalies),
        "anomaly_details": anomalies,
        "anomaly_engine": anomaly_engine,
        "quality_score": quality_score,
        "date_range": [str(series["ds"].min().date()), str(series["ds"].max().date())],
    }
    return series, report
