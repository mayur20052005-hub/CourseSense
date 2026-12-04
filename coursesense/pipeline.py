"""CourseSense automated ML pipeline: collect, ML-clean, store, multi-model forecast, score, save.

Run from the coursesense folder:   python pipeline.py
Offline / existing CSVs only:      python pipeline.py --no-trends --no-adzuna
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from prophet import Prophet

from ml_cleaning import clean_course_trends
from trends_collector import collect_google_trends

# ---------------- Settings ----------------
COURSES = [
    {
        "csv": "cybersecurity.csv",
        "name": "B.Tech in Cybersecurity, Digital Forensics and AI Security",
        "slug": "cybersecurity",
        "keyword": "cyber security",
    },
    {
        "csv": "data_analytics.csv",
        "name": "B.Sc. in Data Science, Statistics and Business Analytics",
        "slug": "data_analytics",
        "keyword": "data analytics",
    },
    {
        "csv": "digital_marketing.csv",
        "name": "BBA / MBA in Digital Marketing, MarTech Attribution and E-Commerce",
        "slug": "digital_marketing",
        "keyword": "digital marketing",
    },
    {
        "csv": "climate_tech.csv",
        "name": "B.Tech / M.Tech in Climate Technology, Energy Storage and Carbon Management",
        "slug": "climate_tech",
        "keyword": "energy storage",
    },
    {
        "csv": "quantum.csv",
        "name": "M.Tech / M.S. in Quantum Computing, Quantum Information and Cryptography",
        "slug": "quantum",
        "keyword": "quantum computing",
    },
]

ADZUNA_COUNTRY = "in"
ADZUNA_WHERE = "Maharashtra"
HOLDOUT_MONTHS = 12
FORECAST_MONTHS = 36
MIN_POINTS = 5
WEIGHTS = {"student": 0.4, "job": 0.4, "gap": 0.2}

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DB = ROOT / "data" / "coursesense.db"
RAW.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(PROCESSED / "pipeline.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("coursesense")


# ---------------- Collect ----------------
def fetch_job_counts() -> None:
    """Ask Adzuna how many jobs are open for each course keyword and append to job_counts.csv."""
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not (app_id and app_key):
        log.info("Adzuna keys not set (ADZUNA_APP_ID, ADZUNA_APP_KEY): using saved job_counts.csv")
        return
    import requests

    rows = []
    for c in COURSES:
        try:
            r = requests.get(
                f"https://api.adzuna.com/v1/api/jobs/{ADZUNA_COUNTRY}/search/1",
                params={
                    "app_id": app_id,
                    "app_key": app_key,
                    "what": c["keyword"],
                    "where": ADZUNA_WHERE,
                    "results_per_page": 1,
                },
                timeout=20,
            )
            r.raise_for_status()
            rows.append([date.today().isoformat(), c["slug"], c["keyword"], int(r.json()["count"])])
            log.info("Adzuna %s: %s open jobs", c["keyword"], rows[-1][-1])
        except Exception as exc:
            log.warning("Adzuna fetch failed for %s: %s (keeping the last saved count)", c["keyword"], exc)

    if rows:
        path = RAW / "job_counts.csv"
        pd.DataFrame(rows, columns=["date", "slug", "keyword", "count"]).to_csv(
            path, mode="a", header=not path.exists(), index=False
        )


def ensure_college_counts() -> dict[str, int]:
    """Ensure data/raw/colleges.csv exists with Maharashtra college counts."""
    path = RAW / "colleges.csv"
    defaults = {
        "cybersecurity": (85, "midpoint of 71-101 listing counts"),
        "data_analytics": (18, "approx Maharashtra institutions"),
        "digital_marketing": (42, "approx Maharashtra institutions"),
        "climate_tech": (3, "about 3 found"),
        "quantum": (6, "about 6 found"),
    }
    if not path.exists():
        df = pd.DataFrame(
            [{"slug": k, "colleges": v[0], "note": v[1]} for k, v in defaults.items()]
        )
        df.to_csv(path, index=False)
        log.info("Created %s with approximate counts.", path)
    else:
        df = pd.read_csv(path)
        existing = set(df["slug"].astype(str))
        missing = [{"slug": k, "colleges": v[0], "note": v[1]} for k, v in defaults.items() if k not in existing]
        if missing:
            df = pd.concat([df, pd.DataFrame(missing)], ignore_index=True)
            df.to_csv(path, index=False)
            log.info("Added %d missing course(s) to %s", len(missing), path.name)
    return df.set_index("slug")["colleges"].to_dict()


# ---------------- Validate ----------------
def validate(series: pd.DataFrame, granularity: str = "monthly") -> None:
    """Stop early on invalid data instead of forecasting from it."""
    if len(series) < MIN_POINTS:
        raise ValueError(f"only {len(series)} observations, need at least {MIN_POINTS}")
    if series["y"].isna().any():
        raise ValueError("missing values after ML cleaning")
    max_gap = 8 if granularity == "weekly" else 31
    if len(series) > 1 and series["ds"].diff().dropna().dt.days.max() > max_gap:
        raise ValueError(f"gap of more than {max_gap} days after ML imputation")
    if not series["y"].between(0, 100).all():
        raise ValueError("values outside the 0 to 100 Google Trends range")


# ---------------- Multi-Model ML Forecasting ----------------
def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))


def _make_lag_features(series: np.ndarray, dates: pd.Series, lags: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Create supervised lag + rolling + cyclical calendar features for RF/XGBoost."""
    X, y = [], []
    months = pd.to_datetime(dates).dt.month.to_numpy()
    for i in range(lags, len(series)):
        lag_vals = series[i - lags : i][::-1]
        roll_mean = float(np.mean(lag_vals))
        roll_std = float(np.std(lag_vals))
        trend_idx = float(i) / max(1.0, len(series))
        sin_m = float(np.sin(2 * np.pi * months[i] / 12.0))
        cos_m = float(np.cos(2 * np.pi * months[i] / 12.0))
        X.append(np.concatenate([lag_vals, [roll_mean, roll_std, trend_idx, sin_m, cos_m]]))
        y.append(float(series[i]))
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)


def _recursive_ml_predict(model: Any, history: np.ndarray, future_dates: pd.Series, lags: int = 6) -> np.ndarray:
    buf = list(map(float, history[-lags:]))
    total_len = len(history) + len(future_dates)
    preds = []
    for step, dt in enumerate(pd.to_datetime(future_dates)):
        lag_vals = np.array(buf[-lags:][::-1], dtype=float)
        roll_mean = float(np.mean(lag_vals))
        roll_std = float(np.std(lag_vals))
        trend_idx = float(len(history) + step) / max(1.0, total_len)
        m = dt.month
        feat = np.concatenate(
            [lag_vals, [roll_mean, roll_std, trend_idx, np.sin(2 * np.pi * m / 12.0), np.cos(2 * np.pi * m / 12.0)]]
        ).reshape(1, -1)
        yhat = float(np.clip(model.predict(feat)[0], 0.0, 100.0))
        preds.append(yhat)
        buf.append(yhat)
    return np.asarray(preds, dtype=float)


class _PureRidgeAR:
    """Zero-dependency regularized autoregressive fallback when statsmodels is absent."""

    def __init__(self, alpha: float = 2.0):
        self.alpha = alpha
        self.w: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_PureRidgeAR":
        Xb = np.column_stack([np.ones(len(X)), X])
        reg = np.eye(Xb.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        self.w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xb = np.column_stack([np.ones(len(X)), X])
        return Xb @ self.w


class _PureBaggedStumps:
    """Lightweight NumPy ensemble fallback for Random Forest / Gradient Boosting."""

    def __init__(self, n_estimators: int = 24, boosted: bool = False):
        self.n_estimators = n_estimators
        self.boosted = boosted
        self.models: list[_PureRidgeAR] = []
        self.lr = 0.25
        self.base = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_PureBaggedStumps":
        rng = np.random.default_rng(42)
        self.models = []
        if self.boosted:
            self.base = float(np.mean(y))
            pred = np.full_like(y, self.base, dtype=float)
            for _ in range(self.n_estimators):
                resid = y - pred
                idx = rng.choice(len(X), size=len(X), replace=True)
                m = _PureRidgeAR(alpha=5.0).fit(X[idx], resid[idx])
                self.models.append(m)
                pred += self.lr * m.predict(X)
        else:
            for _ in range(self.n_estimators):
                idx = rng.choice(len(X), size=len(X), replace=True)
                m = _PureRidgeAR(alpha=3.0).fit(X[idx], y[idx])
                self.models.append(m)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.boosted:
            out = np.full(len(X), self.base, dtype=float)
            for m in self.models:
                out += self.lr * m.predict(X)
            return out
        preds = np.mean([m.predict(X) for m in self.models], axis=0)
        return preds


def _fit_eval_tree_model(train: pd.DataFrame, test: pd.DataFrame, kind: str) -> tuple[float, float, str]:
    lags = min(6, max(2, len(train) // 3))
    X_tr, y_tr = _make_lag_features(train["y"].to_numpy(), train["ds"], lags=lags)
    if kind == "random_forest":
        try:
            from sklearn.ensemble import RandomForestRegressor  # type: ignore

            model = RandomForestRegressor(n_estimators=120, max_depth=6, random_state=42)
            engine = "sklearn_random_forest"
        except ImportError:
            model = _PureBaggedStumps(n_estimators=24, boosted=False)
            engine = "numpy_bagged_ensemble"
    else:
        try:
            from xgboost import XGBRegressor  # type: ignore

            model = XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.06, random_state=42)
            engine = "xgboost"
        except ImportError:
            try:
                from sklearn.ensemble import GradientBoostingRegressor  # type: ignore

                model = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.06, random_state=42)
                engine = "sklearn_gradient_boosting"
            except ImportError:
                model = _PureBaggedStumps(n_estimators=24, boosted=True)
                engine = "numpy_boosted_ensemble"

    model.fit(X_tr, y_tr)
    preds = _recursive_ml_predict(model, train["y"].to_numpy(), test["ds"], lags=lags)
    mae, rmse = _metrics(test["y"].to_numpy(), preds)
    return round(mae, 2), round(rmse, 2), engine


def _fit_eval_arima(train: pd.DataFrame, test: pd.DataFrame) -> tuple[float, float, str]:
    try:
        from statsmodels.tsa.arima.model import ARIMA  # type: ignore

        fit = ARIMA(train["y"].to_numpy(), order=(2, 1, 1)).fit()
        preds = np.clip(fit.forecast(steps=len(test)), 0.0, 100.0)
        engine = "statsmodels_arima"
    except Exception:
        lags = min(6, max(2, len(train) // 3))
        X_tr, y_tr = _make_lag_features(train["y"].to_numpy(), train["ds"], lags=lags)
        ar = _PureRidgeAR(alpha=2.5).fit(X_tr, y_tr)
        preds = _recursive_ml_predict(ar, train["y"].to_numpy(), test["ds"], lags=lags)
        engine = "ridge_autoregressive"
    mae, rmse = _metrics(test["y"].to_numpy(), preds)
    return round(mae, 2), round(rmse, 2), engine


def make_prophet(yearly: bool = True) -> Prophet:
    return Prophet(yearly_seasonality=yearly, weekly_seasonality=False, daily_seasonality=False)


def _fit_prophet_or_fallback(train: pd.DataFrame, horizon_dates: pd.Series, yearly: bool = True) -> tuple[pd.DataFrame, str]:
    """Fit Prophet; if cmdstan binary fails in restricted environments, use seasonal-trend regression."""
    try:
        m = make_prophet(yearly=yearly).fit(train)
        pred = m.predict(pd.DataFrame({"ds": horizon_dates}))
        return pred[["ds", "yhat", "yhat_lower", "yhat_upper"]], "prophet"
    except Exception as exc:
        log.warning("Prophet runtime unavailable (%s); using seasonal-trend fallback", exc)
        ds_train = pd.to_datetime(train["ds"])
        y_train = train["y"].to_numpy(dtype=float)
        t0 = ds_train.min()
        t_tr = (ds_train - t0).dt.days.to_numpy(dtype=float) / 365.25
        m_tr = ds_train.dt.month.to_numpy()
        cols_tr = [np.ones(len(t_tr)), t_tr]
        if yearly:
            cols_tr.extend([np.sin(2 * np.pi * m_tr / 12.0), np.cos(2 * np.pi * m_tr / 12.0)])
        X_tr = np.column_stack(cols_tr)
        w, *_ = np.linalg.lstsq(X_tr, y_train, rcond=None)
        resid_std = float(np.std(y_train - X_tr @ w))

        ds_all = pd.to_datetime(horizon_dates)
        t_all = (ds_all - t0).dt.days.to_numpy(dtype=float) / 365.25
        m_all = ds_all.dt.month.to_numpy()
        cols_all = [np.ones(len(t_all)), t_all]
        if yearly:
            cols_all.extend([np.sin(2 * np.pi * m_all / 12.0), np.cos(2 * np.pi * m_all / 12.0)])
        X_all = np.column_stack(cols_all)
        yhat = X_all @ w
        spread = 1.64 * resid_std * (1.0 + 0.12 * np.maximum(0.0, t_all - t_tr.max()))
        return (
            pd.DataFrame(
                {
                    "ds": ds_all,
                    "yhat": yhat,
                    "yhat_lower": yhat - spread,
                    "yhat_upper": yhat + spread,
                }
            ),
            "seasonal_trend_fallback",
        )


def _dampen_long_horizon(fc: pd.DataFrame, last_actual: pd.Timestamp) -> pd.DataFrame:
    """Apply smooth logistic saturation for multi-year (up to 10-year) horizons inside [0, 100]."""
    out = fc.copy()
    future_mask = out["ds"] > last_actual
    if not future_mask.any():
        return out
    years_ahead = np.maximum(0.0, (out.loc[future_mask, "ds"] - last_actual).dt.days.to_numpy(dtype=float) / 365.25)
    # Softly compress extreme slopes beyond year 3 using tanh saturation toward [5, 99]
    vals = out.loc[future_mask, "yhat"].to_numpy(dtype=float)
    damped = np.where(vals > 85.0, 85.0 + 14.0 * np.tanh((vals - 85.0) / 18.0), vals)
    damped = np.where(damped < 10.0, 10.0 - 8.0 * np.tanh((10.0 - damped) / 15.0), damped)
    spread = (out.loc[future_mask, "yhat_upper"] - out.loc[future_mask, "yhat_lower"]).to_numpy(dtype=float) * 0.5
    spread = np.minimum(24.0, spread * (1.0 + 0.04 * years_ahead))
    out.loc[future_mask, "yhat"] = np.clip(damped, 0.0, 100.0)
    out.loc[future_mask, "yhat_lower"] = np.clip(damped - spread, 0.0, 100.0)
    out.loc[future_mask, "yhat_upper"] = np.clip(damped + spread, 0.0, 100.0)
    return out


def forecast(series: pd.DataFrame, horizon_years: int = 3, granularity: str = "monthly") -> tuple[pd.DataFrame, float, float, dict[str, Any]]:
    """Run holdout benchmarking across Prophet, ARIMA, Random Forest, and XGBoost; produce 1-N yr forecast."""
    horizon_years = max(1, min(25, int(horizon_years)))
    holdout = min(HOLDOUT_MONTHS, max(2, len(series) // 4))
    train, test = series.iloc[:-holdout], series.iloc[-holdout:]
    use_yearly = granularity == "monthly" and len(series) >= 18

    # 1. Prophet (with graceful seasonal-trend fallback if cmdstan cannot run)
    pred_p, p_eng = _fit_prophet_or_fallback(train, test["ds"], yearly=use_yearly)
    p_mae, p_rmse = _metrics(test["y"].to_numpy(), pred_p["yhat"].to_numpy())

    # 2. ARIMA, Random Forest, XGBoost benchmarks (from PPT Model Suite)
    a_mae, a_rmse, a_eng = _fit_eval_arima(train, test)
    rf_mae, rf_rmse, rf_eng = _fit_eval_tree_model(train, test, "random_forest")
    xgb_mae, xgb_rmse, xgb_eng = _fit_eval_tree_model(train, test, "xgboost")

    benchmarks = {
        "holdout_points": holdout,
        "horizon_years": horizon_years,
        "granularity": granularity,
        "models": [
            {"model": "Prophet", "mae": round(p_mae, 2), "rmse": round(p_rmse, 2), "engine": p_eng, "role": "Time-series trend + seasonality + uncertainty intervals"},
            {"model": "ARIMA", "mae": a_mae, "rmse": a_rmse, "engine": a_eng, "role": "Autoregressive baseline"},
            {"model": "Random Forest", "mae": rf_mae, "rmse": rf_rmse, "engine": rf_eng, "role": "Feature-based lag & seasonal ensemble"},
            {"model": "XGBoost / GBRT", "mae": xgb_mae, "rmse": xgb_rmse, "engine": xgb_eng, "role": "Gradient boosted non-linear predictor"},
        ],
    }
    best = min(benchmarks["models"], key=lambda m: m["rmse"])
    benchmarks["best_model"] = best["model"]

    # Generate future monthly horizon (1..10 years) cleanly regardless of weekly/monthly input
    freq = "MS"
    future_start = series["ds"].max() + pd.offsets.MonthBegin(1)
    future_dates = pd.date_range(future_start, periods=horizon_years * 12, freq=freq)
    all_dates = pd.Series(list(series["ds"]) + list(future_dates))
    fc, _ = _fit_prophet_or_fallback(series, all_dates, yearly=use_yearly)
    fc["yhat"] = fc["yhat"].clip(0.0, 100.0)
    fc["yhat_lower"] = fc["yhat_lower"].clip(0.0, 100.0)
    fc["yhat_upper"] = fc["yhat_upper"].clip(0.0, 100.0)
    fc = _dampen_long_horizon(fc, series["ds"].max())

    return fc[["ds", "yhat", "yhat_lower", "yhat_upper"]], float(p_mae), float(p_rmse), benchmarks


# ---------------- Score ----------------
def job_index() -> dict[str, float]:
    """Latest Adzuna count per course, scaled so the course with most openings = 100."""
    path = RAW / "job_counts.csv"
    if not path.exists():
        return {}
    latest = pd.read_csv(path).drop_duplicates("slug", keep="last").set_index("slug")["count"]
    return (latest / latest.max() * 100).round(1).to_dict() if latest.max() > 0 else {}


def verdict(priority: float, colleges: int) -> str:
    if colleges >= 50:
        return "Crowded: specialise"
    return "Launch now" if priority >= 80 else "Emerging: watch"


def score(course: dict[str, Any], fc: pd.DataFrame, last_actual: pd.Timestamp, jobs: float | None, colleges: int) -> dict[str, Any]:
    future = fc[fc["ds"] > last_actual]
    student = float(np.clip(future["yhat"].tail(12).mean(), 0, 100))
    gap = 100 - min(colleges, 100)
    parts = {"student": student, "job": jobs, "gap": gap}
    used = {k: v for k, v in parts.items() if v is not None}
    if len(used) < len(parts):
        log.warning("%s: missing %s, weights re-balanced", course["slug"], set(parts) - set(used))
    priority = sum(WEIGHTS[k] * v for k, v in used.items()) / sum(WEIGHTS[k] for k in used)
    return {
        "student_demand": round(student, 1),
        "job_demand": jobs,
        "colleges": colleges,
        "gap": gap,
        "priority": round(priority, 1),
        "verdict": verdict(priority, colleges),
    }


# ---------------- Store & Save ----------------
def save_course(
    course: dict[str, Any],
    monthly: pd.DataFrame,
    fc: pd.DataFrame,
    mae: float,
    rmse: float,
    benchmarks: dict[str, Any],
    clean_report: dict[str, Any],
    trend_meta: dict[str, Any],
) -> None:
    slug = course["slug"]
    fc.to_csv(PROCESSED / f"{slug}_forecast.csv", index=False)
    monthly.to_csv(PROCESSED / f"{slug}_actual.csv", index=False)
    meta = {
        "course": course["name"],
        "slug": slug,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "last_actual": str(monthly["ds"].max().date()),
        "generated": date.today().isoformat(),
        "cities": trend_meta.get("cities", {}),
        "data_source": trend_meta.get("source", "existing_csv"),
        "quality_score": clean_report.get("quality_score"),
        "benchmarks": benchmarks,
    }
    (PROCESSED / f"{slug}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main(
    use_adzuna: bool = True,
    refresh_trends: bool = True,
    force_trends: bool = False,
    horizon_years: int = 3,
) -> None:
    log.info("=== CourseSense ML pipeline started (horizon=%dy) ===", horizon_years)
    trend_info = collect_google_trends(COURSES, RAW, refresh=refresh_trends, force=force_trends)
    if use_adzuna:
        fetch_job_counts()

    colleges, jobs = ensure_college_counts(), job_index()
    rows, forecasts, cleaning_reports, all_benchmarks = [], [], {}, {}

    for c in COURSES:
        slug = c["slug"]
        try:
            path = RAW / c["csv"]
            if not path.exists():
                log.warning("%s: %s not found in data/raw/, skipped", slug, c["csv"])
                continue

            series, clean_report = clean_course_trends(path, c, COURSES)
            granularity = clean_report.get("granularity", "monthly")
            cleaning_reports[slug] = clean_report
            validate(series, granularity=granularity)

            fc, mae, rmse, benchmarks = forecast(series, horizon_years=horizon_years, granularity=granularity)
            all_benchmarks[slug] = benchmarks

            save_course(c, series, fc, mae, rmse, benchmarks, clean_report, trend_info.get(slug, {}))
            s = score(c, fc, series["ds"].max(), jobs.get(slug), int(colleges.get(slug, 0)))

            rows.append(
                {
                    "run_date": date.today().isoformat(),
                    "slug": slug,
                    "course": c["name"],
                    **s,
                    "mae": round(mae, 2),
                    "rmse": round(rmse, 2),
                    "quality_score": clean_report["quality_score"],
                }
            )
            forecasts.append(fc.assign(slug=slug, run_date=date.today().isoformat()))
            log.info(
                "%s: Quality %.1f | Best=%s | MAE %.1f RMSE %.1f | Priority %.1f (%s)",
                slug,
                clean_report["quality_score"],
                benchmarks["best_model"],
                mae,
                rmse,
                s["priority"],
                s["verdict"],
            )
        except Exception as exc:
            log.error("%s failed: %s", slug, exc)

    if not rows:
        log.error("No course finished. Nothing saved.")
        return

    scores = pd.DataFrame(rows).sort_values("priority", ascending=False)
    scores.to_csv(PROCESSED / "course_scores.csv", index=False)
    (PROCESSED / "cleaning_report.json").write_text(json.dumps(cleaning_reports, indent=2), encoding="utf-8")
    (PROCESSED / "model_benchmarks.json").write_text(json.dumps(all_benchmarks, indent=2), encoding="utf-8")

    with sqlite3.connect(DB) as con:
        existing_cols = {
            row[1]
            for row in con.execute("PRAGMA table_info(course_scores)").fetchall()
        }
        if existing_cols and "quality_score" not in existing_cols:
            con.execute("ALTER TABLE course_scores ADD COLUMN quality_score REAL")
        scores.to_sql("course_scores", con, if_exists="append", index=False)
        pd.concat(forecasts).to_sql("forecasts", con, if_exists="append", index=False)

    log.info("Saved %d course(s) to data/processed/ and %s", len(rows), DB.name)
    log.info("=== Pipeline finished ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-adzuna", action="store_true", help="skip the Adzuna job fetch")
    ap.add_argument("--no-trends", action="store_true", help="skip live Google Trends collection and clean local CSVs")
    ap.add_argument("--force-trends", action="store_true", help="force fresh Google Trends fetch even if CSV is <24h old")
    ap.add_argument("--horizon-years", type=int, default=3, help="forecast horizon in years (1 to 10)")
    args = ap.parse_args()
    main(
        use_adzuna=not args.no_adzuna,
        refresh_trends=not args.no_trends,
        force_trends=args.force_trends,
        horizon_years=args.horizon_years,
    )
