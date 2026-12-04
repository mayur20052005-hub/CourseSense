"""Field-based ML course discovery and 1-to-10 year demand forecasting catalog.

The catalog is built from genuine national and foreign university degree programs
(see degree_catalog.py). Standalone tool tags and location-only SEO phrases are
never valid entries: every course is a real degree pathway that a student can
apply to after Class 12 or after a bachelor's degree.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from degree_catalog import DEGREE_PROGRAMS, FIELD_LABELS, FIELDS, history_relative_shape

__all__ = [
    "FIELDS",
    "FIELD_LABELS",
    "COURSE_CATALOG",
    "project_horizon",
    "discover_courses_for_field",
]


def _trend_label(momentum: float, colleges: int) -> str:
    if colleges >= 150:
        return "Crowded: Specialise"
    if momentum >= 90:
        return "Surging: Priority Launch"
    if momentum >= 80:
        return "High growth: Add"
    if momentum >= 72:
        return "Steady expansion"
    return "Stable / Review"


def _history(base: float, momentum: float, slug: str, kind: str) -> list[float]:
    """Build a varied 2021-2026 adoption history ending near the base value.

    Instead of applying the same exponential to every degree, each program gets
    a deterministic shape (plateau, late surge, mid-period dip, or wave) based on
    its slug. Student and job-market series use different shapes so the two lines
    can cross, as they do in real search data.
    """
    shape = history_relative_shape(slug, kind, momentum)
    return [round(float(np.clip(base * rel, 5.0, 96.0)), 1) for rel in shape]


def _build_catalog() -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for program in DEGREE_PROGRAMS:
        momentum = float(program["intl_momentum"])
        student_history = _history(
            float(program["student_base"]), momentum, str(program["slug"]), "student"
        )
        job_history = _history(
            float(program["job_base"]),
            momentum * 0.94 + 3.0,
            str(program["slug"]),
            "job",
        )
        cap = min(99.0, max(78.0, max(program["student_base"], program["job_base"]) + 20.0))
        catalog.append(
            {
                "slug": program["slug"],
                "field": program["field"],
                "short": program["short"],
                "name": program["name"],
                "degree_level": program["degree_level"],
                "keyword": program["keywords"][0],
                "course_type": program["course_type"],
                "credit_model": program["credit_model"],
                "national_ref": program["national_ref"],
                "foreign_ref": program["foreign_ref"],
                "international_ref": (
                    f"National: {program['national_ref']} | Foreign: {program['foreign_ref']}"
                ),
                "trend_label": _trend_label(momentum, int(program["colleges"])),
                "student_history": student_history,
                "job_history": job_history,
                "growth_rate": round(0.14 + (momentum / 100.0) * 0.20, 2),
                "saturation_cap": round(cap, 1),
                "colleges": int(program["colleges"]),
                "specs": list(program["specs"]),
                "cities": dict(program["cities"]),
            }
        )
    return catalog


COURSE_CATALOG: list[dict[str, Any]] = _build_catalog()


def project_horizon(history: list[float], growth_rate: float, cap: float, horizon_years: int) -> list[float]:
    """Project demand across `horizon_years` (1..10) using logistic saturation damping."""
    cur = float(history[-1])
    out: list[float] = []
    for _yr in range(1, horizon_years + 1):
        if growth_rate >= 0:
            headroom = max(0.0, cap - cur)
            step = headroom * (1.0 - np.exp(-growth_rate * 0.65))
            cur = min(float(cap), cur + step)
        else:
            floor = 32.0
            cur = max(floor, cur + (cur - floor) * growth_rate * 0.45)
        out.append(round(cur, 1))
    return out


def discover_courses_for_field(
    field: str = "All Fields",
    horizon_years: int = 3,
    include_credit_based: bool = True,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Score and rank genuine national + foreign university degree programs for a field."""
    horizon_years = max(1, min(25, int(horizon_years)))
    w = weights or {"student": 0.4, "job": 0.4, "gap": 0.2}
    w_sum = max(1e-6, w["student"] + w["job"] + w["gap"])

    results: list[dict[str, Any]] = []
    for item in COURSE_CATALOG:
        if field != "All Fields" and item["field"].lower() != field.lower():
            continue
        if not include_credit_based and (
            "credit" in item["course_type"].lower()
            or "international" in item["course_type"].lower()
        ):
            continue

        s_proj = project_horizon(item["student_history"], item["growth_rate"], item["saturation_cap"], horizon_years)
        j_proj = project_horizon(item["job_history"], item["growth_rate"] * 0.95, item["saturation_cap"], horizon_years)

        sd_end = s_proj[-1]
        jd_end = j_proj[-1]
        gap = 100 - min(int(item["colleges"]), 100)
        priority = round(
            min(99.0, (w["student"] * sd_end + w["job"] * jd_end + w["gap"] * gap) / w_sum),
            1,
        )
        verdict = "Crowded: specialise" if item["colleges"] >= 50 else ("Launch now" if priority >= 80 else "Emerging: watch")

        results.append(
            {
                **item,
                "horizon_years": horizon_years,
                "student_projected": s_proj,
                "job_projected": j_proj,
                "student_demand": sd_end,
                "job_demand": jd_end,
                "gap": gap,
                "priority": priority,
                "verdict": verdict,
            }
        )

    results.sort(key=lambda r: r["priority"], reverse=True)
    return results
