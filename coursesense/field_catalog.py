"""Field-based ML course discovery & 1-to-10 year demand forecasting catalog.

Covers formal degree/PG programs AND international / unofficial credit-based courses
(Coursera, edX/MITx MicroMasters, NPTEL/SWAYAM, AICTE NEP-2020 credit-transfer tracks)
across Tech, Engineering, Business, and Interdisciplinary domains.
"""
from __future__ import annotations

from typing import Any

import numpy as np

FIELDS = ["All Fields", "Tech", "Engineering", "Business", "Interdisciplinary"]

COURSE_CATALOG: list[dict[str, Any]] = [
    # ---- TECH ----
    {
        "slug": "genai_mlops",
        "field": "Tech",
        "short": "Generative AI & MLOps",
        "name": "Generative AI Systems, LLMOps and Agentic Engineering",
        "keyword": "generative ai",
        "course_type": "Credit-Based Micro-Credential",
        "credit_model": "16 NEP / Industry Credits (Modular)",
        "international_ref": "Stanford Online / DeepLearning.AI & Coursera Credit Track",
        "trend_label": "Surging: Priority Launch",
        "student_history": [12, 18, 34, 58, 76, 88],  # 2021..2026
        "job_history": [10, 16, 30, 54, 72, 86],
        "growth_rate": 0.34,
        "saturation_cap": 99,
        "colleges": 7,
        "specs": ["Enterprise RAG & Agents", "LLMOps & Model Evals", "Edge Inference Optimization"],
        "cities": {"Pune": 94, "Mumbai": 91, "Nagpur": 64, "Nashik": 56, "Chhatrapati Sambhajinagar": 46, "Kolhapur": 41},
    },
    {
        "slug": "data_analytics",
        "field": "Tech",
        "short": "Data Analytics & AI",
        "name": "Data Analytics, Applied AI and Business Intelligence",
        "keyword": "data analytics",
        "course_type": "Degree / PG Track",
        "credit_model": "Full PG / Minor + 20 AICTE Credits",
        "international_ref": "Georgia Tech OMSCS / MITx MicroMasters in Statistics & Data Science",
        "trend_label": "High growth: Add",
        "student_history": [44, 51, 58, 66, 74, 80],
        "job_history": [48, 56, 64, 71, 78, 84],
        "growth_rate": 0.24,
        "saturation_cap": 96,
        "colleges": 18,
        "specs": ["Applied GenAI Systems", "Decision Analytics", "MLOps & Data Engineering"],
        "cities": {"Pune": 92, "Mumbai": 89, "Nagpur": 62, "Nashik": 53, "Chhatrapati Sambhajinagar": 45, "Kolhapur": 40},
    },
    {
        "slug": "cybersecurity",
        "field": "Tech",
        "short": "Cybersecurity & AI Sec",
        "name": "Cybersecurity, Digital Forensics and AI Security",
        "keyword": "cyber security",
        "course_type": "Degree / PG Track",
        "credit_model": "Degree + ISC2 / CompTIA Credit Mapping",
        "international_ref": "CMU / SANS / EC-Council International Benchmarks",
        "trend_label": "Crowded: Specialise",
        "student_history": [38, 45, 53, 61, 69, 77],
        "job_history": [42, 50, 58, 66, 74, 82],
        "growth_rate": 0.22,
        "saturation_cap": 95,
        "colleges": 85,
        "specs": ["AI Threat Forensics", "Cloud Zero-Trust Ops", "OT & FinTech Security"],
        "cities": {"Mumbai": 90, "Pune": 84, "Nagpur": 58, "Nashik": 49, "Chhatrapati Sambhajinagar": 44, "Kolhapur": 38},
    },
    {
        "slug": "cloud_finops",
        "field": "Tech",
        "short": "Cloud Native & Platform Eng",
        "name": "Cloud Architecture, Kubernetes Platform Engineering and FinOps",
        "keyword": "cloud computing",
        "course_type": "Credit-Based Micro-Credential",
        "credit_model": "12 NEP / AWS-CNCF Skill Credits",
        "international_ref": "Linux Foundation / AWS Academy International Credit Certificate",
        "trend_label": "Steady expansion",
        "student_history": [46, 52, 57, 63, 68, 72],
        "job_history": [50, 57, 62, 68, 73, 78],
        "growth_rate": 0.16,
        "saturation_cap": 90,
        "colleges": 24,
        "specs": ["Multi-Cloud SRE", "Kubernetes Security", "AI Infrastructure FinOps"],
        "cities": {"Pune": 90, "Mumbai": 87, "Nagpur": 55, "Nashik": 48, "Chhatrapati Sambhajinagar": 42, "Kolhapur": 36},
    },
    {
        "slug": "quantum",
        "field": "Tech",
        "short": "Quantum & Post-Quantum",
        "name": "Quantum Computing, Quantum Information and Post-Quantum Cryptography",
        "keyword": "quantum computing",
        "course_type": "International Dual-Credit",
        "credit_model": "14 International Dual-Credit / NPTEL Honors",
        "international_ref": "ETH Zurich / IBM Quantum / MITx Quantum Track",
        "trend_label": "Long-horizon breakout (5–10y)",
        "student_history": [8, 11, 15, 20, 27, 35],
        "job_history": [5, 8, 12, 17, 24, 32],
        "growth_rate": 0.28,
        "saturation_cap": 88,
        "colleges": 6,
        "specs": ["Post-Quantum Cryptography", "Quantum Algorithms Lab", "Qiskit Simulation Minor"],
        "cities": {"Pune": 70, "Mumbai": 66, "Nagpur": 35, "Nashik": 28, "Chhatrapati Sambhajinagar": 22, "Kolhapur": 19},
    },
    # ---- ENGINEERING ----
    {
        "slug": "climate_tech",
        "field": "Engineering",
        "short": "Climate Tech & Energy",
        "name": "Climate Technology, Energy Storage and Carbon Management",
        "keyword": "energy storage",
        "course_type": "Degree / PG Track",
        "credit_model": "Full PG / 18 NEP Green Credits",
        "international_ref": "Imperial College London / TU Delft Energy Transition Track",
        "trend_label": "High growth: Add",
        "student_history": [20, 27, 36, 47, 60, 71],
        "job_history": [15, 22, 31, 42, 55, 68],
        "growth_rate": 0.30,
        "saturation_cap": 98,
        "colleges": 3,
        "specs": ["Battery & Grid Storage", "Carbon Accounting ESG", "Solar Microgrid Engineering"],
        "cities": {"Pune": 88, "Mumbai": 82, "Nagpur": 61, "Nashik": 54, "Chhatrapati Sambhajinagar": 47, "Kolhapur": 41},
    },
    {
        "slug": "semiconductor_vlsi",
        "field": "Engineering",
        "short": "Semiconductor & VLSI",
        "name": "Semiconductor Fabrication, Chiplet Architecture and VLSI Verification",
        "keyword": "vlsi design",
        "course_type": "International Dual-Credit",
        "credit_model": "18 AICTE India Semiconductor Mission Credits",
        "international_ref": "Arizona State / Purdue / IMEC Microelectronics Curriculum",
        "trend_label": "Surging: Strategic Gap",
        "student_history": [22, 28, 36, 46, 58, 69],
        "job_history": [25, 32, 42, 54, 67, 79],
        "growth_rate": 0.29,
        "saturation_cap": 97,
        "colleges": 9,
        "specs": ["RTL & UVM Verification", "Chiplet Packaging", "AI Accelerator Silicon"],
        "cities": {"Pune": 91, "Mumbai": 78, "Nagpur": 58, "Nashik": 52, "Chhatrapati Sambhajinagar": 49, "Kolhapur": 39},
    },
    {
        "slug": "ev_mobility",
        "field": "Engineering",
        "short": "EV Powertrain & BMS",
        "name": "Electric Vehicles, Battery Management Systems and Autonomous Mobility",
        "keyword": "electric vehicle engineering",
        "course_type": "Credit-Based Micro-Credential",
        "credit_model": "15 NEP / SAE Auto-Tech Credits",
        "international_ref": "TU Munich / Udacity Self-Driving & Bosch EV Track",
        "trend_label": "High growth: Industrial Hub",
        "student_history": [24, 33, 43, 53, 62, 70],
        "job_history": [28, 37, 48, 59, 68, 77],
        "growth_rate": 0.25,
        "saturation_cap": 94,
        "colleges": 14,
        "specs": ["Lithium-Ion BMS", "Power Electronics", "ADAS Sensor Fusion"],
        "cities": {"Pune": 95, "Chhatrapati Sambhajinagar": 76, "Nashik": 68, "Mumbai": 64, "Nagpur": 54, "Kolhapur": 52},
    },
    {
        "slug": "robotics_mechatronics",
        "field": "Engineering",
        "short": "Robotics & Smart Mfg",
        "name": "Autonomous Robotics, Cobots and Industry 5.0 Mechatronics",
        "keyword": "robotics engineering",
        "course_type": "Credit-Based Micro-Credential",
        "credit_model": "16 ROS2 / Siemens Mechatronics Credits",
        "international_ref": "ETH Zurich / UPenn Robotics MicroMasters (edX)",
        "trend_label": "Strong 5–10y trajectory",
        "student_history": [28, 32, 38, 45, 53, 61],
        "job_history": [26, 31, 38, 46, 56, 66],
        "growth_rate": 0.24,
        "saturation_cap": 93,
        "colleges": 16,
        "specs": ["ROS2 & Embodied AI", "Digital Twin Factories", "Precision Actuation"],
        "cities": {"Pune": 90, "Mumbai": 77, "Nashik": 62, "Chhatrapati Sambhajinagar": 58, "Nagpur": 49, "Kolhapur": 45},
    },
    # ---- BUSINESS ----
    {
        "slug": "fintech_quant",
        "field": "Business",
        "short": "FinTech & Algo Finance",
        "name": "FinTech, Digital Payments Architecture and Quantitative Risk Analytics",
        "keyword": "fintech",
        "course_type": "Credit-Based Micro-Credential",
        "credit_model": "14 CFA / Wharton Online FinTech Credits",
        "international_ref": "Wharton FinTech / NUS Asian Institute of Digital Finance",
        "trend_label": "High growth: Mumbai BFSI Hub",
        "student_history": [30, 36, 42, 49, 57, 65],
        "job_history": [35, 42, 50, 58, 66, 75],
        "growth_rate": 0.23,
        "saturation_cap": 92,
        "colleges": 12,
        "specs": ["UPI & RegTech Systems", "Credit Risk ML", "Algorithmic Treasury"],
        "cities": {"Mumbai": 96, "Pune": 84, "Nagpur": 52, "Nashik": 46, "Chhatrapati Sambhajinagar": 39, "Kolhapur": 35},
    },
    {
        "slug": "digital_marketing",
        "field": "Business",
        "short": "Digital Marketing & MarTech",
        "name": "Digital Marketing, Growth Analytics and E-Commerce",
        "keyword": "digital marketing",
        "course_type": "Degree / PG Track",
        "credit_model": "12 Google/Meta + MBA Elective Credits",
        "international_ref": "Kellogg / Columbia Digital Marketing Micro-Program",
        "trend_label": "Stable / Review",
        "student_history": [68, 72, 74, 71, 67, 64],
        "job_history": [60, 64, 67, 66, 64, 62],
        "growth_rate": -0.06,
        "saturation_cap": 78,
        "colleges": 42,
        "specs": ["MarTech & Attribution", "B2B Revenue Analytics", "AI Content Automation"],
        "cities": {"Mumbai": 88, "Pune": 82, "Nagpur": 64, "Nashik": 58, "Chhatrapati Sambhajinagar": 48, "Kolhapur": 43},
    },
    # ---- INTERDISCIPLINARY ----
    {
        "slug": "bioinformatics_ai",
        "field": "Interdisciplinary",
        "short": "Bioinformatics & Health AI",
        "name": "Computational Biology, Genomics and Clinical AI Informatics",
        "keyword": "bioinformatics",
        "course_type": "International Dual-Credit",
        "credit_model": "16 HarvardX / UCSD Bioinformatics Credits",
        "international_ref": "UC San Diego / HarvardX Genomic Data Science Track",
        "trend_label": "Emerging 5–10y growth",
        "student_history": [18, 22, 28, 35, 44, 53],
        "job_history": [16, 21, 27, 35, 45, 56],
        "growth_rate": 0.27,
        "saturation_cap": 91,
        "colleges": 5,
        "specs": ["AlphaFold & Drug Discovery", "Clinical NLP Pipelines", "Genomic Data Engineering"],
        "cities": {"Pune": 86, "Mumbai": 83, "Nagpur": 54, "Nashik": 42, "Chhatrapati Sambhajinagar": 38, "Kolhapur": 33},
    },
]


def project_horizon(history: list[float], growth_rate: float, cap: float, horizon_years: int) -> list[float]:
    """Project demand across `horizon_years` (1..10) using logistic saturation damping."""
    cur = float(history[-1])
    out: list[float] = []
    for yr in range(1, horizon_years + 1):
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
    """Score and rank trending formal + international credit-based courses for a chosen field & horizon."""
    horizon_years = max(1, min(25, int(horizon_years)))
    w = weights or {"student": 0.4, "job": 0.4, "gap": 0.2}
    w_sum = max(1e-6, w["student"] + w["job"] + w["gap"])

    results: list[dict[str, Any]] = []
    for item in COURSE_CATALOG:
        if field != "All Fields" and item["field"].lower() != field.lower():
            continue
        if not include_credit_based and item["course_type"] != "Degree / PG Track":
            continue

        s_proj = project_horizon(item["student_history"], item["growth_rate"], item["saturation_cap"], horizon_years)
        j_proj = project_horizon(item["job_history"], item["growth_rate"] * 0.95, item["saturation_cap"], horizon_years)

        sd_end = s_proj[-1]
        jd_end = j_proj[-1]
        gap = 100 - min(int(item["colleges"]), 100)
        credit_bonus = 3.0 if item["course_type"] != "Degree / PG Track" else 0.0
        priority = round(
            min(99.0, (w["student"] * sd_end + w["job"] * jd_end + w["gap"] * gap) / w_sum + credit_bonus),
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
