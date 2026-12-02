"""CourseSense local backend & static app server.

Serves the web prototype alongside data/processed/*, provides ML field-based
course discovery & 1-to-10 year forecasting endpoints, and protects internal
ML diagnostics and pipeline triggers behind an X-Admin-Token gate.
Run: python api.py
"""
from __future__ import annotations

import hmac
import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from degree_catalog import FIELD_LABELS, REFERENCE_SOURCES
from field_catalog import FIELDS, discover_courses_for_field
from ml_discovery import discover_courses_ml

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
HOST = "127.0.0.1"
PORT = int(os.getenv("PORT", "8000"))
ADMIN_KEY = os.getenv("COURSESENSE_ADMIN_KEY", "COURSESENSE-ADMIN")


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _is_valid_admin(token: str | None) -> bool:
    return bool(token) and hmac.compare_digest(token.strip(), ADMIN_KEY)


def _discover_payload(field: str, horizon_years: int, include_credit: bool) -> dict[str, Any]:
    courses = discover_courses_for_field(
        field=field,
        horizon_years=horizon_years,
        include_credit_based=include_credit,
    )
    return {
        "field": field,
        "horizon_years": max(1, min(25, int(horizon_years))),
        "include_credit_based": include_credit,
        "fields": FIELDS,
        "field_labels": FIELD_LABELS,
        "reference_sources": REFERENCE_SOURCES,
        "count": len(courses),
        "courses": courses,
    }


try:
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel
    import uvicorn

    class AdminAuthBody(BaseModel):
        passcode: str = ""

    app = FastAPI(title="CourseSense ML API", version="2.2")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "backend": "fastapi", "admin_protected": True}

    @app.get("/api/discover")
    def discover(
        field: str = "All Fields",
        horizon_years: int = 3,
        include_credit: bool = True,
    ) -> dict[str, Any]:
        return _discover_payload(field, horizon_years, include_credit)

    @app.get("/api/discover-ml")
    def discover_ml(
        field: str = "Tech",
        custom_focus: str = "",
        horizon_years: int = 3,
        include_credit: bool = True,
        fetch_live_trends: bool = True,
    ) -> dict[str, Any]:
        return discover_courses_ml(
            field=field,
            custom_focus=custom_focus,
            horizon_years=horizon_years,
            include_credit_based=include_credit,
            fetch_live_trends=fetch_live_trends,
        )

    @app.post("/api/admin/verify")
    def verify_admin(body: AdminAuthBody) -> dict[str, Any]:
        if not _is_valid_admin(body.passcode):
            raise HTTPException(status_code=401, detail="Invalid admin passcode")
        return {"ok": True}

    @app.get("/api/cleaning-report")
    def cleaning_report(x_admin_token: str | None = Header(default=None)) -> Any:
        if not _is_valid_admin(x_admin_token):
            raise HTTPException(status_code=401, detail="Admin authentication required")
        return _read_json(PROCESSED / "cleaning_report.json", {})

    @app.get("/api/benchmarks")
    def benchmarks(x_admin_token: str | None = Header(default=None)) -> Any:
        if not _is_valid_admin(x_admin_token):
            raise HTTPException(status_code=401, detail="Admin authentication required")
        return _read_json(PROCESSED / "model_benchmarks.json", {})

    @app.post("/api/run-pipeline")
    def run_pipeline(
        refresh_trends: bool = False,
        use_adzuna: bool = False,
        horizon_years: int = 3,
        x_admin_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if not _is_valid_admin(x_admin_token):
            raise HTTPException(status_code=401, detail="Admin authentication required")
        try:
            import pipeline

            pipeline.main(use_adzuna=use_adzuna, refresh_trends=refresh_trends, horizon_years=horizon_years)
            return {"status": "completed", "cleaning_report": _read_json(PROCESSED / "cleaning_report.json", {})}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    app.mount("/", StaticFiles(directory=str(ROOT), html=True), name="static")

    def serve() -> None:
        uvicorn.run(app, host=HOST, port=PORT)

except ImportError:
    class CourseSenseHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(ROOT), **kwargs)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/health":
                self._send_json(200, {"status": "ok", "backend": "stdlib_http", "admin_protected": True})
                return
            if parsed.path == "/api/discover":
                qs = parse_qs(parsed.query)
                field = qs.get("field", ["All Fields"])[0]
                horizon = int(qs.get("horizon_years", ["3"])[0])
                inc_cred = qs.get("include_credit", ["true"])[0].lower() != "false"
                self._send_json(200, _discover_payload(field, horizon, inc_cred))
                return
            if parsed.path == "/api/discover-ml":
                qs = parse_qs(parsed.query)
                field = qs.get("field", ["Tech"])[0]
                focus = qs.get("custom_focus", [""])[0]
                horizon = int(qs.get("horizon_years", ["3"])[0])
                inc_cred = qs.get("include_credit", ["true"])[0].lower() != "false"
                live_tr = qs.get("fetch_live_trends", ["true"])[0].lower() != "false"
                self._send_json(200, discover_courses_ml(field, focus, horizon, inc_cred, live_tr))
                return
            if parsed.path in ("/api/cleaning-report", "/api/benchmarks"):
                if not _is_valid_admin(self.headers.get("X-Admin-Token")):
                    self._send_json(401, {"detail": "Admin authentication required"})
                    return
                target = "cleaning_report.json" if "cleaning-report" in parsed.path else "model_benchmarks.json"
                self._send_json(200, _read_json(PROCESSED / target, {}))
                return
            super().do_GET()

        def do_POST(self) -> None:
            if self.path == "/api/admin/verify":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    data = {}
                if _is_valid_admin(data.get("passcode")):
                    self._send_json(200, {"ok": True})
                else:
                    self._send_json(401, {"detail": "Invalid admin passcode"})
                return
            if self.path.startswith("/api/run-pipeline"):
                if not _is_valid_admin(self.headers.get("X-Admin-Token")):
                    self._send_json(401, {"detail": "Admin authentication required"})
                    return
                try:
                    import pipeline

                    pipeline.main(use_adzuna=False, refresh_trends=False)
                    self._send_json(200, {"status": "completed"})
                except Exception as exc:
                    self._send_json(500, {"detail": str(exc)})
                return
            self._send_json(404, {"detail": "Not found"})

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def serve() -> None:
        server = ThreadingHTTPServer((HOST, PORT), CourseSenseHandler)
        print(f"CourseSense serving at http://{HOST}:{PORT} (stdlib mode)")
        server.serve_forever()


if __name__ == "__main__":
    serve()
