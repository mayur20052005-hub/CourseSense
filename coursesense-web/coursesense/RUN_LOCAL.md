# Run CourseSense on another computer

You only need Python to run the full app locally. The catalog and processed data are already
committed in `data/`, so no rebuild is required.

## 1. Copy the project
Copy the whole `coursesense` folder (USB, OneDrive, Git, ZIP). Do **not** copy `.venv/` or
`__pycache__/`; they are machine-specific. On the new computer the folder should contain
`api.py`, `index.html`, `degree_catalog.py`, `data/`, etc.

## 2. Install Python
Install 64-bit Python 3.11 or 3.12 from https://www.python.org/downloads/.
On Windows, tick **Add python.exe to PATH** during install.

Check it works:
```powershell
python --version
```
If `python` is not recognised, use `py -3.11` in the commands below.

## 3. Create an environment and install dependencies
Open PowerShell in the project folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-app.txt
```

If PowerShell blocks activation, run this once in the same window and retry:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-app.txt
```

## 4. Start the app
```powershell
python api.py
```

Open http://127.0.0.1:8000 in the browser. The full app, live catalog filtering and
`/api/discover` / `/api/discover-ml` endpoints are available.

Stop the server with `Ctrl+C`.

## Variants

**Static only (no Python backend)**
```powershell
python -m http.server 8000
```
Then open http://127.0.0.1:8000. The 53-program catalog and forecasts load, but the live ML
discovery endpoint is unavailable, so field changes filter the catalog locally.

**Open directly by double-clicking `index.html`**
Works for the static catalog, but browsers may block loading `data/processed/` files from
`file://`. Use the local server above when you want the live pipeline data.

**Access from a phone or another PC on the same Wi-Fi**
Edit `HOST = "127.0.0.1"` to `HOST = "0.0.0.0"` in `api.py`, restart, then open
`http://YOUR-PC-IP:8000`. Allow Python through the firewall when Windows asks.

**Different port**
```powershell
$env:PORT = "8001"
python api.py
```

## Rebuilding data (optional)
Only needed after editing programs or adding new Google Trends CSVs:
```powershell
pip install -r requirements-pipeline.txt
python build_degree_catalog.py
python pipeline.py
```

## Useful environment variables
| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | Web server port |
| `COURSESENSE_ADMIN_KEY` | `COURSESENSE-ADMIN` | Admin passcode |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | unset | Live India job counts |
| `SERPAPI_KEY` | unset | Optional Google Trends fallback |
