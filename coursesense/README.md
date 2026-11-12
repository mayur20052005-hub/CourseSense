# CourseSense

AI-driven course demand forecasting for higher education (prototype).

## Folder structure

```
coursesense/
  data/
    raw/          Original downloads (Google Trends CSVs, enrollment files). Never edit these.
    processed/    Cleaned tables and model outputs created by the notebooks.
  notebooks/
    01_trends_forecast.ipynb   Start here: clean Google Trends data and forecast with Prophet.
  app/            Streamlit dashboard (built later, after the first forecast works).
  requirements.txt       Libraries for the first notebook
  requirements-app.txt   Extra libraries for the dashboard (install later)
  README.md
```

## Setup

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt     # just what the first notebook needs
# later, when you build the dashboard: pip install -r requirements-app.txt
# then open the notebook in VS Code (Jupyter extension) or Google Colab
```

If Prophet fails to install on your machine, run the notebook in Google Colab instead
(upload the notebook and your CSV; `pip install prophet` is usually quick there).

## Step 1: get the Google Trends file

1. Go to trends.google.com and search your first course keyword.
2. Set region = India (or Maharashtra), time = past 5 years, category = Education.
3. Click the download icon on "Interest over time".
4. Save the file in `data/raw/` and rename it, for example `cybersecurity_trends.csv`.

Use the same region, time range and category for every course so the data stays comparable.

## Step 2: run the notebook

Open `notebooks/01_trends_forecast.ipynb`. It starts with `USE_DEMO_DATA = True` so you can see
it work before you have a file. Set it to `False` and set `TRENDS_CSV` to your file name, then
run all cells. You will get a cleaned monthly series, an error score (MAE and RMSE), a forecast
chart, and a forecast file in `data/processed/`.

## What comes next

1. Repeat the notebook for your other two courses.
2. Find the enrollment dataset (AISHE or AICTE) and add it to `data/raw/`.
3. Add job-market data and the college counts.
4. Build the Streamlit dashboard in `app/`.
