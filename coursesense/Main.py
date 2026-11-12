import json
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                # save charts as images instead of opening windows
import matplotlib.pyplot as plt
from prophet import Prophet

# ---------- Settings ----------
# One line per course: (csv file inside data/raw/, course name, short name used for output files)
# Courses whose CSV file is not found are skipped, so you can add them one by one.
COURSES = [
    ('cybersecurity.csv', 'Cybersecurity, digital forensics and AI Security', 'cybersecurity'),
    ('climate_tech.csv', 'Climate Technology, Energy Storage and Carbon Managements', 'climate_tech'),
    ('quantum.csv', 'Quantum Computing, Quantum information and Cryptography', 'quantum'),
]
DROP_CURRENT_MONTH = True            # the current month is incomplete, so leave it out
HOLDOUT_MONTHS = 12                  # last 12 months are hidden from the model to test it
FORECAST_MONTHS = 36                 # how far ahead to predict

ROOT = Path(__file__).resolve().parent      # Main.py sits in the coursesense folder
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
PROCESSED.mkdir(parents=True, exist_ok=True)


def load_trends_csv(path):
    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    start = next(i for i, l in enumerate(lines)
                 if l.split(',')[0].strip('"').lower() in ('week', 'month', 'day', 'time'))
    df = pd.read_csv(path, skiprows=start, encoding='utf-8-sig')
    df = df.iloc[:, :2]
    df.columns = ['ds', 'y']
    df['ds'] = pd.to_datetime(df['ds'])
    df['y'] = pd.to_numeric(df['y'].astype(str).str.replace('<1', '0.5'), errors='coerce')
    return df.dropna().sort_values('ds').reset_index(drop=True)


def make_model():
    return Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)


def run_course(csv_name, course, slug):
    raw = load_trends_csv(RAW / csv_name)
    monthly = raw.set_index('ds')['y'].resample('MS').mean().reset_index()
    if DROP_CURRENT_MONTH:
        this_month = pd.Timestamp.today().to_period('M').to_timestamp()
        monthly = monthly[monthly['ds'] < this_month].reset_index(drop=True)
    print(f'{course}: {len(monthly)} months, {monthly["ds"].min().date()} to {monthly["ds"].max().date()}')

    # test on data the model has not seen
    train, test = monthly.iloc[:-HOLDOUT_MONTHS], monthly.iloc[-HOLDOUT_MONTHS:]
    pred = make_model().fit(train).predict(test[['ds']])
    mae = float(np.mean(np.abs(test['y'].values - pred['yhat'].values)))
    rmse = float(np.sqrt(np.mean((test['y'].values - pred['yhat'].values) ** 2)))
    print(f'  MAE {mae:.2f}  RMSE {rmse:.2f}')

    # forecast with all the data
    final = make_model().fit(monthly)
    future = final.make_future_dataframe(periods=FORECAST_MONTHS, freq='MS')
    fc = final.predict(future)[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]

    fc.to_csv(PROCESSED / f'{slug}_forecast.csv', index=False)
    monthly.to_csv(PROCESSED / f'{slug}_actual.csv', index=False)
    meta = {'course': course, 'slug': slug, 'mae': round(mae, 2), 'rmse': round(rmse, 2),
            'last_actual': str(monthly['ds'].max().date()), 'generated': str(date.today())}
    (PROCESSED / f'{slug}_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly['ds'], monthly['y'], color='#0B2545', label='Actual')
    fut = fc[fc['ds'] > monthly['ds'].max()]
    ax.plot(fut['ds'], fut['yhat'], color='#13A89E', linestyle='--', label='Forecast')
    ax.fill_between(fut['ds'], fut['yhat_lower'], fut['yhat_upper'], color='#13A89E', alpha=0.15)
    ax.set_title(f'{course}: demand forecast'); ax.set_ylabel('Interest (0-100)'); ax.legend()
    fig.tight_layout(); fig.savefig(PROCESSED / f'{slug}_forecast.png', dpi=150); plt.close(fig)
    print('  saved files for', slug)


for csv_name, course, slug in COURSES:
    if not (RAW / csv_name).exists():
        print(f'Skipped {course}: {csv_name} not found in data/raw/')
        continue
    run_course(csv_name, course, slug)
