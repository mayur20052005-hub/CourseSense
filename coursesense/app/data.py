"""Loads the files that Main.py saves in data/processed/. No Streamlit code here."""
import json
from pathlib import Path
import pandas as pd


def load_courses(processed_dir):
    courses = {}
    for f in sorted(Path(processed_dir).glob('*_forecast.csv')):
        slug = f.name[:-len('_forecast.csv')]
        fc = pd.read_csv(f, parse_dates=['ds'])
        ap = Path(processed_dir) / f'{slug}_actual.csv'
        actual = pd.read_csv(ap, parse_dates=['ds']) if ap.exists() else None
        mp = Path(processed_dir) / f'{slug}_meta.json'
        meta = json.loads(mp.read_text(encoding='utf-8')) if mp.exists() else {}
        last_actual = pd.Timestamp(meta['last_actual']) if 'last_actual' in meta else (
            actual['ds'].max() if actual is not None else None)
        courses[slug] = {'name': meta.get('course', slug.replace('_', ' ').title()),
                         'forecast': fc, 'actual': actual, 'meta': meta, 'last_actual': last_actual}
    return courses


def future_part(course, months):
    """Forecast rows after the last real data point, limited to the next `months` months."""
    fc, last = course['forecast'], course['last_actual']
    fut = fc[fc['ds'] > last] if last is not None else fc
    return fut.head(months).reset_index(drop=True)


def summary(course, months):
    fut = future_part(course, months)
    act = course['actual']
    latest = float(act['y'].iloc[-1]) if act is not None and len(act) else None
    end = float(fut['yhat'].iloc[-1]) if len(fut) else None
    change = (end - latest) if latest is not None and end is not None else None
    pct = (change / latest * 100) if change is not None and latest else None
    return {'latest': latest, 'end': end, 'end_date': fut['ds'].iloc[-1] if len(fut) else None,
            'change': change, 'pct': pct,
            'mae': course['meta'].get('mae'), 'rmse': course['meta'].get('rmse')}
