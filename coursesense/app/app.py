from pathlib import Path
import plotly.graph_objects as go
import streamlit as st
from data import load_courses, future_part, summary

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / 'data' / 'processed'
NAVY, TEAL, AMBER, GREY = '#0B2545', '#13A89E', '#E8A317', '#5B6B7C'
PALETTE = [TEAL, NAVY, AMBER, '#D64545', '#6C5CE7']

st.set_page_config(page_title='CourseSense', layout='wide')
st.markdown(f"""<style>
h1, h2, h3 {{ color: {NAVY}; }}
[data-testid="stMetricValue"] {{ color: {NAVY}; }}
</style>""", unsafe_allow_html=True)


@st.cache_data(ttl=60)
def get_courses():
    return load_courses(PROCESSED)


courses = get_courses()
st.title('CourseSense')
st.caption('Which courses will students want next? Search interest from Google Trends (0 to 100), forecast with Prophet.')

if not courses:
    st.info('No forecasts found yet. Run Main.py first so it creates files in data/processed/.')
    st.stop()


def add_course_traces(fig, course, color, months, show_band=True):
    act, last = course['actual'], course['last_actual']
    name = course['name']
    if act is not None:
        fig.add_trace(go.Scatter(x=act['ds'], y=act['y'], mode='lines', name=f'{name} (actual)',
                                 line=dict(color=color, width=3), legendgroup=name))
    fut = future_part(course, months)
    if len(fut):
        x = list(fut['ds']); y = list(fut['yhat'])
        if act is not None:                      # join the dashed line to the last real point
            x = [act['ds'].iloc[-1]] + x
            y = [float(act['y'].iloc[-1])] + y
        if show_band:
            fig.add_trace(go.Scatter(x=list(fut['ds']) + list(fut['ds'])[::-1],
                                     y=list(fut['yhat_upper']) + list(fut['yhat_lower'])[::-1],
                                     fill='toself', fillcolor='rgba(19,168,158,0.15)',
                                     line=dict(width=0), hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name=f'{name} (forecast)',
                                 line=dict(color=color, width=3, dash='dash'), legendgroup=name))
    return fut


def style(fig, last, end):
    if last is not None and end is not None:
        fig.add_vrect(x0=last, x1=end, fillcolor='#F1F5F9', opacity=0.8, layer='below', line_width=0,
                      annotation_text='Forecast', annotation_position='top left')
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor='white',
                      legend=dict(orientation='h', y=-0.15), hovermode='x unified')
    fig.update_yaxes(rangemode='tozero', title='Interest (0 to 100)', gridcolor='#E1E8EF')
    fig.update_xaxes(gridcolor='#E1E8EF')
    return fig


slugs = list(courses)
st.sidebar.header('Settings')
slug = st.sidebar.selectbox('Course', slugs, format_func=lambda s: courses[s]['name'])
max_months = int(max(len(future_part(c, 999)) for c in courses.values()))
months = st.sidebar.slider('Months ahead', 6, max(6, max_months), min(24, max(6, max_months)), step=6)

tabs = st.tabs(['Forecast', 'Compare courses', 'Data'])

with tabs[0]:
    c = courses[slug]
    s = summary(c, months)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Latest interest', f"{s['latest']:.0f}" if s['latest'] is not None else 'n/a')
    k2.metric(f"Forecast for {s['end_date']:%b %Y}" if s['end_date'] is not None else 'Forecast',
              f"{s['end']:.0f}" if s['end'] is not None else 'n/a',
              f"{s['change']:+.0f} points" if s['change'] is not None else None)
    k3.metric('MAE', f"{s['mae']:.1f}" if s['mae'] is not None else 'n/a')
    k4.metric('RMSE', f"{s['rmse']:.1f}" if s['rmse'] is not None else 'n/a')
    fig = go.Figure()
    fut = add_course_traces(fig, c, TEAL, months)
    st.plotly_chart(style(fig, c['last_actual'], fut['ds'].max() if len(fut) else None), use_container_width=True)
    st.caption('MAE and RMSE show how far off the model was, in interest points, on the last 12 months it had not seen. Lower is better.')

with tabs[1]:
    if len(slugs) < 2:
        st.info('Add a second course (run Main.py with another CSV) to compare courses here.')
    else:
        fig = go.Figure()
        end = None
        for i, sl in enumerate(slugs):
            fut = add_course_traces(fig, courses[sl], PALETTE[i % len(PALETTE)], months, show_band=False)
            end = fut['ds'].max() if len(fut) else end
        last = max(c['last_actual'] for c in courses.values() if c['last_actual'] is not None)
        st.plotly_chart(style(fig, last, end), use_container_width=True)

with tabs[2]:
    c = courses[slug]
    fut = future_part(c, months).rename(columns={'ds': 'Month', 'yhat': 'Forecast',
                                                 'yhat_lower': 'Low', 'yhat_upper': 'High'}).round(1)
    st.dataframe(fut, use_container_width=True, hide_index=True)
    st.download_button('Download forecast as CSV', fut.to_csv(index=False), file_name=f'{slug}_forecast.csv')
