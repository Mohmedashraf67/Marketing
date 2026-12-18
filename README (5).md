# Marketing Analytics Dashboard

A Streamlit app for marketing campaign performance, built from a campaign export.

## What it does

You upload a CSV with campaign, channel, country and device columns. The app checks the required columns are there, then splits the analysis into three views:

- **Overview**: spend, reach and results at a glance
- **Traffic Sources**: where the traffic comes from and how each source performs
- **Campaign Performance**: campaigns compared side by side, including email campaign performance and its trend over time

## Running it

```
pip install -r requirements.txt
streamlit run marketing.py
```

## Stack

Python, pandas, Plotly and Streamlit.
