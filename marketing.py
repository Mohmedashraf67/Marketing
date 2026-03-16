import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import time

# ══════════════════════════════════════════════════════════════════════════════
# REQUIRED COLUMNS & VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
REQUIRED_COLUMNS = [
    "Date", "Campaign", "Channel", "Country", "Device",
    "Impressions", "Clicks", "Website_Visits", "Leads", "Sales",
    "Marketing_Spend", "Revenue",
    "New_Customers", "Returning_Customers",
    "Sessions", "Page_Views", "Avg_Session_Duration", "Bounce_Rate", "Pages_Per_Session",
    "Email_Sent", "Email_Opens", "Email_Clicks", "Email_Unsubscribes",
    "Social_Followers", "Social_Likes", "Social_Shares", "Social_Comments",
]


def validate_dataframe(df):
    errors, warnings = [], []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {', '.join(missing)}")
    if "Date" in df.columns:
        try:
            df["Date"] = pd.to_datetime(df["Date"])
        except Exception:
            errors.append("Column 'Date' cannot be parsed as date.")
    nulls = df.isnull().sum()
    for col, cnt in nulls[nulls > len(df) * 0.2].items():
        warnings.append(f"Column '{col}' has {cnt} missing values ({cnt/len(df)*100:.1f}%)")
    return errors, warnings


# ══════════════════════════════════════════════════════════════════════════════
# METRICS COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════
def compute_metrics(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    if "CTR" not in df.columns:
        df["CTR"] = (df["Clicks"] / df["Impressions"] * 100).clip(0, 100).fillna(0)

    if "Conversion_Rate" not in df.columns:
        df["Conversion_Rate"] = (df["Sales"] / df["Website_Visits"] * 100).clip(0, 100).fillna(0)

    if "ROAS" not in df.columns:
        df["ROAS"] = (df["Revenue"] / df["Marketing_Spend"].replace(0, np.nan)).fillna(0).round(2)

    if "CAC" not in df.columns:
        df["CAC"] = (df["Marketing_Spend"] / df["New_Customers"].replace(0, np.nan)).fillna(0).round(2)

    if "CLV" not in df.columns:
        df["CLV"] = (df["Revenue"] / (df["New_Customers"] + df["Returning_Customers"]).replace(0, np.nan)).fillna(0).round(2)

    if "Email_Open_Rate" not in df.columns:
        df["Email_Open_Rate"] = (df["Email_Opens"] / df["Email_Sent"].replace(0, np.nan) * 100).clip(0, 100).fillna(0)

    if "Email_Click_Rate" not in df.columns:
        df["Email_Click_Rate"] = (df["Email_Clicks"] / df["Email_Sent"].replace(0, np.nan) * 100).clip(0, 100).fillna(0)

    if "Email_Unsub_Rate" not in df.columns:
        df["Email_Unsub_Rate"] = (df["Email_Unsubscribes"] / df["Email_Sent"].replace(0, np.nan) * 100).clip(0, 100).fillna(0)

    if "Total_Visitors" not in df.columns:
        df["Total_Visitors"] = df["New_Customers"] + df["Returning_Customers"]

    return df


def get_top_kpis(df):
    total_visitors = int(df["Total_Visitors"].sum()) if "Total_Visitors" in df.columns else int((df["New_Customers"] + df["Returning_Customers"]).sum())
    return {
        "total_visitors":      total_visitors,
        "new_customers":       int(df["New_Customers"].sum()),
        "returning_customers": int(df["Returning_Customers"].sum()),
        "sessions":            int(df["Sessions"].sum()),
        "page_views":          int(df["Page_Views"].sum()),
        "impressions":         int(df["Impressions"].sum()),
        "clicks":              int(df["Clicks"].sum()),
        "leads":               int(df["Leads"].sum()),
        "sales":               int(df["Sales"].sum()),
        "ctr":                 round(df["CTR"].mean(), 2),
        "conversion_rate":     round(df["Conversion_Rate"].mean(), 2),
        "marketing_spend":     round(df["Marketing_Spend"].sum(), 2),
        "revenue":             round(df["Revenue"].sum(), 2),
        "roas":                round(df["Revenue"].sum() / df["Marketing_Spend"].sum() if df["Marketing_Spend"].sum() > 0 else 0, 2),
        "cac":                 round(df["CAC"].mean(), 2),
        "clv":                 round(df["CLV"].mean(), 2),
        "avg_session_duration":round(df["Avg_Session_Duration"].mean(), 1),
        "bounce_rate":         round(df["Bounce_Rate"].mean(), 1),
        "pages_per_session":   round(df["Pages_Per_Session"].mean(), 2),
        "email_open_rate":     round(df["Email_Open_Rate"].mean(), 1),
        "email_click_rate":    round(df["Email_Click_Rate"].mean(), 1),
    }


def get_auto_insights(df):
    insights = []
    kpis = get_top_kpis(df)

    # ROAS
    if kpis["roas"] >= 4:
        insights.append({"type": "success", "icon": "💰", "text": f"Excellent ROAS of {kpis['roas']}x — every $1 spent returns ${kpis['roas']}. Campaigns are highly profitable."})
    elif kpis["roas"] >= 2:
        insights.append({"type": "warning", "icon": "📊", "text": f"ROAS is {kpis['roas']}x — acceptable but room to optimize. Target 4x or higher."})
    else:
        insights.append({"type": "danger", "icon": "🚨", "text": f"ROAS is only {kpis['roas']}x — spending more than earning. Immediate campaign review needed."})

    # Conversion Rate
    if kpis["conversion_rate"] >= 3:
        insights.append({"type": "success", "icon": "✅", "text": f"Strong conversion rate of {kpis['conversion_rate']}% — above the 2-3% industry average."})
    elif kpis["conversion_rate"] < 1:
        insights.append({"type": "danger", "icon": "📉", "text": f"Conversion rate is {kpis['conversion_rate']}% — critically low. Review landing pages and targeting."})

    # Best channel
    if "Channel" in df.columns:
        best_channel = df.groupby("Channel")["Revenue"].sum().idxmax()
        best_rev = df.groupby("Channel")["Revenue"].sum().max()
        insights.append({"type": "info", "icon": "📢", "text": f"'{best_channel}' is the top revenue-generating channel with ${best_rev:,.0f} — consider increasing budget allocation."})

    # CTR
    if kpis["ctr"] < 1:
        insights.append({"type": "warning", "icon": "👆", "text": f"CTR is {kpis['ctr']}% — below 1% benchmark. Ad creatives may need refreshing."})
    elif kpis["ctr"] >= 3:
        insights.append({"type": "success", "icon": "🎯", "text": f"CTR of {kpis['ctr']}% is excellent — ads are resonating well with the audience."})

    # Bounce Rate
    if kpis["bounce_rate"] > 60:
        insights.append({"type": "danger", "icon": "⚡", "text": f"Bounce rate is {kpis['bounce_rate']}% — visitors are leaving too quickly. Check landing page relevance and load speed."})
    elif kpis["bounce_rate"] < 40:
        insights.append({"type": "success", "icon": "🔥", "text": f"Low bounce rate of {kpis['bounce_rate']}% — visitors are engaging well with the content."})

    # CAC
    if kpis["cac"] > 0 and kpis["clv"] > 0:
        ratio = kpis["clv"] / kpis["cac"]
        if ratio >= 3:
            insights.append({"type": "success", "icon": "🏆", "text": f"CLV/CAC ratio is {ratio:.1f}x — healthy customer economics. Target is 3x or above."})
        else:
            insights.append({"type": "warning", "icon": "⚠️", "text": f"CLV/CAC ratio is {ratio:.1f}x — below the 3x healthy threshold. Focus on retention or reducing acquisition costs."})

    # Email
    if kpis["email_open_rate"] >= 25:
        insights.append({"type": "success", "icon": "📧", "text": f"Email open rate of {kpis['email_open_rate']}% is above the 20-25% industry average — great subject lines!"})
    elif kpis["email_open_rate"] < 15:
        insights.append({"type": "warning", "icon": "📬", "text": f"Email open rate of {kpis['email_open_rate']}% is below average — review send times and subject line strategy."})

    # Trend check
    if len(df["Date"].unique()) > 7:
        recent = df[df["Date"] >= df["Date"].max() - pd.Timedelta(days=7)]["Conversion_Rate"].mean()
        previous = df[df["Date"] < df["Date"].max() - pd.Timedelta(days=7)]["Conversion_Rate"].mean()
        delta = recent - previous
        if abs(delta) > 0.5:
            direction = "increased" if delta > 0 else "dropped"
            insights.append({
                "type": "success" if delta > 0 else "warning",
                "icon": "📈" if delta > 0 else "📉",
                "text": f"Conversion rate {direction} by {abs(delta):.1f}% in the last 7 days vs prior period."
            })

    return insights


# ══════════════════════════════════════════════════════════════════════════════
# COLOR PALETTES
# ══════════════════════════════════════════════════════════════════════════════
PALETTES = {
    "Neon Growth": {
        "primary": "#00D4AA", "secondary": "#00B894", "accent": "#FDCB6E",
        "success": "#00B894", "warning": "#FDCB6E", "danger": "#FF7675",
        "bg": "#0A0E1A", "card": "#111827", "border": "#1F2937",
        "text": "#F9FAFB", "sub": "#9CA3AF", "label": "#6B7280",
        "chart": ["#00D4AA","#FDCB6E","#74B9FF","#A29BFE","#FF7675","#FD79A8","#55EFC4","#0984E3"],
    },
    "Electric Blue": {
        "primary": "#3B82F6", "secondary": "#2563EB", "accent": "#F59E0B",
        "success": "#10B981", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#F0F4FF", "card": "#FFFFFF", "border": "#E5E7EB",
        "text": "#0F172A", "sub": "#64748B", "label": "#6B7280",
        "chart": ["#3B82F6","#F59E0B","#10B981","#8B5CF6","#EF4444","#EC4899","#06B6D4","#84CC16"],
    },
    "Purple Haze": {
        "primary": "#8B5CF6", "secondary": "#7C3AED", "accent": "#F472B6",
        "success": "#34D399", "warning": "#FBBF24", "danger": "#F87171",
        "bg": "#0F0A1E", "card": "#1A1033", "border": "#2D1F50",
        "text": "#F5F3FF", "sub": "#A78BFA", "label": "#7C3AED",
        "chart": ["#8B5CF6","#F472B6","#34D399","#FBBF24","#60A5FA","#F87171","#A78BFA","#FDE68A"],
    },
    "Solar Orange": {
        "primary": "#F97316", "secondary": "#EA580C", "accent": "#FACC15",
        "success": "#22C55E", "warning": "#FACC15", "danger": "#EF4444",
        "bg": "#FFF7ED", "card": "#FFFFFF", "border": "#FED7AA",
        "text": "#1C1917", "sub": "#78716C", "label": "#92400E",
        "chart": ["#F97316","#FACC15","#22C55E","#3B82F6","#A855F7","#EF4444","#EC4899","#14B8A6"],
    },
    "Midnight Pro": {
        "primary": "#6366F1", "secondary": "#4F46E5", "accent": "#22D3EE",
        "success": "#34D399", "warning": "#FCD34D", "danger": "#F87171",
        "bg": "#0F172A", "card": "#1E293B", "border": "#334155",
        "text": "#F1F5F9", "sub": "#94A3B8", "label": "#64748B",
        "chart": ["#6366F1","#22D3EE","#34D399","#FCD34D","#F87171","#A78BFA","#F472B6","#FB923C"],
    },
    "Emerald Pro": {
        "primary": "#059669", "secondary": "#047857", "accent": "#3B82F6",
        "success": "#10B981", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#F0FDF4", "card": "#FFFFFF", "border": "#D1FAE5",
        "text": "#064E3B", "sub": "#6B7280", "label": "#374151",
        "chart": ["#059669","#3B82F6","#F59E0B","#8B5CF6","#EF4444","#06B6D4","#F472B6","#84CC16"],
    },
}


def cl(pal):
    return PALETTES.get(pal, PALETTES["Neon Growth"])


def is_dark(pal):
    return PALETTES[pal]["bg"].startswith("#0") or PALETTES[pal]["bg"] in ["#0A0E1A","#0F0A1E","#0F172A"]


def get_template(pal):
    return "plotly_dark" if is_dark(pal) else "plotly_white"


def hex_to_rgba(hex_color, alpha=0.1):
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════════════════
def traffic_trend(df, pal):
    daily = df.groupby("Date").agg(
        Visitors=("Total_Visitors", "sum"),
        Sessions=("Sessions", "sum"),
        New=("New_Customers", "sum"),
    ).reset_index()
    fig = go.Figure()
    colors = cl(pal)["chart"]
    for i, (col_name, color) in enumerate(zip(["Visitors","Sessions","New"], colors[:3])):
        width = 2.5 if col_name == "Visitors" else 1.8
        fig.add_trace(go.Scatter(
            x=daily["Date"], y=daily[col_name], name=col_name,
            line=dict(color=color, width=width), mode="lines",
            fill="tozeroy" if col_name == "Visitors" else None,
            fillcolor=hex_to_rgba(color, 0.07) if col_name == "Visitors" else None,
        ))
    fig.update_layout(title="Traffic Trend", template=get_template(pal), height=300,
                      legend=dict(orientation="h", y=-0.22), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)")
    return fig


def traffic_by_channel(df, pal):
    data = df.groupby("Channel")[["Sessions","Clicks"]].sum().reset_index().sort_values("Sessions", ascending=False)
    fig = go.Figure()
    colors = cl(pal)["chart"]
    fig.add_trace(go.Bar(x=data["Channel"], y=data["Sessions"], name="Sessions",
                         marker_color=colors[0], text=data["Sessions"], textposition="outside"))
    fig.add_trace(go.Bar(x=data["Channel"], y=data["Clicks"], name="Clicks",
                         marker_color=colors[1], text=data["Clicks"], textposition="outside"))
    fig.update_layout(title="Traffic by Channel", barmode="group", template=get_template(pal),
                      height=300, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def source_pie(df, pal):
    data = df.groupby("Channel")["Sessions"].sum().reset_index()
    fig = px.pie(data, values="Sessions", names="Channel",
                 color_discrete_sequence=cl(pal)["chart"],
                 title="Traffic Source Distribution", hole=0.5)
    fig.update_layout(template=get_template(pal), height=300, paper_bgcolor="rgba(0,0,0,0)")
    return fig


def campaign_comparison(df, pal):
    data = df.groupby("Campaign").agg(
        Impressions=("Impressions","sum"),
        Clicks=("Clicks","sum"),
        Leads=("Leads","sum"),
        Sales=("Sales","sum"),
        Revenue=("Revenue","sum"),
        Spend=("Marketing_Spend","sum"),
    ).reset_index()
    data["ROAS"] = (data["Revenue"] / data["Spend"].replace(0, np.nan)).round(2)
    data["CTR"] = (data["Clicks"] / data["Impressions"].replace(0, np.nan) * 100).round(2)
    data = data.sort_values("Revenue", ascending=False)
    colors = cl(pal)["chart"]
    bar_colors = [colors[i % len(colors)] for i in range(len(data))]
    fig = go.Figure(go.Bar(
        x=data["Campaign"], y=data["Revenue"], name="Revenue",
        marker_color=bar_colors, text=[f"${v:,.0f}" for v in data["Revenue"]], textposition="outside",
    ))
    fig.update_layout(title="Campaign Revenue Comparison", template=get_template(pal),
                      height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def ctr_by_campaign(df, pal):
    data = df.groupby("Campaign").agg(Clicks=("Clicks","sum"), Impressions=("Impressions","sum")).reset_index()
    data["CTR"] = (data["Clicks"] / data["Impressions"].replace(0, np.nan) * 100).round(2)
    data = data.sort_values("CTR", ascending=True)
    avg = data["CTR"].mean()
    data["Color"] = data["CTR"].apply(
        lambda x: cl(pal)["success"] if x >= avg * 1.1 else (cl(pal)["warning"] if x >= avg * 0.9 else cl(pal)["danger"])
    )
    fig = go.Figure(go.Bar(
        x=data["CTR"], y=data["Campaign"], orientation="h",
        marker_color=data["Color"],
        text=data["CTR"].apply(lambda x: f"{x:.2f}%"), textposition="outside",
    ))
    fig.add_vline(x=avg, line_dash="dash", line_color="#6B7280", annotation_text=f"Avg {avg:.1f}%")
    fig.update_layout(title="CTR by Campaign", template=get_template(pal), height=320,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def funnel_chart(df, pal):
    colors = cl(pal)["chart"]
    stages = ["Impressions", "Clicks", "Website_Visits", "Leads", "Sales"]
    values = [int(df[s].sum()) for s in stages]
    labels = ["Impressions", "Clicks", "Website Visits", "Leads", "Sales"]
    fig = go.Figure(go.Funnel(
        y=labels, x=values,
        textposition="inside", textinfo="value+percent initial",
        marker=dict(color=colors[:5]),
        connector=dict(line=dict(color="rgba(100,100,100,0.3)", dash="dot", width=2)),
    ))
    fig.update_layout(title="Marketing Funnel", template=get_template(pal), height=380,
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def dropoff_chart(df, pal):
    stages = ["Impressions", "Clicks", "Website_Visits", "Leads", "Sales"]
    labels = ["Impressions", "Clicks", "Visits", "Leads", "Sales"]
    values = [int(df[s].sum()) for s in stages]
    dropoffs = []
    for i in range(1, len(values)):
        if values[i-1] > 0:
            dropoffs.append(round((1 - values[i] / values[i-1]) * 100, 1))
        else:
            dropoffs.append(0)
    pairs = [f"{labels[i]}→{labels[i+1]}" for i in range(len(labels)-1)]
    colors = cl(pal)["chart"]
    bar_colors = [cl(pal)["danger"] if d > 80 else (cl(pal)["warning"] if d > 50 else cl(pal)["success"]) for d in dropoffs]
    fig = go.Figure(go.Bar(
        x=pairs, y=dropoffs,
        marker_color=bar_colors,
        text=[f"{d}% drop" for d in dropoffs], textposition="outside",
    ))
    fig.update_layout(title="Funnel Drop-off Analysis (%)", template=get_template(pal),
                      height=300, yaxis_ticksuffix="%", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def conversion_trend(df, pal):
    daily = df.groupby("Date")["Conversion_Rate"].mean().reset_index()
    fig = go.Figure(go.Scatter(
        x=daily["Date"], y=daily["Conversion_Rate"],
        fill="tozeroy", line_color=cl(pal)["primary"],
        fillcolor=hex_to_rgba(cl(pal)["primary"], 0.12), mode="lines",
    ))
    fig.add_hline(y=2, line_dash="dash", line_color=cl(pal)["warning"], annotation_text="2% target")
    fig.update_layout(title="Conversion Rate Trend", template=get_template(pal),
                      height=280, yaxis_ticksuffix="%", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def conversion_by_channel(df, pal):
    data = df.groupby("Channel")["Conversion_Rate"].mean().reset_index().sort_values("Conversion_Rate", ascending=True)
    avg = data["Conversion_Rate"].mean()
    data["Color"] = data["Conversion_Rate"].apply(
        lambda x: cl(pal)["success"] if x >= avg else cl(pal)["danger"]
    )
    fig = go.Figure(go.Bar(
        x=data["Conversion_Rate"], y=data["Channel"], orientation="h",
        marker_color=data["Color"],
        text=data["Conversion_Rate"].apply(lambda x: f"{x:.2f}%"), textposition="outside",
    ))
    fig.update_layout(title="Conversion Rate by Channel", template=get_template(pal),
                      height=280, xaxis_ticksuffix="%", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def conversion_by_device(df, pal):
    data = df.groupby("Device")["Conversion_Rate"].mean().reset_index()
    fig = px.pie(data, values="Conversion_Rate", names="Device",
                 color_discrete_sequence=cl(pal)["chart"],
                 title="Conversion by Device", hole=0.45)
    fig.update_layout(template=get_template(pal), height=280, paper_bgcolor="rgba(0,0,0,0)")
    return fig


def revenue_trend(df, pal):
    daily = df.groupby("Date").agg(Revenue=("Revenue","sum"), Spend=("Marketing_Spend","sum")).reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=daily["Date"], y=daily["Revenue"], name="Revenue",
                         marker_color=cl(pal)["success"], opacity=0.8), secondary_y=False)
    fig.add_trace(go.Scatter(x=daily["Date"], y=daily["Spend"], name="Spend",
                             line=dict(color=cl(pal)["danger"], width=2), mode="lines"), secondary_y=True)
    fig.update_layout(title="Revenue vs Marketing Spend", template=get_template(pal),
                      height=300, legend=dict(orientation="h", y=-0.25),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(title_text="Revenue ($)", secondary_y=False)
    fig.update_yaxes(title_text="Spend ($)", secondary_y=True)
    return fig


def revenue_by_channel(df, pal):
    data = df.groupby("Channel")[["Revenue","Marketing_Spend"]].sum().reset_index()
    data["ROAS"] = (data["Revenue"] / data["Marketing_Spend"].replace(0, np.nan)).round(2)
    data = data.sort_values("Revenue", ascending=False)
    colors = cl(pal)["chart"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=data["Channel"], y=data["Revenue"], name="Revenue",
                         marker_color=colors[0], text=[f"${v:,.0f}" for v in data["Revenue"]], textposition="outside"))
    fig.add_trace(go.Bar(x=data["Channel"], y=data["Marketing_Spend"], name="Spend",
                         marker_color=colors[4], opacity=0.7))
    fig.update_layout(title="Revenue & Spend by Channel", barmode="group",
                      template=get_template(pal), height=300,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def cac_by_channel(df, pal):
    data = df.groupby("Channel").agg(Spend=("Marketing_Spend","sum"), NewCust=("New_Customers","sum")).reset_index()
    data["CAC"] = (data["Spend"] / data["NewCust"].replace(0, np.nan)).round(2)
    data = data.sort_values("CAC", ascending=True)
    avg = data["CAC"].mean()
    data["Color"] = data["CAC"].apply(
        lambda x: cl(pal)["success"] if x <= avg else cl(pal)["danger"]
    )
    fig = go.Figure(go.Bar(
        x=data["CAC"], y=data["Channel"], orientation="h",
        marker_color=data["Color"],
        text=data["CAC"].apply(lambda x: f"${x:.2f}"), textposition="outside",
    ))
    fig.add_vline(x=avg, line_dash="dash", line_color="#6B7280", annotation_text=f"Avg ${avg:.1f}")
    fig.update_layout(title="Customer Acquisition Cost by Channel", template=get_template(pal),
                      height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def customer_growth(df, pal):
    daily = df.groupby("Date").agg(
        New=("New_Customers","sum"), Returning=("Returning_Customers","sum")
    ).reset_index()
    daily["Total"] = daily["New"] + daily["Returning"]
    fig = go.Figure()
    colors = cl(pal)["chart"]
    fig.add_trace(go.Bar(x=daily["Date"], y=daily["New"], name="New", marker_color=colors[0]))
    fig.add_trace(go.Bar(x=daily["Date"], y=daily["Returning"], name="Returning", marker_color=colors[1], opacity=0.7))
    fig.update_layout(title="Customer Growth Trend", barmode="stack",
                      template=get_template(pal), height=300,
                      legend=dict(orientation="h", y=-0.22),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def engagement_by_channel(df, pal):
    data = df.groupby("Channel").agg(
        Bounce=("Bounce_Rate","mean"), Session=("Avg_Session_Duration","mean"), Pages=("Pages_Per_Session","mean")
    ).round(2).reset_index()
    colors = cl(pal)["chart"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=data["Channel"], y=data["Bounce"], name="Bounce Rate %", marker_color=colors[4]))
    fig.add_trace(go.Bar(x=data["Channel"], y=data["Pages"], name="Pages/Session", marker_color=colors[0]))
    fig.update_layout(title="Engagement Metrics by Channel", barmode="group",
                      template=get_template(pal), height=300,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def bounce_trend(df, pal):
    daily = df.groupby("Date")["Bounce_Rate"].mean().reset_index()
    fig = go.Figure(go.Scatter(
        x=daily["Date"], y=daily["Bounce_Rate"],
        fill="tozeroy", line_color=cl(pal)["warning"],
        fillcolor=hex_to_rgba(cl(pal)["warning"], 0.1), mode="lines",
    ))
    fig.add_hline(y=40, line_dash="dash", line_color=cl(pal)["success"], annotation_text="40% good")
    fig.add_hline(y=60, line_dash="dash", line_color=cl(pal)["danger"], annotation_text="60% critical")
    fig.update_layout(title="Bounce Rate Trend", template=get_template(pal),
                      height=280, yaxis_ticksuffix="%",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def social_engagement(df, pal):
    data = df.groupby("Channel").agg(
        Likes=("Social_Likes","sum"), Shares=("Social_Shares","sum"), Comments=("Social_Comments","sum")
    ).reset_index()
    colors = cl(pal)["chart"]
    fig = go.Figure()
    for i, (col_name, label) in enumerate(zip(["Likes","Shares","Comments"], ["Likes","Shares","Comments"])):
        fig.add_trace(go.Bar(x=data["Channel"], y=data[col_name], name=label, marker_color=colors[i]))
    fig.update_layout(title="Social Engagement by Channel", barmode="group",
                      template=get_template(pal), height=300,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def followers_trend(df, pal):
    daily = df.groupby("Date")["Social_Followers"].sum().reset_index()
    fig = go.Figure(go.Scatter(
        x=daily["Date"], y=daily["Social_Followers"],
        fill="tozeroy", line_color=cl(pal)["accent"],
        fillcolor=hex_to_rgba(cl(pal)["accent"], 0.1), mode="lines+markers",
        marker=dict(size=5),
    ))
    fig.update_layout(title="Social Followers Growth", template=get_template(pal),
                      height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def email_performance(df, pal):
    daily = df.groupby("Date").agg(
        OpenRate=("Email_Open_Rate","mean"),
        ClickRate=("Email_Click_Rate","mean"),
    ).reset_index()
    colors = cl(pal)["chart"]
    fig = make_subplots()
    fig.add_trace(go.Scatter(x=daily["Date"], y=daily["OpenRate"], name="Open Rate %",
                             line=dict(color=colors[0], width=2), mode="lines"))
    fig.add_trace(go.Scatter(x=daily["Date"], y=daily["ClickRate"], name="Click Rate %",
                             line=dict(color=colors[1], width=2), mode="lines"))
    fig.add_hline(y=20, line_dash="dash", line_color=cl(pal)["warning"], annotation_text="20% open target")
    fig.update_layout(title="Email Performance Trend", template=get_template(pal),
                      height=280, yaxis_ticksuffix="%",
                      legend=dict(orientation="h", y=-0.25),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def email_campaign_bars(df, pal):
    data = df.groupby("Campaign").agg(
        Sent=("Email_Sent","sum"), Opens=("Email_Opens","sum"), Clicks=("Email_Clicks","sum")
    ).reset_index().sort_values("Opens", ascending=False)
    colors = cl(pal)["chart"]
    fig = go.Figure()
    for i, (col_name, label) in enumerate(zip(["Sent","Opens","Clicks"], ["Sent","Opens","Clicks"])):
        fig.add_trace(go.Bar(x=data["Campaign"], y=data[col_name], name=label, marker_color=colors[i]))
    fig.update_layout(title="Email Campaign Performance", barmode="group",
                      template=get_template(pal), height=300,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def roas_gauge(value, pal):
    col_v = cl(pal)
    bar_color = col_v["success"] if value >= 4 else (col_v["warning"] if value >= 2 else col_v["danger"])
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": "ROAS", "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 10]},
            "bar": {"color": bar_color, "thickness": 0.3},
            "steps": [
                {"range": [0, 2], "color": "#FEE2E2"},
                {"range": [2, 4], "color": "#FEF3C7"},
                {"range": [4, 10], "color": "#D1FAE5"},
            ],
            "threshold": {"line": {"color": "#6B7280", "width": 2}, "thickness": 0.75, "value": 4},
        },
        number={"suffix": "x", "valueformat": ".2f"},
    ))
    fig.update_layout(height=220, margin=dict(t=40, b=10, l=20, r=20),
                      template=get_template(pal), paper_bgcolor="rgba(0,0,0,0)")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SAMPLE DATA GENERATOR (10 rows)
# ══════════════════════════════════════════════════════════════════════════════
def generate_sample_data():
    rng = np.random.default_rng(99)
    n = 10
    campaigns = ["Summer Sale", "Brand Awareness", "Retargeting", "Email Blast", "Influencer"]
    channels = ["Google Ads", "Facebook", "Email", "Organic", "Instagram"]
    countries = ["US", "UK", "Egypt", "UAE", "Germany"]
    devices = ["Desktop", "Mobile", "Tablet"]

    dates = pd.date_range("2024-06-01", periods=10)
    data = {
        "Date": [str(d.date()) for d in dates],
        "Campaign": rng.choice(campaigns, n).tolist(),
        "Channel": rng.choice(channels, n).tolist(),
        "Country": rng.choice(countries, n).tolist(),
        "Device": rng.choice(devices, n).tolist(),
        "Impressions": rng.integers(5000, 80000, n).tolist(),
        "Clicks": rng.integers(200, 5000, n).tolist(),
        "Website_Visits": rng.integers(150, 4000, n).tolist(),
        "Leads": rng.integers(20, 500, n).tolist(),
        "Sales": rng.integers(5, 150, n).tolist(),
        "Marketing_Spend": np.round(rng.uniform(500, 8000, n), 2).tolist(),
        "Revenue": np.round(rng.uniform(2000, 40000, n), 2).tolist(),
        "New_Customers": rng.integers(5, 120, n).tolist(),
        "Returning_Customers": rng.integers(3, 80, n).tolist(),
        "Sessions": rng.integers(200, 6000, n).tolist(),
        "Page_Views": rng.integers(500, 20000, n).tolist(),
        "Avg_Session_Duration": np.round(rng.uniform(1.0, 8.0, n), 1).tolist(),
        "Bounce_Rate": np.round(rng.uniform(25, 75, n), 1).tolist(),
        "Pages_Per_Session": np.round(rng.uniform(1.5, 6.0, n), 2).tolist(),
        "Email_Sent": rng.integers(500, 10000, n).tolist(),
        "Email_Opens": rng.integers(100, 3000, n).tolist(),
        "Email_Clicks": rng.integers(20, 800, n).tolist(),
        "Email_Unsubscribes": rng.integers(0, 50, n).tolist(),
        "Social_Followers": rng.integers(1000, 50000, n).tolist(),
        "Social_Likes": rng.integers(50, 3000, n).tolist(),
        "Social_Shares": rng.integers(10, 500, n).tolist(),
        "Social_Comments": rng.integers(5, 200, n).tolist(),
    }
    return pd.DataFrame(data)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG & CSS
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Marketing Analytics Pro",
    page_icon="📈",
    layout="wide",
)


def inject_css(pal):
    p = cl(pal)
    dark = is_dark(pal)
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Space Grotesk', sans-serif !important;
        background-color: {p['bg']} !important;
        color: {p['text']} !important;
    }}
    .main {{ background: {p['bg']}; }}
    .stApp {{ background: {p['bg']}; }}
    section[data-testid="stSidebar"] {{
        background: {p['card']} !important;
        border-right: 1px solid {p['border']} !important;
    }}

    /* KPI Cards */
    .kpi-card {{
        background: {p['card']};
        border: 1px solid {p['border']};
        border-radius: 16px;
        padding: 1.1rem 1.25rem;
        text-align: center;
        min-height: 116px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        position: relative;
        overflow: hidden;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }}
    .kpi-card::before {{
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, {p['primary']}, {p['accent']});
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0,0,0,{0.3 if dark else 0.12});
    }}
    .kpi-label {{
        font-size: 0.65rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: {p['label']};
        margin-bottom: 7px;
    }}
    .kpi-value {{
        font-size: 1.9rem;
        font-weight: 700;
        color: {p['primary']};
        line-height: 1;
        font-variant-numeric: tabular-nums;
        font-family: 'JetBrains Mono', monospace;
    }}
    .kpi-sub {{
        font-size: 0.7rem;
        color: {p['sub']};
        margin-top: 6px;
        font-family: 'JetBrains Mono', monospace;
    }}
    .kpi-good  {{ color: {p['success']} !important; }}
    .kpi-warn  {{ color: {p['warning']} !important; }}
    .kpi-bad   {{ color: {p['danger']}  !important; }}

    /* Insight Cards */
    .insight-card {{
        padding: 0.85rem 1.1rem;
        border-radius: 12px;
        margin-bottom: 10px;
        font-size: 0.875rem;
        font-weight: 500;
        border-left: 4px solid;
        line-height: 1.5;
    }}
    .insight-success {{ background: {'#0D2818' if dark else '#F0FDF4'}; border-color: {p['success']}; color: {'#86EFAC' if dark else '#166534'}; }}
    .insight-warning {{ background: {'#2A1F00' if dark else '#FFFBEB'}; border-color: {p['warning']}; color: {'#FDE68A' if dark else '#92400E'}; }}
    .insight-danger  {{ background: {'#2A0A0A' if dark else '#FEF2F2'}; border-color: {p['danger']};  color: {'#FCA5A5' if dark else '#991B1B'}; }}
    .insight-info    {{ background: {'#0A1628' if dark else '#EFF6FF'}; border-color: {p['primary']}; color: {'#93C5FD' if dark else '#1E40AF'}; }}

    /* Page Title */
    .page-title {{
        font-size: 1.6rem;
        font-weight: 700;
        color: {p['text']};
        margin-bottom: 0.1rem;
        letter-spacing: -0.03em;
    }}
    .page-sub {{
        font-size: 0.82rem;
        color: {p['sub']};
        margin-bottom: 1.2rem;
    }}

    /* Section divider */
    .section-label {{
        font-size: 0.66rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.13em;
        color: {p['label']};
        margin: 14px 0 7px 0;
    }}

    /* Active filter badge */
    .active-filter {{
        background: {p['primary']}22;
        border: 1px solid {p['primary']}44;
        border-radius: 6px;
        padding: 3px 10px;
        font-size: 0.76rem;
        color: {p['primary']};
        font-weight: 600;
        display: inline-block;
        margin: 2px;
    }}

    div[data-testid="stSidebarNav"] {{ display: none; }}
    .stButton > button {{
        text-align: left !important;
        justify-content: flex-start !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 0.84rem !important;
        background: transparent !important;
        border: none !important;
        color: {p['text']} !important;
        border-radius: 8px !important;
        padding: 6px 10px !important;
    }}
    .stButton > button:hover {{
        background: {p['primary']}18 !important;
        color: {p['primary']} !important;
    }}
    .nav-active > button {{
        background: {p['primary']}25 !important;
        color: {p['primary']} !important;
        font-weight: 600 !important;
        border-left: 3px solid {p['primary']} !important;
    }}

    /* Metric widget */
    [data-testid="metric-container"] {{
        background: {p['card']};
        border: 1px solid {p['border']};
        border-radius: 12px;
        padding: 14px 18px;
    }}
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for key, val in [
    ("df", None), ("palette", "Neon Growth"), ("page", "Overview"), ("loading_shown", False),
]:
    if key not in st.session_state:
        st.session_state[key] = val


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📈 Marketing Analytics")
    st.divider()

    palette = st.selectbox(
        "Color Palette",
        list(PALETTES.keys()),
        index=list(PALETTES.keys()).index(st.session_state.palette),
    )
    st.session_state.palette = palette
    inject_css(palette)

    if st.session_state.df is not None:
        st.divider()
        st.markdown('<p class="section-label">Navigation</p>', unsafe_allow_html=True)
        pages = [
            "Overview", "Traffic Sources", "Campaign Performance",
            "Funnel Analysis", "Conversion Analysis", "Revenue Analysis",
            "Customer Acquisition", "Engagement Metrics",
            "Social Media", "Email Marketing",
            "Time Analysis", "Insights", "Export",
        ]
        for name in pages:
            active = "nav-active" if st.session_state.page == name else ""
            with st.container():
                if active:
                    st.markdown(f'<div class="{active}">', unsafe_allow_html=True)
                if st.button(name, key=f"nav_{name}", use_container_width=True):
                    st.session_state.page = name
                if active:
                    st.markdown('</div>', unsafe_allow_html=True)

        st.divider()
        st.markdown('<p class="section-label">Filters</p>', unsafe_allow_html=True)
        df_full = st.session_state.df
        d_min = df_full["Date"].min().date()
        d_max = df_full["Date"].max().date()
        date_range  = st.date_input("Date Range", value=(d_min, d_max), min_value=d_min, max_value=d_max)
        sel_campaign = st.multiselect("Campaign",  sorted(df_full["Campaign"].unique()))
        sel_channel  = st.multiselect("Channel",   sorted(df_full["Channel"].unique()))
        sel_country  = st.multiselect("Country",   sorted(df_full["Country"].unique()))
        sel_device   = st.multiselect("Device",    sorted(df_full["Device"].unique()))

        fdf = df_full.copy()
        if len(date_range) == 2:
            fdf = fdf[(fdf["Date"].dt.date >= date_range[0]) & (fdf["Date"].dt.date <= date_range[1])]
        if sel_campaign: fdf = fdf[fdf["Campaign"].isin(sel_campaign)]
        if sel_channel:  fdf = fdf[fdf["Channel"].isin(sel_channel)]
        if sel_country:  fdf = fdf[fdf["Country"].isin(sel_country)]
        if sel_device:   fdf = fdf[fdf["Device"].isin(sel_device)]
        st.session_state.filtered_df = fdf

        st.divider()
        if st.button("🔄 Reset / New Data", use_container_width=True):
            for k in ["df", "filtered_df", "loading_shown"]:
                st.session_state[k] = None
            st.session_state.loading_shown = False
            st.session_state.page = "Overview"
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def kpi_card(label, value, unit="", sub="", color_class=""):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value {color_class}">{value}{unit}</div>
        <div class="kpi-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)


def show_insight(ins):
    st.markdown(
        f'<div class="insight-card insight-{ins["type"]}">{ins["icon"]} {ins["text"]}</div>',
        unsafe_allow_html=True,
    )


def show_active_filters():
    df_full = st.session_state.df
    fdf = st.session_state.get("filtered_df", df_full)
    if fdf is not None and df_full is not None and len(fdf) < len(df_full):
        badge = f'<span class="active-filter">Showing {len(fdf):,} of {len(df_full):,} rows</span>'
        st.markdown(f'<div style="margin-bottom:10px">{badge}</div>', unsafe_allow_html=True)


def kpi_main_row(kpis, pal):
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi_card("Total Visitors",   f"{kpis['total_visitors']:,}", "", f"New: {kpis['new_customers']:,}")
    with c2: kpi_card("Total Clicks",     f"{kpis['clicks']:,}",         "", f"CTR: {kpis['ctr']}%")
    with c3: kpi_card("Conversion Rate",  kpis['conversion_rate'],       "%", "vs 2% target",
                      "kpi-good" if kpis['conversion_rate'] >= 2 else "kpi-bad")
    with c4: kpi_card("Marketing Spend",  f"${kpis['marketing_spend']:,.0f}", "", "total budget")
    with c5: kpi_card("Revenue",          f"${kpis['revenue']:,.0f}",    "", f"ROAS: {kpis['roas']}x",
                      "kpi-good" if kpis['roas'] >= 4 else ("kpi-warn" if kpis['roas'] >= 2 else "kpi-bad"))
    st.markdown("<br>", unsafe_allow_html=True)
    c6, c7, c8, c9, c10 = st.columns(5)
    with c6:  kpi_card("Impressions",       f"{kpis['impressions']:,}",   "", "total ad impressions")
    with c7:  kpi_card("Leads Generated",   f"{kpis['leads']:,}",         "", "qualified leads")
    with c8:  kpi_card("Sales",             f"{kpis['sales']:,}",         "", "total conversions")
    with c9:  kpi_card("CAC",               f"${kpis['cac']:,.2f}",       "", "cost per customer",
                       "kpi-good" if kpis['cac'] < 50 else "kpi-warn")
    with c10: kpi_card("ROAS",              f"{kpis['roas']}x",           "", "return on ad spend",
                       "kpi-good" if kpis['roas'] >= 4 else ("kpi-warn" if kpis['roas'] >= 2 else "kpi-bad"))


# ══════════════════════════════════════════════════════════════════════════════
# LOADING SCREEN — 3 seconds
# ══════════════════════════════════════════════════════════════════════════════
def show_loading_screen(pal):
    p = cl(pal)
    placeholder = st.empty()
    steps = [
        (0,   "Initializing analytics engine..."),
        (0.75, "Parsing campaign data..."),
        (1.5,  "Computing marketing KPIs..."),
        (2.25, "Building visualizations..."),
        (3.0,  "Done! Launching dashboard..."),
    ]
    for delay, msg in steps:
        time.sleep(0.75 if delay > 0 else 0)
        with placeholder.container():
            st.markdown(f"""
            <style>
            .ld-wrap {{
                display: flex; flex-direction: column; align-items: center;
                justify-content: center; min-height: 82vh; gap: 22px;
                background: {p['bg']};
            }}
            .ld-logo {{
                width: 80px; height: 80px;
                background: linear-gradient(135deg, {p['primary']}, {p['accent']});
                border-radius: 24px;
                display: flex; align-items: center; justify-content: center;
                font-size: 2.5rem;
                animation: ldPulse 1s ease-in-out infinite alternate;
                box-shadow: 0 0 40px {p['primary']}55;
            }}
            @keyframes ldPulse {{
                from {{ transform: scale(0.95); box-shadow: 0 0 30px {p['primary']}44; }}
                to   {{ transform: scale(1.05); box-shadow: 0 0 60px {p['primary']}88; }}
            }}
            .ld-title {{
                font-family: 'Space Grotesk', sans-serif;
                font-size: 2.1rem; font-weight: 700;
                color: {p['text']}; letter-spacing: -0.04em; margin: 0;
            }}
            .ld-sub {{
                font-family: 'Space Grotesk', sans-serif;
                font-size: 0.88rem; color: {p['sub']}; margin: 0;
            }}
            .ld-bar-track {{
                width: 340px; height: 5px;
                background: {p['border']}; border-radius: 999px; overflow: hidden;
            }}
            .ld-bar-fill {{
                height: 100%;
                background: linear-gradient(90deg, {p['primary']}, {p['accent']});
                border-radius: 999px;
                width: {int((steps.index((delay,msg))+1) / len(steps) * 100)}%;
                transition: width 0.6s ease;
            }}
            .ld-step {{
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.76rem; color: {p['primary']};
            }}
            </style>
            <div class="ld-wrap">
                <div class="ld-logo">📈</div>
                <p class="ld-title">Marketing Analytics Pro</p>
                <p class="ld-sub">Preparing your marketing performance dashboard</p>
                <div class="ld-bar-track"><div class="ld-bar-fill"></div></div>
                <p class="ld-step">▍ {msg}</p>
            </div>
            """, unsafe_allow_html=True)

    placeholder.empty()


# ══════════════════════════════════════════════════════════════════════════════
# UPLOAD PAGE
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.df is None:
    p = cl(st.session_state.palette)

    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, {p['primary']}12, {p['accent']}08);
        border: 1px solid {p['primary']}25;
        border-radius: 20px;
        padding: 2.2rem 2.8rem;
        margin-bottom: 2rem;
        position: relative; overflow: hidden;
    ">
        <div style="position:absolute;top:-40px;right:-40px;width:200px;height:200px;
            background:radial-gradient({p['primary']}18,transparent 70%);border-radius:50%;"></div>
        <div style="display:flex; align-items:center; gap:18px; margin-bottom:1.2rem;">
            <div style="width:60px;height:60px;background:linear-gradient(135deg,{p['primary']},{p['accent']});
                border-radius:16px;display:flex;align-items:center;justify-content:center;font-size:1.8rem;
                box-shadow:0 8px 24px {p['primary']}44;">📈</div>
            <div>
                <p style="font-size:2rem;font-weight:700;margin:0;color:{p['text']};letter-spacing:-0.04em;">
                    Marketing Analytics Pro
                </p>
                <p style="font-size:0.9rem;color:{p['sub']};margin:4px 0 0 0;">
                    Upload your marketing data for instant campaign performance insights
                </p>
            </div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:1rem;">
            {"".join([
                f'<div style="display:flex;align-items:center;gap:8px;">'
                f'<div style="background:{p["primary"]};color:white;border-radius:50%;width:28px;height:28px;'
                f'display:flex;align-items:center;justify-content:center;font-weight:700;font-size:0.82rem;">{i+1}</div>'
                f'<span style="font-weight:600;font-size:0.9rem;color:{p["text"]}">{s}</span>'
                + (f'<span style="color:{p["sub"]};margin:0 4px;font-size:0.8rem;">→</span>' if i < 3 else '')
                + '</div>'
                for i, s in enumerate(["Upload Data", "Validate", "Dashboard", "Export Insights"])
            ])}
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2], gap="large")

    with col1:
        st.markdown("#### 📂 Upload Your Marketing Data")
        uploaded = st.file_uploader("Marketing data (CSV or Excel)", type=["csv", "xlsx", "xls"])

        if uploaded:
            with st.spinner("Reading file..."):
                df_raw = (
                    pd.read_csv(uploaded)
                    if uploaded.name.endswith(".csv")
                    else pd.read_excel(uploaded)
                )
            with st.spinner("Validating..."):
                errors, warns = validate_dataframe(df_raw)

            if errors:
                st.error("Data Errors Found")
                for e in errors:
                    st.markdown(f"• {e}")
                st.info("Download the template on the right, fill it in, and re-upload.")
            else:
                if warns:
                    st.warning("Data Warnings")
                    for w in warns:
                        st.markdown(f"• {w}")
                with st.spinner("Computing metrics..."):
                    df_proc = compute_metrics(df_raw)
                st.session_state.df = df_proc
                st.session_state.loading_shown = False
                st.session_state.page = "Overview"
                st.success(
                    f"✅ Loaded — {df_proc.shape[0]:,} records · "
                    f"{df_proc['Campaign'].nunique()} campaigns · "
                    f"{df_proc['Channel'].nunique()} channels · "
                    f"{df_proc['Date'].min().date()} → {df_proc['Date'].max().date()}"
                )
                st.rerun()

    with col2:
        st.markdown("#### Required Columns")
        for col_name in REQUIRED_COLUMNS[:14]:
            st.markdown(f"• `{col_name}`")
        st.markdown("• *(and more — see template)*")
        st.divider()

        sample_df = generate_sample_data()
        buf = io.BytesIO()
        sample_df.to_excel(buf, index=False)
        st.download_button(
            "⬇ Download Excel Template (10 rows)",
            data=buf.getvalue(),
            file_name="marketing_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# LOADING SCREEN (once after upload)
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.loading_shown:
    show_loading_screen(st.session_state.palette)
    st.session_state.loading_shown = True


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
df   = st.session_state.get("filtered_df", st.session_state.df)
pal  = st.session_state.palette
page = st.session_state.page
kpis = get_top_kpis(df)


# ── Overview ──────────────────────────────────────────────────────────────────
if page == "Overview":
    st.markdown('<p class="page-title">📊 Marketing Overview</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Real-time snapshot of your marketing performance</p>', unsafe_allow_html=True)
    show_active_filters()
    kpi_main_row(kpis, pal)
    st.divider()
    c1, c2 = st.columns([2, 1])
    with c1:
        st.plotly_chart(traffic_trend(df, pal), use_container_width=True)
    with c2:
        st.plotly_chart(roas_gauge(kpis["roas"], pal), use_container_width=True)
        st.plotly_chart(conversion_by_device(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(revenue_by_channel(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(source_pie(df, pal), use_container_width=True)
    st.divider()
    st.markdown("### 🔍 Auto-Generated Insights")
    for ins in get_auto_insights(df):
        show_insight(ins)


# ── Traffic Sources ───────────────────────────────────────────────────────────
elif page == "Traffic Sources":
    st.markdown('<p class="page-title">🚦 Traffic Sources</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Understand where your visitors come from</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Visitors",  f"{kpis['total_visitors']:,}")
    c2.metric("Sessions",        f"{kpis['sessions']:,}")
    c3.metric("Page Views",      f"{kpis['page_views']:,}")
    c4.metric("New Customers",   f"{kpis['new_customers']:,}")
    st.plotly_chart(traffic_trend(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(traffic_by_channel(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(source_pie(df, pal), use_container_width=True)


# ── Campaign Performance ──────────────────────────────────────────────────────
elif page == "Campaign Performance":
    st.markdown('<p class="page-title">🎯 Campaign Performance</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Compare campaign results and identify top performers</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Impressions",  f"{kpis['impressions']:,}")
    c2.metric("Total Clicks", f"{kpis['clicks']:,}")
    c3.metric("CTR",          f"{kpis['ctr']}%", delta=f"{kpis['ctr']-2:.2f}% vs 2% target")
    c4.metric("Total Sales",  f"{kpis['sales']:,}")
    st.plotly_chart(campaign_comparison(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(ctr_by_campaign(df, pal), use_container_width=True)
    with col2:
        conv_camp = df.groupby("Campaign")["Sales"].sum().reset_index().sort_values("Sales", ascending=True)
        fig = px.bar(conv_camp, x="Sales", y="Campaign", orientation="h",
                     color="Sales", color_continuous_scale=[cl(pal)["danger"], cl(pal)["success"]],
                     title="Sales by Campaign")
        fig.update_layout(template=get_template(pal), height=320,
                          coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Campaign Summary Table")
    tbl = df.groupby("Campaign").agg(
        Impressions=("Impressions","sum"), Clicks=("Clicks","sum"),
        Leads=("Leads","sum"), Sales=("Sales","sum"),
        Spend=("Marketing_Spend","sum"), Revenue=("Revenue","sum"),
    ).round(0)
    tbl["CTR %"] = (tbl["Clicks"] / tbl["Impressions"] * 100).round(2)
    tbl["ROAS"]  = (tbl["Revenue"] / tbl["Spend"].replace(0, np.nan)).round(2)
    tbl["Status"] = tbl["ROAS"].apply(lambda x: "🟢 Profitable" if x >= 4 else ("🟡 Break Even" if x >= 2 else "🔴 Loss"))
    st.dataframe(tbl.reset_index(), use_container_width=True, hide_index=True)


# ── Funnel Analysis ───────────────────────────────────────────────────────────
elif page == "Funnel Analysis":
    st.markdown('<p class="page-title">🔽 Funnel Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Track the customer journey from impression to sale</p>', unsafe_allow_html=True)
    show_active_filters()
    stages = ["Impressions","Clicks","Website_Visits","Leads","Sales"]
    labels = ["Impressions","Clicks","Visits","Leads","Sales"]
    vals   = [int(df[s].sum()) for s in stages]
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, val in zip([c1,c2,c3,c4,c5], labels, vals):
        col.metric(label, f"{val:,}")
    col1, col2 = st.columns([3, 2])
    with col1:
        st.plotly_chart(funnel_chart(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(dropoff_chart(df, pal), use_container_width=True)


# ── Conversion Analysis ───────────────────────────────────────────────────────
elif page == "Conversion Analysis":
    st.markdown('<p class="page-title">⚡ Conversion Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Where are visitors converting — and where are they dropping off?</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3 = st.columns(3)
    c1.metric("Conversion Rate",  f"{kpis['conversion_rate']}%", delta=f"{kpis['conversion_rate']-2:.2f}% vs 2% target")
    c2.metric("Total Sales",      f"{kpis['sales']:,}")
    c3.metric("Total Leads",      f"{kpis['leads']:,}")
    st.plotly_chart(conversion_trend(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(conversion_by_channel(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(conversion_by_device(df, pal), use_container_width=True)


# ── Revenue Analysis ──────────────────────────────────────────────────────────
elif page == "Revenue Analysis":
    st.markdown('<p class="page-title">💰 Revenue Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Track revenue, spend efficiency and return on investment</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue",    f"${kpis['revenue']:,.0f}")
    c2.metric("Marketing Spend",  f"${kpis['marketing_spend']:,.0f}")
    c3.metric("ROAS",             f"{kpis['roas']}x", delta=f"{kpis['roas']-4:.2f}x vs 4x target")
    c4.metric("Net Profit",       f"${kpis['revenue']-kpis['marketing_spend']:,.0f}")
    st.plotly_chart(revenue_trend(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(revenue_by_channel(df, pal), use_container_width=True)
    with col2:
        roas_camp = df.groupby("Campaign").agg(Rev=("Revenue","sum"), Spend=("Marketing_Spend","sum")).reset_index()
        roas_camp["ROAS"] = (roas_camp["Rev"] / roas_camp["Spend"].replace(0, np.nan)).round(2)
        roas_camp = roas_camp.sort_values("ROAS", ascending=True)
        colors = [cl(pal)["success"] if x >= 4 else (cl(pal)["warning"] if x >= 2 else cl(pal)["danger"]) for x in roas_camp["ROAS"]]
        fig = go.Figure(go.Bar(x=roas_camp["ROAS"], y=roas_camp["Campaign"], orientation="h",
                               marker_color=colors,
                               text=roas_camp["ROAS"].apply(lambda x: f"{x:.2f}x"), textposition="outside"))
        fig.add_vline(x=4, line_dash="dash", line_color=cl(pal)["success"], annotation_text="4x target")
        fig.update_layout(title="ROAS by Campaign", template=get_template(pal), height=320,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)


# ── Customer Acquisition ──────────────────────────────────────────────────────
elif page == "Customer Acquisition":
    st.markdown('<p class="page-title">👥 Customer Acquisition</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Understand the cost and value of acquiring new customers</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("New Customers",  f"{kpis['new_customers']:,}")
    c2.metric("CAC",            f"${kpis['cac']:,.2f}")
    c3.metric("CLV",            f"${kpis['clv']:,.2f}")
    c4.metric("CLV / CAC",      f"{kpis['clv']/kpis['cac']:.1f}x" if kpis['cac'] > 0 else "N/A")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(customer_growth(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(cac_by_channel(df, pal), use_container_width=True)


# ── Engagement Metrics ────────────────────────────────────────────────────────
elif page == "Engagement Metrics":
    st.markdown('<p class="page-title">💡 Engagement Metrics</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">How visitors interact with your website and content</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg Session Duration", f"{kpis['avg_session_duration']:.1f} min")
    c2.metric("Bounce Rate",          f"{kpis['bounce_rate']}%",
              delta=f"{40-kpis['bounce_rate']:.1f}% vs 40% target", delta_color="inverse")
    c3.metric("Pages Per Session",    f"{kpis['pages_per_session']:.2f}")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(engagement_by_channel(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(bounce_trend(df, pal), use_container_width=True)


# ── Social Media ──────────────────────────────────────────────────────────────
elif page == "Social Media":
    st.markdown('<p class="page-title">📱 Social Media Performance</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Track social engagement, growth and platform performance</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Followers",  f"{int(df['Social_Followers'].sum()):,}")
    c2.metric("Total Likes",      f"{int(df['Social_Likes'].sum()):,}")
    c3.metric("Total Shares",     f"{int(df['Social_Shares'].sum()):,}")
    c4.metric("Total Comments",   f"{int(df['Social_Comments'].sum()):,}")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(social_engagement(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(followers_trend(df, pal), use_container_width=True)


# ── Email Marketing ───────────────────────────────────────────────────────────
elif page == "Email Marketing":
    st.markdown('<p class="page-title">📧 Email Marketing</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Measure email campaign effectiveness and subscriber engagement</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Emails Sent",    f"{int(df['Email_Sent'].sum()):,}")
    c2.metric("Open Rate",      f"{kpis['email_open_rate']}%",
              delta=f"{kpis['email_open_rate']-20:.1f}% vs 20% target")
    c3.metric("Click Rate",     f"{kpis['email_click_rate']}%")
    c4.metric("Unsubscribes",   f"{int(df['Email_Unsubscribes'].sum()):,}")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(email_campaign_bars(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(email_performance(df, pal), use_container_width=True)


# ── Time Analysis ─────────────────────────────────────────────────────────────
elif page == "Time Analysis":
    st.markdown('<p class="page-title">📅 Time Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Performance trends over time across key metrics</p>', unsafe_allow_html=True)
    show_active_filters()
    st.plotly_chart(traffic_trend(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(conversion_trend(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(revenue_trend(df, pal), use_container_width=True)
    st.plotly_chart(customer_growth(df, pal), use_container_width=True)


# ── Insights ──────────────────────────────────────────────────────────────────
elif page == "Insights":
    st.markdown('<p class="page-title">🧠 Smart Insights</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Auto-generated marketing observations and recommendations</p>', unsafe_allow_html=True)
    show_active_filters()
    for ins in get_auto_insights(df):
        show_insight(ins)
    st.divider()
    st.markdown("### 🏆 Campaign Leaderboard")
    rank = df.groupby("Campaign").agg(
        Impressions=("Impressions","sum"), Clicks=("Clicks","sum"),
        Sales=("Sales","sum"), Revenue=("Revenue","sum"),
        Spend=("Marketing_Spend","sum"),
    ).round(0)
    rank["CTR %"] = (rank["Clicks"] / rank["Impressions"].replace(0, np.nan) * 100).round(2)
    rank["ROAS"]  = (rank["Revenue"] / rank["Spend"].replace(0, np.nan)).round(2)
    rank = rank.sort_values("ROAS", ascending=False).reset_index()
    rank.insert(0, "Rank", range(1, len(rank)+1))
    rank["Status"] = rank["ROAS"].apply(
        lambda x: "🥇 Top" if x >= 4 else ("🟢 Good" if x >= 2 else ("🟡 Watch" if x >= 1 else "🔴 Poor"))
    )
    st.dataframe(rank, use_container_width=True, hide_index=True)


# ── Export ────────────────────────────────────────────────────────────────────
elif page == "Export":
    st.markdown('<p class="page-title">📤 Reports & Export</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Download your marketing analysis and KPI summaries</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Processed Data")
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        st.download_button("⬇ Download Excel",
                           data=buf.getvalue(), file_name="marketing_data.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
        st.download_button("⬇ Download CSV",
                           data=df.to_csv(index=False),
                           file_name="marketing_data.csv", mime="text/csv",
                           use_container_width=True)
    with col2:
        st.markdown("#### KPI Summary")
        kpi_df = pd.DataFrame([{"Metric": k.replace("_"," ").title(), "Value": v} for k, v in kpis.items()])
        buf2 = io.BytesIO()
        kpi_df.to_excel(buf2, index=False, engine="openpyxl")
        st.download_button("⬇ Download KPI Summary",
                           data=buf2.getvalue(), file_name="marketing_kpis.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    st.divider()
    st.dataframe(pd.DataFrame([{"Metric": k.replace("_"," ").title(), "Value": v} for k, v in kpis.items()]),
                 use_container_width=True, hide_index=True)