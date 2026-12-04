"""Interactive figures for saved owner backtests."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bess_optimizer.market import MADRID

STRATEGY = "#087f74"
HINDSIGHT = "#5b709d"
LOSS = "#ba4455"
IMPORT = "#4965b4"
GRID = "rgba(107, 125, 149, 0.22)"
LIMIT = "rgba(107, 125, 149, 0.65)"
MARKET_NAMES = {
    "DA": "Day-ahead",
    "Continuous": "Continuous intraday",
    "aFRR energy": "aFRR balancing energy",
}


def style(figure, height, *, hovermode="x unified"):
    figure.update_layout(
        height=height, margin=dict(l=12, r=16, t=48, b=14), hovermode=hovermode,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font_size=12, traceorder="normal"),
        hoverlabel=dict(namelength=-1),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=LIMIT, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=LIMIT, automargin=True)
    return figure


def profit_history(daily):
    """Compare cumulative profits and locate losing days on the same timeline."""
    cash = daily[["strategy_eur", "reference_eur", "reference_upper_eur"]].sort_index().cumsum()
    daily = daily.reindex(cash.index)
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.63, .37], vertical_spacing=.09)
    mode = "lines+markers" if len(cash) <= 21 else "lines"
    figure.add_trace(go.Scatter(
        x=cash.index, y=cash.reference_eur, name="Verified hindsight", mode=mode,
        line=dict(color=HINDSIGHT, width=2, dash="dash"), marker_size=6, hovertemplate="€%{y:,.2f}",
    ), row=1, col=1)
    if (cash.reference_upper_eur - cash.reference_eur).ge(.005).any():
        figure.add_trace(go.Scatter(
            x=cash.index, y=cash.reference_upper_eur, name="Hindsight upper bound",
            mode="lines+markers" if len(cash) == 1 else "lines", marker_size=5,
            fill="tonexty", fillcolor="rgba(91,112,157,.15)",
            line=dict(color=HINDSIGHT, width=1.5, dash="dot"), hovertemplate="€%{y:,.2f}",
        ), row=1, col=1)
    figure.add_trace(go.Scatter(
        x=cash.index, y=cash.strategy_eur, name="Your strategy", mode=mode, legendrank=1,
        line=dict(color=STRATEGY, width=3), marker_size=7, hovertemplate="€%{y:,.2f}",
    ), row=1, col=1)
    figure.add_trace(go.Bar(
        x=daily.index, y=daily.strategy_eur, name="Daily net profit", showlegend=False,
        marker_color=[LOSS if value < -.005 else STRATEGY for value in daily.strategy_eur],
        hovertemplate="Daily net: €%{y:,.2f}<extra></extra>",
    ), row=2, col=1)
    first, last = cash.index[0], cash.index[-1]
    tick_days = max(1, ((last - first).days + 4) // 5)
    figure.update_xaxes(
        showgrid=False, hoverformat="%d %b %Y",
        tickformat="%d %b" if first.year == last.year else "%d %b %Y",
        tick0=first, dtick=tick_days * 86_400_000,
    )
    figure.update_xaxes(title_text="Delivery date", row=2, col=1)
    figure.update_yaxes(title_text="Cumulative profit (€)", tickformat="~s", rangemode="tozero", row=1, col=1)
    figure.update_yaxes(title_text="Daily profit (€)", tickformat="~s", rangemode="tozero", row=2, col=1)
    return style(figure, 450)


def market_contribution(market):
    """Compare the signed cash allocations from the two combined schedules."""
    names = market.market.replace(MARKET_NAMES)
    figure = go.Figure()
    for column, label, color in (("strategy_eur", "Your strategy", STRATEGY),
                                 ("reference_eur", "Verified hindsight", HINDSIGHT)):
        figure.add_bar(
            x=market[column], y=names, orientation="h", name=label, marker_color=color,
            hovertemplate="€%{x:,.2f}",
        )
    figure.update_layout(barmode="group", bargap=.32, bargroupgap=.12)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    figure.update_xaxes(title_text="Cash contribution (€)", tickformat="~s", rangemode="tozero")
    return style(figure, max(260, 100 + 47 * len(market)), hovermode="y unified")


def monthly_profit(monthly):
    """Compare like-for-like calendar months within the tested dates."""
    months = pd.to_datetime(monthly.month, format="%Y-%m").dt.strftime("%b %Y")
    figure = go.Figure()
    for column, label, color in (("strategy_eur", "Your strategy", STRATEGY),
                                 ("reference_eur", "Verified hindsight", HINDSIGHT)):
        figure.add_bar(
            x=months, y=monthly[column], name=label, marker_color=color, customdata=monthly.days,
            hovertemplate="€%{y:,.2f} · %{customdata} tested days",
        )
    figure.update_layout(barmode="group", bargap=.33, bargroupgap=.12)
    figure.update_xaxes(showgrid=False, type="category", title_text="Delivery month")
    figure.update_yaxes(title_text="Monthly net profit (€)", tickformat="~s", rangemode="tozero")
    return style(figure, 320)


def schedule_intervals(schedule):
    utc = pd.to_datetime(schedule.delivery_utc, utc=True, format="mixed").sort_values()
    day = schedule.loc[utc.index].copy()
    duration = pd.to_timedelta(day.duration_minutes, unit="min")
    day["Start"] = utc.dt.tz_convert(MADRID)
    day["End"] = (utc + duration).dt.tz_convert(MADRID)
    day["Import (MW)"] = day.imported_mwh / (day.duration_minutes / 60)
    day["Export (MW)"] = day.exported_mwh / (day.duration_minutes / 60)
    return day


def battery_schedule(day, *, opening, battery):
    """Align physical dispatch, stored energy and awarded reserve in delivery time."""
    elapsed = (day.Start - day.Start.iat[0]).dt.total_seconds() / 3600
    widths = day.duration_minutes / 60
    ends = elapsed + widths
    starts_label = day.Start.dt.strftime("%H:%M %Z")
    ends_label = day.End.dt.strftime("%H:%M %Z")
    interval_labels = starts_label + "–" + ends_label
    reserve = {"reserve_up_mw", "reserve_down_mw"}.issubset(day) and (
        day[["reserve_up_mw", "reserve_down_mw"]].abs().max().max() > 1e-6
    )
    count = 3 if reserve else 2
    figure = make_subplots(rows=count, cols=1, shared_xaxes=True, vertical_spacing=.075,
                           row_heights=[.37, .37, .26] if reserve else [.5, .5])
    state = pd.concat([pd.Series([opening]), day.soc_mwh], ignore_index=True)
    figure.add_trace(go.Scatter(
        x=[0., *ends], y=state, customdata=[starts_label.iat[0], *ends_label], name="Stored energy",
        mode="lines", fill="tozeroy", fillcolor="rgba(8,127,116,.13)",
        line=dict(color=STRATEGY, width=2.7), hovertemplate="%{customdata}<br>%{y:,.2f} MWh",
    ), row=1, col=1)
    figure.update_yaxes(title_text="Stored energy (MWh)", rangemode="tozero", row=1, col=1)

    def power_bar(name, value, color, row, direction):
        figure.add_trace(go.Bar(
            x=elapsed + widths / 2, width=widths, y=direction * value, name=name,
            customdata=interval_labels, marker_color=color, hovertemplate="%{customdata}<br>%{y:+.2f} MW",
        ), row=row, col=1)

    power_bar("Discharging", day["Export (MW)"], STRATEGY, 2, 1)
    power_bar("Charging", day["Import (MW)"], IMPORT, 2, -1)
    figure.update_yaxes(title_text="Grid power (MW)", rangemode="tozero", row=2, col=1)
    if reserve:
        power_bar("Up reserve awarded", day.reserve_up_mw, "#9463b7", 3, 1)
        power_bar("Down reserve awarded", day.reserve_down_mw, "#ba85bf", 3, -1)
        figure.update_yaxes(title_text="aFRR capacity (MW)", rangemode="tozero", row=3, col=1)
    for value, row in ((battery.get("usable_mwh"), 1), (battery.get("export_mw"), 2),
                       (-battery["import_mw"] if "import_mw" in battery else None, 2)):
        if value is not None:
            figure.add_hline(y=value, line_width=1, line_color=LIMIT, line_dash="dot", row=row, col=1)

    # Position intervals on elapsed time and label ticks in Spain local time.
    # This keeps the two occurrences of 02:00 separate on a winter-clock day.
    hours = ends.iat[-1]
    ticks = day.Start.dt.minute.eq(0) & day.Start.dt.hour.mod(4).eq(0)
    labels = day.Start[ticks].dt.strftime("%H:%M")
    figure.update_xaxes(range=[0, hours], tickvals=[*elapsed[ticks], hours], ticktext=[*labels, "24:00"])
    figure.update_xaxes(title_text="Delivery time in mainland Spain", row=count, col=1)
    figure.update_layout(barmode="relative")
    return style(figure, 610 if reserve else 465, hovermode="closest")
