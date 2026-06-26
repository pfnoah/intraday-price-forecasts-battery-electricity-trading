import re
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from ipywidgets import interact, widgets, interactive
from IPython.display import display, clear_output

def compare_single_date_pct_sym_id3(df_pct: pd.DataFrame, df_sym: pd.DataFrame):
    """
    Interactive overlay of the 10th/90th percentiles (dotted red), the mean (solid red),
    and realized ID3 price (solid green) for a single chosen date,
    with the area between 10th–90th in translucent red,
    and a draggable legend.
    """
    # copy + ensure datetime
    df1 = df_pct.copy()
    df2 = df_sym.copy()
    df1['delivery_start'] = pd.to_datetime(df1['delivery_start'], utc=True).dt.tz_convert('Europe/Zurich')
    df2['delivery_start'] = pd.to_datetime(df2['delivery_start'], utc=True).dt.tz_convert('Europe/Zurich')

    # extract date + hour
    for df in (df1, df2):
        df['date'] = df['delivery_start'].dt.date
        df['hour'] = df['delivery_start'].dt.hour

    # only keep dates present in both
    common_dates = sorted(set(df1['date']).intersection(df2['date']))

    @interact(
        date=widgets.Dropdown(options=common_dates, description='Date')
    )
    def _plot(date):
        sub1 = df1[df1['date'] == date]
        sub2 = df2[df2['date'] == date]
        x = sub1['hour']

        fig = go.Figure()

        # 10th pct (dotted red)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['0.1'],
            mode='lines',
            name='Forecast 10th pct',
            line=dict(color='red', dash='dot')
        ))
        # 90th pct (dotted red + fill)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['0.9'],
            mode='lines',
            name='Forecast 90th pct',
            line=dict(color='red', dash='dot'),
            fill='tonexty',
            fillcolor='rgba(255,0,0,0.2)'
        ))
        # mean (solid red)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['mean'],
            mode='lines+markers',
            name='Forecast Mean Price',
            line=dict(color='red', dash='solid')
        ))
        # realized ID3 (solid green)
        fig.add_trace(go.Scatter(
            x=sub2['hour'], y=sub2['buy_price'],
            mode='lines+markers',
            name='Realized ID3 Price',
            line=dict(color='green', dash='solid')
        ))

        fig.update_layout(
            title=f'Realized ID3 Prices vs. Probabilistic ID3 Forecast on {date}',
            title_x=0.5,
            xaxis_title='Delivery Hour [CET]',
            yaxis_title='Price [€/MWh]',
            hovermode='x unified'
        )
        fig.update_xaxes(dtick=1, tick0=0, range=[-0.5, 23.5])
        # enable dragging of legend
        fig.show(config={
            'editable': True,
            'edits': {'legendPosition': True}
        })

def compare_single_date_pct_id3_da_res(df_pct: pd.DataFrame, df_sym: pd.DataFrame):
    """
    Interactive overlay of the 10th/90th percentiles (dotted red), the mean (solid red),
    and realized ID3 price (solid green) for a single chosen date,
    with the area between 10th–90th in translucent red,
    and a draggable legend.
    """
    # copy + ensure datetime
    df1 = df_pct.copy()
    df2 = df_sym.copy()
    df1['delivery_start'] = pd.to_datetime(df1['delivery_start']).dt.tz_convert('Europe/Zurich')
    df2['delivery_start'] = pd.to_datetime(df2['delivery_start']).dt.tz_convert('Europe/Zurich')

    # extract date + hour
    for df in (df1, df2):
        df['date'] = df['delivery_start'].dt.date
        df['hour'] = df['delivery_start'].dt.hour

    # only keep dates present in both
    common_dates = sorted(set(df1['date']).intersection(df2['date']))

    @interact(
        date=widgets.Dropdown(options=common_dates, description='Date')
    )
    def _plot(date):
        sub1 = df1[df1['date'] == date]
        sub2 = df2[df2['date'] == date]
        x = sub1['hour']

        fig = go.Figure()

        # 10th pct (dotted red)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['0.1'],
            mode='lines',
            name='Forecast 10th pct',
            line=dict(color='red', dash='dot')
        ))
        # 90th pct (dotted red + fill)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['0.9'],
            mode='lines',
            name='Forecast 90th pct',
            line=dict(color='red', dash='dot'),
            fill='tonexty',
            fillcolor='rgba(255,0,0,0.2)'
        ))
        # mean (solid red)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['mean'],
            mode='lines+markers',
            name='Forecast Mean Price',
            line=dict(color='red', dash='solid')
        ))
        # realized ID3 (solid green)
        fig.add_trace(go.Scatter(
            x=sub2['hour'], y=sub2['buy_price'],
            mode='lines+markers',
            name='Realized ID3 Price',
            line=dict(color='green', dash='solid')
        ))

        fig.update_layout(
            title=f'Realized ID3 Prices vs. Probabilistic ID3-DA Residual Forecast on {date}',
            title_x=0.5,
            xaxis_title='Delivery Hour [CET]',
            yaxis_title='Price [€/MWh]',
            hovermode='x unified'
        )
        fig.update_xaxes(dtick=1, tick0=0, range=[-0.5, 23.5])
        # enable dragging of legend
        fig.show(config={
            'editable': True,
            'edits': {'legendPosition': True}
        })

def compare_single_date_pct_sym_stat_id3(df_pct: pd.DataFrame, df_sym: pd.DataFrame):
    """
    Interactive overlay of the 10th/90th percentiles (dotted red), the mean (solid red),
    and realized ID3 price (solid green) for a single chosen date,
    with the area between 10th–90th in translucent red,
    and a draggable legend.
    """
    # copy + ensure datetime
    df1 = df_pct.copy()
    df2 = df_sym.copy()
    df1['delivery_start'] = pd.to_datetime(df1['delivery_start']).dt.tz_convert('Europe/Zurich')
    df2['delivery_start'] = pd.to_datetime(df2['delivery_start']).dt.tz_convert('Europe/Zurich')

    # extract date + hour
    for df in (df1, df2):
        df['date'] = df['delivery_start'].dt.date
        df['hour'] = df['delivery_start'].dt.hour

    # only keep dates present in both
    common_dates = sorted(set(df1['date']).intersection(df2['date']))

    @interact(
        date=widgets.Dropdown(options=common_dates, description='Date')
    )
    def _plot(date):
        sub1 = df1[df1['date'] == date]
        sub2 = df2[df2['date'] == date]
        x = sub1['hour']

        fig = go.Figure()

        # 10th pct (dotted red)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['0.1'],
            mode='lines',
            name='Forecast 10th pct',
            line=dict(color='red', dash='dot')
        ))
        # 90th pct (dotted red + fill)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['0.9'],
            mode='lines',
            name='Forecast 90th pct',
            line=dict(color='red', dash='dot'),
            fill='tonexty',
            fillcolor='rgba(255,0,0,0.2)'
        ))
        # mean (solid red)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['mean'],
            mode='lines+markers',
            name='Forecast Mean Price',
            line=dict(color='red', dash='solid')
        ))
        # realized ID3 (solid green)
        fig.add_trace(go.Scatter(
            x=sub2['hour'], y=sub2['buy_price'],
            mode='lines+markers',
            name='Realized ID3 Price',
            line=dict(color='green', dash='solid')
        ))

        fig.update_layout(
            title=f'Realized ID3 Prices vs. Naive Statistical ID3 Forecast on {date}',
            title_x=0.5,
            xaxis_title='Delivery Hour [CET]',
            yaxis_title='Price [€/MWh]',
            hovermode='x unified'
        )
        fig.update_xaxes(dtick=1, tick0=0, range=[-0.5, 23.5])
        # enable dragging of legend
        fig.show(config={
            'editable': True,
            'edits': {'legendPosition': True}
        })

def compare_single_date_pct_sym_da(df_pct: pd.DataFrame, df_sym: pd.DataFrame):
    """
    Interactive overlay of the 10th/90th percentiles (dotted red), the mean (solid red),
    and realized ID3 price (solid green) for a single chosen date,
    with the area between 10th–90th in translucent red,
    and a draggable legend.
    """
    # copy + ensure datetime
    df1 = df_pct.copy()
    df2 = df_sym.copy()
    df1['delivery_start'] = pd.to_datetime(df1['delivery_start']).dt.tz_convert('Europe/Zurich')
    df2['delivery_start'] = pd.to_datetime(df2['delivery_start']).dt.tz_convert('Europe/Zurich')

    # extract date + hour
    for df in (df1, df2):
        df['date'] = df['delivery_start'].dt.date
        df['hour'] = df['delivery_start'].dt.hour

    # only keep dates present in both
    common_dates = sorted(set(df1['date']).intersection(df2['date']))

    @interact(
        date=widgets.Dropdown(options=common_dates, description='Date')
    )
    def _plot(date):
        sub1 = df1[df1['date'] == date]
        sub2 = df2[df2['date'] == date]
        x = sub1['hour']

        fig = go.Figure()

        # 10th pct (dotted red)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['0.1'],
            mode='lines',
            name='Forecast 10th pct',
            line=dict(color='red', dash='dot')
        ))
        # 90th pct (dotted red + fill)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['0.9'],
            mode='lines',
            name='Forecast 90th pct',
            line=dict(color='red', dash='dot'),
            fill='tonexty',
            fillcolor='rgba(255,0,0,0.2)'
        ))
        # mean (solid red)
        fig.add_trace(go.Scatter(
            x=x, y=sub1['mean'],
            mode='lines+markers',
            name='Forecast Mean Price',
            line=dict(color='red', dash='solid')
        ))
        # realized ID3 (solid green)
        fig.add_trace(go.Scatter(
            x=sub2['hour'], y=sub2['price'],
            mode='lines+markers',
            name='Realized DA Price',
            line=dict(color='green', dash='solid')
        ))

        fig.update_layout(
            title=f'Realized DA Prices vs. Probabilistic DA Forecast on {date}',
            title_x=0.5,
            xaxis_title='Delivery Hour [CET]',
            yaxis_title='Price [€/MWh]',
            hovermode='x unified'
        )
        fig.update_xaxes(dtick=1, tick0=0, range=[-0.5, 23.5])
        # enable dragging of legend
        fig.show(config={
            'editable': True,
            'edits': {'legendPosition': True}
        })

def interactive_da_price_schedule_plotly(
    df: pd.DataFrame,
    tz: str = "Europe/Zurich",
    time_candidates=("delivery_time", "delivery_start_utc", "delivery_start"),
    price_candidates=("da_price", "price"),
    volume_candidates=("order_volume", "executed_volume", "schedule_volume", "schedule", "da_volume", "volume"),
    optimal: bool = False,  # <<< NEW
):
    """
    Interactively plot price vs. schedule/volume by delivery hour for a selected date.

    If `optimal=True`, the plot switches to:
      - Title: "Realized DA Price vs. Optimal Schedule — <date>"
      - Price legend: "Realized DA Price"
      - Volume legend(s): "Optimal Schedule" (or "Optimal <label>" when multiple series)
    """

    # --- helpers ---
    def _pick_first(cands):
        for c in cands:
            if c in df.columns:
                return c
        raise ValueError(f"None of {cands} found in df columns.")

    def _pick_all(cands, limit=None):
        found = [c for c in cands if c in df.columns]
        return found if limit is None else found[:limit]

    # --- resolve columns ---
    tcol = _pick_first(time_candidates)
    pcol = _pick_first(price_candidates)
    vcols = _pick_all(volume_candidates, limit=3)  # up to 3 volume-like series

    # --- time prep ---
    dfl = df.copy()
    ts = pd.to_datetime(dfl[tcol], errors="coerce")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    ts_local = ts.dt.tz_convert(tz)
    dfl["_ts_local"] = ts_local
    dfl["_date"] = ts_local.dt.date
    dfl["_hour"] = ts_local.dt.hour

    dates = sorted(dfl["_date"].dropna().unique().tolist())
    if not dates:
        raise ValueError("No valid timestamps to build the date dropdown.")

    # --- widgets ---
    date_dd = widgets.Dropdown(options=dates, description="Date", value=dates[0])
    out = widgets.Output()

    nice_label = {
        "order_volume": "Order Volume",
        "executed_volume": "Executed Volume",
        "schedule_volume": "Schedule Volume",
        "schedule": "Schedule",
        "da_volume": "DA Volume",
        "volume": "Volume",
    }

    price_color = "green"
    volume_colors = ["blue", "purple", "orange"]

    # names depending on optimal flag
    price_name = "Realized DA Price" if optimal else "Forecasted DA Price"

    def _vol_legend(base_label: str, n_series: int) -> str:
        if not optimal:
            return base_label
        # If only one volume series, show "Optimal Schedule"
        return "Optimal Schedule" if n_series == 1 else f"Optimal {base_label}"

    def _plot(date):
        with out:
            out.clear_output(wait=True)
            sub = dfl[dfl["_date"] == date].sort_values("_ts_local")
            if sub.empty:
                print(f"No rows for {date}.")
                return

            x = sub["_hour"]
            fig = go.Figure()

            # price (left axis)
            fig.add_trace(go.Scatter(
                x=x, y=sub[pcol],
                mode="lines+markers",
                name=price_name,
                line=dict(color=price_color, dash="solid"),
                hovertemplate="Hour %{x}: %{y:.2f} €/MWh<extra></extra>",
            ))

            # volumes (right axis)
            for i, vcol in enumerate(vcols):
                base = nice_label.get(vcol, vcol)
                vname = _vol_legend(base, len(vcols))
                fig.add_trace(go.Scatter(
                    x=x, y=sub[vcol],
                    mode="lines+markers",
                    name=vname,
                    line=dict(color=volume_colors[i % len(volume_colors)], dash="solid"),
                    yaxis="y2",
                    hovertemplate="Hour %{x}: %{y:.2f} MWh<extra></extra>",
                ))

            title = (
                f"Realized DA Price vs. Corresponding Optimal Schedule on {date}"
                if optimal else
                f"Forecasted DA Price vs. Corresponding Schedule on {date}"
            )

            fig.update_layout(
                title=title,
                title_x=0.5,
                hovermode="x unified",
                xaxis=dict(title="Delivery Hour [CET]", dtick=1, tick0=0, range=[-0.5, 23.5]),
                yaxis=dict(title="Price [€/MWh]"),
                yaxis2=dict(title="Volume [MWh]", overlaying="y", side="right", showgrid=False),
                legend=dict(orientation="v", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                margin=dict(l=60, r=60, t=60, b=40),
            )
            fig.update_xaxes(dtick=1, tick0=0, range=[-0.5, 23.5])

            fig.show(config={"editable": True, "edits": {"legendPosition": True}})

            # missing-value heads-up
            msgs = []
            for vcol in vcols:
                miss = int(sub[vcol].isna().sum())
                if miss:
                    msgs.append(f"{miss} missing in '{vcol}'")
            if msgs:
                print("[Warning]", " | ".join(msgs))

    widgets.interactive_output(_plot, {"date": date_dd})
    display(widgets.VBox([date_dd, out]))

def interactive_da_price_schedule_compare_plotly(
    df_forecast: pd.DataFrame,
    df_optimal: pd.DataFrame,
    *,
    tz: str = "Europe/Zurich",
    time_candidates=("delivery_time", "delivery_start_utc", "delivery_start"),
    price_candidates=("da_price", "price"),
    volume_candidates=("schedule_volume", "schedule", "executed_volume", "order_volume", "da_volume", "volume"),
):
    """
    Interactively compare forecasted vs. optimal DA price & schedule for a chosen date.

    Styling (as requested):
      - Optimal DA Price:   green, solid line
      - Forecasted DA Price: red, dotted line
      - Optimal Schedule:    blue, solid line  (y2 axis)
      - Forecasted Schedule: orange, dotted line (y2 axis)
    """

    # --- helpers ---
    def _pick_first(cands, cols):
        for c in cands:
            if c in cols:
                return c
        raise ValueError(f"None of {cands} found in columns: {list(cols)}")

    def _prep(df, label):
        cols = df.columns
        tcol = _pick_first(time_candidates, cols)
        pcol = _pick_first(price_candidates, cols)
        vcol = _pick_first(volume_candidates, cols)  # exactly one schedule series per df

        dfl = df.copy()
        ts = pd.to_datetime(dfl[tcol], errors="coerce")
        if ts.dt.tz is None:
            # assume UTC if naive, then convert
            ts = ts.dt.tz_localize("UTC")
        ts_local = ts.dt.tz_convert(tz)
        dfl["_ts_local"] = ts_local
        dfl["_date"] = ts_local.dt.date
        dfl["_hour"] = ts_local.dt.hour
        dfl["_pcol"] = dfl[pcol].astype(float)
        dfl["_vcol"] = dfl[vcol].astype(float)
        dfl["_src"] = label
        return dfl[["_ts_local", "_date", "_hour", "_pcol", "_vcol", "_src"]]

    fcast = _prep(df_forecast, "forecast")
    optim = _prep(df_optimal, "optimal")

    # dates to pick (union so you still see if one side is missing)
    dates = sorted(set(fcast["_date"].dropna()).union(set(optim["_date"].dropna())))
    if not dates:
        raise ValueError("No valid timestamps to build the date dropdown.")

    date_dd = widgets.Dropdown(options=dates, description="Date", value=dates[0], layout=widgets.Layout(width="250px"))
    out = widgets.Output()

    def _plot(date):
        with out:
            out.clear_output(wait=True)

            sf = fcast[fcast["_date"] == date].sort_values("_ts_local")
            so = optim[optim["_date"] == date].sort_values("_ts_local")

            # Prepare x-axis hours 0..23 (if present)
            # If a dataset is missing some hours, Plotly handles gaps gracefully.
            fig = go.Figure()

            # --- PRICES ---
            if not so.empty:
                fig.add_trace(go.Scatter(
                    x=so["_hour"], y=so["_pcol"],
                    mode="lines+markers",
                    name="Realized DA Price",
                    line=dict(color="green", dash="solid"),
                    hovertemplate="Hour %{x}: %{y:.2f} €/MWh<extra></extra>",
                ))
            if not sf.empty:
                fig.add_trace(go.Scatter(
                    x=sf["_hour"], y=sf["_pcol"],
                    mode="lines+markers",
                    name="Forecasted DA Price",
                    line=dict(color="red", dash="dot"),
                    hovertemplate="Hour %{x}: %{y:.2f} €/MWh<extra></extra>",
                ))

            # --- SCHEDULES (y2) ---
            if not so.empty:
                fig.add_trace(go.Scatter(
                    x=so["_hour"], y=so["_vcol"],
                    mode="lines+markers",
                    name="Optimal Schedule",
                    line=dict(color="blue", dash="solid"),
                    yaxis="y2",
                    hovertemplate="Hour %{x}: %{y:.2f} MWh<extra></extra>",
                ))
            if not sf.empty:
                fig.add_trace(go.Scatter(
                    x=sf["_hour"], y=sf["_vcol"],
                    mode="lines+markers",
                    name="Forecast Schedule",
                    line=dict(color="orange", dash="dot"),
                    yaxis="y2",
                    hovertemplate="Hour %{x}: %{y:.2f} MWh<extra></extra>",
                ))

            title = f"Forecasted vs. Optimal DA Price & Schedule on {date}"
            fig.update_layout(
                title=title,
                title_x=0.5,
                hovermode="x unified",
                xaxis=dict(title="Delivery Hour [CET]", dtick=1, tick0=0, range=[-0.5, 23.5]),
                yaxis=dict(title="Price [€/MWh]"),
                yaxis2=dict(title="Volume [MWh]", overlaying="y", side="right", showgrid=False),
                legend=dict(orientation="v", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                margin=dict(l=60, r=60, t=60, b=40),
            )

            fig.show(config={"editable": True, "edits": {"legendPosition": True}})

            # Heads-up on missing values
            msgs = []
            if not sf.empty:
                mp = int(sf["_pcol"].isna().sum()); mv = int(sf["_vcol"].isna().sum())
                if mp or mv: msgs.append(f"forecast: {mp} price NA | {mv} schedule NA")
            if not so.empty:
                mp = int(so["_pcol"].isna().sum()); mv = int(so["_vcol"].isna().sum())
                if mp or mv: msgs.append(f"optimal: {mp} price NA | {mv} schedule NA")
            if msgs:
                print("[Warning]", "  |  ".join(msgs))
            if so.empty or sf.empty:
                which = "optimal" if so.empty else "forecast"
                print(f"[Note] No {which} rows for {date}.")

    widgets.interactive_output(_plot, {"date": date_dd})
    display(widgets.VBox([date_dd, out]))

def compare_single_date_pct_id3_vs_da(
    df_da: pd.DataFrame,
    df_id3: pd.DataFrame,
    *,
    price_col: str = "buy_price",           # one column from each df (symmetrical anyway)
    da_label: str = "Day-Ahead Price",
    id3_label: str = "ID3 Price"
):
    """
    Interactive overlay for a single chosen date comparing DA vs. ID3 prices by delivery hour.

    Parameters
    ----------
    df_da : pd.DataFrame
        Columns required: ['creation_time','delivery_start', price_col]
    df_id3 : pd.DataFrame
        Columns required: ['creation_time','delivery_start', price_col]
    price_col : str
        Which column to compare ('buy_price' or 'sell_price'). Default 'buy_price'.
    da_label : str
        Legend label for the first dataframe (DA).
    id3_label : str
        Legend label for the second dataframe (ID3).

    Behavior
    --------
    - Ensures datetimes are tz-aware (UTC if naive).
    - For each dataframe, if multiple rows exist for the same delivery_start,
      keeps the latest (max) creation_time snapshot.
    - Interactively selects a common date and plots both series over delivery hours (0–23).
    - Draggable legend enabled (via Plotly editable config).
    """

    # Copy and ensure datetime (tz-aware)
    da = df_da.copy()
    id3 = df_id3.copy()

    da["creation_time"] = pd.to_datetime(da["creation_time"], utc=True).dt.tz_convert('Europe/Zurich')
    da["delivery_start"] = pd.to_datetime(da["delivery_start"], utc=True).dt.tz_convert('Europe/Zurich')
    id3["creation_time"] = pd.to_datetime(id3["creation_time"], utc=True).dt.tz_convert('Europe/Zurich')
    id3["delivery_start"] = pd.to_datetime(id3["delivery_start"], utc=True).dt.tz_convert('Europe/Zurich')

    # Keep latest snapshot per delivery_start (if duplicates)
    da = da.sort_values("creation_time").groupby("delivery_start", as_index=False).tail(1)
    id3 = id3.sort_values("creation_time").groupby("delivery_start", as_index=False).tail(1)

    # Extract date + hour from delivery_start
    for d in (da, id3):
        d["date"] = d["delivery_start"].dt.date
        d["hour"] = d["delivery_start"].dt.hour

    # Only keep dates present in both
    common_dates = sorted(set(da["date"]).intersection(id3["date"]))
    if not common_dates:
        raise ValueError("No overlapping dates between the two dataframes.")

    @interact(date=widgets.Dropdown(options=common_dates, description="Date"))
    def _plot(date):
        sub_da = da[da["date"] == date][["hour", price_col]].set_index("hour")
        sub_id3 = id3[id3["date"] == date][["hour", price_col]].set_index("hour")

        # Reindex to full 0..23 for clean x-axis; allows gaps if hours are missing
        hours = pd.Index(range(24), name="hour")
        sub_da = sub_da.reindex(hours)
        sub_id3 = sub_id3.reindex(hours)

        fig = go.Figure()

        # DA (red)
        fig.add_trace(go.Scatter(
            x=hours, y=sub_da[price_col],
            mode="lines+markers",
            name=da_label,
            line=dict(color="red", dash="solid")
        ))

        # ID3 (green)
        fig.add_trace(go.Scatter(
            x=hours, y=sub_id3[price_col],
            mode="lines+markers",
            name=id3_label,
            line=dict(color="green", dash="solid")
        ))

        fig.update_layout(
            title=f"{da_label} vs. {id3_label} on {date}",
            title_x=0.5,
            xaxis_title="Delivery Hour [CET]",
            yaxis_title="Price [€/MWh]",
            hovermode="x unified",
            legend=dict(x=0.01, y=0.99)  # starting spot; draggable enabled below
        )
        fig.update_xaxes(dtick=1, tick0=0, range=[-0.5, 23.5])

        # Enable dragging of legend
        fig.show(config={
            "editable": True,
            "edits": {"legendPosition": True}
        })

def explore_bin_targets(df_bins: pd.DataFrame):
    """
    Interactive overlay of buy/sell avg_price bin trajectories for a chosen date & delivery hour.
    Layout and style follow the reference example (white bg, simple axes, unified hover).
    """
    df = df_bins.copy()
    df["delivery_hour"] = pd.to_datetime(df["delivery_hour"], utc=True).dt.tz_convert('Europe/Zurich')
    df["time_bin"] = pd.to_datetime(df["time_bin"], utc=True).dt.tz_convert('Europe/Zurich')
    df["date"] = df["delivery_hour"].dt.date
    df["hour"] = df["delivery_hour"].dt.hour
    df["stack"] = df["stack"].str.lower()

    dates = sorted(df["date"].unique())
    w_date = widgets.Dropdown(options=dates, description="Date", layout=widgets.Layout(width="220px"))

    def hours_for_date(d):
        return sorted(df.loc[df["date"] == d, "hour"].unique())

    w_hour = widgets.Dropdown(options=hours_for_date(dates[0]), description="Hour", layout=widgets.Layout(width="160px"))
    out = widgets.Output()

    def _on_date_change(change):
        if change["name"] == "value":
            hrs = hours_for_date(change["new"])
            w_hour.options = hrs
            if hrs:
                w_hour.value = hrs[0]
            _plot()
    w_date.observe(_on_date_change, names="value")

    def _plot(_=None):
        with out:
            clear_output(wait=True)
            d, h = w_date.value, w_hour.value
            mask = (df["date"] == d) & (df["hour"] == h)
            sub = df.loc[mask].sort_values("time_bin")

            if sub.empty:
                print("No data for this selection.")
                return

            fig = go.Figure()

            for side, color in [("buy", "blue"), ("sell", "green")]:
                s = sub[sub["stack"] == side]
                if not s.empty:
                    fig.add_trace(go.Scatter(
                        x=s["time_bin"],  # center of bin
                        y=s["avg_price"],
                        mode="lines+markers",
                        name=f"{side.capitalize()} Order Price Path",
                        line=dict(color=color, width=2),
                        marker=dict(size=6)
                    ))

            end_h = (h + 1) % 24
            fig.update_layout(
                title=f"Buy vs. Sell Order Price Paths on {d} for Delivery Hour {h}:00–{end_h}:00 (CET)",
                title_x=0.5,
                xaxis_title="Creation Time Bin [CET]",
                yaxis_title="Price [€/MWh]",
                hovermode="x unified",
                legend=dict(
                    orientation="v",
                    yanchor="top", y=0.99,
                    xanchor="left", x=1.02
                )
            )
            fig.show(config={
                "editable": True,
                "edits": {"legendPosition": True}
            })

    _plot()
    w_hour.observe(_plot, names="value")
    display(widgets.HBox([w_date, w_hour]))
    display(out)

def plot_targets_distributions(
    df: pd.DataFrame,
    *,
    q_low: float = 0.1,
    q_high: float = 0.9,
    show_extrema: bool = False,   # plot 0.05 & 0.95 as dotted guides
    title_prefix: str = "Price Path Distributions per Delivery Hour"
):
    """
    Interactive overlay of buy/sell quantile bands per delivery day.
    
    - Buy distribution in blue; Sell distribution in green
    - Shaded area between q_low and q_high for each side
    - Solid line for the 0.5 (median) on each side
    - Optional dotted guides for 0.05 and 0.95

    Expected columns:
      delivery_hour (datetime-like, tz-aware OK)
      buy_q_{p}  and sell_q_{p} for p in {0.05, 0.1, ..., 0.95}
    """

    def _qcol(side: str, q: float) -> str:
        # Format 0.1 -> '0.1', 0.05 -> '0.05'
        qs = ('%g' % q).rstrip('.')  # avoids '0.10'
        return f"{side}_q_{qs}"

    # Basic checks
    needed = ["delivery_hour", _qcol("buy", q_low), _qcol("buy", q_high),
              _qcol("sell", q_low), _qcol("sell", q_high),
              _qcol("buy", 0.5), _qcol("sell", 0.5)]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df_plot = df.copy()
    df_plot["delivery_hour"] = pd.to_datetime(df_plot["delivery_hour"]).dt.tz_convert('Europe/Zurich')
    df_plot["date"] = df_plot["delivery_hour"].dt.date
    df_plot["hour"] = df_plot["delivery_hour"].dt.hour

    dates = sorted(df_plot["date"].unique())

    @interact(
        date=widgets.Dropdown(options=dates, description='Date'),
    )
    def _plot(date):
        sub = df_plot[df_plot["date"] == date].sort_values("hour")
        x = sub["hour"]

        # Resolve column names
        b_lo = _qcol("buy", q_low);  b_hi = _qcol("buy", q_high);  b_md = _qcol("buy", 0.5)
        s_lo = _qcol("sell", q_low); s_hi = _qcol("sell", q_high); s_md = _qcol("sell", 0.5)

        fig = go.Figure()

        # --- BUY (blue) band ---
        fig.add_trace(go.Scatter(
            x=x, y=sub[b_lo], mode='lines', name=f'Buy Orders q={q_low:g}',
            line=dict(color='blue', dash='dot')
        ))
        fig.add_trace(go.Scatter(
            x=x, y=sub[b_hi], mode='lines', name=f'Buy q={q_high:g}',
            line=dict(color='blue', dash='dot'),
            fill='tonexty', fillcolor='rgba(0, 0, 255, 0.15)'
        ))
        # median
        fig.add_trace(go.Scatter(
            x=x, y=sub[b_md], mode='lines+markers', name='Buy Orders median',
            line=dict(color='blue')
        ))

        # optional extrema (0.05 / 0.95)
        if show_extrema:
            for qext in (0.05, 0.95):
                col = _qcol("buy", qext)
                if col in sub.columns:
                    fig.add_trace(go.Scatter(
                        x=x, y=sub[col], mode='lines', name=f'Buy q={qext:g}',
                        line=dict(color='blue', dash='dash')
                    ))

        # --- SELL (green) band ---
        fig.add_trace(go.Scatter(
            x=x, y=sub[s_lo], mode='lines', name=f'Sell Orders q={q_low:g}',
            line=dict(color='green', dash='dot')
        ))
        fig.add_trace(go.Scatter(
            x=x, y=sub[s_hi], mode='lines', name=f'Sell Orders q={q_high:g}',
            line=dict(color='green', dash='dot'),
            fill='tonexty', fillcolor='rgba(0, 128, 0, 0.15)'
        ))
        # median
        fig.add_trace(go.Scatter(
            x=x, y=sub[s_md], mode='lines+markers', name='Sell Orders median',
            line=dict(color='green')
        ))

        # optional extrema (0.05 / 0.95)
        if show_extrema:
            for qext in (0.05, 0.95):
                col = _qcol("sell", qext)
                if col in sub.columns:
                    fig.add_trace(go.Scatter(
                        x=x, y=sub[col], mode='lines', name=f'Sell q={qext:g}',
                        line=dict(color='green', dash='dash')
                    ))

        fig.update_layout(
            title=f"{title_prefix} on {date}",
            title_x=0.5,
            xaxis_title="Delivery Hour [CET]",
            yaxis_title="Price [€/MWh]",
            hovermode="x unified",
            legend=dict(title=None)
        )

        # Nice hourly ticks
        fig.update_xaxes(dtick=1, tick0=0, range=[-0.5, 23.5])

        # Draggable legend like your reference
        fig.show(config={'editable': True, 'edits': {'legendPosition': True}})


def compare_target_forecast_distributions(
    df_target: pd.DataFrame,
    df_forecast: pd.DataFrame,
    *,
    title_prefix: str = "Targets vs Forecast Quantiles per Delivery Hour",
    default_buy_q: float = 0.95,
    default_sell_q: float = 0.05,
    line_width: int = 2,
    forecast_dash: str = "dash"  # 'solid' | 'dash' | 'dot' etc.
):
    """
    Interactive overlay of chosen buy/sell quantiles from the target distribution
    against the same quantiles from the forecast distribution.

    Colors:
      - Target: buy=blue, sell=green (matches your reference)
      - Forecast: buy=red, sell=orange

    Expected columns in both dataframes:
      - 'delivery_hour' (datetime-like; tz-aware OK)
      - 'buy_q_<q>' and 'sell_q_<q>' for various quantiles, e.g. 'buy_q_0.1', 'sell_q_0.9', etc.

    Notes:
      - The widget only lists quantiles available in BOTH dfs for each stack.
      - Dates dropdown is the intersection of available dates in both dfs.
    """

    def _ensure_dt(df):
        out = df.copy()
        out["delivery_hour"] = pd.to_datetime(out["delivery_hour"]).dt.tz_convert('Europe/Zurich')
        out["date"] = out["delivery_hour"].dt.date
        out["hour"] = out["delivery_hour"].dt.hour
        return out

    def _parse_quantiles(cols, side):
        """
        From columns like 'buy_q_0.05', 'sell_q_0.5' -> return sorted list of floats.
        """
        prefix = f"{side}_q_"
        qs = []
        for c in cols:
            if c.startswith(prefix):
                try:
                    q = float(c.split(prefix, 1)[1])
                    qs.append(q)
                except ValueError:
                    pass
        return sorted(set(qs))

    def _qcol(side, q):
        # normalize quantile string to match columns like '0.05' and '0.1'
        # We’ll format with minimal trailing zeros, but also try fallback match.
        candidates = [f"{side}_q_{q:g}", f"{side}_q_{q:.2f}", f"{side}_q_{q:.3f}"]
        return candidates

    # --- Prep ---
    t = _ensure_dt(df_target)
    f = _ensure_dt(df_forecast)

    common_dates = sorted(set(t["date"]).intersection(f["date"]))
    if not common_dates:
        raise ValueError("No overlapping dates between target and forecast data.")

    # Available quantiles per stack in BOTH dfs
    t_buy_qs  = set(_parse_quantiles(t.columns, "buy"))
    f_buy_qs  = set(_parse_quantiles(f.columns, "buy"))
    t_sell_qs = set(_parse_quantiles(t.columns, "sell"))
    f_sell_qs = set(_parse_quantiles(f.columns, "sell"))

    buy_q_choices  = sorted(t_buy_qs.intersection(f_buy_qs))
    sell_q_choices = sorted(t_sell_qs.intersection(f_sell_qs))

    if not buy_q_choices:
        raise ValueError("No overlapping BUY quantiles between target and forecast.")
    if not sell_q_choices:
        raise ValueError("No overlapping SELL quantiles between target and forecast.")

    # pick defaults if not present
    if default_buy_q not in buy_q_choices:
        default_buy_q = buy_q_choices[0]
    if default_sell_q not in sell_q_choices:
        default_sell_q = sell_q_choices[0]

    # Widgets
    w_date = widgets.Dropdown(options=common_dates, description="Date")
    w_buyq = widgets.Dropdown(options=buy_q_choices, value=default_buy_q, description="Buy q")
    w_selq = widgets.Dropdown(options=sell_q_choices, value=default_sell_q, description="Sell q")

    def _resolve_col(df_sub, side, q):
        """
        Try multiple numeric string formats to find matching column.
        """
        for cand in _qcol(side, q):
            if cand in df_sub.columns:
                return cand
        # if not found, try a tolerant search among that side's columns
        prefix = f"{side}_q_"
        for c in df_sub.columns:
            if c.startswith(prefix):
                try:
                    if abs(float(c.split(prefix, 1)[1]) - float(q)) < 1e-9:
                        return c
                except Exception:
                    pass
        raise KeyError(f"Column for side='{side}' and q={q} not found.")

    def _plot(date, buy_q, sell_q):
        sub_t = t[t["date"] == date].sort_values("hour")
        sub_f = f[f["date"] == date].sort_values("hour")

        if sub_t.empty or sub_f.empty:
            with out_box:
                print("No data for the selected date in one of the dataframes.")
            return

        x = sub_t["hour"]

        # Resolve cols
        tb = _resolve_col(sub_t, "buy",  buy_q)
        ts = _resolve_col(sub_t, "sell", sell_q)
        fb = _resolve_col(sub_f, "buy",  buy_q)
        fs = _resolve_col(sub_f, "sell", sell_q)

        fig = go.Figure()

        # TARGET lines
        fig.add_trace(go.Scatter(
            x=x, y=sub_t[tb], mode="lines+markers", name=f"Target Buy q={buy_q:g}",
            line=dict(color="blue", width=line_width)
        ))
        fig.add_trace(go.Scatter(
            x=x, y=sub_t[ts], mode="lines+markers", name=f"Target Sell q={sell_q:g}",
            line=dict(color="green", width=line_width)
        ))

        # FORECAST lines
        fig.add_trace(go.Scatter(
            x=x, y=sub_f[fb], mode="lines+markers", name=f"Forecast Buy q={buy_q:g}",
            line=dict(color="red", width=line_width, dash=forecast_dash)
        ))
        fig.add_trace(go.Scatter(
            x=x, y=sub_f[fs], mode="lines+markers", name=f"Forecast Sell q={sell_q:g}",
            line=dict(color="orange", width=line_width, dash=forecast_dash)
        ))

        fig.update_layout(
            title=f"{title_prefix} on {date}",
            title_x=0.5,
            xaxis_title="Delivery Hour [CET]",
            yaxis_title="Price [€/MWh]",
            hovermode="x unified",
            legend=dict(title=None)
        )
        fig.update_xaxes(dtick=1, tick0=0, range=[-0.5, 23.5])
        fig.show(config={"editable": True, "edits": {"legendPosition": True}})

    ui = widgets.HBox([w_date, w_buyq, w_selq])
    out = interactive(_plot, date=w_date, buy_q=w_buyq, sell_q=w_selq)
    display(ui, out)

def explore_distribution_vs_normal(df_bins: pd.DataFrame, bins: float=20):
    """
    Plot the buy/sell order distributions for a selected day and delivery hour,
    overlayed with a normal distribution curve for comparison.
    """

    df = df_bins.copy()
    df["delivery_hour"] = pd.to_datetime(df["delivery_hour"], utc=True).dt.tz_convert('Europe/Zurich')
    df["time_bin"] = pd.to_datetime(df["time_bin"], utc=True).dt.tz_convert('Europe/Zurich')
    df["date"] = df["delivery_hour"].dt.date
    df["hour"] = df["delivery_hour"].dt.hour
    df["stack"] = df["stack"].str.lower()

    dates = sorted(df["date"].unique())
    w_date = widgets.Dropdown(options=dates, description="Date", layout=widgets.Layout(width="220px"))

    def hours_for_date(d):
        return sorted(df.loc[df["date"] == d, "hour"].unique())

    w_hour = widgets.Dropdown(options=hours_for_date(dates[0]), description="Hour", layout=widgets.Layout(width="160px"))
    out = widgets.Output()

    def _on_date_change(change):
        if change["name"] == "value":
            hrs = hours_for_date(change["new"])
            w_hour.options = hrs
            if hrs:
                w_hour.value = hrs[0]
            _plot()
    w_date.observe(_on_date_change, names="value")

    def _plot(_=None):
        with out:
            clear_output(wait=True)
            d, h = w_date.value, w_hour.value
            mask = (df["date"] == d) & (df["hour"] == h)
            sub = df.loc[mask]

            if sub.empty:
                print("No data for this selection.")
                return

            fig = go.Figure()

            for side, color in [("buy", "blue"), ("sell", "green")]:
                s = sub[sub["stack"] == side]
                if not s.empty:
                    values = s["avg_price"].dropna().values
                    if len(values) > 1:
                        mean, std = np.mean(values), np.std(values)
                        x_range = np.linspace(mean - 6 * std, mean + 6 * std, 200)
                        y_norm = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_range - mean) / std) ** 2)

                        fig.add_trace(go.Histogram(
                            x=values,
                            histnorm="probability density",
                            nbinsx=bins,
                            name=f"{side.capitalize()} Orders Histogram",
                            marker=dict(color=color),
                            opacity=0.5
                        ))

                        fig.add_trace(go.Scatter(
                            x=x_range,
                            y=y_norm,
                            mode="lines",
                            line=dict(color=color, width=2),
                            name=f"{side.capitalize()} Orders Normal Distribution Fit"
                        ))

            end_h = (h + 1) % 24
            fig.update_layout(
                title=f"Distribution of Buy/Sell Orders using {bins} Bins on {d} for Delivery Hour {h}:00–{end_h}:00 (CET)",
                title_x=0.5,  # center title
                xaxis_title="Price [€/MWh]",
                yaxis_title="Probability Density",
                hovermode="x unified",
                legend=dict(
                    orientation="v",   # vertical legend
                    yanchor="top", y=0.99,
                    xanchor="left", x=1.02
                )
            )
            fig.show(config={"editable": True, "edits": {"legendPosition": True}})

    _plot()
    w_hour.observe(_plot, names="value")
    display(widgets.HBox([w_date, w_hour]))
    display(out)
