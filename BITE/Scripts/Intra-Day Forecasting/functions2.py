# Helper functions for the id3 forecasting jupyter notebooks
import os
import io
import sys
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from entsoe import EntsoePandasClient
from autogluon.timeseries import TimeSeriesDataFrame
import plotly.graph_objects as go
from ipywidgets import interact, widgets
import ipywidgets as widgets

def get_price_data(start: str,
                   end: str,
                   load_from_api: bool = False,
                   file_path: str = None,
                   use_cache: bool = True) -> pd.DataFrame:
    """
    Lädt stündliche Intraday-Preise (ID3, Min, Max) zwischen start und end.
    Konvertiert CET/CEST → UTC, droppt dabei die doppelt vorkommenden DST-Stunden
    bzw. überspringt die nicht-existente Stunde im Frühjahr.
    """

    # 1) Eingaben parsen
    start_dt = datetime.strptime(start, "%Y%m%d")
    end_dt   = datetime.strptime(end,   "%Y%m%d") + timedelta(hours=23, minutes=59)

    # 2) Nur CSV laden?
    if not load_from_api:
        if not file_path or not os.path.exists(file_path):
            raise ValueError("When load_from_api=False you must supply an existing file_path.")
        df = pd.read_csv(file_path, parse_dates=['delivery_hour'])
        if df['delivery_hour'].dt.tz is None:
            df['delivery_hour'] = df['delivery_hour'].dt.tz_localize('UTC')

        start_utc = pd.Timestamp(start_dt).tz_localize('Europe/Berlin').tz_convert('UTC')
        end_utc   = pd.Timestamp(end_dt).tz_localize('Europe/Berlin').tz_convert('UTC')
        df = df[(df.delivery_hour >= start_utc) & (df.delivery_hour <= end_utc)].reset_index(drop=True)
        return df

    # 3) Session für API
    sess = requests.Session()
    sess.headers.update({"User-Agent": "my-thesis-fetcher/1.0"})
    timeout = 10

    # 4) Optionalen Cache laden
    cache_df = None
    if use_cache and file_path and os.path.exists(file_path):
        tmp = pd.read_csv(file_path, parse_dates=['delivery_hour'])
        if tmp['delivery_hour'].dt.tz is None:
            tmp['delivery_hour'] = tmp['delivery_hour'].dt.tz_localize('UTC')
        start_utc = pd.Timestamp(start_dt).tz_localize('Europe/Berlin').tz_convert('UTC')
        end_utc   = pd.Timestamp(end_dt).tz_localize('Europe/Berlin').tz_convert('UTC')
        cache_df = tmp[(tmp.delivery_hour >= start_utc) & (tmp.delivery_hour <= end_utc)].copy()
        print(f"→ Loaded {len(cache_df)} rows from cache")

    # 5) Hilfsiterator Monate
    def month_iter(s, e):
        y, m = s.year, s.month
        while True:
            yield y, m
            if (y, m) == (e.year, e.month):
                break
            m += 1
            if m > 12:
                m, y = 1, y + 1

    # 6) Finder für JSON-Serien
    def find_series(data, target):
        for serie in data:
            if not isinstance(serie, dict) or "name" not in serie:
                continue
            nd = serie["name"]
            txt = ""
            if isinstance(nd, str):
                txt = nd
            elif isinstance(nd, list):
                for e in nd:
                    if isinstance(e, str):
                        txt += " "+e
                    elif isinstance(e, dict):
                        for v in e.values():
                            if isinstance(v, str):
                                txt += " "+v
            elif isinstance(nd, dict):
                for v in nd.values():
                    if isinstance(v, str):
                        txt += " "+v
            if target.lower() in txt.lower():
                return serie["data"]
        raise KeyError(f"Keine Serie mit '{target}' gefunden")

    # 7) Loop über Monate
    times, mins, maxs, id3s = [], [], [], []
    for (y, m) in month_iter(start_dt, end_dt):
        # 7a) Cache prüfen
        if cache_df is not None:
            ms = pd.Timestamp(datetime(y, m, 1)).tz_localize('Europe/Berlin').tz_convert('UTC')
            me = (pd.Timestamp((datetime(y, m, 1) + timedelta(days=32))
                               .replace(day=1) - timedelta(seconds=1))
                  .tz_localize('Europe/Berlin').tz_convert('UTC'))
            mask_mon = (cache_df.delivery_hour >= ms) & (cache_df.delivery_hour <= me)
            expected = int(((me - ms).total_seconds() // 3600) + 1)
            if mask_mon.sum() == expected:
                print(f"✅ {y}-{m:02} already cached")
                continue

        # 7b) JSON holen
        url = (f"https://energy-charts.info/charts/price_spot_market/"
               f"data/de/month_{y}_{m:02}.json")
        print(f"Fetching {y}-{m:02}…", end=" ", flush=True)
        try:
            r = sess.get(url, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            print("OK")
        except Exception as e:
            print(f"FAILED ({e})")
            continue

        # 7c) Daten extrahieren
        arr_min = find_series(data, "Low Price")
        arr_max = find_series(data, "High Price")
        arr_id3 = find_series(data, "ID3-Price")

        # 7d) lokalen Stunden-Index erzeugen (DST-freundlich)
        local_idx = pd.date_range(
            start=pd.Timestamp(year=y, month=m, day=1),
            periods=len(arr_id3),
            freq="h",
            tz="Europe/Berlin",
            ambiguous="infer",           # Okt: doppelte Stunde
            nonexistent="shift_forward"  # März: übersprungene Stunde
        )
        utc_idx = local_idx.tz_convert("UTC")

        # 7e) in kleines DataFrame packen und filtern
        dfm = pd.DataFrame({
            "delivery_hour": utc_idx,
            "min_price":     arr_min,
            "max_price":     arr_max,
            "id3_price":     arr_id3
        })
        start_utc = pd.Timestamp(start_dt).tz_localize('Europe/Berlin').tz_convert('UTC')
        end_utc   = pd.Timestamp(end_dt).tz_localize('Europe/Berlin').tz_convert('UTC')
        dfm = dfm[(dfm.delivery_hour >= start_utc) & (dfm.delivery_hour <= end_utc)]

        # 7f) in Ergebnislisten übernehmen
        times.extend(dfm.delivery_hour.dt.tz_localize(None).to_list())
        mins.extend(dfm.min_price.to_list())
        maxs.extend(dfm.max_price.to_list())
        id3s.extend(dfm.id3_price.to_list())

        time.sleep(0.1)

    # 8) DataFrame bauen und richtig tz-lokalisieren
    df = pd.DataFrame({
        'delivery_hour': times,   # Liste von naiven datetime-Objekten (UTC)
        'min_price':     mins,
        'max_price':     maxs,
        'id3_price':     id3s
    })
    # jetzt die Series in datetime64[ns], dann auf UTC setzen
    df['delivery_hour'] = pd.to_datetime(df['delivery_hour']).dt.tz_localize('UTC')

    if file_path:
        df.to_csv(file_path, index=False)

    return df

def load_entsoe_data(start: str, end: str, api_key: str='b34e664a-666f-4b88-9d77-daff5c2a3ed7', country_code: str = 'DE_LU',
                     filepath: str = 'price_and_wind_solar_forecast.csv', load_from_api: bool = False) -> pd.DataFrame:
    """
    Load ENTSO-E day-ahead price and wind/solar forecast data.

    Parameters:
        api_key (str): ENTSO-E API key
        start (str): Start date in 'YYYYMMDD' format
        end (str): End date in 'YYYYMMDD' format
        country_code (str): Bidding zone (default: 'DE_LU')
        filename (str): Path to save/load CSV file
        load_from_api (bool): If True, download data from API; else, load from CSV

    Returns:
        pd.DataFrame: DataFrame with hourly prices and renewable forecasts
    """
    tz = 'Europe/Berlin'
    start = pd.Timestamp(start, tz=tz)
    end = pd.Timestamp(end, tz=tz)

    if load_from_api:
        client = EntsoePandasClient(api_key=api_key)

        # Load day-ahead prices
        price_series = client.query_day_ahead_prices(country_code, start=start, end=end)
        price_series.index = pd.to_datetime(price_series.index, utc=True).sort_values()
        price_series = price_series.groupby(price_series.index).mean().asfreq('h').interpolate(method='time')
        price_df = price_series.to_frame(name="price")

        # Load wind and solar forecasts
        forecast = client.query_wind_and_solar_forecast(country_code, start=start, end=end)
        forecast.index = pd.to_datetime(forecast.index, utc=True).sort_values()
        forecast = forecast.asfreq('h').interpolate(method='time')

        # Merge datasets
        data = price_df.join(forecast, how='inner')

        # Save to file
        data.to_csv(filepath)
    else:
        data = pd.read_csv(filepath, index_col=0, parse_dates=True)

    return data


def merge_and_clean(id3_prices: pd.DataFrame, entsoe_data: pd.DataFrame) -> pd.DataFrame:
    """
    Merge ID3 price data with ENTSO-E data on delivery_hour, then clean
    delivery_hour to remove DST duplicates/gaps and enforce strict hourly UTC index.

    Parameters
    ----------
    id3_prices : pd.DataFrame
        Must contain 'delivery_hour' (UTC-aware) and columns ['id3_price','min_price','max_price'].
    entsoe_data : pd.DataFrame
        Must contain 'delivery_hour' (UTC-aware) and columns ['price','Solar','Wind Offshore','Wind Onshore'].

    Returns
    -------
    pd.DataFrame
        Columns: ['delivery_hour','id3_price','min_price','max_price','da_price',
                  'Solar','Wind Offshore','Wind Onshore']
        delivery_hour: timezone-aware UTC at strict 1h frequency.
    """
    # 1) Merge on delivery_hour
    merged = (
        id3_prices.set_index('delivery_hour')
                  .join(entsoe_data.set_index('delivery_hour'), how='inner')
                  .reset_index()
    )
    
    # 2) Rename day-ahead price column
    merged['da_price'] = merged['price']
    
    # 3) Select relevant columns
    full_data = merged[[
        'delivery_hour', 'id3_price', 'min_price', 'max_price',
        'da_price', 'Solar', 'Wind Offshore', 'Wind Onshore'
    ]].copy()
    
    # 4) Ensure UTC-aware datetime
    full_data['delivery_hour'] = pd.to_datetime(full_data['delivery_hour'], utc=True)
    
    # 5) Convert to Berlin time, drop DST-edge hours, convert back to UTC
    s = full_data['delivery_hour'].dt.tz_convert('Europe/Berlin')
    s = s.dt.tz_localize(None)
    s = s.dt.tz_localize('Europe/Berlin', ambiguous='NaT', nonexistent='NaT')
    s = s.dt.tz_convert('UTC')
    
    # 6) Apply mask for non-NaT, drop duplicates
    mask = s.notna()
    full_data = full_data.loc[mask].copy()
    full_data['delivery_hour'] = s[mask]
    full_data = full_data.loc[~full_data['delivery_hour'].duplicated(keep='first')].copy()

    # 7) Enforce strict hourly UTC index
    full_data = full_data.set_index('delivery_hour').asfreq('h').reset_index()
    
    return full_data

def feature_engineering(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Create features for BOTH residual-forecasting (id3 - da) and direct ID3 forecasting.

    Columns expected in df:
      - 'delivery_hour' (tz-aware datetime)
      - 'id3_price', 'da_price', 'min_price', 'max_price'
      - 'Solar', 'Wind Offshore', 'Wind Onshore'  (optional but supported)

    Targets (optional via target_lead_hours):
      - 'target_residual' = id3_da_residual at t+lead
      - 'target_id3'      = id3_price at t+lead
    """
    df = df.copy()

    # --- datetime guard ---
    df["delivery_hour"] = pd.to_datetime(df["delivery_hour"], utc=True)

    # --- base targets ---
    df["id3_da_residual"] = df["id3_price"] - df["da_price"]

    # --- time dummies / cyclical encodings ---
    df["hour"] = df["delivery_hour"].dt.hour
    df["weekday"] = df["delivery_hour"].dt.weekday  # 0=Mon
    df['dayofmonth'] = df["delivery_hour"].dt.day
    df['dayofyear'] = df["delivery_hour"].dt.dayofyear
    df['weekofyear'] = df["delivery_hour"].dt.isocalendar().week
    df["month"] = df["delivery_hour"].dt.month
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # --- spread / microstructure proxies ---
    df["range_price"] = df["max_price"] - df["min_price"]
    df["normalized_residual"] = df["id3_da_residual"] / (df["da_price"].abs() + 1e-9)

    # ============= housekeeping ========================
    # Replace infs from ratios with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    return df


def convert_to_forecast_format(df: pd.DataFrame, min_max: bool=False, buy_fc_qt: str=None, sell_fc_qt: str=None, spread_factor: float=None, price_col: str = None) -> pd.DataFrame:
    """
    Converts price and volume DataFrames into BITE-compatible simulation format.
    
    The function ensures proper timezone handling by:
    1. Converting timestamps to CET to determine delivery day
    2. Setting creation time to always be 15:00 CET on the previous day
    3. Converting both times back to UTC for the final output
    4. Properly handling DST transitions using nonexistent='shift_forward' and ambiguous='infer'

    Parameters:
        df (pd.DataFrame): DataFrame with a UTC datetime index and a price column.
        min_max (bool): If True, uses separate buy/sell price columns for min/max pricing.
        price_col (str, optional): Name of the column with price data. If None, uses 'id3_price' or 'mean'.

    Returns:
        pd.DataFrame: DataFrame with 'creation_time', 'delivery_start', 'buy_price', 'sell_price'
                      columns, all in UTC timezone.
    """
    # Determine which price column to use
    if price_col is None:
        if 'id3_price' in df.columns:
            price_col = 'id3_price'
            if min_max:
                buy_price_col = 'min_price'
                sell_price_col = 'max_price'
        elif 'mean' in df.columns:
            price_col = 'mean'
            if min_max and buy_fc_qt is None and sell_fc_qt is None:
                buy_price_col = "0.3"
                sell_price_col = '0.1'
            elif min_max and buy_fc_qt is not None and sell_fc_qt is not None:
                buy_price_col = buy_fc_qt
                sell_price_col = sell_fc_qt
        elif 'price' in df.columns:
            price_col = 'price'
            df.index.name = 'timestamp'
        elif "id3_price_forecast" in df.columns:
            price_col = 'id3_price_forecast'
            if min_max and buy_fc_qt is None and sell_fc_qt is None:
                buy_price_col = "0.3"
                sell_price_col = '0.1'
            elif min_max and buy_fc_qt is not None and sell_fc_qt is not None:
                buy_price_col = buy_fc_qt
                sell_price_col = sell_fc_qt
        else:
            raise ValueError("No 'price' or 'mean' column found. Please specify 'price_col'.")

    # Convert timestamp to CET and calculate setting time (always 15:00 CET on previous day)
    timestamp = df.index.get_level_values("timestamp")
    
    # First convert to UTC if not already timezone-aware
    if timestamp.tz is None:
        utc_timestamp = timestamp.tz_localize('UTC')
    else:
        utc_timestamp = timestamp.tz_convert('UTC')
    
    # Convert to CET to determine the delivery day
    cet_timestamp = utc_timestamp.tz_convert("Europe/Brussels")
    delivery_start_utc = utc_timestamp
    
    # Get the delivery day in CET (floor to start of day)
    delivery_day_cet = cet_timestamp.floor('D')
    
    # Calculate setting time: 15:00 CET on the previous day
    # Remove timezone info first, then add hours, then localize to CET
    setting_date_naive = (delivery_day_cet - pd.Timedelta(days=1)).tz_localize(None).normalize() + pd.Timedelta(hours=15)
    
    # Localize to CET timezone (this handles DST transitions properly)
    setting_time_utc = setting_date_naive.tz_localize("Europe/Brussels", nonexistent='shift_forward', ambiguous='infer').tz_convert('UTC')
    

    # Extract data
    buy_price = df[price_col]
    sell_price = df[price_col]  
    if min_max:
        buy_price = df[buy_price_col]
        sell_price = df[sell_price_col]
        if spread_factor is not None:
            delta= (buy_price-sell_price)/2
            buy_price = buy_price + delta * spread_factor
            sell_price = sell_price - delta * spread_factor


    # Final result
    result = pd.DataFrame({
        'creation_time': setting_time_utc.values,
        'delivery_start': delivery_start_utc.values,
        'buy_price': buy_price.values,
        'sell_price': sell_price.values
    })

    result["creation_time"] = (
        pd.to_datetime(result["creation_time"], utc=True)
    )
    result["delivery_start"] = (
        pd.to_datetime(result["delivery_start"], utc=True)
    )

    return result.reset_index(drop=True)

def prepare_autogluon_timeseries_df(data: pd.DataFrame) -> TimeSeriesDataFrame:
    """
    Prepares a TimeSeriesDataFrame for AutoGluon from a raw DataFrame with datetime index
    and forecast covariates.

    Parameters:
        df (pd.DataFrame): DataFrame with UTC datetime index and columns: 
                           'price', 'Solar', 'Wind Offshore', 'Wind Onshore'.
        item_id (str): Identifier for the time series (used to group the data; default 'DE_LU').

    Returns:
        TimeSeriesDataFrame: Ready-to-use object for AutoGluon training.
    """

    
    # --- Assign single item_id for the entire series ---
    data["item_id"] = "prices"

    # --- Reset index and ensure timestamp is datetime64[ns] ---
    df_reset = data
    df_reset["timestamp"] = df_reset["delivery_hour"]
    df_reset["timestamp"] = pd.to_datetime(df_reset["timestamp"]).dt.tz_localize(None)

    df_reset = df_reset.rename(columns={
        "Wind Offshore": "Wind_Offshore_forecast",
        "Wind Onshore": "Wind_Onshore_forecast",
        "Solar": "Solar_forecast"
    })

    # --- Always include all available columns ---
    ts_df = TimeSeriesDataFrame.from_data_frame(
        df=df_reset,
        id_column="item_id",
        timestamp_column="timestamp"
    )

    return ts_df

def split_dataframe_by_cet_range(df, start_date, end_date):
    # convert your Berlin‐tz start/end into UTC
    start_utc = start_date.tz_convert("UTC")
    end_utc   = end_date.tz_convert("UTC")
    
    # Boolean masks
    before_mask = df["delivery_hour"] < start_utc
    range_mask  = (df["delivery_hour"] >= start_utc) & (df["delivery_hour"] <= end_utc)
    
    before_df         = df.loc[before_mask].reset_index(drop=True)
    selected_range_df = df.loc[range_mask].reset_index(drop=True)
    
    return before_df, selected_range_df


def rolling_predictions(predictor, ts_train, ts_sim, model, step_size=24):
    """
    Rolling 24h forecasting with a causal cutoff:
    - For each forecast, mask NOT-known-in-advance columns in ts_input
      on the previous day AFTER 14:00 UTC.
    - Also mask these columns in known_covariates beyond the cutoff.

    Columns masked: id3_price, min_price, max_price, id3_da_residual,
                    range_price, normalized_residual
    """
    prediction_length = predictor.prediction_length
    item_id = ts_sim.index.get_level_values("item_id")[0]

    # Work on DataFrame copies
    df_train = pd.DataFrame(ts_train)
    df_sim = pd.DataFrame(ts_sim)

    # Only mask columns that actually exist
    leak_cols = [
        "id3_price",
        "min_price",
        "max_price",
        "id3_da_residual",
        "range_price",
        "normalized_residual",
    ]
    leak_cols = [c for c in leak_cols if c in df_sim.columns]

    timestamps = df_sim.index.get_level_values("timestamp").unique()
    results = []

    # roll in steps, but stop when we can still predict a full horizon
    for i in range(0, len(timestamps) - prediction_length + 1, step_size):
        first_pred_ts = timestamps[i]                    # first timestamp to be predicted
        forecast_start = first_pred_ts - pd.Timedelta(hours=1)  # last observed timestamp
        prev_day_midnight = (first_pred_ts - pd.Timedelta(days=1)).normalize()
        cutoff_utc = prev_day_midnight + pd.Timedelta(hours=14)  # 14:00 UTC day before

        # Build observable input up to last observed timestamp
        sim_slice = df_sim[
            (df_sim.index.get_level_values("item_id") == item_id) &
            (df_sim.index.get_level_values("timestamp") <= forecast_start)
        ].copy()

        # Mask leak columns AFTER 14:00 UTC on the previous day within ts_input
        if leak_cols:
            idx_ts = sim_slice.index.get_level_values("timestamp")
            sim_slice.loc[idx_ts > cutoff_utc, leak_cols] = float("nan")

        # Combine with training
        df_input = pd.concat([df_train, sim_slice], axis=0)
        ts_input = TimeSeriesDataFrame.from_data_frame(df_input)

        # Known covariates for the model: pass full frame, but keep it causal too
        covariates = df_sim.copy()
        if leak_cols:
            cov_idx_ts = covariates.index.get_level_values("timestamp")
            covariates.loc[cov_idx_ts > cutoff_utc, leak_cols] = float("nan")
        covariates = TimeSeriesDataFrame.from_data_frame(covariates)

        preds = predictor.predict(ts_input, model=model, known_covariates=covariates)
        results.append(preds)

    return pd.concat(results)


def compare_days_interactive(df1: pd.DataFrame, df2: pd.DataFrame):
    """
    Interactive comparison of hourly buy/sell prices for any two selected dates—
    one from df1, one from df2—with distinct line styles.
    """
    # Ensure datetime conversion
    df1 = df1.copy()
    df2 = df2.copy()
    df1['delivery_start'] = pd.to_datetime(df1['delivery_start'])
    df2['delivery_start'] = pd.to_datetime(df2['delivery_start'])
    
    # Extract date and hour
    for df in (df1, df2):
        df['date'] = df['delivery_start'].dt.date
        df['hour'] = df['delivery_start'].dt.hour

    dates1 = sorted(df1['date'].unique())
    dates2 = sorted(df2['date'].unique())

    @interact(
        day1=widgets.Dropdown(options=dates1, description='Day DF 1'),
        day2=widgets.Dropdown(options=dates2, description='Day DF 2'),
    )
    def _plot(day1, day2):
        sub1 = df1[df1['date'] == day1]
        sub2 = df2[df2['date'] == day2]
        
        fig = go.Figure()
        
        # DF1: solid lines
        fig.add_trace(go.Scatter(
            x=sub1['hour'], y=sub1['buy_price'],
            mode='lines+markers',
            name=f'Buy {day1} (DF1)',
            line=dict(dash='solid')
        ))
        fig.add_trace(go.Scatter(
            x=sub1['hour'], y=sub1['sell_price'],
            mode='lines+markers',
            name=f'Sell {day1} (DF1)',
            line=dict(dash='solid')
        ))
        
        # DF2: dashed lines
        fig.add_trace(go.Scatter(
            x=sub2['hour'], y=sub2['buy_price'],
            mode='lines+markers',
            name=f'Buy {day2} (DF2)',
            line=dict(dash='dash')
        ))
        fig.add_trace(go.Scatter(
            x=sub2['hour'], y=sub2['sell_price'],
            mode='lines+markers',
            name=f'Sell {day2} (DF2)',
            line=dict(dash='dash')
        ))
        
        fig.update_layout(
            title=f'Price comparison: {day1} vs {day2}',
            xaxis_title='Hour of Delivery',
            yaxis_title='Price',
            legend_title='Series',
            hovermode='x unified'
        )
        fig.show()


def evaluate_forecast(df_true, df_pred, stack=True):
    """
    Evaluate forecast performance comparing buy/sell prices per delivery_hour.

    Parameters
    ----------
    df_true : pd.DataFrame
        True prices. Needs columns: delivery_start, buy_price, sell_price.
    df_pred : pd.DataFrame
        Predicted prices. Same columns as df_true.
    stack : bool, default=True
        If True, returns metrics for buy and sell separately.
        If False, returns averaged metrics across both.

    Returns
    -------
    pd.DataFrame
        Metrics (MAE, RMSE, sMAPE, MASE) per stack or averaged.
    """
    # --- prepare ---
    def prep(df):
        out = df.copy()
        out["delivery_hour"] = pd.to_datetime(out["delivery_start"], utc=True)
        out["buy"]  = pd.to_numeric(out["buy_price"], errors="coerce")
        out["sell"] = pd.to_numeric(out["sell_price"], errors="coerce")
        return out[["delivery_hour","buy","sell"]]

    t = prep(df_true)
    p = prep(df_pred)

    # --- align ---
    m = t.merge(p, on="delivery_hour", suffixes=("_true", "_pred"))

    # --- find missing ---
    missing_mask = m[["buy_true","buy_pred","sell_true","sell_pred"]].isna().any(axis=1)
    missing_rows = m.loc[missing_mask, ["delivery_hour","buy_true","buy_pred","sell_true","sell_pred"]]

    # --- drop missing ---
    m = m.dropna(subset=["buy_true","buy_pred","sell_true","sell_pred"])

    # --- metrics ---
    def mae(y, yhat): return np.mean(np.abs(y - yhat))
    def rmse(y, yhat): return np.sqrt(np.mean((y - yhat)**2))
    def smape(y, yhat):
        denom = (np.abs(y) + np.abs(yhat))
        return 100*np.mean(2*np.abs(y - yhat) / np.where(denom==0, 1, denom))
    def mase(y, yhat):
        naive = np.mean(np.abs(np.diff(y)))
        return mae(y, yhat) / (naive if naive != 0 else np.nan)

    if stack:
        metrics = {}
        for col in ["buy", "sell"]:
            yt, yp = m[f"{col}_true"], m[f"{col}_pred"]
            metrics[col] = [mae(yt, yp), rmse(yt, yp), smape(yt, yp), mase(yt, yp)]
        return pd.DataFrame(metrics, index=["MAE","RMSE","sMAPE","MASE"])
    else:
        yt = pd.concat([m["buy_true"], m["sell_true"]])
        yp = pd.concat([m["buy_pred"], m["sell_pred"]])
        return pd.DataFrame({
            "avg": [mae(yt, yp), rmse(yt, yp), smape(yt, yp), mase(yt, yp)]
        }, index=["MAE","RMSE","sMAPE","MASE"])


def add_id3_forecast_from_residuals(training_data: pd.DataFrame,
                                    simulation_data: pd.DataFrame,
                                    *,
                                    add_uncertainty: bool = True) -> pd.DataFrame:
    sim = simulation_data.copy()

    # --- ensure time keys ---
    sim["delivery_hour"] = pd.to_datetime(sim["delivery_hour"], utc=True)
    sim["hour"] = sim["delivery_hour"].dt.hour
    sim["weekday"] = sim["delivery_hour"].dt.weekday

    # --- training set residual stats ---
    td = training_data.copy()
    td["delivery_hour"] = pd.to_datetime(td["delivery_hour"], utc=True)
    td["hour"] = td["delivery_hour"].dt.hour
    td["weekday"] = td["delivery_hour"].dt.weekday

    if "id3_da_residual" not in td.columns:
        td["id3_da_residual"] = td["id3_price"] - td["da_price"]

    resid_global = td["id3_da_residual"].mean()

    resid_hw = td.groupby(["weekday","hour"])["id3_da_residual"].mean().rename("resid_hw").reset_index()
    resid_h  = td.groupby("hour")["id3_da_residual"].mean().rename("resid_h").reset_index()
    resid_w  = td.groupby("weekday")["id3_da_residual"].mean().rename("resid_w").reset_index()

    if add_uncertainty:
        std_hw = td.groupby(["weekday","hour"])["id3_da_residual"].std().rename("std_hw").reset_index()
        std_h  = td.groupby("hour")["id3_da_residual"].std().rename("std_h").reset_index()
        std_w  = td.groupby("weekday")["id3_da_residual"].std().rename("std_w").reset_index()
        global_std = td["id3_da_residual"].std()

    # --- merge + fallback ---
    sim = sim.merge(resid_hw, on=["weekday","hour"], how="left") \
             .merge(resid_h, on="hour", how="left") \
             .merge(resid_w, on="weekday", how="left")

    sim["residual_pred"] = (
        sim["resid_hw"]
          .fillna(sim["resid_h"])
          .fillna(sim["resid_w"])
          .fillna(resid_global)
    )

    sim["id3_price_forecast"] = sim["da_price"] + sim["residual_pred"]

    if add_uncertainty:
        sim = sim.merge(std_hw, on=["weekday","hour"], how="left") \
                 .merge(std_h, on="hour", how="left") \
                 .merge(std_w, on="weekday", how="left")

        sim["residual_std"] = (
            sim["std_hw"]
              .fillna(sim["std_h"])
              .fillna(sim["std_w"])
              .fillna(global_std)
        )
        # Z-scores for different quantiles (assuming normal distribution)
        z_scores = {
            0.1: -1.282,  # 10th percentile
            0.2: -0.842,  # 20th percentile
            0.3: -0.524,  # 30th percentile
            0.4: -0.253,  # 40th percentile
            0.5: 0.0,     # 50th percentile (median)
            0.6: 0.253,   # 60th percentile
            0.7: 0.524,   # 70th percentile
            0.8: 0.842,   # 80th percentile
            0.9: 1.282    # 90th percentile
        }
        
        # Create all quantile forecasts
        for q, z in z_scores.items():
            sim[f"{q}"] = sim["id3_price_forecast"] + z * sim["residual_std"]
        

    # --- tidy up: only forecast + bands ---
    cols = ["id3_price_forecast"]
    if add_uncertainty:
        cols += ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]

    # rename delivery_hour → timestamp and set as index
    sim = sim[["delivery_hour"] + cols].rename(columns={"delivery_hour":"timestamp"})
    sim = sim.set_index("timestamp")

    return sim