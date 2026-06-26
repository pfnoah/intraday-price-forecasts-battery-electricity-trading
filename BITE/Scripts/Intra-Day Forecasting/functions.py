# Helper functions for the naive forecasting jupyter notebooks
import pandas as pd
import numpy as np
import sys
from typing import Any, Dict, List, Union, Optional, Sequence, Iterable, Tuple
import bite
import re
import pickle
import os
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from ipywidgets import interact, widgets
import ipywidgets as widgets
from IPython.display import display, clear_output
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
        RBF, Matern, RationalQuadratic, ExpSineSquared, DotProduct,
        ConstantKernel as C, WhiteKernel
    )
from scipy.stats import norm
import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis

def generate_price_vol_map(
    start_date: Union[str, pd.Timestamp],
    end_date: Union[str, pd.Timestamp],
    bin_path: str,
    params: Dict[str, float],
    vol_steps: List[int] = [-10, -5, -1, 0, 1, 5, 10],
    frequency_seconds: int = 0,
    from_file: bool = False,
    file_path: str = r"C:\Users\noahp\OneDrive - ETH Zurich\Schule\Fächer\Master\Semester 4\Masterarbeit\Code\intraday-price-forecasts-for-battery-electricity-trading\BITE\Data\price_vol_map.pkl",
    combine: bool = True
) -> Union[List[Any], pd.DataFrame]:
    """
    Run BITE simulation over orderbook bins or load result from file.

    Parameters:
        start_date (str or pd.Timestamp): Start date (ISO or Timestamp).
        end_date (str or pd.Timestamp): End date (ISO or Timestamp).
        bin_path (str): Path to orderbook binary directory.
        params (dict): Simulation parameters (e.g., tec_delay, fixed_solve_time, solve_frequency).
        vol_steps (list): List of volumes (in MWh) to simulate.
        frequency_seconds (int): Frequency of simulation in seconds.
        from_file (bool): Load results from pickle if exists.
        file_path (str): Path to pickle file for caching results.
        combine (bool): If True, returns a single DataFrame combining all days.

    Returns:
        List[dict] or pd.DataFrame: If combine=False: list of dicts with 'datetime' and 'vol_price_map'.
                                 If combine=True: one DataFrame with all vol_price_map rows and a 'date' column.
    """
    # Try loading from cache
    if from_file and os.path.exists(file_path):
        with open(file_path, "rb") as f:
            return pickle.load(f)

    # Parse timestamps
    def to_berlin(ts):
        if isinstance(ts, str):
            return pd.Timestamp(ts).tz_localize("Europe/Berlin")
        return ts.tz_convert("Europe/Berlin") if ts.tzinfo else ts.tz_localize("Europe/Berlin")

    start_ts = to_berlin(start_date)
    end_ts = to_berlin(end_date)

    sim = bite.Simulation(start_ts, end_ts, **params)
    lob_paths = sim.get_data_bins_for_each_day(str(bin_path), start_ts, end_ts)
    print("Number of files to be read:", len(lob_paths))

    results = []
    combined_list = []
    vol_array = np.array(vol_steps)

    for i, path in enumerate(lob_paths):
        sim.add_bin_to_orderqueue(path)
        vol_price_map = sim.return_vol_price_pairs(
            i == len(lob_paths) - 1,
            frequency_seconds,
            vol_array
        )
        vol_price_map=vol_price_map.replace(-21474836.48, np.nan) 

        # Extract date
        match = re.search(r"orderbook_(\d{4}-\d{2}-\d{2})\.bin", path)
        if not match:
            raise ValueError(f"Could not extract date from path: {path}")
        date = pd.Timestamp(match.group(1)).tz_localize("Europe/Berlin")

        if combine:
            # Tag and accumulate
            df = vol_price_map.copy()
            df['date'] = date
            combined_list.append(df)
        else:
            # Original per-day structure
            results.append({
                "datetime": date,
                "vol_price_map": vol_price_map
            })

    # Finalize output
    if combine:
        combined_df = pd.concat(combined_list, ignore_index=True)
        # Cache combined DataFrame
        with open(file_path, "wb") as f:
            pickle.dump(combined_df, f)
        return combined_df
    else:
        # Cache list of dicts
        with open(file_path, "wb") as f:
            pickle.dump(results, f)
        return results


def create_real_bin_targets(
    df: pd.DataFrame,
    start_date: Optional[Union[str, pd.Timestamp]] = None,
    end_date: Optional[Union[str, pd.Timestamp]] = None,
    time_col: str = 'current_time',
    delivery_col: str = 'delivery_hour',
    price_col: str = 'avg_price',
    stack_col: str = 'type',
    bin_freq: str = '5min',
    use_interarrival_weights: bool = True
) -> pd.DataFrame:
    """
    Simplified bin target generation using pandas aggregations.

    Steps:
      - Filter by delivery date if provided.
      - Floor timestamps to whole seconds.
      - *NEW*: Collapse duplicates per (delivery_hour, second, stack) by averaging price columns.
      - Compute interarrival (if enabled).
      - Bin to `bin_freq` and aggregate weighted/simple stats.
    """
    import numpy as np
    df = df.copy()

    # Ensure timezone-aware datetimes
    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    df[delivery_col] = pd.to_datetime(df[delivery_col], utc=True)

    # Filter by date range (on delivery start)
    if start_date is not None:
        df = df[df[delivery_col] >= pd.to_datetime(start_date)]
    if end_date is not None:
        df = df[df[delivery_col] <= pd.to_datetime(end_date)]
    if df.empty:
        return pd.DataFrame()

    # Normalize stack into a dedicated column
    df['stack'] = df[stack_col].str.lower()

    # Floor to whole seconds (avoid shifting events forward in time)
    df[time_col] = df[time_col].dt.floor('1s')

    # --- NEW: per-second collapse (average duplicates at same second) ---
    # Build aggregation map: always average `price_col`; also average `worst_price` if present
    agg_map = {price_col: 'mean'}
    if 'worst_price' in df.columns:
        agg_map['worst_price'] = 'mean'

    # If you had other numeric columns you want to preserve, add them to agg_map as needed.
    df = (df
          .groupby([delivery_col, time_col, 'stack'], as_index=False)
          .agg(agg_map))

    # Interarrival weights (computed AFTER collapsing to one row per second)
    if use_interarrival_weights and not df.empty:
        df = df.sort_values([delivery_col, 'stack', time_col])
        inter = (df.groupby([delivery_col, 'stack'])[time_col]
                   .diff()
                   .dt.total_seconds()
                   .fillna(0))
        df['interarrival'] = inter
        # Drop first-in-chain zeros so weights > 0
        df = df[df['interarrival'] > 0]

    if df.empty:
        return pd.DataFrame()

    # Bin times
    df['time_bin'] = df[time_col].dt.floor(bin_freq)

    # Grouping
    gb = df.groupby([delivery_col, 'time_bin', 'stack'])

    # Weighted average helper
    def weighted_avg_price(x: pd.DataFrame) -> float:
        if x.empty:
            return np.nan
        if use_interarrival_weights and ('interarrival' in x):
            w = x['interarrival']
            if w.sum() > 0:
                return np.average(x[price_col], weights=w)
        return x[price_col].mean()

    # Aggregate traditional metrics
    trad = gb.apply(lambda x: pd.Series({
        'avg_price': weighted_avg_price(x),
        'min_price': x[price_col].min(),
        'max_price': x[price_col].max(),
        'std_price': x[price_col].std(ddof=1),
        'median_price': x[price_col].median(),
        'skew_price': x[price_col].skew() if len(x) > 2 else 0.0,
        'kurt_price': x[price_col].kurtosis() if len(x) > 3 else 0.0,
        'count': len(x)
    }))

    # Return tidy frame
    result = trad.reset_index()
    return result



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
    

def rolling_avg_price_path(
    bin_targets: pd.DataFrame,
    start_date: str,
    end_date: str,
    window_days: int = 365,
    weights: Optional[List[float]] = None
) -> pd.DataFrame:
    """
    Rolling prediction of next-day average price paths using a simple historical average model.
    Works with output from create_real_bin_targets which has columns:
    delivery_hour, time_bin, stack, avg_price, min_price, max_price, std_price, 
    median_price, skew_price, kurt_price, count

    :param bin_targets: DataFrame output from create_real_bin_targets
    :param start_date: Start date for predictions 
    :param end_date: End date for predictions
    :param window_days: Number of historical days to use for averaging
    :param weights: Optional list of length `window_days` summing to 1. 
                    weights[0] is for data 1 day before the reference date,
                    weights[1] for 2 days before, …, weights[window_days-1] for `window_days` days before.
    """
    if weights is not None:
        if len(weights) != window_days or not np.isclose(sum(weights), 1.0):
            raise ValueError("`weights` must be a list of length `window_days` that sums to 1")

    all_preds = []
    dates = pd.date_range(start=start_date, end=end_date, freq='D')

    # Prepare the dataframe
    df = bin_targets.copy()
    df['delivery_hour'] = pd.to_datetime(df['delivery_hour'], utc=True)
    df['time_bin'] = pd.to_datetime(df['time_bin'], utc=True)

    for date in dates:
        forecast_day = pd.to_datetime(date).date()
        ref_date = pd.to_datetime(date) - timedelta(days=1)
        start_hist = ref_date - timedelta(days=window_days)

        # Get timezone from the data
        tz = df['delivery_hour'].dt.tz
        if tz is not None:
            start_hist = start_hist.tz_localize(tz)
            ref_date = ref_date.tz_localize(tz)

        # Filter historical data by delivery date range
        hist_mask = (df['delivery_hour'] >= start_hist) & (df['time_bin'] <= (ref_date + timedelta(hours=14)))
        hist = df.loc[hist_mask].copy()

        if hist.empty:
            print(f"No historical data available for {forecast_day}. Skipping.")
            continue

        # Apply day-level weights if provided
        if weights is not None:
            hist['day_offset'] = (
                (ref_date.normalize() - hist['delivery_hour'].dt.normalize()).dt.days
            )
            hist['day_weight'] = hist['day_offset'].apply(
                lambda x: weights[x-1] if 1 <= x <= window_days else 0.0
            )
            # Filter out records with zero weight
            hist = hist[hist['day_weight'] > 0]

        if hist.empty:
            print(f"No weighted data for {forecast_day}. Skipping.")
            continue

        # Group by hour, time_bin, and stack to compute weighted averages
        # Extract hour from delivery_hour for grouping by same time of day
        hist['delivery_hour_time'] = hist['delivery_hour'].dt.hour
        hist['time_bin_time'] = hist['time_bin'].dt.time
        
        gb = hist.groupby(['delivery_hour_time', 'time_bin_time', 'stack'])

        # Weighted average function for combining day weights with existing bin statistics
        def weighted_avg_stats(x):
            if len(x) == 0:
                return pd.Series({
                    'avg_price': np.nan, 'min_price': np.nan, 'max_price': np.nan,
                    'std_price': np.nan, 'median_price': np.nan, 'skew_price': np.nan,
                    'kurt_price': np.nan, 'count': 0
                })
            
            # Use day weights if available, otherwise equal weights
            if weights is not None and 'day_weight' in x:
                w = x['day_weight']  # Just use day weights directly
            else:
                w = np.ones(len(x))  # Equal weights for all bins
            
            if w.sum() > 0:
                # Weighted averages for price statistics
                avg_price = np.average(x['avg_price'], weights=w)
                median_price = np.average(x['median_price'], weights=w) 
                std_price = np.average(x['std_price'], weights=w)
                skew_price = np.average(x['skew_price'], weights=w)
                kurt_price = np.average(x['kurt_price'], weights=w)
                
                return pd.Series({
                    'avg_price': avg_price,
                    'min_price': x['min_price'].min(),
                    'max_price': x['max_price'].max(),
                    'std_price': std_price,
                    'median_price': median_price,
                    'skew_price': skew_price,
                    'kurt_price': kurt_price,
                    'count': x['count'].sum()  # Sum the counts
                })
            else:
                return pd.Series({
                    'avg_price': x['avg_price'].mean(),
                    'min_price': x['min_price'].min(),
                    'max_price': x['max_price'].max(),
                    'std_price': x['std_price'].mean(),
                    'median_price': x['median_price'].mean(),
                    'skew_price': x['skew_price'].mean(),
                    'kurt_price': x['kurt_price'].mean(),
                    'count': x['count'].sum()
                })

        # Apply aggregation
        agg_result = gb.apply(weighted_avg_stats).reset_index()

        # Convert back to forecast day timestamps
        forecast_day_tz = pd.Timestamp(forecast_day).tz_localize(tz)
        
        def create_forecast_timestamp(row):
            # Create delivery_hour for forecast day
            delivery_dt = forecast_day_tz.replace(hour=int(row['delivery_hour_time']))
            
            # Create time_bin timestamp 
            time_bin_dt = pd.Timestamp.combine(forecast_day, row['time_bin_time']).tz_localize(tz)
            
            return delivery_dt, time_bin_dt

        forecast_timestamps = agg_result.apply(create_forecast_timestamp, axis=1, result_type='expand')
        agg_result['delivery_hour'] = forecast_timestamps[0]
        agg_result['time_bin'] = forecast_timestamps[1]

        # Clean up and sort
        agg_result = agg_result.drop(['delivery_hour_time', 'time_bin_time'], axis=1)
        agg_result = agg_result.sort_values(['delivery_hour', 'time_bin'])

        all_preds.append(
            agg_result[['delivery_hour', 'time_bin', 'stack',
                       'avg_price', 'min_price', 'max_price',
                       'std_price', 'median_price', 'skew_price', 'kurt_price', 'count']]
        )

    if not all_preds:
        return pd.DataFrame(columns=['delivery_hour', 'time_bin', 'stack',
                                   'avg_price', 'min_price', 'max_price',
                                   'std_price', 'median_price', 'skew_price', 'kurt_price', 'count'])

    return pd.concat(all_preds, ignore_index=True)

def rolling_delta_price_path(
    bin_targets: pd.DataFrame,
    da_prices: pd.DataFrame,
    start_date: str,
    end_date: str,
    window_days: int = 365,
    weights: Optional[List[float]] = None,
    da_price_col: str = 'price'
) -> pd.DataFrame:
    """
    Rolling forecast of intraday price paths by averaging historical deltas from
    day-ahead price (per stack), over a fixed window. Works with output from 
    create_real_bin_targets which has columns: delivery_hour, time_bin, stack, 
    avg_price, min_price, max_price, std_price, median_price, skew_price, kurt_price, count

    :param bin_targets: DataFrame output from create_real_bin_targets
    :param da_prices: DataFrame with day-ahead prices, indexed by timestamp
    :param start_date: Start date for predictions
    :param end_date: End date for predictions  
    :param window_days: Number of historical days to use for averaging
    :param weights: Optional list of length `window_days` summing to 1
    :param da_price_col: Column name for day-ahead price in da_prices DataFrame
    """

    # --- validate optional day weights
    if weights is not None:
        if len(weights) != window_days or not np.isclose(sum(weights), 1.0):
            raise ValueError("`weights` must be a list of length `window_days` that sums to 1")

    # --- prepare bin targets data (ensure tz-aware UTC)
    df = bin_targets.copy()
    df['delivery_hour'] = pd.to_datetime(df['delivery_hour'], utc=True)
    df['time_bin'] = pd.to_datetime(df['time_bin'], utc=True)

    # --- prepare DA prices as a lookup by FULL timestamp (index)
    da = da_prices.copy()
    da.index = pd.to_datetime(da.index, utc=True)
    da = da.rename(columns={da_price_col: 'da_price'})[['da_price']]

    # --- iterate forecast days (inclusive)
    dates = pd.date_range(start=start_date, end=end_date, freq='D', tz='UTC')

    results = []
    for today in dates:
        ref_day = today - pd.Timedelta(days=1)
        hist_start = ref_day - pd.Timedelta(days=window_days)

        # slice history up to ref_day (inclusive) and deliveries within window
        hist = df[(df['delivery_hour'] >= hist_start) & (df['time_bin'] <= (ref_day + timedelta(hours=14)))].copy()
        if hist.empty:
            continue

        # merge DA by FULL delivery timestamp (date+hour), then compute deltas
        hist = hist.merge(da, left_on='delivery_hour', right_index=True, how='left')
        hist = hist.dropna(subset=['da_price'])
        if hist.empty:
            continue

        # compute deltas for all price statistics
        hist['avg_delta'] = hist['avg_price'] - hist['da_price']
        hist['min_delta'] = hist['min_price'] - hist['da_price']
        hist['max_delta'] = hist['max_price'] - hist['da_price']
        hist['median_delta'] = hist['median_price'] - hist['da_price']

        # optional day-level weights over the window
        if weights is not None:
            day_offset = (ref_day.normalize() - hist['delivery_hour'].dt.normalize()).dt.days
            hist['day_weight'] = day_offset.apply(lambda x: weights[x-1] if 1 <= x <= window_days else 0.0)
            hist = hist[hist['day_weight'] > 0]
            if hist.empty:
                continue

        # group for aggregation by hour and time_bin and stack
        hist['delivery_hour_time'] = hist['delivery_hour'].dt.hour
        hist['time_bin_time'] = hist['time_bin'].dt.time
        
        gb = hist.groupby(['delivery_hour_time', 'time_bin_time', 'stack'])

        def weighted_avg_deltas(x: pd.DataFrame) -> pd.Series:
            if x.empty:
                return pd.Series({
                    'avg_delta': np.nan, 'min_delta': np.nan, 'max_delta': np.nan,
                    'median_delta': np.nan, 'std_price': np.nan, 'skew_price': np.nan,
                    'kurt_price': np.nan, 'count': 0
                })
            
            # Use day weights if available, otherwise equal weights
            if weights is not None and 'day_weight' in x:
                w = x['day_weight']  # Just use day weights directly
            else:
                w = np.ones(len(x))  # Equal weights for all bins
            
            if w.sum() > 0:
                return pd.Series({
                    'avg_delta':    np.average(x['avg_delta'], weights=w),
                    'min_delta':    np.average(x['min_delta'], weights=w),
                    'max_delta':    np.average(x['max_delta'], weights=w),
                    'median_delta': np.average(x['median_delta'], weights=w),
                    # keep raw-price stats (useful diagnostics)
                    'std_price':    np.average(x['std_price'], weights=w),
                    'skew_price':   np.average(x['skew_price'], weights=w),
                    'kurt_price':   np.average(x['kurt_price'], weights=w),
                    'count':        x['count'].sum(),  # Sum the counts
                })
            else:
                return pd.Series({
                    'avg_delta':    x['avg_delta'].mean(),
                    'min_delta':    x['min_delta'].mean(),
                    'max_delta':    x['max_delta'].mean(),
                    'median_delta': x['median_delta'].mean(),
                    'std_price':    x['std_price'].mean(),
                    'skew_price':   x['skew_price'].mean(),
                    'kurt_price':   x['kurt_price'].mean(),
                    'count':        x['count'].sum(),
                })

        agg = gb.apply(weighted_avg_deltas).reset_index()
        if agg.empty:
            continue

        # map original delivery hours onto the forecast day (same clock time on 'today')
        forecast_day = today.normalize()  # tz-aware UTC midnight
        
        def create_forecast_timestamp(row):
            # Create delivery_hour for forecast day
            delivery_dt = forecast_day.replace(hour=int(row['delivery_hour_time']))
            
            # Create time_bin timestamp 
            time_bin_dt = pd.Timestamp.combine(forecast_day.date(), row['time_bin_time']).tz_localize('UTC')
            
            return delivery_dt, time_bin_dt

        forecast_timestamps = agg.apply(create_forecast_timestamp, axis=1, result_type='expand')
        agg['delivery_hour'] = forecast_timestamps[0]
        agg['time_bin'] = forecast_timestamps[1]

        # join DA for the forecast day by FULL timestamp, then reconstruct prices
        m = agg.merge(da, left_on='delivery_hour', right_index=True, how='left', validate='m:1')
        m = m.dropna(subset=['da_price'])
        if m.empty:
            continue

        m['avg_price']    = m['da_price'] + m['avg_delta']
        m['min_price']    = m['da_price'] + m['min_delta']
        m['max_price']    = m['da_price'] + m['max_delta']
        m['median_price'] = m['da_price'] + m['median_delta']

        # Clean up and sort
        m = m.drop(['delivery_hour_time', 'time_bin_time'], axis=1)
        out = m[['delivery_hour', 'time_bin', 'stack',
                 'avg_price', 'min_price', 'max_price', 'std_price',
                 'median_price', 'skew_price', 'kurt_price', 'count']].sort_values(['delivery_hour', 'time_bin'])

        results.append(out)

    if not results:
        return pd.DataFrame(columns=[
            'delivery_hour', 'time_bin', 'stack',
            'avg_price', 'min_price', 'max_price', 'std_price',
            'median_price', 'skew_price', 'kurt_price', 'count'
        ])

    return pd.concat(results, ignore_index=True)


def convert_to_forecast(agg: pd.DataFrame, method: str = "max_avg", z0: float=3, α: float=0.3, β:float=0.1, quantile_buy: float = 0.5, quantile_sell: float = 0.5) -> pd.DataFrame:
    """
    Converts aggregated forecast bins to a standardized forecast DataFrame.

    Parameters:
    - agg: aggregated DataFrame with delivery_hour, time_bin, stack, and price metrics.
    - method: 'max_avg', 'quantile', or 'quantile_min_max'.  
    - quantile_buy: quantile value for buy stack when method='quantile' or 'quantile_min_max' (default 0.5, range 0-1).
                   Lower values (e.g., 0.2) are more aggressive for buying.
    - quantile_sell: quantile value for sell stack when method='quantile' or 'quantile_min_max' (default 0.5, range 0-1).
                    Higher values (e.g., 0.8) are more aggressive for selling.
    - z0, α, β: parameters for max_avg method statistical adjustments.

    Returns:
    - DataFrame with creation_time, delivery_start, buy_price, sell_price.
    """
    
    # --- STEP 1: Normalize input data - convert buy prices to positive ---
    agg_normalized = agg.copy()
    
    tz = ZoneInfo("Europe/Zurich")

    def creation_time_from_delivery_utc(delivery_series: pd.Series) -> pd.Series:
        d_utc   = pd.to_datetime(delivery_series, utc=True)
        d_local = d_utc.dt.tz_convert(tz)
        local_midnight = d_local.dt.normalize()  # tz-aware local midnight
        prev_day_15_local = local_midnight - pd.Timedelta(days=1) + pd.Timedelta(hours=15)
        return prev_day_15_local.dt.tz_convert("UTC")
    
    if method == "quantile":
        # Validate quantile parameters
        if not 0 <= quantile_buy <= 1:
            raise ValueError("quantile_buy must be between 0 and 1")
        if not 0 <= quantile_sell <= 1:
            raise ValueError("quantile_sell must be between 0 and 1")
        
        # Calculate quantiles for each delivery hour and stack across all time bins
        # Use different quantiles for buy and sell stacks
        buy_agg = (
            agg_normalized[agg_normalized['stack'] == 'buy']
            .groupby(["delivery_hour"])
            .agg({
                'avg_price': lambda x: x.quantile(quantile_buy),
                'std_price': 'mean',
                'kurt_price': 'mean', 
                'skew_price': 'mean',
                'min_price': 'min',
                'max_price': 'max'
            })
            .reset_index()
            .assign(stack='buy')
        )
        
        sell_agg = (
            agg_normalized[agg_normalized['stack'] == 'sell']
            .groupby(["delivery_hour"])
            .agg({
                'avg_price': lambda x: x.quantile(quantile_sell),
                'std_price': 'mean',
                'kurt_price': 'mean', 
                'skew_price': 'mean',
                'min_price': 'min',
                'max_price': 'max'
            })
            .reset_index()
            .assign(stack='sell')
        )
        
        # Combine buy and sell aggregations
        quantile_agg = pd.concat([buy_agg, sell_agg], ignore_index=True)
        
        # Pivot to one row per delivery_hour
        sub = quantile_agg.pivot_table(
            index=["delivery_hour"],
            columns="stack",
            values=["avg_price", "std_price", "kurt_price", "skew_price", "min_price", "max_price"]
        )
        sub.columns = ['_'.join(col).strip() for col in sub.columns.values]
        sub = sub.rename(columns={
            "avg_price_buy": "forecast_buy",
            "avg_price_sell": "forecast_sell",
            "std_price_buy": "std_buy",
            "std_price_sell": "std_sell",
            "kurt_price_buy": "kurt_buy",
            "kurt_price_sell": "kurt_sell",
            "skew_price_buy": "skew_buy",
            "skew_price_sell": "skew_sell",
            "min_price_buy": "min_buy",
            "max_price_buy": "max_buy",
            "min_price_sell": "min_sell",
            "max_price_sell": "max_sell"
        }).reset_index()

        # For quantile method, use the quantile values directly as prices
        # Convert buy prices to positive (since they're negative in your data)
        sub["buy_price"] = sub["forecast_sell"]   # Convert negative buy prices to positive
        sub["sell_price"] = sub["forecast_buy"]        # Keep sell prices as positive

        sub["delivery_start"] = pd.to_datetime(sub["delivery_hour"], utc=True)
        sub["creation_time"]  = creation_time_from_delivery_utc(sub["delivery_start"])


        return sub.sort_values(["delivery_start", "creation_time"])[[
            "creation_time", "delivery_start", "buy_price", "sell_price"
        ]]

    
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



def stack_quantiles_by_delivery_hour(
    targets: pd.DataFrame,
    *,
    value_col: str = "avg_price",
    quantiles: Iterable[float] = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
    normalize_stack_labels: bool = True,
) -> pd.DataFrame:
    """
    For each delivery_hour, compute per-stack quantiles for `value_col`
    (default: 'avg_price'), and return one row per delivery_hour with
    both stacks' quantiles as columns.

    Columns created follow the pattern:
        {stack}_{value_col}_q{pct}
      e.g., 'buy_avg_price_q10', 'sell_avg_price_q50', ...

    Parameters
    ----------
    targets : pd.DataFrame
        Must contain columns: ['delivery_hour', 'time_bin', 'stack', value_col]
    value_col : str
        Column to compute quantiles on (default 'avg_price').
    quantiles : Iterable[float]
        Quantiles to compute (between 0 and 1).
    include_counts : bool
        If True, also include per-stack observation counts per delivery_hour.
    normalize_stack_labels : bool
        If True, lowercases 'stack' entries (e.g., 'Buy' -> 'buy').

    Returns
    -------
    pd.DataFrame
        Index: delivery_hour (as datetime if convertible)
        Columns: {stack}_{value_col}_q{pct} (and optionally {stack}_count)
    """
    df = targets.copy()

    # Ensure datetime for grouping column (safe if already datetime-like)
    df["delivery_hour"] = pd.to_datetime(df["delivery_hour"], utc=True, errors="coerce")

    # Optionally normalize stack labels to e.g. 'buy'/'sell'
    if normalize_stack_labels:
        df["stack"] = df["stack"].astype(str).str.strip().str.lower()

    # Drop rows where the value is NaN for quantile computation
    df_q = df.dropna(subset=[value_col])

    # Compute quantiles per (delivery_hour, stack)
    q_series = (
        df_q.groupby(["delivery_hour", "stack"])[value_col]
        .quantile(list(quantiles))
    )

    # Reset and pivot into wide format
    q_df = (
        q_series.reset_index()
        .pivot(index="delivery_hour", columns=["stack", "level_2"], values=value_col)
        .sort_index(axis=1)
    )

    # --- flatten the MultiIndex into proper string names ---
    def _fmt_q(q: float) -> str:
        pct = q
        return f"q_{pct}"

    q_df.columns = [
        f"{stack}_{_fmt_q(q)}"
        for stack, q in q_df.columns
    ]

    # Make sure columns are in a stable, intuitive order: buy then sell (if present)
    buy_cols = [c for c in q_df.columns if c.startswith("buy_")]
    sell_cols = [c for c in q_df.columns if c.startswith("sell_")]
    other_cols = [c for c in q_df.columns if not (c.startswith("buy_") or c.startswith("sell_"))]
    ordered = buy_cols + sell_cols + other_cols
    q_df = q_df.reindex(columns=ordered)

    # Sort index just in case and return
    return q_df.sort_index()

def attach_intraday_distributions(
    da_df: pd.DataFrame,
    distributions: pd.DataFrame
) -> pd.DataFrame:
    da = da_df.copy()
    dist = distributions.copy()

    # --- Ensure datetime index named 'delivery_hour' and tz-aware UTC ---
    # DA
    if da.index.name != "delivery_hour":
        da.index = pd.to_datetime(da.index, utc=True, errors="coerce")
        da.index.name = "delivery_hour"
    else:
        da.index = pd.to_datetime(da.index, utc=True, errors="coerce")

    # Distributions
    if dist.index.name != "delivery_hour":
        dist.index = pd.to_datetime(dist.index, utc=True, errors="coerce")
        dist.index.name = "delivery_hour"
    else:
        dist.index = pd.to_datetime(dist.index, utc=True, errors="coerce")

    # --- If any duplicate delivery_hour slipped in, aggregate (mean) ---
    if not dist.index.is_unique:
        dist = dist.groupby(level=0).mean()

    # --- Left join on the index ---
    merged = da.join(dist, how="left").drop(columns=["Solar", "Wind Offshore","Wind Onshore"])
    merged = merged.loc[dist.index.min()-pd.Timedelta(days=4): dist.index.max()]
    return merged


def _validate_inputs(full_df: pd.DataFrame,
                     weights: Sequence[float],
                     price_col: str) -> Tuple[pd.DataFrame, List[str], np.ndarray]:
    if full_df.index.tz is None:
        raise ValueError("full_df index must be timezone-aware (UTC).")

    if not len(weights):
        raise ValueError("weights must be a non-empty sequence.")
    w = np.asarray(weights, dtype=float)
    if np.any(~np.isfinite(w)) or np.all(w == 0):
        raise ValueError("weights must be finite and not all zeros.")
    w = w / w.sum()

    quant_cols = [c for c in full_df.columns if c.startswith("buy_q_") or c.startswith("sell_q_")]
    if price_col not in full_df.columns:
        raise ValueError(f"'{price_col}' not found in full_df.")
    if not quant_cols:
        raise ValueError("No quantile columns (buy_q_* / sell_q_*) found.")

    base = full_df.copy()
    base["utc_date"] = base.index.date
    base["utc_hour"] = base.index.hour
    return base, quant_cols, w


def _iter_reference_days(start_date: pd.Timestamp,
                         end_date: pd.Timestamp) -> Iterable[pd.Timestamp]:
    """Yield each *reference* UTC day D (inclusive) in [start_date, end_date] as tz-aware midnight."""
    if start_date.tz is None or end_date.tz is None:
        raise ValueError("start_date and end_date must be timezone-aware.")
    start_date = start_date.tz_convert("UTC")
    end_date   = end_date.tz_convert("UTC")
    D0 = start_date.normalize()
    D1 = end_date.normalize()
    for D in pd.date_range(D0, D1, freq="D", tz="UTC"):
        yield D

# ---------- rolling forecasts (UTC-only) ----------
def rolling_delta_forecast(
    full_df: pd.DataFrame,
    weights: Sequence[float],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    price_col: str = "price",
) -> pd.DataFrame:
    """
    For each UTC reference day D in [start_date, end_date], forecast each hour of D+1 as:
        q_fore[h @ (D+1)] = DA[h @ (D+1)] + weighted_avg_{k=1..L}( (q - DA)[h @ (D-k)] )
    Missing deltas -> 0 (falls back to DA).
    """
    base, quant_cols, w = _validate_inputs(full_df, weights, price_col)

    # deltas = quantile - DA; NaN -> 0
    deltas = base[quant_cols].sub(base[price_col], axis=0).astype(float).fillna(0.0)

    out_rows = []
    for D in _iter_reference_days(start_date, end_date):
        F = D + pd.Timedelta(days=1)  # forecast day (UTC)
        for h in range(24):
            mask_F = (base["utc_date"] == F.date()) & (base["utc_hour"] == h)
            if not mask_F.any():
                continue

            hist_rows = []
            for k, _wk in enumerate(w):
                day_k = (D - pd.Timedelta(days=k + 1)).date()
                mask_k = (base["utc_date"] == day_k) & (base["utc_hour"] == h)
                if mask_k.any():
                    hist_rows.append(deltas.loc[mask_k, quant_cols].mean())
                else:
                    hist_rows.append(pd.Series(0.0, index=quant_cols))

            hist_mat = pd.concat(hist_rows, axis=1)  # [quant_cols, lookback]
            wa_delta = hist_mat.dot(w)               # [quant_cols]

            da_vals = base.loc[mask_F, price_col].astype(float)
            q_fore = da_vals.to_frame("da_price").join(
                pd.DataFrame([wa_delta.values] * da_vals.shape[0],
                             index=da_vals.index, columns=quant_cols)
            )
            for qc in quant_cols:
                q_fore[qc] = q_fore["da_price"] + q_fore[qc]

            out_rows.append(q_fore)

    if not out_rows:
        return pd.DataFrame(columns=["da_price"] + quant_cols).astype(float)

    out = pd.concat(out_rows).sort_index()
    buy_cols = [c for c in quant_cols if c.startswith("buy_")]
    sell_cols = [c for c in quant_cols if c.startswith("sell_")]
    out = out[["da_price"] + buy_cols + sell_cols]
    out.index.name = full_df.index.name or "delivery_hour"
    return out


def rolling_ratio_forecast(
    full_df: pd.DataFrame,
    weights: Sequence[float],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    price_col: str = "price",
    eps: float = 5.0,
) -> pd.DataFrame:
    """
    For each UTC reference day D in [start_date, end_date], forecast each hour of D+1 as:
        q_fore[h @ (D+1)] = DA[h @ (D+1)] * weighted_avg_{k=1..L}( ratio[h @ (D-k)] )
    where ratio := |quantile| / max(|DA|, eps). NaN/inf -> 1 (falls back to DA).
    """
    base, quant_cols, w = _validate_inputs(full_df, weights, price_col)

    price = base[price_col].astype(float)
    den = price.abs().clip(lower=eps)  # guard small magnitudes
    ratios = base[quant_cols].abs().div(den, axis=0)
    ratios = ratios.replace([np.inf, -np.inf], np.nan).fillna(1.0).astype(float)

    out_rows = []
    for D in _iter_reference_days(start_date, end_date):
        F = D + pd.Timedelta(days=1)
        for h in range(24):
            mask_F = (base["utc_date"] == F.date()) & (base["utc_hour"] == h)
            if not mask_F.any():
                continue

            hist_rows = []
            for k, _wk in enumerate(w):
                day_k = (D - pd.Timedelta(days=k + 1)).date()
                mask_k = (base["utc_date"] == day_k) & (base["utc_hour"] == h)
                if mask_k.any():
                    hist_rows.append(ratios.loc[mask_k, quant_cols].mean())
                else:
                    hist_rows.append(pd.Series(1.0, index=quant_cols))

            hist_mat = pd.concat(hist_rows, axis=1)
            wa_ratio = hist_mat.dot(w)

            da_vals = base.loc[mask_F, price_col].astype(float)
            q_fore = da_vals.to_frame("da_price").join(
                pd.DataFrame([wa_ratio.values] * da_vals.shape[0],
                             index=da_vals.index, columns=quant_cols)
            )
            for qc in quant_cols:
                q_fore[qc] = q_fore["da_price"] * q_fore[qc]

            out_rows.append(q_fore)

    if not out_rows:
        return pd.DataFrame(columns=["da_price"] + quant_cols).astype(float)

    out = pd.concat(out_rows).sort_index()
    buy_cols = [c for c in quant_cols if c.startswith("buy_")]
    sell_cols = [c for c in quant_cols if c.startswith("sell_")]
    out = out[["da_price"] + buy_cols + sell_cols]
    out.index.name = full_df.index.name or "delivery_hour"
    return out

def creation_time_from_delivery_utc(delivery_series: pd.Series,
                                    tz: ZoneInfo = ZoneInfo("Europe/Zurich")) -> pd.Series:
    d_utc   = pd.to_datetime(delivery_series, utc=True)
    d_local = d_utc.dt.tz_convert(tz)
    local_midnight = d_local.dt.normalize()
    prev_day_15_local = local_midnight - pd.Timedelta(days=1) + pd.Timedelta(hours=15)
    return prev_day_15_local.dt.tz_convert("UTC")

def build_forecast_from_cols(
    df: pd.DataFrame,
    *,
    buy_col: str,
    sell_col: str,
    tz: ZoneInfo = ZoneInfo("Europe/Zurich"),
) -> pd.DataFrame:
    """
    df: indexed by UTC delivery_hour; contains your chosen columns.
    buy_col/sell_col: exact column names to use.
    Returns columns: creation_time, delivery_start, buy_price, sell_price (all UTC tz-aware).
    """
    if df.index.tz is None:
        raise ValueError("Index must be timezone-aware. Convert to UTC before calling.")
    idx_utc = df.index.tz_convert("UTC")

    # Basic checks
    for c in (buy_col, sell_col):
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not found in df.")

    out = pd.DataFrame(
        {
            "delivery_start": idx_utc,
            "buy_price": df[buy_col].astype("float64"),
            "sell_price": df[sell_col].astype("float64"),
        },
        index=idx_utc,
    )
    out["creation_time"] = creation_time_from_delivery_utc(out["delivery_start"], tz=tz)

    out = out.reset_index(drop=True)[["creation_time", "delivery_start", "buy_price", "sell_price"]]
    out = out.sort_values(["creation_time", "delivery_start"], kind="stable").reset_index(drop=True)
    return out

# ---- helpers (unchanged except: no ridge) ----
def _assert_utc_index(df: pd.DataFrame):
    if df.index.tz is None:
        raise ValueError("full_df.index must be timezone-aware (UTC).")
    try:
        df.index = df.index.tz_convert("UTC")
    except Exception:
        pass
    if str(df.index.tz) not in ("UTC", "UTC+00:00"):
        raise ValueError("full_df.index must be in UTC.")
    if not df.index.is_monotonic_increasing:
        df.sort_index(inplace=True)

def _side_quant_cols(columns: Sequence[str], side: str) -> list[str]:
    pre = f"{side}_q_"
    qs = [c for c in columns if c.startswith(pre)]
    def _qkey(c):
        s = c.split(pre, 1)[1]
        try:
            return float(s)
        except:
            return np.inf
    return sorted(qs, key=_qkey)

def _iter_reference_days(start_date: pd.Timestamp,
                         end_date: pd.Timestamp) -> Iterable[pd.Timestamp]:
    if start_date.tz is None or end_date.tz is None:
        raise ValueError("start_date and end_date must be timezone-aware.")
    start_date = start_date.tz_convert("UTC")
    end_date   = end_date.tz_convert("UTC")
    D0 = start_date.normalize()
    D1 = end_date.normalize()
    for D in pd.date_range(D0, D1, freq="D", tz="UTC"):
        yield D

def _fit_gp_or_none(X: np.ndarray, y: np.ndarray, min_samples: int = 20):
    """Return a fitted GP or None if not enough samples / fit fails."""
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    if X.ndim == 1:
        X = X[:, None]

    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[mask], y[mask]

    if len(y) < min_samples:
        return None

    try:
        # --- kernel options (pick one by setting `kernel = ...`) ---

        # 1) RBF (original default)
        kernel_rbf = (
            C(1.0, (1e-3, 1e3)) *
            RBF(length_scale=5.0, length_scale_bounds=(1e-2, 1e3))
            + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-6, 1e3))
        )

        # 2) Rational Quadratic (multi-scale variability)
        kernel_rq = (
            C(1.0, (1e-3, 1e3)) *
            RationalQuadratic(length_scale=5.0, alpha=1.0,
                              length_scale_bounds=(1e-2, 1e3),
                              alpha_bounds=(1e-2, 1e3))
            + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-6, 1e3))
        )

        # 3) Matérn × Periodic (rough changes modulated by cycles)
        #    NOTE: the periodic term is most useful if X includes a cyclical component (e.g., hour-of-day).
        kernel_matern_periodic = (
            C(1.0, (1e-3, 1e3)) *
            (Matern(length_scale=5.0, nu=1.5, length_scale_bounds=(1e-2, 1e3)) *
             ExpSineSquared(length_scale=10.0, periodicity=24.0,
                            length_scale_bounds=(1e-2, 1e3),
                            periodicity_bounds=(1.0, 1e3)))
            + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-6, 1e3))
        )

        kernel_linear = (
            C(1.0, (1e-3, 1e3)) *
            DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e3))
            + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-6, 1e3))
        )

        kernel_linear_plus_rbf = (
            C(1.0, (1e-3, 1e3)) *
            (DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e3)) +
            RBF(length_scale=5.0, length_scale_bounds=(1e-2, 1e3)))
            + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-6, 1e3))
        )

        kernel_linear_plus_matern = (
            C(1.0, (1e-3, 1e3)) *
            (DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e3)) +
            Matern(length_scale=1.0, nu=0.5, length_scale_bounds=(1e-2, 1e2)))
            + WhiteKernel(noise_level=5.0, noise_level_bounds=(1e-2, 1e2))
        )

        kernel_linear_matern_plus_periodic = (
            C(1.0, (1e-3, 1e3)) *
            (DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e3)) +
            Matern(length_scale=1.0, nu=1.5, length_scale_bounds=(1e-2, 1e2)) +
            ExpSineSquared(length_scale=5.0, periodicity=24.0,
                            length_scale_bounds=(1e-2, 1e3),
                            periodicity_bounds=(24.0, 24.0)))
            + WhiteKernel(noise_level=5.0, noise_level_bounds=(1e-2, 1e2))
        )
        # try: smaller l, smaller nu and higher noise

        # --- choose the kernel you want to use ---
        # kernel = kernel_rbf
        # kernel = kernel_rq
        # kernel = kernel_matern_periodic
        # kernel = kernel_linear
        # kernel = kernel_linear_plus_rbf
        # kernel = kernel_linear_plus_matern
        kernel = kernel_linear_matern_plus_periodic

        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=2,
            alpha=1e-6,
            random_state=0,
        )
        gp.fit(X, y)
        return gp
    except Exception:
        return None
    
def _encode_hour_features(index: pd.DatetimeIndex) -> np.ndarray:
    """Return sin/cos encodings of hour-of-day for given timestamps."""
    # ensure DatetimeIndex
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.DatetimeIndex(index)
    hours = index.hour.values + index.minute.values / 60.0
    angle = 2 * np.pi * hours / 24.0
    return np.column_stack([np.sin(angle), np.cos(angle)])


def rolling_gp_distribution_forecast(
    full_df: pd.DataFrame,
    *,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    window_days: int = 30,
    price_col: str = "price",
    quantiles: Sequence[float] = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
    min_samples: int = 20,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    For each UTC reference day D in [start_date, end_date]:
      - Fit one GP for BUY and one for SELL on the previous `window_days`
        (now using features: [DA price, sin(hour/24), cos(hour/24)] -> quantile values, flattened).
      - Predict D+1 (00..23). If a GP has < min_samples or fit fails, **fallback to DA price for all quantiles**.
    """
    _assert_utc_index(full_df)
    if price_col not in full_df.columns:
        raise ValueError(f"Column '{price_col}' not found in full_df.")

    def qlab(q): return f"{q:g}"

    out_frames = []
    total_days = len(list(_iter_reference_days(start_date, end_date)))

    for day_idx, D in enumerate(_iter_reference_days(start_date, end_date), 1):
        if verbose:
            print(f"\rProcessing: [{day_idx}/{total_days}] {D.date()}", end="", flush=True)

        tr_start = (D - pd.Timedelta(days=window_days)).normalize()
        tr_end   = D - pd.Timedelta(microseconds=1)

        df_tr = full_df.loc[tr_start:tr_end].copy()
        if df_tr.empty:
            continue

        buy_cols  = _side_quant_cols(df_tr.columns, "buy")
        sell_cols = _side_quant_cols(df_tr.columns, "sell")
        if not buy_cols and not sell_cols:
            continue

        df_tr = df_tr[df_tr[price_col].notna()]
        if df_tr.empty:
            continue

        # === Fit BUY/SELL GPs (or None), using features: [price, sin(hour), cos(hour)] ===
        gp_buy = None
        if buy_cols:
            # flatten price and time to align with y shape
            Xb_price = np.repeat(df_tr[price_col].values, len(buy_cols))
            # repeat timestamps accordingly
            hours_rep_b = pd.DatetimeIndex(np.tile(df_tr.index.values, len(buy_cols)))
            Xb_time = _encode_hour_features(hours_rep_b)
            Xb = np.column_stack([Xb_price, Xb_time])  # shape (N*Q, 3)
            yb = df_tr[buy_cols].values.reshape(-1)
            gp_buy = _fit_gp_or_none(Xb, yb, min_samples=min_samples)

        gp_sell = None
        if sell_cols:
            Xs_price = np.repeat(df_tr[price_col].values, len(sell_cols))
            hours_rep_s = pd.DatetimeIndex(np.tile(df_tr.index.values, len(sell_cols)))
            Xs_time = _encode_hour_features(hours_rep_s)
            Xs = np.column_stack([Xs_price, Xs_time])  # shape (N*Q, 3)
            ys = df_tr[sell_cols].values.reshape(-1)
            gp_sell = _fit_gp_or_none(Xs, ys, min_samples=min_samples)

        # === Forecast day = D+1 ===
        F = (D + pd.Timedelta(days=1)).normalize()
        pred_index = pd.date_range(F, periods=24, freq="h", tz="UTC",
                                   name=full_df.index.name or "delivery_hour")
        da_price = full_df.reindex(pred_index)[price_col]
        if da_price.isna().all():
            continue

        # prediction features
        X_pred_price = da_price.values.astype(float)[:, None]          # (24, 1)
        X_pred_time  = _encode_hour_features(pred_index)               # (24, 2)
        X_pred = np.column_stack([X_pred_price, X_pred_time])          # (24, 3)

        df_out = pd.DataFrame(index=pred_index)
        df_out["da_price"] = da_price.values.astype(float)

        # BUY side
        if gp_buy is None:
            for q in quantiles:
                df_out[f"buy_q_{qlab(q)}"] = df_out["da_price"].values
        else:
            valid_mask = np.isfinite(X_pred).all(axis=1)
            if valid_mask.any():
                mu_b, sd_b = gp_buy.predict(X_pred[valid_mask], return_std=True)
                mu_b_full = np.full(len(X_pred), np.nan)
                sd_b_full = np.full(len(X_pred), np.nan)
                mu_b_full[valid_mask] = mu_b
                sd_b_full[valid_mask] = sd_b
            else:
                mu_b_full = np.full(len(X_pred), np.nan)
                sd_b_full = np.full(len(X_pred), np.nan)
            for q in quantiles:
                z = norm.ppf(q)
                df_out[f"buy_q_{qlab(q)}"] = (mu_b_full + z * sd_b_full).astype(float)

        # SELL side
        if gp_sell is None:
            for q in quantiles:
                df_out[f"sell_q_{qlab(q)}"] = df_out["da_price"].values
        else:
            valid_mask = np.isfinite(X_pred).all(axis=1)
            if valid_mask.any():
                mu_s, sd_s = gp_sell.predict(X_pred[valid_mask], return_std=True)
                mu_s_full = np.full(len(X_pred), np.nan)
                sd_s_full = np.full(len(X_pred), np.nan)
                mu_s_full[valid_mask] = mu_s
                sd_s_full[valid_mask] = sd_s
            else:
                mu_s_full = np.full(len(X_pred), np.nan)
                sd_s_full = np.full(len(X_pred), np.nan)
            for q in quantiles:
                z = norm.ppf(q)
                df_out[f"sell_q_{qlab(q)}"] = (mu_s_full + z * sd_s_full).astype(float)

        # order columns
        buy_out  = [f"buy_q_{qlab(q)}" for q in quantiles]
        sell_out = [f"sell_q_{qlab(q)}" for q in quantiles]
        df_out = df_out[["da_price"] + buy_out + sell_out]

        out_frames.append(df_out)

    if not out_frames:
        if verbose:
            print(f"\rNo predictions generated - returning empty DataFrame")
        return pd.DataFrame(columns=["da_price"]).astype(float)

    if verbose:
        print(f"\r✓ Completed! Generated {len(out_frames)} prediction days")

    out = pd.concat(out_frames).sort_index()
    out.index.name = full_df.index.name or "delivery_hour"
    return out

def aggregate_distributional_metrics(df: pd.DataFrame, granularity: str = "full") -> pd.DataFrame:
    """
    Step 1: Collapse raw bins into delivery-hour stats per stack (unweighted).
    Step 2: Average those delivery-hour stats across the selected granularity:
            'hour_of_day' | 'day_of_week' | 'month_of_year' | 'full'.
    """
    x = df.copy()
    x["delivery_hour"] = pd.to_datetime(x["delivery_hour"], utc=True, errors="coerce")

    # --- Step 1: per (delivery_hour, stack) from raw bins (avg_price) ---
    def _std_unbiased(vals):
        vals = np.asarray(vals, dtype=float)
        return np.std(vals, ddof=1) if vals.size > 1 else np.nan

    def _skew_unbiased(vals):
        vals = np.asarray(vals, dtype=float)
        return skew(vals, bias=False) if vals.size > 2 else np.nan

    def _kurt_unbiased(vals):
        vals = np.asarray(vals, dtype=float)
        return kurtosis(vals, bias=False) if vals.size > 3 else np.nan  # excess kurtosis

    hourly_stats = (
        x.groupby(["delivery_hour", "stack"], dropna=False)
         .agg(
             mean_price=("avg_price", "mean"),
             std_price=("avg_price", _std_unbiased),
             skew_price=("avg_price", _skew_unbiased),
             kurt_price=("avg_price", _kurt_unbiased),
             n_bins=("avg_price", "size"),
         )
         .reset_index()
    )

    # Time keys for Step 2
    hourly_stats["hour_of_day"] = hourly_stats["delivery_hour"].dt.hour
    hourly_stats["day_of_week"] = hourly_stats["delivery_hour"].dt.dayofweek  # 0=Mon
    hourly_stats["month_of_year"] = hourly_stats["delivery_hour"].dt.month     # 1..12

    # --- Step 2: average delivery-hour stats over granularity ---
    if granularity == "hour_of_day":
        keys = ["hour_of_day", "stack"]
    elif granularity == "day_of_week":
        keys = ["day_of_week", "stack"]
    elif granularity == "month_of_year":
        keys = ["month_of_year", "stack"]
    elif granularity == "full":
        keys = ["stack"]
    else:
        raise ValueError("granularity must be one of: 'full', 'hour_of_day', 'day_of_week', 'month_of_year'")

    result = (
        hourly_stats.groupby(keys, dropna=False)
        .agg(
            mean_price=("mean_price", "mean"),
            std_price=("std_price", "mean"),
            skew_price=("skew_price", "mean"),
            kurt_price=("kurt_price", "mean"),
            n_hours=("n_bins", "count"),
            n_bins=("n_bins", "sum"),
        )
        .reset_index()
    )

    # Nice ordering
    if granularity == "hour_of_day":
        result = result.sort_values(["hour_of_day", "stack"]).reset_index(drop=True)
    elif granularity == "day_of_week":
        result = result.sort_values(["day_of_week", "stack"]).reset_index(drop=True)
    elif granularity == "month_of_year":
        result = result.sort_values(["month_of_year", "stack"]).reset_index(drop=True)
    else:  # full
        result = result.sort_values(["stack"]).reset_index(drop=True)

    return result