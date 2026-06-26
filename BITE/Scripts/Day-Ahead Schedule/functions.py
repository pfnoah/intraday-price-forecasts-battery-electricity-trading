import pandas as pd
import io
import gurobipy as gp # Import the Gurobi library
from gurobipy import GRB # Import Gurobi constants
import sys
import numpy as np
import pandas as pd
from entsoe import EntsoePandasClient
import pytz
import matplotlib.pyplot as plt
from autogluon.timeseries import TimeSeriesDataFrame
from ipywidgets import Dropdown, VBox, interactive_output
from IPython.display import display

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
    data.index.name = "timestamp"
    df_reset = data.reset_index()
    df_reset["timestamp"] = pd.to_datetime(df_reset["timestamp"]).dt.tz_localize(None)

    df_reset = df_reset.rename(columns={
        "Wind Offshore": "Wind_Offshore_forecast",
        "Wind Onshore": "Wind_Onshore_forecast",
        "Solar": "Solar_forecast"
    })


    # --- Create the TimeSeriesDataFrame with covariates ---
    ts_df = TimeSeriesDataFrame.from_data_frame(
        df=df_reset[[
            "item_id", "timestamp", "price",
            "Solar_forecast", "Wind_Offshore_forecast", "Wind_Onshore_forecast"
        ]],
        id_column="item_id",
        timestamp_column="timestamp"
    )

    return ts_df

def split_dataframe_by_cet_range(df: pd.DataFrame,
                                  start_date: pd.Timestamp,
                                  end_date: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits a UTC-indexed DataFrame into two parts using CET start and end timestamps.

    Parameters:
        df (pd.DataFrame): Input DataFrame with UTC datetime index.
        start_date (pd.Timestamp): Start datetime in CET (tz-aware).
        end_date (pd.Timestamp): End datetime in CET (tz-aware).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (before_df, selected_range_df)
    """
    # Convert CET to UTC for correct slicing
    start_utc = start_date.tz_convert("UTC")
    end_utc = end_date.tz_convert("UTC")

    before_df = df.loc[:start_utc - pd.Timedelta(seconds=1)]
    selected_range_df = df.loc[start_utc:end_utc]

    return before_df, selected_range_df

def convert_to_day_ahead_format(df: pd.DataFrame, price_col: str = None) -> pd.DataFrame:
    """
    Converts a DataFrame with UTC hourly index to ENTSO-E Day-Ahead market format.

    Parameters:
        df (pd.DataFrame): Input DataFrame with UTC datetime index and a price column.
        price_col (str, optional): Column name for price. If None, tries 'price' or 'mean'.

    Returns:
        pd.DataFrame: DataFrame with setting_time_utc, delivery_start_utc, da_price.
    """
    # Determine which price column to use
    if price_col is None:
        if 'price' in df.columns:
            price_col = 'price'
        elif 'mean' in df.columns:
            price_col = 'mean'
        else:
            raise ValueError("No 'price' or 'mean' column found. Please specify 'price_col'.")

    # Convert timestamp level to Europe/Brussels (CET/CEST aware)
    timestamp = df.index.get_level_values("timestamp")
    if timestamp.tz is None:
        cet_index = timestamp.tz_localize("Europe/Brussels", nonexistent="shift_forward", ambiguous="NaT")
    else:
        cet_index = timestamp.tz_convert("Europe/Brussels")

    # Delivery start time in UTC (remains the same)
    delivery_start_utc = df.index.get_level_values("timestamp")

    # Compute 12:00 CET of previous day for each delivery hour
    delivery_day_cet = cet_index.floor('D')
    setting_time_cet = (delivery_day_cet - pd.Timedelta(days=1)) + pd.Timedelta(hours=12)
    setting_time_utc = setting_time_cet.tz_convert('UTC')

    # Construct final DataFrame
    result = pd.DataFrame({
        'setting_time_utc': setting_time_utc.values,
        'delivery_start_utc': delivery_start_utc.values,
        'da_price': df[price_col].values
    })

    return result.reset_index(drop=True)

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

def solveGurobi(df_sub):
    try:
        # Create a new model (uses default environment unless one is passed)
        # model = gp.Model("milp_solver", env=self._env) # If using specific env
        model = gp.Model(f"milp_solver")
        model.setParam('OutputFlag', 0) # Suppress Gurobi output

        # Set Gurobi parameters
        model.Params.Threads = 1
        model.Params.MIPGap = 0.0
        # Ensure gurobiTimeout is defined in self.params
        model.Params.TimeLimit = 60.

        # Number of time steps
        T = len(df_sub)
        #print(f"Number of time steps: {T}")

        # Set relevant parameters in units that are used inside the c++ code
        s_max = 100
        eta_plus = 0.95
        eta_minus = 0.95
        u = 1
        Cmax = 50
        linDegCost = 400
        tradingFee = 9
        maxActionInt = Cmax

        # Prepare data structures for Gurobi variables and constraints
        P_data = []

        # Iterate over the selected subproblems (time steps, ie single hours of df_sub)
        for t in range(T):
            # Extract data for Gurobi model
            P_data.append((df_sub.iloc[t:t+1]["da_price"].values[0]*100).astype(int))

        # --- Create Gurobi Decision Variables ---
        k_buy = [None] * T # accepted buy orders
        k_sell = [None] * T # accepted sell orders
        alpha_t = [None] * T
        i_tVar = [None] * T
        w_tVar = [None] * T

        for t in range(T):
            # Binary decision variable for charge/discharge mode
            alpha_t[t] = model.addVar(vtype=GRB.BINARY, name=f"alpha_{t}")
            # Integer variables for amount injected/withdrawn
            i_tVar[t] = model.addVar(vtype=GRB.INTEGER, lb=0.0, ub=maxActionInt, name=f"i_{t}")
            w_tVar[t] = model.addVar(vtype=GRB.INTEGER, lb=0.0, ub=maxActionInt, name=f"w_{t}")

            k_buy[t] = model.addVar(vtype=GRB.INTEGER, lb=0.0, ub=maxActionInt, 
                                            name=f"k_buy_{t}")
            k_sell[t] = model.addVar(vtype=GRB.INTEGER, lb=0.0, ub=maxActionInt, 
                                            name=f"k_sell_{t}")

        # --- Set Initial Values (Warm Start) ---
        # This helps the solver start from a potentially good solution
        for t in range(T):
            # All k_buy and k_sell start at 0
            k_buy[t].Start = 0.0
            k_sell[t].Start = 0.0

            # Set start values
            alpha_t[t].Start = 1.0
            i_tVar[t].Start = 0.0
            w_tVar[t].Start = 0.0

        # --- Define the Objective Function (Maximize Profit) ---
        objective = gp.LinExpr()
        for t in range(T):
            if k_buy[t] is not None:
                profit_per_unit = P_data[t] - linDegCost - tradingFee
                objective += profit_per_unit * u * k_buy[t]

            # Add cost from accepted buy orders (buying from the grid = sell orders in queue)
            if k_sell[t] is not None:
                cost_per_unit = P_data[t] + linDegCost + tradingFee
                objective -= cost_per_unit * u * k_sell[t] # Subtract cost

        model.setObjective(objective, GRB.MAXIMIZE)

        # --- Define Constraints ---

        # Determine initial storage level for the optimization horizon
        initStorage = 0.0

        # Track storage level across time steps using a Gurobi linear expression
        # s_t = s_{t-1} + eta_plus * i_t - (1/eta_minus) * w_t
        inStorageExpr = gp.LinExpr(initStorage) # Start with the initial storage

        for t in range(T):
            # Calculate net flow from market orders for this time step
            f_plus_t = gp.LinExpr()  # Flow from selling to grid (charging battery)
            if k_sell[t] is not None:
                f_plus_t += u * k_sell[t]

            f_minus_t = gp.LinExpr() # Flow from buying from grid (discharging battery)
            if k_buy[t] is not None:
                f_minus_t += u * k_buy[t]

            # Net position change from market orders
            # Requires previous final position from DP
            f_t = f_plus_t - f_minus_t

            # Injection/Withdrawal limits
            model.addConstr(f_t <= Cmax, name=f"f_t_upper_{t}")
            model.addConstr(f_t >= -Cmax, name=f"f_t_lower_{t}")

            # Relate net market position change to injection/withdrawal variables
            i_minus_w = i_tVar[t] - w_tVar[t]
            model.addConstr(f_t == i_minus_w, name=f"f_t_equal_i_w_{t}")

            # Link injection/withdrawal to binary variable alpha_t
            # i_t <= alpha_t * Cmax  (Inject only if alpha_t = 1)
            model.addConstr(i_tVar[t] <= alpha_t[t] * Cmax, name=f"i_t_max_{t}")
            # i_t >= 0 (already handled by variable definition lb=0.0)
            # model.addConstr(i_tVar[t] >= 0, name=f"i_t_min_{t}") # Redundant if lb=0

            # w_t <= (1 - alpha_t) * Cmax (Withdraw only if alpha_t = 0)
            model.addConstr(w_tVar[t] <= (1 - alpha_t[t]) * Cmax, name=f"w_t_max_{t}")
            # w_t >= 0 (already handled by variable definition lb=0.0)
            # model.addConstr(w_tVar[t] >= 0, name=f"w_t_min_{t}") # Redundant if lb=0

            # Storage evolution constraint
            # s_t = s_{t-1} + eta_plus * i_t - (1/eta_minus) * w_t
            # Note: Use 1.0 / eta_minus carefully if eta_minus can be 0
            if eta_minus == 0:
                    print("Error: eta_minus is zero, division by zero in storage constraint.", file=sys.stderr)
                    raise ValueError("eta_minus cannot be zero.")

            s_t = gp.LinExpr(inStorageExpr) # Copy expression from previous step
            s_t += eta_plus * i_tVar[t]
            s_t -= (1.0 / eta_minus) * w_tVar[t]

            # Storage bounds
            model.addConstr(s_t <= s_max, name=f"storage_max_{t}")
            model.addConstr(s_t >= 0.0, name=f"storage_min_{t}")

            # Update storage expression for the next iteration
            inStorageExpr = s_t

        # --- Optimize the Model ---
        model.optimize()

        # --- Gather Stats ---
        runtime = model.Runtime
        num_vars = model.NumVars
        #print(f"Model solved in {runtime:.2f} seconds with {num_vars} variables.")

        mipGap = model.MIPGap if model.Status in [GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.INTERRUPTED, GRB.SOLUTION_LIMIT] else float('inf')

        # --- Check Optimization Status ---
        status = model.Status
        timedOut = False
        solution_accepted = False # Flag to track if we proceed with the solution

        if status == GRB.OPTIMAL:
            #print(f"Optimal solution found.")
            solution_accepted = True
        elif status == GRB.TIME_LIMIT:
            print(f"Time limit reached for day {df_sub.iloc[0]['delivery_start_utc'].date()}. MIP Gap: {mipGap:.4f}")
            timedOut = True
            # Accept solution if gap is acceptable (e.g., < 10%)
            if mipGap < 0.1:
                print("  MIPGap < 0.1, accepting suboptimal solution.")
                solution_accepted = True
            else:
                    print("  MIPGap >= 0.1, solution not accepted due to timeout and large gap.")
        elif status == GRB.INFEASIBLE:
            print("The model is infeasible.", file=sys.stderr)
            # model.computeIIS() # Compute and print Irreducible Inconsistent Subsystem
            # print(f"IIS computed and written to file: {model.ModelName}.ilp")
        elif status == GRB.UNBOUNDED:
            print("The model is unbounded.", file=sys.stderr)
        elif status == GRB.INF_OR_UNBD:
            print("Model is infeasible or unbounded.", file=sys.stderr)
        elif status == GRB.INTERRUPTED:
                print("The optimization was interrupted.", file=sys.stderr)
                # Potentially check if a feasible solution exists
                if model.SolCount > 0:
                    print(f"  Interrupted, but a feasible solution exists. MIP Gap: {mipGap:.4f}")
                    # Decide if acceptable based on gap or other criteria
                    if mipGap < 0.1: # Example threshold
                        print("  MIPGap < 0.1, accepting interrupted solution.")
                        solution_accepted = True
                    else:
                        print("  MIPGap >= 0.1, solution not accepted due to interruption and large gap.")
                else:
                    print("  Interrupted with no feasible solution found.")
        elif status == GRB.NUMERIC:
            print("Numerical issues encountered.", file=sys.stderr)
        else:
            print(f"Optimization stopped with status code: {status}", file=sys.stderr)

        # --- Extract Solution and Create Execution Orders ---
        # Proceed only if an acceptable solution was found
        if solution_accepted and model.SolCount > 0: # Ensure a solution exists
            # We need to reconstruct storage levels based on the solution
            # Start with the same initial storage used in the constraints
            current_storage = initStorage

            stor_array = []
            order_array = []
            
            for t in range(T):

                buy_vol_to_exec = 0
                sell_vol_to_exec = 0

                if k_buy[t] is not None:
                    # Use round() for potentially non-integer results if needed
                    val = k_buy[t].X * u
                    buy_vol_to_exec += val

                if k_sell[t] is not None:
                    val = k_sell[t].X * u
                    sell_vol_to_exec += val

                # Sanity check: Should not buy and sell in the same interval based on model logic
                if sell_vol_to_exec > 0 and buy_vol_to_exec > 0:
                    print(f"Error in time step {t}: Both SellVol ({sell_vol_to_exec}) and BuyVol ({buy_vol_to_exec}) > 0.", file=sys.stderr)

                # Determine market price based on executed volume
                price = 0
                order_type = ""
                vol = 0
                if buy_vol_to_exec > 0:
                        # Executed buy orders means we are *selling* from storage
                        # Price is determined from the buy queue (offers to buy from us)
                        price = P_data[t]
                        order_type = "Sell"
                        vol = buy_vol_to_exec # Positive volume for the order object
                elif sell_vol_to_exec > 0:
                    # Executed sell orders means we are *buying* into storage
                    # Price is determined from the sell queue (offers to sell to us)
                    # getPriceInQueue should return positive price, make result negative for cost? Check C++ intent.
                    # C++ used `-getPriceInQueue`. Assuming getPriceInQueue returns the positive price.
                    price = P_data[t]
                    order_type = "Buy"
                    vol = sell_vol_to_exec # Positive volume for the order object

                # Update the DPObject's final storage based on the solved i_t and w_t
                i_solved = i_tVar[t].X
                w_solved = w_tVar[t].X
                new_storage = current_storage + eta_plus * i_solved - (1.0 / eta_minus) * w_solved

                # Apply rounding if specified
                new_storage = np.round(new_storage, 10)

                stor_array.append(new_storage)
                order_array.append(np.array((order_type, price, vol, t)))

                current_storage = new_storage # Update for the next iteration's initial storage
            
            order_array = np.array(order_array)
            stor_array = np.array(stor_array)

            # prices is the same if order_array[:, 0] == "Buy" else multiply by -1
            prices = order_array[:,1].astype(float)
            #print(f"Prices: {prices}")
            volumes = np.where(order_array[:, 0] == "Buy", order_array[:, 2].astype(float), -order_array[:, 2].astype(float))

            # create a DataFrame with "delivery_time" "order_volume" "reward" "storage_level"
            order_df = pd.DataFrame()
            order_df['delivery_time'] = df_sub['delivery_start_utc']
            order_df['da_price'] = df_sub.set_index('delivery_start_utc').loc[order_df['delivery_time']]['da_price'].values
            order_df['order_volume'] = volumes / 10
            order_df['order_reward_no_deg_cost'] = prices * volumes / 1000
            order_df['order_reward'] = (prices * volumes - linDegCost * volumes - tradingFee * volumes) / 1000
            order_df['storage_level'] = np.array(stor_array) / 10

            return order_df

        else:
            # Handle cases where no acceptable solution was found (infeasible, bad timeout gap, etc.)
                print(f"No acceptable solution found (Status: {status}, Day: {df_sub['delivery_start_utc'][0].day} TimedOut: {timedOut}, MIPGap: {mipGap:.4f}). No orders generated.")
                # Depending on requirements, might need to take alternative actions here.


    except gp.GurobiError as e:
        print(f"Gurobi exception occurred: Error code {e.errno}: {e}", file=sys.stderr)
        # Potentially re-raise or exit
        # sys.exit(1) # Original C++ exits
        raise # Re-raise the exception for higher level handling
    except Exception as e:
        print(f"An unexpected error occurred in solveGurobi: {e}", file=sys.stderr)
        # sys.exit(1) # Optional: exit on unexpected errors
        raise # Re-raise



def rolling_predictions(predictor, ts_train, ts_sim, model, step_size=24):
    """
    Performs rolling 24h forecasting using fixed training history and 
    24-hour incremental additions from ts_sim.

    Parameters:
        predictor: Trained AutoGluon TimeSeriesPredictor.
        ts_train (TimeSeriesDataFrame): Training data.
        ts_sim (TimeSeriesDataFrame): Full data (target + covariates) for testing.
        model (str): Model name to use for prediction.
        step_size (int): Rolling window stride (in hours).

    Returns:
        pd.DataFrame: Concatenated predictions from all forecast windows.
    """
    prediction_length = predictor.prediction_length
    item_id = ts_sim.index.get_level_values("item_id")[0]

    # Convert once to DataFrame for easy manipulation
    df_train = pd.DataFrame(ts_train)
    df_sim = pd.DataFrame(ts_sim)

    # Timestamps to roll over
    timestamps = df_sim.index.get_level_values("timestamp").unique()
    results = []

    for i in range(0, len(timestamps) - 1, step_size):
        forecast_start = timestamps[i] - pd.Timedelta(hours=1)
        forecast_end = timestamps[i + prediction_length - 1]

        # Build full input = training + up to forecast_start
        sim_slice = df_sim[
            (df_sim.index.get_level_values("item_id") == item_id) &
            (df_sim.index.get_level_values("timestamp") <= forecast_start)
        ]

        df_input = pd.concat([df_train, sim_slice])
        ts_input = TimeSeriesDataFrame.from_data_frame(df_input)

        # Use all of ts_sim as known covariates (it includes future covariates too)
        preds = predictor.predict(ts_input, model=model, known_covariates=ts_sim)
        results.append(preds)

    return pd.concat(results)

def convert_to_simulation_format(df: pd.DataFrame, volume_df: pd.DataFrame, price_col: str = None) -> pd.DataFrame:
    """
    Converts price and volume DataFrames into BITE-compatible simulation format.

    Parameters:
        df (pd.DataFrame): DataFrame with a UTC datetime index and a price column.
        volume_df (pd.DataFrame): DataFrame with the same index and one column of order volumes.
        price_col (str, optional): Name of the column with price data. If None, uses 'price' or 'mean'.

    Returns:
        pd.DataFrame: DataFrame with 'setting_time_utc', 'delivery_start_utc', 'da_price',
                      'da_volume', and a nested 'da_schedule' column for simulation use.
    """
    # Determine which price column to use
    if price_col is None:
        if 'price' in df.columns:
            price_col = 'price'
        elif 'mean' in df.columns:
            price_col = 'mean'
        else:
            raise ValueError("No 'price' or 'mean' column found. Please specify 'price_col'.")

    # Convert timestamp to CET and calculate setting time
    timestamp = df.index.get_level_values("timestamp")
    cet_index = timestamp.tz_localize("Europe/Brussels") if timestamp.tz is None else timestamp.tz_convert("Europe/Brussels")
    delivery_start_utc = timestamp
    delivery_day_cet = cet_index.floor('D')
    setting_time_utc = (delivery_day_cet - pd.Timedelta(days=1) + pd.Timedelta(hours=12)).tz_convert('UTC')
    

    # Extract data
    da_price = df[price_col]
    da_volume = volume_df['order_volume']


    # Final result
    result = pd.DataFrame({
        'setting_time': setting_time_utc.values,
        'delivery_start': delivery_start_utc.values,
        'da_price': da_price.values,
        'da_pos': da_volume.values,
        'stor_min': -9999,
        'stor_max': -9999,
        'inj_max': -9999,
        'inj_min': -9999,
        'with_min': -9999,
        'with_max': -9999
    })

    result["setting_time"] = (
        pd.to_datetime(result["setting_time"], utc=True)
    )
    result["delivery_start"] = (
        pd.to_datetime(result["delivery_start"], utc=True)
    )

    return result.reset_index(drop=True)

def evaluate_schedule(actual: pd.DataFrame, forecast: pd.DataFrame, plot: bool=False) -> pd.DataFrame:
    
    da_actual = convert_to_day_ahead_format(actual)
    da_forecast = convert_to_day_ahead_format(forecast)

    if len(da_actual) != len(da_forecast):
        raise ValueError("The actual and forecast DataFrames must have the same length.")

    # Gruppiere nach Tag
    days = da_actual['delivery_start_utc'].dt.date.unique()
    
    schedules_actual = []
    schedules_forecast = []

    for day in days:
        actual_day = da_actual[da_actual['delivery_start_utc'].dt.date == day]
        forecast_day = da_forecast[da_forecast['delivery_start_utc'].dt.date == day]

        if len(actual_day) != len(forecast_day):
            continue  # Überspringe inkonsistente Tage

        schedule_actual = solveGurobi(actual_day)
        schedule_forecast = solveGurobi(forecast_day)

        schedules_actual.append(schedule_actual)
        schedules_forecast.append(schedule_forecast)

    schedule_actual_all = pd.concat(schedules_actual, ignore_index=True)
    schedule_forecast_all = pd.concat(schedules_forecast, ignore_index=True)

    # Bewertung
    reward_actual = -1 * np.dot(schedule_actual_all['order_volume'], schedule_actual_all['da_price'])
    reward_forecast = -1 * np.dot(schedule_forecast_all['order_volume'], schedule_forecast_all['da_price'])

    # Fehlermaße für Volumen
    mae = np.mean(np.abs(schedule_actual_all['order_volume'] - schedule_forecast_all['order_volume']))
    mse = np.mean((schedule_actual_all['order_volume'] - schedule_forecast_all['order_volume']) ** 2)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((schedule_actual_all['order_volume'] - schedule_forecast_all['order_volume']) / schedule_actual_all['order_volume'])) * 100
    smape = np.mean(np.abs(schedule_actual_all['order_volume'] - schedule_forecast_all['order_volume']) / ((np.abs(schedule_actual_all['order_volume']) + np.abs(schedule_forecast_all['order_volume'])) / 2)) * 100
    mase = np.mean(np.abs(schedule_actual_all['order_volume'] - schedule_forecast_all['order_volume'])) / np.mean(np.abs(schedule_actual_all['order_volume'] - np.roll(schedule_actual_all['order_volume'], 1)))

    # Fehlermaße für Preise
    mae_price = np.mean(np.abs(schedule_actual_all['da_price'] - schedule_forecast_all['da_price']))
    mse_price = np.mean((schedule_actual_all['da_price'] - schedule_forecast_all['da_price']) ** 2)
    rmse_price = np.sqrt(mse_price)
    mape_price = np.mean(np.abs((schedule_actual_all['da_price'] - schedule_forecast_all['da_price']) / schedule_actual_all['da_price'])) * 100
    smape_price = np.mean(np.abs(schedule_actual_all['da_price'] - schedule_forecast_all['da_price']) / ((np.abs(schedule_actual_all['da_price']) + np.abs(schedule_forecast_all['da_price'])) / 2)) * 100
    mase_price = np.mean(np.abs(schedule_actual_all['da_price'] - schedule_forecast_all['da_price'])) / np.mean(np.abs(schedule_actual_all['da_price'] - np.roll(schedule_actual_all['da_price'], 1)))

    reward_similarity_score = 1 - (reward_actual - reward_forecast) / abs(reward_actual)

    print(f"Order Volume - MAE: {mae}, MSE: {mse}, RMSE: {rmse}, MAPE: {mape}%, SMAPE: {smape}%, MASE: {mase}")
    print(f"DA Price - MAE: {mae_price}, MSE: {mse_price}, RMSE: {rmse_price}, MAPE: {mape_price}%, SMAPE: {smape_price}%, MASE: {mase_price}")
    print(f"Reward Actual: {reward_actual}, Reward Forecast: {reward_forecast}")
    print(f"Reward Similarity Score: {reward_similarity_score}")

    if plot:
        fig, ax1 = plt.subplots(figsize=(15, 8))
        ax2 = ax1.twinx()
        ax1.plot(schedule_actual_all['delivery_time'], schedule_actual_all['da_price'], 'r-', label='Actual DA Price')
        ax1.plot(schedule_forecast_all['delivery_time'], schedule_forecast_all['da_price'], 'orange', linestyle='--', label='Forecast DA Price')
        ax2.plot(schedule_actual_all['delivery_time'], schedule_actual_all['order_volume'], 'b-', label='Actual Order Volume')
        ax2.plot(schedule_forecast_all['delivery_time'], schedule_forecast_all['order_volume'], 'g--', label='Forecast Order Volume')
        ax1.set_xlabel('Time')
        ax1.set_ylabel('DA Price [€/MWh]', color='red')
        ax2.set_ylabel('Order Volume [MWh]', color='blue')
        ax1.tick_params(axis='y', labelcolor='red')
        ax2.tick_params(axis='y', labelcolor='blue')
        ax1.tick_params(axis='x', rotation=90)
        ax1.set_title("Actual vs Forecast: DA Price and Order Volume")
        ax1.grid(True, linestyle='--', linewidth=0.5)
        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        fig.legend(lines_1 + lines_2, labels_1 + labels_2, loc='lower left', bbox_to_anchor=(0.05, 0.05), bbox_transform=ax1.transAxes)
        plt.tight_layout()
        plt.show()

    summary_dict = {
        'mae': mae, 'mse': mse, 'rmse': rmse, 'mape': mape, 'smape': smape, 'mase': mase,
        'mae_price': mae_price, 'mse_price': mse_price, 'rmse_price': rmse_price,
        'mape_price': mape_price, 'smape_price': smape_price, 'mase_price': mase_price,
        'reward_actual': reward_actual, 'reward_forecast': reward_forecast,
        'reward_similarity_score': reward_similarity_score
    }

    return summary_dict, schedule_forecast_all, schedule_actual_all