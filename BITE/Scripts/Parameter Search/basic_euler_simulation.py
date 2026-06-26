import pandas as pd
import numpy as np
import os
import multiprocessing
from datetime import datetime
import bite  # assumes your existing bite package is installed

# --- Paths and constants ---
binary_path     = "/cluster/home/pfnoah/master-thesis/data/binary"
forecast_path   = "/cluster/home/pfnoah/master-thesis/data/da_prices.csv"
fc_pen_map_path = "/cluster/home/pfnoah/master-thesis/data/fc_penalty_map.csv"
save_path       = "/cluster/home/pfnoah/master-thesis/output"

# Determine overall date range
start_date = pd.Timestamp("2021-01-02 00:00:00", tz="Europe/Berlin")
end_date   = pd.Timestamp("2021-01-31 23:00:00", tz="Europe/Berlin")

# Ensure output directory exists
os.makedirs(save_path, exist_ok=True)

# Detect available CPUs
available_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", multiprocessing.cpu_count()))
print(f"🔍 Detected {available_cpus} logical CPUs available to this job.", flush=True)

# Choose how to run simulation
forecast         = True
fc_pen_map       = False
global_fc_penalty = 0

# Base parameters (all except fc_penalty)
base_params = {
    "storage_max": 10.0,
    "lin_deg_cost": 4.0,
    "loss_in": 0.95,
    "loss_out": 0.95,
    "trading_fee": 0.09,
    "num_stor_states": 11,
    "tec_delay": 0,
    "fixed_solve_time": 0,
    "solve_frequency": 1.0,
    "withdraw_max": 5.0,
    "inject_max": 5.0,
    "forecast_horizon_start": 32 * 60,
    "forecast_horizon_end": 75,
}

# --- Print configuration summary ---
print("\n⚙️  Simulation settings:")
print(f"   • Date range:            {start_date} → {end_date}")
print(f"   • Add forecasts?         {forecast}")
if forecast:
    if fc_pen_map:
        print(f"   • Use fc_penalty map?    {fc_pen_map}")
    else:
        print(f"   • Global fc_penalty:     {global_fc_penalty}")

# --- Load forecasts ---
def load_forecasts(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["creation_time"] = (
        pd.to_datetime(df["creation_time"], utc=True)
          .dt.tz_convert("Europe/Berlin")
    )
    df["delivery_start"] = (
        pd.to_datetime(df["delivery_start"], utc=True)
          .dt.tz_convert("Europe/Berlin")
    )
    return df

# --- Load penalty map ---
def load_penalty_map(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Expect columns: 'hour_start' (ISO or YYYY-MM-DD HH:MM), 'fc_penalty'
    df["delivery_start"] = pd.to_datetime(df["delivery_start"], utc=True).dt.tz_convert("Europe/Berlin")
    return df

# Prepare simulation parameters
params = base_params.copy()

# Load forecasts if requested
if forecast:
    fc_df = load_forecasts(forecast_path)
    print(f"✅ Loaded {len(fc_df)} forecast records.", flush=True)

# Load penalty map if requested
if fc_pen_map:
    fc_pen_df = load_penalty_map(fc_pen_map_path)
    print(f"✅ Loaded fc_pen_map with {len(fc_pen_df)} hourly entries.", flush=True)

# --- Run one simulation ---
print(f"\n▶ Starting simulation from {start_date} to {end_date}", flush=True)

params = base_params.copy()

if forecast:
    
    if fc_pen_map:
        sim = bite.Simulation(start_date, end_date, **params)
        sim.add_forecast_from_df(fc_df.copy(deep=True))
        sim.add_param_map_from_df(fc_pen_df.copy(deep=True))
        sim.run(binary_path, verbose=True)
        logs = sim.get_logs()
        reward = bite.Results(logs).get_total_reward()

    else:
        params.update({
        "fc_penalty": global_fc_penalty,
        })
        sim = bite.Simulation(start_date, end_date, **params)
        sim.add_forecast_from_df(fc_df.copy(deep=True))
        sim.run(binary_path, verbose=True)
        logs = sim.get_logs()
        reward = bite.Results(logs).get_total_reward()


else:

    sim = bite.Simulation(start_date, end_date, **params)
    sim.run(binary_path, verbose=True)
    logs = sim.get_logs()
    reward = bite.Results(logs).get_total_reward()

print("▶ Simulation complete. Gathering results...", flush=True)
print(f"\n🏁 Total reward: {reward:.2f}", flush=True)


