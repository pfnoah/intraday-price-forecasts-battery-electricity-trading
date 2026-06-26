import pandas as pd
import numpy as np
import os
import multiprocessing
from datetime import datetime, timedelta
from pandas.tseries.offsets import DateOffset
import bite  # assumes your existing bite package is installed

# --- Test Mode Flag ---
test_mode = False  # Set to False to run real simulations

# --- Paths and constants ---
binary_path   = "/cluster/home/pfnoah/master-thesis/data/binary"
forecast_path = "/cluster/home/pfnoah/master-thesis/data/da_prices.csv"
save_path     = "/cluster/home/pfnoah/master-thesis/output"

# Determine overall date range
start = pd.Timestamp("2021-01-02 00:00:00", tz="Europe/Berlin")
end   = pd.Timestamp("2021-12-31 23:00:00", tz="Europe/Berlin")

# --- Rolling‐origin parameters ---
use_months       = False   # if True, roll by calendar months; if False, roll by fixed days
growing_isd      = True   # aggregate in-sample days/months
in_sample_days   = 30     # only used if use_months == False
oos_days         = 30     # only used if use_months == False
in_sample_months = 1      # number of months for in-sample (only if use_months == True)
oos_months       = 1      # number of months for out-of-sample (only if use_months == True)
lower, upper     = 0, 2000  # search bracket for fc_penalty
tol              = 10
max_iter         = 30      # or override

# Ensure output directory exists (unless in test mode)
if not test_mode:
    os.makedirs(save_path, exist_ok=True)

available_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", multiprocessing.cpu_count()))
print(f"🔍 Detected {available_cpus} logical CPUs available to this job.", flush=True)

# --- Utility Functions ---

def get_max_iterations():
    return 30

def get_base_params():
    return {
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

def load_forecasts(path: str):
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

fc_df = load_forecasts(forecast_path)
print(f"Loaded {len(fc_df)} forecast records.", flush=True)

def slice_window(df, start_ts, end_ts):
    return df[(df["delivery_start"] >= start_ts) & (df["delivery_start"] < end_ts)].copy()

# --- Simulation wrappers ---

def simulate_fixed_penalty(df, penalty, start_ts, end_ts):
    if test_mode:
        print(f"    [TEST MODE] Skipping simulation for {start_ts}->{end_ts}, returning NaN.", flush=True)
        return np.nan
    print(f"    [Sim] Running simulation with fc_penalty={penalty:.4f} on {start_ts}→{end_ts}", flush=True)
    params = get_base_params()
    params.update({"fc_penalty": penalty})
    sim = bite.Simulation(start_ts, end_ts, **params)
    sim.add_forecast_from_df(slice_window(df, start_ts, end_ts))
    sim.run(binary_path, verbose=False)
    reward = bite.Results(sim.get_logs()).get_total_reward()
    print(f"    [Sim] Completed: reward={reward:.2f}", flush=True)
    return reward

# Globals for GSS
obj_start = None
obj_end = None

def objective(p):
    return -simulate_fixed_penalty(fc_df, p, obj_start, obj_end)

def golden_section_search_mp(a, b, tol=1e-3, max_iter=None, start_date=None, end_date=None):
    if test_mode:
        print(f"[GSS TEST MODE] Window {start_date}->{end_date}, skipping search.", flush=True)
        empty = pd.DataFrame(columns=["fc_penalty", "reward"])
        return np.nan, np.nan, empty

    global obj_start, obj_end
    obj_start, obj_end = start_date, end_date
    if max_iter is None:
        max_iter = get_max_iterations()
    gr = (np.sqrt(5) + 1) / 2

    print(f"[GSS] Start search on [{a}, {b}] tol={tol}, max_iter={max_iter} for window {start_date}→{end_date}", flush=True)
    c = b - (b - a) / gr
    d = a + (b - a) / gr
    samples = []

    with multiprocessing.Pool(processes=available_cpus) as pool:
        print(f"[GSS] Iteration 0: evaluating c={c:.4f}, d={d:.4f}", flush=True)
        fc, fd = pool.map(objective, [c, d])
        samples.append((c, -fc)); samples.append((d, -fd))

        for i in range(1, max_iter+1):
            if abs(b - a) < tol:
                print(f"[GSS] Converged: interval size {abs(b-a):.6f} < tol")
                break
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - (b - a) / gr
                print(f"[GSS] Iteration {i}: shrinking {'right' if fc<fd else 'left'}, new value", flush=True)
                fc = pool.apply(objective, args=(c,))
                samples.append((c, -fc))
            else:
                a, c, fc = c, d, fd
                d = a + (b - a) / gr
                print(f"[GSS] Iteration {i}: shrinking left, new d={d:.4f}", flush=True)
                fd = pool.apply(objective, args=(d,))
                samples.append((d, -fd))

    df_samples = pd.DataFrame(samples, columns=["fc_penalty", "reward"])
    best = df_samples.loc[df_samples["reward"].idxmax()]
    return best["fc_penalty"], best["reward"], df_samples

# --- Rolling‐Origin Evaluation ---
print("=== Starting Rolling-Origin Evaluation ===", flush=True)
results = []
window_start = start
iter_count = 0

while True:
    # compute IS and OOS windows
    if use_months:
        if growing_isd:
            is_start = start
            total_months = in_sample_months + iter_count * oos_months
            is_end   = start + DateOffset(months=total_months)
        else:
            is_start = window_start
            is_end   = window_start + DateOffset(months=in_sample_months)
        oos_start = is_end
        oos_end   = is_end + DateOffset(months=oos_months)
    else:
        if growing_isd:
            is_start = start
            is_end   = start + timedelta(days=in_sample_days + iter_count * oos_days)
        else:
            is_start = window_start
            is_end   = window_start + timedelta(days=in_sample_days)
        oos_start = is_end
        oos_end   = is_end + timedelta(days=oos_days)

    # stop when we'd exceed the end date
    if oos_end > end:
        break

    print(f"\n>> Window #{iter_count+1}: IS {is_start}→{is_end}, OOS {oos_start}→{oos_end}", flush=True)

    opt_fp, _, _ = golden_section_search_mp(
        lower, upper, tol=tol, max_iter=max_iter,
        start_date=is_start, end_date=is_end
    )

    print(f"[OOS] Testing fc_penalty={opt_fp:.4f} on {oos_start}→{oos_end}", flush=True)
    oos_reward = simulate_fixed_penalty(fc_df, opt_fp, oos_start, oos_end)

    results.append({
        "is_start": is_start, "is_end": is_end,
        "oos_start": oos_start, "oos_end": oos_end,
        "opt_fc_penalty": opt_fp, "oos_reward": oos_reward
    })

    iter_count += 1
    if not growing_isd:
        if use_months:
            window_start = window_start + DateOffset(months=oos_months)
        else:
            window_start = window_start + timedelta(days=oos_days)

res_df = pd.DataFrame(results)
# convert timestamps to UTC
for col in ["is_start", "is_end", "oos_start", "oos_end"]:
    res_df[col] = res_df[col].dt.tz_convert("UTC")
res_df["cum_oos_reward"] = res_df["oos_reward"].cumsum()

# Save output only when not in test mode
if not test_mode:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"gss_oos_fc_penalty_results_mp_{timestamp}.csv"
    output_file = os.path.join(save_path, filename)
    res_df.to_csv(output_file, index=False)
    print(f"\n✅ Rolling-origin complete. Results saved to {output_file}", flush=True)
    print(res_df, flush=True)
else:
    print(res_df, flush=True)
    print("\n✅ Test mode complete. No files were saved.", flush=True)
