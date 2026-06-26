import pandas as pd
import numpy as np
import bite
import os
import time
from datetime import datetime
from typing import Dict
from multiprocessing import Pool

# Paths and constants (adjust as needed)
binary_path = "/cluster/home/pfnoah/master-thesis/data/binary"
forecast_path = "/cluster/home/pfnoah/master-thesis/data/da_prices.csv"
save_path = "/cluster/home/pfnoah/master-thesis/output"
start_date = pd.Timestamp("2021-01-02 00:00:00", tz="Europe/Berlin")
end_date   = pd.Timestamp("2021-12-31 23:00:00", tz="Europe/Berlin")

# Golden-section default iterations
def get_max_iterations():
    return 30  # override if needed

# Base simulation parameters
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

# Load forecast data once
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

# Simulation wrapper
def simulate(fc_penalty: float) -> float:
    """
    Runs one simulation for a given fc_penalty and returns the total reward.
    """
    params = get_base_params()
    params.update({"fc_penalty": fc_penalty})

    print(f"  [Sim] Starting simulation with fc_penalty={fc_penalty:.4f}", flush=True)
    sim = bite.Simulation(start_date, end_date, **params)
    sim.add_forecast_from_df(fc_df.copy(deep=True))
    sim.run(binary_path, verbose=False)
    logs = sim.get_logs()
    reward = bite.Results(logs).get_total_reward()
    print(f"  [Sim] Completed: reward={reward:.2f}", flush=True)
    return reward

# Objective for multiprocessing
def objective_func(x: float) -> float:
    r = simulate(x)
    return -r  # minimize negative reward

# Golden-section search for maximizing reward with logging
def golden_section_search(a: float, b: float, tol: float = 10, max_iter: int = None):
    if max_iter is None:
        max_iter = get_max_iterations()
    gr = (np.sqrt(5) + 1) / 2

    # initial bracket
    c = b - (b - a) / gr
    d = a + (b - a) / gr
    samples = []  # (fc_penalty, reward)

    print(f"[GSS] Starting golden-section search on [{a}, {b}] with tol={tol}, max_iter={max_iter}", flush=True)
    with Pool(processes=2) as pool:
        # initial evaluation in parallel
        print(f"[GSS] Iteration 0: evaluating c={c:.4f}, d={d:.4f}", flush=True)
        fc, fd = pool.map(objective_func, [c, d])
        samples.append((c, -fc))
        samples.append((d, -fd))

        for i in range(1, max_iter+1):
            if abs(b - a) < tol:
                print(f"[GSS] Converged: interval size {abs(b-a):.6f} < tol")
                break

            # decide which subinterval to keep
            if fc < fd:
                # maximum reward in [a, d]
                b, d, fd = d, c, fc
                c = b - (b - a) / gr
                print(f"[GSS] Iteration {i}: shrinking {'right' if fc<fd else 'left'}, new value", flush=True)
                fc = pool.map(objective_func, [c])[0]
                samples.append((c, -fc))
            else:
                # maximum reward in [c, b]
                a, c, fc = c, d, fd
                d = a + (b - a) / gr
                print(f"[GSS] Iteration {i}: shrinking left, new d={d:.4f}", flush=True)
                fd = pool.map(objective_func, [d])[0]
                samples.append((d, -fd))

    # assemble results
    df_samples = pd.DataFrame(samples, columns=["fc_penalty", "reward"])
    best_idx = df_samples['reward'].idxmax()
    best_fp = df_samples.loc[best_idx, 'fc_penalty']
    best_reward = df_samples.loc[best_idx, 'reward']

    # save to CSV
    os.makedirs(save_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"gss_fc_penalty_samples_{timestamp}.csv"
    df_samples.to_csv(os.path.join(save_path, filename), index=False)
    print(f"[GSS] Finished. Best fc_penalty={best_fp:.4f}, reward={best_reward:.2f}", flush=True)
    print(f"[GSS] Samples saved to {filename}", flush=True)

    return best_fp, best_reward, df_samples, filename

if __name__ == "__main__":
    lower, upper = 0, 2000
    start = time.time()

    opt_fp, max_reward, df_samples, filename = golden_section_search(lower, upper)

    elapsed = (time.time() - start) / 60
    print(f"\nOptimal fc_penalty (GSS): {opt_fp:.4f}")
    print(f"Estimated max reward: {max_reward:.2f} €")
    print(f"Elapsed time: {elapsed:.1f} minutes")
    print(f"Sampled points saved to {filename}")


