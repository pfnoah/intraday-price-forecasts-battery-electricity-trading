import pandas as pd
import numpy as np
import bite
import os
import time
import multiprocessing
from multiprocessing import Pool
from datetime import datetime
from typing import Dict
from skopt import gp_minimize
from skopt.space import Real
from skopt.callbacks import VerboseCallback

# Paths and constants
binary_path = "/cluster/home/pfnoah/master-thesis/data/binary"
forecast_path = "/cluster/home/pfnoah/master-thesis/data/da_prices.csv"
save_path = "/cluster/home/pfnoah/master-thesis/output"
start_date = pd.Timestamp("2021-01-02 00:00:00", tz="Europe/Berlin")
end_date   = pd.Timestamp("2021-12-31 23:00:00", tz="Europe/Berlin")

# Load forecast data once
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

fc_df = load_forecasts(forecast_path)

# Base params helper
def get_base_params() -> Dict:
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

# Single-simulation wrapper
def simulate(fc_penalty: float) -> float:
    params = get_base_params()
    params.update({"fc_penalty": fc_penalty})
    print(f"[Sim] Running with fc_penalty={fc_penalty:.4f}", flush=True)
    sim = bite.Simulation(start_date, end_date, **params)
    sim.add_forecast_from_df(fc_df.copy(deep=True))
    sim.run(binary_path, verbose=False)
    reward = bite.Results(sim.get_logs()).get_total_reward()
    print(f"[Sim] Completed fc_penalty={fc_penalty:.4f}, reward={reward:.2f}", flush=True)
    return reward

# Objective for skopt (minimize negative reward)
def objective(xs):
    x = xs[0]
    r = simulate(x)
    print(f"[BO-Obj] Evaluated fc_penalty={x:.4f} -> reward={r:.2f}", flush=True)
    return -r

# Define search space
space = [Real(0, 2000, name='fc_penalty')]

if __name__ == "__main__":
    print("[BO] Starting parallel Bayesian Optimization for fc_penalty on [0.01,2.0]", flush=True)
    start = time.time()

    # Initialize optimizer for 1D
    from skopt import Optimizer
    opt = Optimizer(
        dimensions=space,
        base_estimator="GP",
        acq_func="EI",
        random_state=42
    )

    # 1) Initial random evaluations
    n_initial = 20
    init_points = opt.ask(n_points=n_initial)

    available_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", multiprocessing.cpu_count()))
    print(f"🔍 Detected {available_cpus} logical CPUs available to this job.")
    num_workers = available_cpus  # You can scale this up or down based on your cluster config
    
    print(f"[BO] Initial random sampling of {n_initial} points: {init_points}", flush=True)
    # Record initial evaluations
    def simulate_point(x_list):
        # unpack the single-element list for consistency with opt.ask output
        return simulate(x_list[0])

    # Use a named function for multiprocessing instead of a lambda
    with Pool(processes=min(n_initial, num_workers)) as pool:
        rewards = pool.map(simulate_point, init_points)

    # Record

    for x, r in zip(init_points, rewards):
        print(f"[BO] Init eval: fc_penalty={x[0]:.4f} -> reward={r:.2f}", flush=True)
        opt.tell(x, -r)

    # 2) Sequential iterations
    n_iter = 30
    for i in range(n_iter):
        x_next = opt.ask()
        print(f"[BO] Iter {i+1}/{n_iter}: evaluating {x_next[0]:.4f}", flush=True)
        r_next = simulate(x_next[0])
        print(f"[BO] Iter {i+1}: fc_penalty={x_next[0]:.4f} -> reward={r_next:.2f}", flush=True)
        opt.tell(x_next, -r_next)

    # Gather all evaluated points
    all_x = [pt[0] for pt in opt.Xi]
    all_r = [-val for val in opt.yi]

    # Identify best
    best_idx = int(np.argmax(all_r))
    best_fp = all_x[best_idx]
    best_reward = all_r[best_idx]
    elapsed = (time.time() - start) / 60

    # Save results
    df = pd.DataFrame({'fc_penalty': all_x, 'reward': all_r})
    os.makedirs(save_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"bo_parallel_fc_penalty_results_{timestamp}.csv"
    df.to_csv(os.path.join(save_path, filename), index=False)

    # Summary
    print(f"[BO] Best fc_penalty: {best_fp:.4f}", flush=True)
    print(f"[BO] Estimated max reward: {best_reward:.2f} €", flush=True)
    print(f"[BO] All evaluations saved to {filename}", flush=True)
    print(f"[BO] Elapsed time: {elapsed:.1f} minutes", flush=True)
