import os
# IMPORTANT: do this before importing numpy/pandas if possible, or at top of script
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import pandas as pd
import numpy as np
import bite
import time
from datetime import datetime
import multiprocessing as mp
from typing import Dict

# Constants
start_date = pd.Timestamp("2021-01-02 00:00:00", tz="Europe/Berlin")
end_date   = pd.Timestamp("2021-12-31 23:00:00", tz="Europe/Berlin")

binary_path   = "/cluster/home/pfnoah/master-thesis/data/binary"
forecast_path = "/cluster/home/pfnoah/master-thesis/data/da_prices.csv"
save_path     = "/cluster/home/pfnoah/master-thesis/output"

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

# choose how many grid points you want
# fc_penalty_values = np.linspace(0, 2, 50)
fc_penalty_values = np.linspace(0, 10000, 500)

# Load forecast data ONCE in the parent (fast to copy per process)
fc_df = pd.read_csv(forecast_path)
fc_df["creation_time"]   = pd.to_datetime(fc_df["creation_time"],   utc=True).dt.tz_convert("Europe/Berlin")
fc_df["delivery_start"]  = pd.to_datetime(fc_df["delivery_start"],  utc=True).dt.tz_convert("Europe/Berlin")
fc_df = fc_df[["creation_time", "delivery_start", "buy_price", "sell_price"]]

def simulate_with_fc_penalty(fc_penalty: float) -> Dict:
    params = base_params.copy()
    params["fc_penalty"] = fc_penalty

    pid = os.getpid()
    print(f"▶️ START fc_penalty={fc_penalty:.3f} on PID {pid}", flush=True)

    # DO NOT print from workers; it can deadlock under heavy load
    try:
        sim = bite.Simulation(start_date, end_date, **params)
        # pass a private copy
        local_df = fc_df.copy(deep=True)
        sim.add_forecast_from_df(local_df)
        # CRUCIAL: silence verbose output
        sim.run(binary_path, verbose=False)  # verbose=False prevents flood from tqdm/prints 
        logs = sim.get_logs()
        reward = bite.Results(logs).get_total_reward()  # sums decision_record['real_reward'] 
    except Exception as e:
        # Return the error as text; parent can still save partial results
        return {"fc_penalty": fc_penalty, "reward": np.nan, "error": str(e)}
    print(f"⏹ END   fc_penalty={fc_penalty:.3f} on PID {pid}", flush=True)

    return {"fc_penalty": fc_penalty, "reward": reward, "error": ""}

if __name__ == "__main__":
    # Use SPAWN to avoid forking a process that has already loaded C++ extensions
    mp.set_start_method("spawn", force=True)
    ctx = mp.get_context("spawn")

    available_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", mp.cpu_count()))
    # Using *all* 45 can create heavy I/O/memory pressure; 8–16 is usually plenty for CPU-bound Bite runs
    num_workers = available_cpus

    os.makedirs(save_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"fc_penalty_parallel_results_{timestamp}.csv"
    outpath   = os.path.join(save_path, filename)

    results = []
    t0 = time.time()
    try:
        with ctx.Pool(processes=num_workers, maxtasksperchild=25) as pool:
            # Stream results; chunksize=1 prevents long task buffering
            for i, res in enumerate(pool.imap_unordered(simulate_with_fc_penalty, fc_penalty_values, chunksize=1), start=1):
                results.append(res)
                # Save incrementally every 10 results to be crash-safe
                if i % 10 == 0:
                    pd.DataFrame(results).to_csv(outpath, index=False)
    finally:
        # Always write whatever we have
        pd.DataFrame(results).to_csv(outpath, index=False)
        dt = time.time() - t0
        print(f"Completed {len(results)} / {len(fc_penalty_values)} in {dt/60:.1f} min. Saved to {outpath}")