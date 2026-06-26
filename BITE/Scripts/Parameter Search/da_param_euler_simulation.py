import pandas as pd
import numpy as np
import bite
import os
import time
from datetime import datetime
import multiprocessing
from multiprocessing import Pool
from typing import Dict

# Constants
start_date = pd.Timestamp("2021-01-02 00:00:00", tz="Europe/Berlin")
end_date   = pd.Timestamp("2021-12-31 23:00:00", tz="Europe/Berlin")

binary_path = "/cluster/home/pfnoah/master-thesis/data/binary"
da_map_path = "/cluster/home/pfnoah/master-thesis/data/DA_map.csv"
da_map_optimal_path = "/cluster/home/pfnoah/master-thesis/data/DA_map_optimal.csv"
save_path = "/cluster/home/pfnoah/master-thesis/output"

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
    "forecast_horizon_start": 10 * 60,
    "forecast_horizon_end": 75,
}

map_penalty_values = np.linspace(0, 1, 500)

# Load DA maps
da_map = pd.read_csv(da_map_path)
da_map["setting_time"] = pd.to_datetime(da_map["setting_time"], utc=True).dt.tz_convert("Europe/Berlin")
da_map["delivery_start"] = pd.to_datetime(da_map["delivery_start"], utc=True).dt.tz_convert("Europe/Berlin")

da_map_optimal = pd.read_csv(da_map_optimal_path)
da_map_optimal["setting_time"] = pd.to_datetime(da_map_optimal["setting_time"], utc=True).dt.tz_convert("Europe/Berlin")
da_map_optimal["delivery_start"] = pd.to_datetime(da_map_optimal["delivery_start"], utc=True).dt.tz_convert("Europe/Berlin")

def simulate_with_map_penalty(map_penalty: float) -> Dict:
    params = base_params.copy()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🔧 map_penalty={map_penalty:.3f} running on PID {os.getpid()}")

    try:
        sim = bite.Simulation(start_date, end_date, **params)
        modified_map = da_map.copy()
        modified_map["da_pos"] *= map_penalty
        sim.add_da_map_from_df(modified_map)
        sim.run(binary_path, verbose=False)
        logs = sim.get_logs()

        return {
            "map_penalty": map_penalty,
            "reward": logs['decision_record']['full_reward'].sum(),
            "id_reward": logs['decision_record']['id_reward_no_deg'].sum(),
            "da_reward": logs['decision_record']['da_reward_no_deg'].sum(),
        }

    except Exception as e:
        print(f"⚠️ Error at map_penalty={map_penalty:.3f}: {e}")
        return {
            "map_penalty": map_penalty,
            "reward": np.nan,
            "id_reward": np.nan,
            "da_reward": np.nan,
        }

if __name__ == "__main__":
    available_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", multiprocessing.cpu_count()))
    print(f"🔍 Detected {available_cpus} logical CPUs available to this job.")
    num_workers = available_cpus

    # Step 1: Optimal simulation
    try:
        params = base_params.copy()
        sim_optimal = bite.Simulation(start_date, end_date, **params)
        sim_optimal.add_da_map_from_df(da_map_optimal)
        sim_optimal.run(binary_path, verbose=False)
        logs_opt = sim_optimal.get_logs()
        print(f"✅ Optimal reward: {logs_opt['decision_record']['full_reward'].sum()}")
    except Exception as e:
        print(f"❌ Error in optimal simulation: {e}")

    # Step 2: Grid search over map_penalty values
    with Pool(processes=num_workers) as pool:
        results = pool.map(simulate_with_map_penalty, map_penalty_values)

    # Save results
    df = pd.DataFrame(results)
    os.makedirs(save_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"da_map_penalty_parallel_results_{timestamp}.csv"
    df.to_csv(os.path.join(save_path, filename), index=False)

    print(f"\n✅ Grid search completed. Results saved to {filename}")

