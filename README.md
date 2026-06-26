# Intraday Price Forecasts for Battery Electricity Trading

Code and experiments developed for the Master's thesis **Price Forecasting for German Wholesale Battery Electricity Trading**. The project studies how day-ahead and intraday electricity price forecasts can support battery scheduling and multi-stage bidding decisions.

## What This Project Shows

- Forecasting workflows for day-ahead and intraday electricity prices.
- Battery scheduling and multi-stage bidding experiments.
- Parameter search routines for simulation and optimization settings.
- Plotting and analysis notebooks for interpreting model behavior.
- Reproducible Conda environment files for the main experiment areas.

## Repository Structure

```text
BITE/
+-- Data/
+-- Environments/
|   +-- bite_env.yml
|   +-- da_schedule_env.yml
|   +-- id_env.yml
|   `-- plot_env.yml
+-- Scripts/
|   +-- Day-Ahead Schedule/
|   +-- Intra-Day Forecasting/
|   +-- Multi-Stage Bidding/
|   +-- Parameter Search/
|   +-- Plotting/
|   `-- Understanding/
+-- Wheels/
`-- Scripts/bite_tutorial.ipynb
```

## Installation

Create the main Conda environment:

```bash
cd BITE
conda env create -f Environments/bite_env.yml
conda activate bite
```

Specialized environments are available for individual parts of the project:

- `da_schedule_env.yml` for day-ahead scheduling experiments.
- `id_env.yml` for intraday forecasting.
- `plot_env.yml` for visualization and analysis.

## How to Use

Start with `BITE/Scripts/bite_tutorial.ipynb` for a guided overview. Then use the relevant script folder:

- `Scripts/Day-Ahead Schedule/` for scheduling optimization.
- `Scripts/Intra-Day Forecasting/` for forecasting models and target generation.
- `Scripts/Multi-Stage Bidding/` for the combined bidding pipeline.
- `Scripts/Parameter Search/` for simulation and hyperparameter searches.
- `Scripts/Plotting/` and `Scripts/Understanding/` for analysis.

## Data Availability

The project assumes access to historical electricity market and forecast data. Raw market data, generated forecast tables, wheels, and model artifacts are treated as local experiment inputs/outputs rather than required public source files.

## Tech Stack

Python, Jupyter Notebook, Conda, pandas, forecasting models, simulation, battery scheduling optimization.
