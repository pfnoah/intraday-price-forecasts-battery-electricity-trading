import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt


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