from ..helpers.config_helper import validate_config
import os
import pandas as pd
import uuid
import glob
import pyarrow.dataset as ds

def get_inference_parquet_path():
    config = validate_config()
    inference_parquet_path = os.path.expanduser(config.get("inference_parquet_path"))
    os.makedirs(inference_parquet_path, exist_ok=True)
    return inference_parquet_path

def ingest_to_inference_parquet(predictions, first_prediction_timestamp, last_prediction_timestamp, frequency):
    inference_parquet_dir = get_inference_parquet_path()
    new_data = pd.DataFrame(predictions)
    if new_data.empty:
        raise ValueError("Predictions contain no rows to timestamp.")

    start = pd.to_datetime(first_prediction_timestamp, unit="s", utc=True)
    end = pd.to_datetime(last_prediction_timestamp, unit="s", utc=True)
    timestamps = pd.date_range(start=start, periods=len(new_data), freq=frequency)
    if timestamps[-1] != end:
        raise ValueError(
            "Prediction timestamps do not match the prediction row count and frequency: "
            f"expected last timestamp {timestamps[-1]}, got {end}."
        )
    new_data["ts"] = timestamps
    file_name = f"batch_{uuid.uuid4().hex}.parquet"
    output_path = os.path.join(inference_parquet_dir, file_name)
    new_data.to_parquet(output_path, index=False)
    return output_path

def _empty_inference_df() -> pd.DataFrame:
    empty = pd.DataFrame(columns=["ts"])
    empty["ts"] = pd.to_datetime(empty["ts"], utc=True)
    return empty

def load_ingested_data() -> pd.DataFrame:
    parquet_dir = get_inference_parquet_path()
    if not os.path.isdir(parquet_dir):
        return _empty_inference_df()

    files = [
        os.path.join(parquet_dir, name)
        for name in os.listdir(parquet_dir)
        if name.endswith(".parquet")
    ]
    if not files:
        return _empty_inference_df()

    files.sort(key=lambda p: (os.stat(p).st_mtime_ns, os.path.basename(p)))
    table = ds.dataset(files, format="parquet").to_table()
    df = table.to_pandas()

    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.drop_duplicates(subset=["ts"], keep="last")
    df = df.sort_values(by="ts").reset_index(drop=True)
    return df