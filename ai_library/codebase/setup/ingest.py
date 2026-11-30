#ingest metrics that were received from query functions into the parquet_file
import pandas as pd
import yaml
import uuid
from ..helpers.config_helper import validate_config
import os
import glob

def ingest_metrics(metric_name, metrics, mode = "raw"):
    if mode not in ["raw", "composite"]:
        raise ValueError(f"Invalid mode: {mode}. Must be 'raw' or 'composite'.")
    config = validate_config()
    parquet_dir = os.path.expanduser(config["parquet_path"])
    os.makedirs(parquet_dir, exist_ok=True)

    datapoints_to_ingest = []
    if mode == "raw":
        for node_ip in metrics.keys():
            for metric in metrics[node_ip]:
                new_row = {
                    "ts": metric["timestamp"],
                    "node_ip": node_ip,
                    "metric_name": metric_name,
                    "metric_value": metric["value"],
                }
                datapoints_to_ingest.append(new_row)
    elif mode == "composite":
        for row in metrics:
            new_row = {
                "ts": row["timestamp"],
                "node_ip": "composite",
                "metric_name": metric_name,
                "metric_value": row["value"],
            }
            datapoints_to_ingest.append(new_row)

    if not datapoints_to_ingest:
        return None
    
    new_df = pd.DataFrame(datapoints_to_ingest)
    new_df["ts"] = pd.to_datetime(new_df["ts"], unit="s", utc=True)
    file_name = f"batch_{uuid.uuid4().hex}.parquet"
    output_path = os.path.join(parquet_dir, file_name)
    new_df.to_parquet(output_path, index=False)
    return output_path

def load_ingested_data() -> pd.DataFrame:
    config = validate_config()
    parquet_dir = os.path.expanduser(config["parquet_path"])
    files = glob.glob(os.path.join(parquet_dir, "*.parquet"))
    if not files:
        return pd.DataFrame(columns=["ts", "node_ip", "metric_name", "metric_value"])
    files.sort(key=lambda p: os.stat(p).st_mtime)
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.drop_duplicates(subset=["ts", "node_ip", "metric_name"], keep="last")
    df = df.sort_values(by="ts").reset_index(drop=True)
    return df