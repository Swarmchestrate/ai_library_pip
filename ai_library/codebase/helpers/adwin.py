from ..helpers.config_helper import validate_config
import os
import pandas as pd
import pickle 
from river import drift
from ..helpers.pivot_df import pivot_df
from ..helpers.to_saved_files import atomic_save
from ..helpers.inference_to_parquet import load_ingested_data as load_inference_data
from ..setup.ingest import load_ingested_data as load_data
import math
import matplotlib.pyplot as plt
'''
def plot_all_columns(df_true, df_preds, output_path="adwin_columns.png"):
    true_indexed = df_true.set_index("ts").sort_index()
    pred_indexed = df_preds.set_index("ts").sort_index()

    all_cols = sorted(set(true_indexed.columns) | set(pred_indexed.columns))
    if not all_cols:
        raise ValueError("No metric columns found to plot.")

    n_cols = 2
    n_rows = math.ceil(len(all_cols) / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(14, max(3.5 * n_rows, 4)),
        squeeze=False,
    )
    flat_axes = axes.flatten()

    for idx, col in enumerate(all_cols):
        ax = flat_axes[idx]

        if col in true_indexed.columns:
            ax.plot(
                true_indexed.index,
                true_indexed[col],
                label="true",
                linewidth=1.5,
            )

        if col in pred_indexed.columns:
            ax.plot(
                pred_indexed.index,
                pred_indexed[col],
                label="pred",
                linestyle="--",
                linewidth=1.5,
            )

        ax.set_title(col)
        ax.set_xlabel("ts")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

    # Hide unused subplot slots when column count is odd
    for ax in flat_axes[len(all_cols) :]:
        ax.set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
'''
def load_parquet(parquet_path):
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Parquet file not found at {parquet_path}")
    
    df = pd.read_parquet(parquet_path)
    if df.empty:
        raise ValueError(f"No data found in parquet file: {parquet_path}")
    
    if "ts" not in df.columns:
        raise ValueError(f"Parquet file {parquet_path} missing required 'ts' column")
    
    df = df.sort_values(by="ts").reset_index(drop=True)
    return df

def load_state(state_path):
    if not os.path.exists(state_path):
        return {}, None
    with open(state_path, "rb") as f:
        state = pickle.load(f)
    return state.get("detectors", {}), state.get("last_ts")

def apply_adwin():
    '''returns True, if drift was detected, else False'''
    config = validate_config()
    saved_files_dir = os.path.expanduser(config.get("saved_files_dir"))
    os.makedirs(saved_files_dir, exist_ok=True)
    state_path = os.path.join(saved_files_dir, "adwin_state.pkl")
    result_path = os.path.join(saved_files_dir, "last_adwin_result.pkl")
    try:
        freq = config.get("data_frequency")
        df_true = load_data()
        df_true = pivot_df(df_true)
        df_true = (
            df_true.set_index("ts")
            .resample(freq)
            .mean()
            .interpolate("linear")
            .bfill()
            .ffill()
            .reset_index()
        )

        df_preds = load_inference_data()
        df_preds = (
            df_preds.set_index("ts")
            .resample(freq)
            .mean()
            .reset_index()
        )
        #plot_all_columns(df_true, df_preds)


    except Exception as exc:
        print(f"Cannot apply adwin ({type(exc).__name__}): {exc}")
        atomic_save(False, final_path=result_path)
        return False
    #find an adwin window where both dataframes have the same timestamps
    common_timestamps = pd.merge(df_true, df_preds, on="ts", how="inner")["ts"]
    if common_timestamps.empty:
        print("No common timestamps found between true and predicted dataframes.")
        atomic_save(False, final_path=result_path)
        return False
    common_column_names = [col for col in df_true.columns if col in df_preds.columns and col != "ts"]
    merged = (
        pd.merge(
            df_true[["ts"] + common_column_names],
            df_preds[["ts"] + common_column_names],
            on="ts",
            how="inner",
            suffixes=("_true", "_pred"),
        )
        .sort_values(by="ts")
        .reset_index(drop=True)
    )

    if merged.empty:
        print("No common timestamps found between true and predicted dataframes.")
        atomic_save(False, final_path=result_path)
        return False
    
    detectors, last_ts = load_state(state_path) 
    if last_ts is not None:
        merged = merged[merged["ts"] > last_ts].reset_index(drop=True)

    for col in common_column_names:
        if col not in detectors:
            detectors[col] = drift.ADWIN(delta=config.get("adwin_delta"))

    drift_detected_any = False

    true_arrays = {col: merged[f"{col}_true"].to_numpy() for col in common_column_names}
    pred_arrays = {col: merged[f"{col}_pred"].to_numpy() for col in common_column_names}

    for idx in range(len(merged)):
        for col in common_column_names:
            t_val = true_arrays[col][idx]
            p_val = pred_arrays[col][idx]

            if pd.isna(t_val) or pd.isna(p_val):
                continue

            error_val = abs(float(t_val) - float(p_val))
            detectors[col].update(error_val)

            if detectors[col].drift_detected:
                drift_detected_any = True

    new_last_ts = merged["ts"].iloc[-1] if not merged.empty else last_ts
    atomic_save({"detectors": detectors, "last_ts": new_last_ts}, final_path = state_path)
    atomic_save(bool(drift_detected_any), final_path=result_path)
    return bool(drift_detected_any)

