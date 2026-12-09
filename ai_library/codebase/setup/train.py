import pandas as pd
from ..models.gmlp_class import gMLP_pipeline
import yaml
from ..models.iTransformer_class import iTransformer_pipeline
from ..helpers.pivot_df import pivot_df
from ..helpers.config_helper import validate_config
import matplotlib.pyplot as plt
from ..setup.ingest import load_ingested_data

def get_last_window_data_and_train():
    config = validate_config()
    train_window = config["window"]
    train_horizon = config["horizon"]
    splits = config.get("splits", [0.7, 0.15, 0.15])
    stride = config.get("stride", train_horizon)
    parquet_path = config["parquet_path"]
    pipeline_type = config["pipeline_type"]
    targets = config["prediction_target"]
    cols_to_drop = config["cols_to_drop"]
    parquet_train_size = config.get("parquet_train_size")
    if pipeline_type == "gmlp":
        pipeline = gMLP_pipeline()
    elif pipeline_type == "xgb":
        try:
            from ..models.xgb_class import XGBoost_pipeline
        except ImportError as exc:
            raise ImportError(
                f"Failed to load XGBoost pipeline ({exc}). "
                "Ensure 'xgboost' and '..models.xgb_class' are available."
            ) from exc
        pipeline = XGBoost_pipeline()
    elif pipeline_type == "itransformer":
        d_model= config["itransformer"]["model_params"]["d_model"]
        n_heads= config["itransformer"]["model_params"]["n_heads"]
        e_layers= config["itransformer"]["model_params"]["e_layers"]
        d_ff= config["itransformer"]["model_params"]["d_ff"]
        dropout= config["itransformer"]["model_params"]["dropout"]
        pipeline = iTransformer_pipeline(d_model=d_model, n_heads=n_heads, e_layers=e_layers, d_ff=d_ff, dropout=dropout)
    df = load_ingested_data()
    #print(df.head())
    # Basic safety checks: parquet should contain time column and enough rows
    if df.empty:
        raise ValueError(f"No data found in parquet file: {parquet_path}")
    if "ts" not in df.columns:
        raise ValueError(f"Parquet file {parquet_path} missing required 'ts' column")
    required_rows = int((train_window + train_horizon + stride) / min(splits))
    df = pivot_df(df)
    #print(df.head())
    df = df.set_index("ts").interpolate("linear").bfill().ffill().reset_index()
    if parquet_train_size:
        df = df.tail(parquet_train_size)
    print(df.head())
    if pipeline_type == "gmlp":
        dls, test_dl = pipeline.preprocess_splits(df, targets, splits, train_horizon, train_window, stride, cols_to_drop)
        model, rmse, conformal_q = pipeline.train(dls, test_dl)
    elif pipeline_type == "xgb":
        train_ds, val_ds, test_ds = pipeline.preprocess_splits(df,targets, splits, train_horizon, train_window, stride, cols_to_drop)
        model, rmse, conformal_q = pipeline.train(train_ds, val_ds, test_ds)
    elif pipeline_type == "itransformer":
        dls, test_dls = pipeline.preprocess_splits(df, targets, splits, train_horizon, train_window, stride, cols_to_drop)
        model, rmse, conformal_q = pipeline.train(dls, test_dls)
    print(f"Trained {pipeline_type} model with RMSE: {rmse}")

if __name__ == "__main__":
    get_last_window_data_and_train()