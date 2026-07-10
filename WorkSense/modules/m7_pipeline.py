import os
import json
import datetime
import warnings
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from evidently.legacy.report import Report as EvidentlyReport
from evidently.legacy.metric_preset import DataDriftPreset

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "ibm_hr.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
PIPELINE_STATUS_PATH = os.path.join(REPORTS_DIR, "pipeline_status.json")
DRIFT_LOG_PATH = os.path.join(REPORTS_DIR, "drift_log.json")
MLFLOW_DB_PATH = os.path.join(BASE_DIR, "mlruns", "mlflow.db")

os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "mlruns"), exist_ok=True)

MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH}"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

SKOPS_TRUSTED_TYPES = ["xgboost.core.Booster", "xgboost.sklearn.XGBRegressor"]
MODEL_NAME = "WorkSense-SalaryModel"
EXPERIMENT_NAME = "worksense_salary_model"
PSI_THRESHOLD = 0.25

DROP_COLS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
CATEGORICAL_COLS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]
TARGET = "MonthlyIncome"
EXCLUDE_FEATURES = [TARGET, "Attrition"]


def load_and_create_batches():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    label_encoders = {}
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le

    if "Attrition" in df.columns:
        df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

    df[TARGET] = df[TARGET].astype(float)

    rng = np.random.default_rng(seed=42)

    batch0 = df.iloc[0:900].copy().reset_index(drop=True)

    batch1 = df.iloc[900:1100].copy().reset_index(drop=True)
    batch1[TARGET] = batch1[TARGET] * rng.uniform(0.95, 1.05, size=len(batch1))

    batch2 = df.iloc[1100:1300].copy().reset_index(drop=True)
    batch2[TARGET] = batch2[TARGET] * rng.uniform(1.10, 1.25, size=len(batch2))

    batch3 = df.iloc[1300:].copy().reset_index(drop=True)
    batch3[TARGET] = batch3[TARGET] * rng.uniform(1.20, 1.40, size=len(batch3))

    return batch0, batch1, batch2, batch3, label_encoders


def _extract_psi_from_report(report_dict):
    for metric in report_dict.get("metrics", []):
        if metric.get("metric") == "DataDriftTable":
            drift_by_columns = metric["result"].get("drift_by_columns", {})
            if TARGET in drift_by_columns:
                return float(drift_by_columns[TARGET]["drift_score"])
    return 0.0


def check_drift(baseline_df, new_batch_df, batch_number):
    report = EvidentlyReport(
        metrics=[
            DataDriftPreset(
                columns=[TARGET],
                num_stattest="psi",
            )
        ]
    )
    report.run(
        reference_data=baseline_df[[TARGET]],
        current_data=new_batch_df[[TARGET]],
    )

    html_path = os.path.join(REPORTS_DIR, f"drift_report_month_{batch_number}.html")
    report.save_html(html_path)

    psi_score = _extract_psi_from_report(report.as_dict())
    drift_detected = psi_score > PSI_THRESHOLD

    print(
        f"  [Batch {batch_number}] PSI={psi_score:.4f} | "
        f"Drift={'YES' if drift_detected else 'NO'} | Report: {html_path}"
    )
    return psi_score, drift_detected


def train_model(df):
    feature_cols = [c for c in df.columns if c not in EXCLUDE_FEATURES]
    X = df[feature_cols]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    return model, rmse, mae, r2, feature_cols


def _load_pipeline_status():
    if os.path.exists(PIPELINE_STATUS_PATH):
        with open(PIPELINE_STATUS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "current_model_version": "1.0",
        "current_rmse": float("inf"),
        "last_retrain_date": None,
        "drift_detected": False,
        "psi_score": 0.0,
        "pipeline_stage": "Monitoring",
        "total_runs": 0,
        "model_registry_name": MODEL_NAME,
    }


def _save_pipeline_status(status):
    with open(PIPELINE_STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)


def _load_drift_log():
    if os.path.exists(DRIFT_LOG_PATH):
        with open(DRIFT_LOG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def _update_drift_log(drift_log, entry):
    drift_log = [e for e in drift_log if e["batch"] != entry["batch"]]
    drift_log.append(entry)
    drift_log = sorted(drift_log, key=lambda x: x["batch"])
    with open(DRIFT_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(drift_log, f, indent=2)


def _count_experiment_runs(client):
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        return 0
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    return len(runs)


def _promote_to_production(client, version):
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if mv.current_stage == "Production" and str(mv.version) != str(version):
            client.transition_model_version_stage(
                name=MODEL_NAME,
                version=mv.version,
                stage="Archived",
            )
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=version,
        stage="Production",
        archive_existing_versions=True,
    )


def _log_training_run(batch_number, model, rmse, mae, r2, psi_score):
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"batch_{batch_number}_retrain") as run:
        mlflow.log_param("n_estimators", 200)
        mlflow.log_param("max_depth", 6)
        mlflow.log_param("batch", batch_number)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("psi_score", psi_score)
        mlflow.sklearn.log_model(
            model,
            "model",
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        model_uri = f"runs:/{run.info.run_id}/model"
        registered = mlflow.register_model(model_uri, MODEL_NAME)
        return registered.version


def initialize_baseline():
    status = _load_pipeline_status()
    model_path = os.path.join(MODEL_DIR, "m1_salary_model.joblib")
    if os.path.exists(model_path) and status.get("total_runs", 0) > 0:
        return status

    print("Initializing baseline model on batch 0...")
    batch0, _, _, _, label_encoders = load_and_create_batches()
    model, rmse, mae, r2, feature_cols = train_model(batch0)

    joblib.dump(model, model_path)
    joblib.dump(label_encoders, os.path.join(MODEL_DIR, "label_encoders.joblib"))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_columns.joblib"))
    joblib.dump(
        batch0[TARGET].values,
        os.path.join(MODEL_DIR, "train_monthly_income.joblib"),
    )

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="baseline_batch_0") as run:
        mlflow.log_param("n_estimators", 200)
        mlflow.log_param("max_depth", 6)
        mlflow.log_param("batch", 0)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("psi_score", 0.0)
        mlflow.sklearn.log_model(
            model,
            "model",
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        model_uri = f"runs:/{run.info.run_id}/model"
        registered = mlflow.register_model(model_uri, MODEL_NAME)

    client = MlflowClient()
    _promote_to_production(client, registered.version)

    status = {
        "current_model_version": str(registered.version),
        "current_rmse": round(rmse, 2),
        "last_retrain_date": datetime.date.today().isoformat(),
        "drift_detected": False,
        "psi_score": 0.0,
        "pipeline_stage": "Production",
        "total_runs": _count_experiment_runs(client),
        "model_registry_name": MODEL_NAME,
    }
    _save_pipeline_status(status)
    print(f"Baseline model deployed: v{registered.version} (RMSE={rmse:.2f})")
    return status


def run_pipeline(batch_number):
    print(f"\n{'=' * 60}")
    print(f"  PIPELINE RUN — Batch {batch_number}")
    print(f"{'=' * 60}")

    initialize_baseline()

    batch0, batch1, batch2, batch3, _ = load_and_create_batches()
    batches = {1: batch1, 2: batch2, 3: batch3}
    if batch_number not in batches:
        raise ValueError("batch_number must be 1, 2, or 3")

    new_batch = batches[batch_number]
    psi_score, drift_detected = check_drift(batch0, new_batch, batch_number)

    drift_log = _load_drift_log()
    drift_entry = {
        "batch": batch_number,
        "psi_score": round(psi_score, 4),
        "drift_detected": drift_detected,
        "action": "No action",
    }

    status = _load_pipeline_status()
    status["psi_score"] = round(psi_score, 4)
    status["drift_detected"] = drift_detected

    if not drift_detected:
        print("No drift detected. Model stable.")
        status["pipeline_stage"] = "Monitoring"
        client = MlflowClient()
        status["total_runs"] = _count_experiment_runs(client)
        _save_pipeline_status(status)
        _update_drift_log(drift_log, drift_entry)
        return

    print(f"Drift detected! Retraining on baseline + batch {batch_number}...")
    status["pipeline_stage"] = "Retraining"
    _save_pipeline_status(status)

    combined_df = pd.concat([batch0, new_batch], ignore_index=True)
    current_rmse = status.get("current_rmse", float("inf"))
    current_version = status.get("current_model_version", "1.0")

    new_model, new_rmse, new_mae, new_r2, feature_cols = train_model(combined_df)
    new_version = _log_training_run(batch_number, new_model, new_rmse, new_mae, new_r2, psi_score)

    client = MlflowClient()
    total_runs = _count_experiment_runs(client)

    print(f"  New model — RMSE: {new_rmse:.2f} | Old RMSE: {current_rmse:.2f}")

    if new_rmse < current_rmse:
        _promote_to_production(client, new_version)
        joblib.dump(new_model, os.path.join(MODEL_DIR, "m1_salary_model.joblib"))
        joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_columns.joblib"))

        drift_entry["action"] = f"Retrained — v{new_version} deployed"
        status["current_model_version"] = str(new_version)
        status["current_rmse"] = round(new_rmse, 2)
        status["last_retrain_date"] = datetime.date.today().isoformat()
        status["pipeline_stage"] = "Production"
        print(f"New model deployed: v{new_version}")
    else:
        drift_entry["action"] = "Retrained — old model retained"
        status["current_model_version"] = current_version
        status["pipeline_stage"] = "Monitoring"
        print("Old model retained")

    status["total_runs"] = total_runs
    _save_pipeline_status(status)
    _update_drift_log(drift_log, drift_entry)


if __name__ == "__main__":
    run_pipeline(1)
    run_pipeline(2)
    run_pipeline(3)
    print("\nFull pipeline complete. Check MLflow UI.")
    print("Run: mlflow ui")
    print("Open: http://localhost:5000")
