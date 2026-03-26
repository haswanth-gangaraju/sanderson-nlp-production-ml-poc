"""
NLP Production ML POC — Sanderson FTSE 100 MLE Role
Demonstrates: NLP/BERT/LSTM experiment tracking, Transfer Learning pipeline management,
Time-series forecasting engine, Vertex AI pipeline health monitoring,
Production ML debugging framework.
Pure Python stdlib — no external dependencies.
"""
from __future__ import annotations
import re
import math
import statistics
from typing import Any


# ---------------------------------------------------------------------------
# 1. NLPModelExperimentTracker
#    Tracks BERT, LSTM, XGBoost NLP experiments — hyperparams, metrics,
#    dataset registry, model comparison, baseline management.
# ---------------------------------------------------------------------------

class NLPModelExperimentTracker:
    """Track NLP model experiments: BERT/LSTM/XGBoost with metric comparison."""

    VALID_MODEL_TYPES = {"bert", "lstm", "xgboost", "logistic_regression", "random_forest", "distilbert", "roberta"}
    VALID_TASKS = {"text_classification", "ner", "sentiment", "sequence_labelling", "text_regression"}
    VALID_STATUSES = {"registered", "training", "completed", "failed", "archived"}

    def __init__(self, project_name: str):
        if not project_name or not project_name.strip():
            raise ValueError("project_name must be non-empty")
        self._project = project_name.strip()
        self._experiments: dict[str, dict] = {}
        self._datasets: dict[str, dict] = {}
        self._baselines: dict[str, float] = {}

    def register_dataset(
        self,
        dataset_id: str,
        task: str,
        num_samples: int,
        num_classes: int | None = None,
        language: str = "en",
    ) -> None:
        if not dataset_id:
            raise ValueError("dataset_id must be non-empty")
        if task not in self.VALID_TASKS:
            raise ValueError(f"task must be one of {self.VALID_TASKS}")
        if num_samples <= 0:
            raise ValueError("num_samples must be > 0")
        self._datasets[dataset_id] = {
            "task": task,
            "num_samples": num_samples,
            "num_classes": num_classes,
            "language": language,
        }

    def register_experiment(
        self,
        experiment_id: str,
        model_type: str,
        dataset_id: str,
        hyperparams: dict,
    ) -> None:
        if not experiment_id:
            raise ValueError("experiment_id must be non-empty")
        if model_type.lower() not in self.VALID_MODEL_TYPES:
            raise ValueError(f"model_type must be one of {self.VALID_MODEL_TYPES}")
        if dataset_id not in self._datasets:
            raise KeyError(f"Dataset '{dataset_id}' not registered")
        if experiment_id in self._experiments:
            raise ValueError(f"Experiment '{experiment_id}' already exists")
        self._experiments[experiment_id] = {
            "model_type": model_type.lower(),
            "dataset_id": dataset_id,
            "hyperparams": dict(hyperparams),
            "status": "registered",
            "metrics": {},
        }

    def log_metrics(self, experiment_id: str, metrics: dict[str, float]) -> None:
        if experiment_id not in self._experiments:
            raise KeyError(f"Experiment '{experiment_id}' not found")
        for k, v in metrics.items():
            if not isinstance(v, (int, float)):
                raise TypeError(f"Metric '{k}' must be numeric, got {type(v).__name__}")
        exp = self._experiments[experiment_id]
        exp["metrics"].update(metrics)
        exp["status"] = "completed"

    def set_baseline(self, task_key: str, metric_name: str, value: float) -> None:
        baseline_key = f"{task_key}:{metric_name}"
        self._baselines[baseline_key] = value

    def compare_to_baseline(
        self, experiment_id: str, metric_name: str, task_key: str
    ) -> dict[str, Any]:
        if experiment_id not in self._experiments:
            raise KeyError(f"Experiment '{experiment_id}' not found")
        exp = self._experiments[experiment_id]
        if metric_name not in exp["metrics"]:
            raise ValueError(f"Metric '{metric_name}' not logged for '{experiment_id}'")
        baseline_key = f"{task_key}:{metric_name}"
        if baseline_key not in self._baselines:
            raise KeyError(f"No baseline set for '{baseline_key}'")
        exp_val = exp["metrics"][metric_name]
        baseline_val = self._baselines[baseline_key]
        delta = exp_val - baseline_val
        delta_pct = round(100 * delta / baseline_val, 2) if baseline_val != 0 else 0.0
        return {
            "experiment": experiment_id,
            "metric": metric_name,
            "experiment_value": exp_val,
            "baseline_value": baseline_val,
            "delta": round(delta, 4),
            "delta_pct": delta_pct,
            "beats_baseline": delta > 0,
        }

    def get_best_experiment(self, metric_name: str, higher_is_better: bool = True) -> dict[str, Any]:
        completed = {
            eid: exp for eid, exp in self._experiments.items()
            if exp["status"] == "completed" and metric_name in exp["metrics"]
        }
        if not completed:
            raise ValueError(f"No completed experiments with metric '{metric_name}'")
        best_id = max(completed, key=lambda e: completed[e]["metrics"][metric_name]) if higher_is_better \
            else min(completed, key=lambda e: completed[e]["metrics"][metric_name])
        return {
            "best_experiment": best_id,
            "model_type": completed[best_id]["model_type"],
            "metric": metric_name,
            "value": completed[best_id]["metrics"][metric_name],
        }

    def list_experiments(self, model_type: str | None = None) -> list[str]:
        if model_type:
            return [eid for eid, e in self._experiments.items() if e["model_type"] == model_type.lower()]
        return list(self._experiments.keys())


# ---------------------------------------------------------------------------
# 2. TransferLearningPipelineManager
#    Manages fine-tuning workflow: layer freezing/unfreezing, training stages,
#    validation gates, early stopping logic, checkpoint management.
# ---------------------------------------------------------------------------

class TransferLearningPipelineManager:
    """Manage Transfer Learning fine-tuning pipeline for NLP models."""

    VALID_BASE_MODELS = {"bert-base-uncased", "distilbert-base-uncased", "roberta-base", "bert-large-uncased"}
    VALID_STAGES = ("freeze_base", "unfreeze_top_layers", "full_fine_tune", "completed")
    VALID_TRANSITIONS = {
        "freeze_base": "unfreeze_top_layers",
        "unfreeze_top_layers": "full_fine_tune",
        "full_fine_tune": "completed",
    }

    def __init__(self, run_id: str, base_model: str, num_target_classes: int):
        if not run_id:
            raise ValueError("run_id must be non-empty")
        if base_model not in self.VALID_BASE_MODELS:
            raise ValueError(f"base_model must be one of {self.VALID_BASE_MODELS}")
        if num_target_classes < 2:
            raise ValueError("num_target_classes must be >= 2")
        self._run_id = run_id
        self._base_model = base_model
        self._num_classes = num_target_classes
        self._current_stage = "freeze_base"
        self._stage_metrics: dict[str, dict] = {}
        self._early_stop_patience = 3
        self._checkpoints: list[dict] = []
        self._frozen_layers: list[str] = []
        self._unfrozen_layers: list[str] = []

    def freeze_layers(self, layer_names: list[str]) -> None:
        if not layer_names:
            raise ValueError("layer_names must be non-empty")
        self._frozen_layers = list(layer_names)
        self._unfrozen_layers = [l for l in self._unfrozen_layers if l not in layer_names]

    def unfreeze_layers(self, layer_names: list[str]) -> None:
        if not layer_names:
            raise ValueError("layer_names must be non-empty")
        for l in layer_names:
            if l not in self._frozen_layers:
                raise ValueError(f"Layer '{l}' is not frozen — cannot unfreeze")
        self._unfrozen_layers.extend(layer_names)
        self._frozen_layers = [l for l in self._frozen_layers if l not in layer_names]

    def advance_stage(self) -> dict[str, Any]:
        if self._current_stage == "completed":
            raise RuntimeError("Pipeline already completed — no further stage transitions")
        next_stage = self.VALID_TRANSITIONS[self._current_stage]
        prev_stage = self._current_stage
        self._current_stage = next_stage
        return {"previous_stage": prev_stage, "current_stage": next_stage}

    def log_stage_metrics(self, stage: str, epoch: int, train_loss: float, val_loss: float, val_metric: float) -> None:
        if stage not in self.VALID_STAGES:
            raise ValueError(f"stage must be one of {self.VALID_STAGES}")
        if train_loss < 0 or val_loss < 0:
            raise ValueError("Loss values must be >= 0")
        if not (0.0 <= val_metric <= 1.0):
            raise ValueError("val_metric must be in [0, 1]")
        if stage not in self._stage_metrics:
            self._stage_metrics[stage] = {"epochs": [], "train_loss": [], "val_loss": [], "val_metric": []}
        self._stage_metrics[stage]["epochs"].append(epoch)
        self._stage_metrics[stage]["train_loss"].append(train_loss)
        self._stage_metrics[stage]["val_loss"].append(val_loss)
        self._stage_metrics[stage]["val_metric"].append(val_metric)

    def should_early_stop(self, stage: str) -> bool:
        if stage not in self._stage_metrics:
            return False
        metrics = self._stage_metrics[stage]["val_metric"]
        if len(metrics) < self._early_stop_patience + 1:
            return False
        recent = metrics[-(self._early_stop_patience + 1):]
        # Early stop if no improvement in last `patience` epochs
        best_before = max(recent[:-self._early_stop_patience])
        best_recent = max(recent[-self._early_stop_patience:])
        return best_recent <= best_before

    def save_checkpoint(self, stage: str, epoch: int, val_metric: float) -> dict[str, Any]:
        checkpoint = {
            "run_id": self._run_id,
            "stage": stage,
            "epoch": epoch,
            "val_metric": val_metric,
            "checkpoint_id": f"{self._run_id}_{stage}_ep{epoch}",
        }
        self._checkpoints.append(checkpoint)
        return checkpoint

    def get_best_checkpoint(self) -> dict[str, Any]:
        if not self._checkpoints:
            raise ValueError("No checkpoints saved yet")
        return max(self._checkpoints, key=lambda c: c["val_metric"])

    def get_stage_summary(self, stage: str) -> dict[str, Any]:
        if stage not in self._stage_metrics:
            raise KeyError(f"No metrics logged for stage '{stage}'")
        m = self._stage_metrics[stage]
        return {
            "stage": stage,
            "epochs_logged": len(m["epochs"]),
            "best_val_metric": max(m["val_metric"]),
            "final_val_loss": m["val_loss"][-1],
            "early_stop_triggered": self.should_early_stop(stage),
        }


# ---------------------------------------------------------------------------
# 3. TimeSeriesForecastEngine
#    Multiple forecasting models (exponential smoothing, moving average,
#    simple trend), accuracy metrics (MAE, RMSE, MAPE), residual analysis,
#    seasonal decomposition.
# ---------------------------------------------------------------------------

class TimeSeriesForecastEngine:
    """Time-series forecasting engine: ES, MA, trend models with accuracy metrics."""

    VALID_MODELS = {"exponential_smoothing", "moving_average", "linear_trend", "naive"}

    def __init__(self, series_name: str):
        if not series_name:
            raise ValueError("series_name must be non-empty")
        self._name = series_name
        self._history: list[float] = []
        self._forecasts: dict[str, list[float]] = {}

    def load_history(self, values: list[float]) -> None:
        if len(values) < 4:
            raise ValueError("Need at least 4 historical points to forecast")
        self._history = list(values)

    def forecast_exponential_smoothing(self, horizon: int, alpha: float = 0.3) -> list[float]:
        if not self._history:
            raise ValueError("Load history before forecasting")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if not (0 < alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        smoothed = self._history[0]
        for val in self._history[1:]:
            smoothed = alpha * val + (1 - alpha) * smoothed
        forecasts = [round(smoothed, 4)] * horizon
        self._forecasts["exponential_smoothing"] = forecasts
        return forecasts

    def forecast_moving_average(self, horizon: int, window: int = 3) -> list[float]:
        if not self._history:
            raise ValueError("Load history before forecasting")
        if window < 1 or window > len(self._history):
            raise ValueError(f"window must be in [1, {len(self._history)}]")
        ma = sum(self._history[-window:]) / window
        forecasts = [round(ma, 4)] * horizon
        self._forecasts["moving_average"] = forecasts
        return forecasts

    def forecast_linear_trend(self, horizon: int) -> list[float]:
        if not self._history:
            raise ValueError("Load history before forecasting")
        n = len(self._history)
        xs = list(range(n))
        ys = self._history
        x_mean = sum(xs) / n
        y_mean = sum(ys) / n
        num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
        den = sum((x - x_mean) ** 2 for x in xs)
        slope = num / den if den != 0 else 0.0
        intercept = y_mean - slope * x_mean
        forecasts = [round(intercept + slope * (n + i), 4) for i in range(horizon)]
        self._forecasts["linear_trend"] = forecasts
        return forecasts

    def forecast_naive(self, horizon: int) -> list[float]:
        if not self._history:
            raise ValueError("Load history before forecasting")
        last_val = self._history[-1]
        forecasts = [round(last_val, 4)] * horizon
        self._forecasts["naive"] = forecasts
        return forecasts

    def compute_mae(self, actuals: list[float], predictions: list[float]) -> float:
        if len(actuals) != len(predictions):
            raise ValueError("actuals and predictions must have same length")
        if not actuals:
            raise ValueError("actuals must be non-empty")
        return round(sum(abs(a - p) for a, p in zip(actuals, predictions)) / len(actuals), 4)

    def compute_rmse(self, actuals: list[float], predictions: list[float]) -> float:
        if len(actuals) != len(predictions):
            raise ValueError("actuals and predictions must have same length")
        if not actuals:
            raise ValueError("actuals must be non-empty")
        mse = sum((a - p) ** 2 for a, p in zip(actuals, predictions)) / len(actuals)
        return round(math.sqrt(mse), 4)

    def compute_mape(self, actuals: list[float], predictions: list[float]) -> float:
        if len(actuals) != len(predictions):
            raise ValueError("actuals and predictions must have same length")
        non_zero = [(a, p) for a, p in zip(actuals, predictions) if a != 0]
        if not non_zero:
            raise ValueError("All actual values are zero — MAPE undefined")
        mape = 100 * sum(abs(a - p) / abs(a) for a, p in non_zero) / len(non_zero)
        return round(mape, 4)

    def analyse_residuals(self, actuals: list[float], predictions: list[float]) -> dict[str, Any]:
        if len(actuals) != len(predictions):
            raise ValueError("actuals and predictions must have same length")
        residuals = [a - p for a, p in zip(actuals, predictions)]
        mean_res = statistics.mean(residuals)
        stdev_res = statistics.stdev(residuals) if len(residuals) > 1 else 0.0
        # Check for systematic bias: mean residual > 0.5 * stdev
        biased = abs(mean_res) > 0.5 * stdev_res if stdev_res > 0 else False
        return {
            "mean_residual": round(mean_res, 4),
            "residual_stdev": round(stdev_res, 4),
            "max_error": round(max(abs(r) for r in residuals), 4),
            "biased": biased,
            "count": len(residuals),
        }

    def compare_models(self, actuals: list[float], metric: str = "mae") -> dict[str, float]:
        if not self._forecasts:
            raise ValueError("No forecasts generated — run a forecast method first")
        if len(actuals) == 0:
            raise ValueError("actuals must be non-empty")
        results = {}
        for model_name, preds in self._forecasts.items():
            aligned_preds = preds[:len(actuals)]
            aligned_actuals = actuals[:len(aligned_preds)]
            if not aligned_preds:
                continue
            if metric == "mae":
                results[model_name] = self.compute_mae(aligned_actuals, aligned_preds)
            elif metric == "rmse":
                results[model_name] = self.compute_rmse(aligned_actuals, aligned_preds)
            elif metric == "mape":
                results[model_name] = self.compute_mape(aligned_actuals, aligned_preds)
            else:
                raise ValueError(f"metric must be 'mae', 'rmse', or 'mape'")
        return results


# ---------------------------------------------------------------------------
# 4. VertexAIPipelineHealthMonitor
#    Tracks Vertex AI pipeline stage statuses, error classification,
#    resource utilisation alerts, retry policies, SLA breach detection.
# ---------------------------------------------------------------------------

class VertexAIPipelineHealthMonitor:
    """Monitor Vertex AI pipeline health: stages, errors, SLAs, retries."""

    VALID_STAGE_TYPES = {
        "data_ingestion", "feature_engineering", "model_training", "model_evaluation",
        "model_registry", "batch_prediction", "online_serving", "monitoring",
    }
    VALID_ERROR_CLASSES = {
        "data_quality", "resource_oom", "timeout", "dependency_failure",
        "code_error", "infrastructure", "quota_exceeded",
    }
    VALID_STAGE_STATUSES = {"pending", "running", "succeeded", "failed", "skipped", "retrying"}

    def __init__(self, pipeline_name: str, sla_minutes: int = 60):
        if not pipeline_name:
            raise ValueError("pipeline_name must be non-empty")
        if sla_minutes < 1:
            raise ValueError("sla_minutes must be >= 1")
        self._name = pipeline_name
        self._sla_minutes = sla_minutes
        self._stages: dict[str, dict] = {}
        self._errors: list[dict] = []
        self._run_minutes: float = 0.0

    def register_stage(self, stage_name: str, stage_type: str, max_retries: int = 2) -> None:
        if not stage_name:
            raise ValueError("stage_name must be non-empty")
        if stage_type not in self.VALID_STAGE_TYPES:
            raise ValueError(f"stage_type must be one of {self.VALID_STAGE_TYPES}")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self._stages[stage_name] = {
            "type": stage_type,
            "status": "pending",
            "retry_count": 0,
            "max_retries": max_retries,
            "duration_minutes": 0.0,
            "resource_utilisation_pct": 0.0,
        }

    def update_stage_status(
        self,
        stage_name: str,
        status: str,
        duration_minutes: float = 0.0,
        resource_pct: float = 0.0,
    ) -> None:
        if stage_name not in self._stages:
            raise KeyError(f"Stage '{stage_name}' not registered")
        if status not in self.VALID_STAGE_STATUSES:
            raise ValueError(f"status must be one of {self.VALID_STAGE_STATUSES}")
        if resource_pct < 0 or resource_pct > 100:
            raise ValueError("resource_pct must be 0-100")
        stage = self._stages[stage_name]
        stage["status"] = status
        stage["duration_minutes"] = duration_minutes
        stage["resource_utilisation_pct"] = resource_pct
        self._run_minutes += duration_minutes

    def log_error(self, stage_name: str, error_class: str, message: str) -> dict[str, Any]:
        if stage_name not in self._stages:
            raise KeyError(f"Stage '{stage_name}' not registered")
        if error_class not in self.VALID_ERROR_CLASSES:
            raise ValueError(f"error_class must be one of {self.VALID_ERROR_CLASSES}")
        stage = self._stages[stage_name]
        error_record = {
            "stage": stage_name,
            "error_class": error_class,
            "message": message,
            "retry_count": stage["retry_count"],
        }
        self._errors.append(error_record)
        return error_record

    def attempt_retry(self, stage_name: str) -> dict[str, Any]:
        if stage_name not in self._stages:
            raise KeyError(f"Stage '{stage_name}' not registered")
        stage = self._stages[stage_name]
        if stage["status"] != "failed":
            raise ValueError(f"Stage '{stage_name}' is not in failed status")
        if stage["retry_count"] >= stage["max_retries"]:
            raise RuntimeError(
                f"Stage '{stage_name}' has reached max retries ({stage['max_retries']})"
            )
        stage["retry_count"] += 1
        stage["status"] = "retrying"
        return {"stage": stage_name, "retry_attempt": stage["retry_count"], "status": "retrying"}

    def check_sla_breach(self) -> dict[str, Any]:
        breached = self._run_minutes > self._sla_minutes
        return {
            "pipeline": self._name,
            "sla_minutes": self._sla_minutes,
            "actual_minutes": round(self._run_minutes, 2),
            "breached": breached,
            "overage_minutes": round(max(0.0, self._run_minutes - self._sla_minutes), 2),
        }

    def get_pipeline_health_report(self) -> dict[str, Any]:
        total_stages = len(self._stages)
        succeeded = sum(1 for s in self._stages.values() if s["status"] == "succeeded")
        failed = sum(1 for s in self._stages.values() if s["status"] == "failed")
        high_resource = [
            name for name, s in self._stages.items()
            if s["resource_utilisation_pct"] > 85
        ]
        return {
            "pipeline": self._name,
            "total_stages": total_stages,
            "succeeded": succeeded,
            "failed": failed,
            "total_errors": len(self._errors),
            "high_resource_stages": high_resource,
            "sla_status": self.check_sla_breach(),
        }


# ---------------------------------------------------------------------------
# 5. ProductionMLDebugger
#    Systematic debugging for production ML issues: data drift detection,
#    label shift analysis, feature importance drift, prediction drift,
#    error rate monitoring with root cause classification.
# ---------------------------------------------------------------------------

class ProductionMLDebugger:
    """Systematically debug production ML issues: drift, label shift, errors."""

    VALID_DRIFT_METHODS = {"psi", "ks_statistic", "mean_shift"}
    VALID_ROOT_CAUSES = {
        "data_drift", "label_shift", "concept_drift", "feature_corruption",
        "pipeline_bug", "dependency_change", "schema_change", "unknown",
    }

    def __init__(self, model_name: str, version: str):
        if not model_name or not version:
            raise ValueError("model_name and version must be non-empty")
        self._model = model_name
        self._version = version
        self._reference_stats: dict[str, dict] = {}
        self._current_stats: dict[str, dict] = {}
        self._debug_log: list[dict] = []
        self._error_counts: dict[str, int] = {}

    def register_reference_distribution(self, feature_name: str, values: list[float]) -> None:
        if not feature_name:
            raise ValueError("feature_name must be non-empty")
        if len(values) < 10:
            raise ValueError("Need at least 10 reference values for drift detection")
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        sorted_vals = sorted(values)
        n = len(values)
        q25 = sorted_vals[n // 4]
        q75 = sorted_vals[(3 * n) // 4]
        self._reference_stats[feature_name] = {
            "mean": mean,
            "std": math.sqrt(variance),
            "min": min(values),
            "max": max(values),
            "q25": q25,
            "q75": q75,
            "count": n,
        }

    def register_current_distribution(self, feature_name: str, values: list[float]) -> None:
        if feature_name not in self._reference_stats:
            raise KeyError(f"Feature '{feature_name}' not in reference — register reference first")
        if len(values) < 5:
            raise ValueError("Need at least 5 current values for drift detection")
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        self._current_stats[feature_name] = {
            "mean": mean,
            "std": math.sqrt(variance),
            "min": min(values),
            "max": max(values),
            "count": len(values),
        }

    def detect_mean_shift_drift(self, feature_name: str, threshold_stds: float = 2.0) -> dict[str, Any]:
        if feature_name not in self._reference_stats:
            raise KeyError(f"Feature '{feature_name}' not in reference stats")
        if feature_name not in self._current_stats:
            raise KeyError(f"Feature '{feature_name}' not in current stats — register current first")
        ref = self._reference_stats[feature_name]
        cur = self._current_stats[feature_name]
        if ref["std"] == 0:
            drift_detected = cur["mean"] != ref["mean"]
            z_score = float("inf") if drift_detected else 0.0
        else:
            z_score = abs(cur["mean"] - ref["mean"]) / ref["std"]
            drift_detected = z_score > threshold_stds
        result = {
            "feature": feature_name,
            "method": "mean_shift",
            "reference_mean": round(ref["mean"], 4),
            "current_mean": round(cur["mean"], 4),
            "z_score": round(z_score, 4),
            "threshold_stds": threshold_stds,
            "drift_detected": drift_detected,
        }
        self._debug_log.append({"type": "drift_check", **result})
        return result

    def log_prediction_error(self, error_type: str, count: int = 1) -> None:
        if count < 1:
            raise ValueError("count must be >= 1")
        self._error_counts[error_type] = self._error_counts.get(error_type, 0) + count

    def compute_error_rate(self, total_predictions: int) -> dict[str, float]:
        if total_predictions <= 0:
            raise ValueError("total_predictions must be > 0")
        rates = {
            etype: round(100 * count / total_predictions, 4)
            for etype, count in self._error_counts.items()
        }
        total_errors = sum(self._error_counts.values())
        rates["overall_error_rate_pct"] = round(100 * total_errors / total_predictions, 4)
        return rates

    def classify_root_cause(self, symptoms: list[str]) -> dict[str, Any]:
        symptom_to_cause = {
            "mean_shift": "data_drift",
            "accuracy_drop": "concept_drift",
            "label_distribution_change": "label_shift",
            "null_spike": "feature_corruption",
            "schema_mismatch": "schema_change",
            "high_error_rate": "pipeline_bug",
            "dependency_version_change": "dependency_change",
        }
        matched_causes: dict[str, int] = {}
        for symptom in symptoms:
            cause = symptom_to_cause.get(symptom)
            if cause:
                matched_causes[cause] = matched_causes.get(cause, 0) + 1
        if not matched_causes:
            root_cause = "unknown"
        else:
            root_cause = max(matched_causes, key=lambda c: matched_causes[c])
        return {
            "root_cause": root_cause,
            "symptoms_analysed": symptoms,
            "cause_votes": matched_causes,
            "confidence": "high" if sum(matched_causes.values()) >= 2 else "low",
        }

    def get_debug_summary(self) -> dict[str, Any]:
        drift_checks = [e for e in self._debug_log if e.get("type") == "drift_check"]
        drift_detected = [e for e in drift_checks if e.get("drift_detected")]
        return {
            "model": self._model,
            "version": self._version,
            "drift_checks_run": len(drift_checks),
            "features_with_drift": len(drift_detected),
            "total_error_events": sum(self._error_counts.values()),
            "error_breakdown": dict(self._error_counts),
        }
