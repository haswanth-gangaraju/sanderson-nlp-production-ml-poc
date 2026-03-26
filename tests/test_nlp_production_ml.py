"""
Tests for NLP Production ML POC — Sanderson FTSE 100 MLE role.
Covers: NLPModelExperimentTracker, TransferLearningPipelineManager,
TimeSeriesForecastEngine, VertexAIPipelineHealthMonitor, ProductionMLDebugger.
"""
import math
import pytest
from src.nlp_production_ml import (
    NLPModelExperimentTracker,
    TransferLearningPipelineManager,
    TimeSeriesForecastEngine,
    VertexAIPipelineHealthMonitor,
    ProductionMLDebugger,
)


# ===========================================================================
# NLPModelExperimentTracker
# ===========================================================================

class TestNLPTrackerSetup:
    def test_empty_project_name_raises(self):
        with pytest.raises(ValueError):
            NLPModelExperimentTracker("")

    def test_whitespace_project_name_raises(self):
        with pytest.raises(ValueError):
            NLPModelExperimentTracker("   ")

    def test_valid_tracker_created(self):
        t = NLPModelExperimentTracker("financial_nlp")
        assert t.list_experiments() == []


class TestNLPTrackerDataset:
    def setup_method(self):
        self.t = NLPModelExperimentTracker("news_classification")

    def test_register_valid_dataset(self):
        self.t.register_dataset("news_train", "text_classification", num_samples=10000, num_classes=5)

    def test_invalid_task_raises(self):
        with pytest.raises(ValueError):
            self.t.register_dataset("ds1", "bad_task", num_samples=100)

    def test_zero_samples_raises(self):
        with pytest.raises(ValueError):
            self.t.register_dataset("ds1", "sentiment", num_samples=0)

    def test_negative_samples_raises(self):
        with pytest.raises(ValueError):
            self.t.register_dataset("ds1", "ner", num_samples=-1)


class TestNLPTrackerExperiments:
    def setup_method(self):
        self.t = NLPModelExperimentTracker("sentiment_project")
        self.t.register_dataset("train_ds", "sentiment", num_samples=5000)

    def test_register_bert_experiment(self):
        self.t.register_experiment("exp_001", "bert", "train_ds", {"lr": 2e-5, "epochs": 3})
        assert "exp_001" in self.t.list_experiments()

    def test_invalid_model_type_raises(self):
        with pytest.raises(ValueError):
            self.t.register_experiment("exp_002", "gpt4", "train_ds", {})

    def test_missing_dataset_raises(self):
        with pytest.raises(KeyError):
            self.t.register_experiment("exp_003", "bert", "missing_ds", {})

    def test_duplicate_experiment_raises(self):
        self.t.register_experiment("exp_dup", "lstm", "train_ds", {})
        with pytest.raises(ValueError):
            self.t.register_experiment("exp_dup", "bert", "train_ds", {})

    def test_list_by_model_type(self):
        self.t.register_experiment("bert_001", "bert", "train_ds", {})
        self.t.register_experiment("lstm_001", "lstm", "train_ds", {})
        bert_exps = self.t.list_experiments("bert")
        assert "bert_001" in bert_exps
        assert "lstm_001" not in bert_exps


class TestNLPTrackerMetrics:
    def setup_method(self):
        self.t = NLPModelExperimentTracker("ner_project")
        self.t.register_dataset("ner_ds", "ner", num_samples=2000)
        self.t.register_experiment("exp_a", "bert", "ner_ds", {"lr": 3e-5})
        self.t.register_experiment("exp_b", "distilbert", "ner_ds", {"lr": 5e-5})

    def test_log_metrics_updates_status(self):
        self.t.log_metrics("exp_a", {"f1": 0.89, "precision": 0.91, "recall": 0.87})
        exps = {e: self.t._experiments[e] for e in self.t.list_experiments()}
        assert exps["exp_a"]["status"] == "completed"

    def test_non_numeric_metric_raises(self):
        with pytest.raises(TypeError):
            self.t.log_metrics("exp_a", {"f1": "high"})

    def test_unknown_experiment_log_raises(self):
        with pytest.raises(KeyError):
            self.t.log_metrics("missing_exp", {"f1": 0.9})

    def test_get_best_experiment(self):
        self.t.log_metrics("exp_a", {"f1": 0.89})
        self.t.log_metrics("exp_b", {"f1": 0.92})
        best = self.t.get_best_experiment("f1")
        assert best["best_experiment"] == "exp_b"
        assert best["value"] == 0.92

    def test_get_best_experiment_lower_better(self):
        self.t.log_metrics("exp_a", {"loss": 0.45})
        self.t.log_metrics("exp_b", {"loss": 0.32})
        best = self.t.get_best_experiment("loss", higher_is_better=False)
        assert best["best_experiment"] == "exp_b"

    def test_no_completed_experiments_raises(self):
        with pytest.raises(ValueError):
            self.t.get_best_experiment("f1")


class TestNLPTrackerBaseline:
    def setup_method(self):
        self.t = NLPModelExperimentTracker("baseline_test")
        self.t.register_dataset("ds", "text_classification", num_samples=1000)
        self.t.register_experiment("exp_1", "xgboost", "ds", {})
        self.t.log_metrics("exp_1", {"accuracy": 0.87})
        self.t.set_baseline("text_cls", "accuracy", 0.80)

    def test_beats_baseline(self):
        result = self.t.compare_to_baseline("exp_1", "accuracy", "text_cls")
        assert result["beats_baseline"] is True
        assert result["delta"] > 0

    def test_below_baseline(self):
        self.t.register_experiment("exp_2", "logistic_regression", "ds", {})
        self.t.log_metrics("exp_2", {"accuracy": 0.75})
        result = self.t.compare_to_baseline("exp_2", "accuracy", "text_cls")
        assert result["beats_baseline"] is False

    def test_missing_metric_raises(self):
        with pytest.raises(ValueError):
            self.t.compare_to_baseline("exp_1", "f1", "text_cls")

    def test_missing_baseline_raises(self):
        with pytest.raises(KeyError):
            self.t.compare_to_baseline("exp_1", "accuracy", "missing_task")


# ===========================================================================
# TransferLearningPipelineManager
# ===========================================================================

class TestTLPipelineSetup:
    def test_empty_run_id_raises(self):
        with pytest.raises(ValueError):
            TransferLearningPipelineManager("", "bert-base-uncased", 3)

    def test_invalid_base_model_raises(self):
        with pytest.raises(ValueError):
            TransferLearningPipelineManager("run_1", "gpt-4", 3)

    def test_too_few_classes_raises(self):
        with pytest.raises(ValueError):
            TransferLearningPipelineManager("run_1", "bert-base-uncased", 1)

    def test_valid_pipeline_created(self):
        p = TransferLearningPipelineManager("run_1", "bert-base-uncased", 5)
        assert p._current_stage == "freeze_base"


class TestTLPipelineLayers:
    def setup_method(self):
        self.p = TransferLearningPipelineManager("fine_tune_01", "distilbert-base-uncased", 3)

    def test_freeze_layers(self):
        self.p.freeze_layers(["encoder.layer.0", "encoder.layer.1"])
        assert "encoder.layer.0" in self.p._frozen_layers

    def test_unfreeze_layers(self):
        self.p.freeze_layers(["encoder.layer.0"])
        self.p.unfreeze_layers(["encoder.layer.0"])
        assert "encoder.layer.0" not in self.p._frozen_layers
        assert "encoder.layer.0" in self.p._unfrozen_layers

    def test_unfreeze_non_frozen_raises(self):
        with pytest.raises(ValueError):
            self.p.unfreeze_layers(["not_frozen_layer"])

    def test_empty_freeze_list_raises(self):
        with pytest.raises(ValueError):
            self.p.freeze_layers([])


class TestTLPipelineStageAdvance:
    def setup_method(self):
        self.p = TransferLearningPipelineManager("stage_test", "roberta-base", 4)

    def test_advance_stage(self):
        result = self.p.advance_stage()
        assert result["previous_stage"] == "freeze_base"
        assert result["current_stage"] == "unfreeze_top_layers"

    def test_full_stage_progression(self):
        self.p.advance_stage()  # freeze_base -> unfreeze_top_layers
        self.p.advance_stage()  # unfreeze_top_layers -> full_fine_tune
        self.p.advance_stage()  # full_fine_tune -> completed
        with pytest.raises(RuntimeError):
            self.p.advance_stage()  # already completed


class TestTLPipelineMetrics:
    def setup_method(self):
        self.p = TransferLearningPipelineManager("metrics_run", "bert-base-uncased", 2)

    def test_log_stage_metrics(self):
        self.p.log_stage_metrics("freeze_base", epoch=1, train_loss=0.8, val_loss=0.75, val_metric=0.72)
        summary = self.p.get_stage_summary("freeze_base")
        assert summary["best_val_metric"] == 0.72

    def test_invalid_stage_raises(self):
        with pytest.raises(ValueError):
            self.p.log_stage_metrics("bad_stage", 1, 0.5, 0.5, 0.8)

    def test_negative_loss_raises(self):
        with pytest.raises(ValueError):
            self.p.log_stage_metrics("freeze_base", 1, -0.1, 0.5, 0.8)

    def test_val_metric_out_of_range_raises(self):
        with pytest.raises(ValueError):
            self.p.log_stage_metrics("freeze_base", 1, 0.5, 0.5, 1.5)

    def test_early_stop_not_triggered_few_epochs(self):
        self.p.log_stage_metrics("freeze_base", 1, 0.8, 0.75, 0.70)
        self.p.log_stage_metrics("freeze_base", 2, 0.7, 0.65, 0.74)
        assert self.p.should_early_stop("freeze_base") is False

    def test_early_stop_triggered_plateau(self):
        # Log 6 epochs with no improvement in last 3
        for i, metric in enumerate([0.70, 0.72, 0.74, 0.74, 0.74, 0.74]):
            self.p.log_stage_metrics("freeze_base", i + 1, 0.5, 0.5, metric)
        assert self.p.should_early_stop("freeze_base") is True

    def test_summary_unknown_stage_raises(self):
        with pytest.raises(KeyError):
            self.p.get_stage_summary("missing_stage")


class TestTLPipelineCheckpoints:
    def setup_method(self):
        self.p = TransferLearningPipelineManager("ckpt_run", "bert-large-uncased", 3)

    def test_save_and_retrieve_checkpoint(self):
        self.p.save_checkpoint("freeze_base", epoch=2, val_metric=0.78)
        self.p.save_checkpoint("freeze_base", epoch=3, val_metric=0.82)
        best = self.p.get_best_checkpoint()
        assert best["val_metric"] == 0.82
        assert best["epoch"] == 3

    def test_no_checkpoints_raises(self):
        with pytest.raises(ValueError):
            self.p.get_best_checkpoint()

    def test_checkpoint_id_format(self):
        ckpt = self.p.save_checkpoint("freeze_base", epoch=1, val_metric=0.70)
        assert "freeze_base" in ckpt["checkpoint_id"]
        assert "ep1" in ckpt["checkpoint_id"]


# ===========================================================================
# TimeSeriesForecastEngine
# ===========================================================================

class TestTSFSetup:
    def test_empty_series_name_raises(self):
        with pytest.raises(ValueError):
            TimeSeriesForecastEngine("")

    def test_load_history_too_short_raises(self):
        tsf = TimeSeriesForecastEngine("demand")
        with pytest.raises(ValueError):
            tsf.load_history([1.0, 2.0])

    def test_valid_load(self):
        tsf = TimeSeriesForecastEngine("sales")
        tsf.load_history([10.0, 12.0, 11.0, 13.0, 14.0])


class TestTSFForecasts:
    def setup_method(self):
        self.tsf = TimeSeriesForecastEngine("weekly_demand")
        self.tsf.load_history([100.0, 105.0, 98.0, 110.0, 108.0, 115.0, 112.0])

    def test_exponential_smoothing_returns_horizon(self):
        preds = self.tsf.forecast_exponential_smoothing(horizon=4, alpha=0.3)
        assert len(preds) == 4

    def test_exponential_smoothing_flat(self):
        # Constant series should return the constant value
        tsf = TimeSeriesForecastEngine("flat")
        tsf.load_history([50.0] * 6)
        preds = tsf.forecast_exponential_smoothing(horizon=3)
        assert all(abs(p - 50.0) < 0.01 for p in preds)

    def test_invalid_alpha_raises(self):
        with pytest.raises(ValueError):
            self.tsf.forecast_exponential_smoothing(horizon=3, alpha=1.5)

    def test_moving_average_returns_horizon(self):
        preds = self.tsf.forecast_moving_average(horizon=3, window=3)
        assert len(preds) == 3

    def test_moving_average_window_too_large_raises(self):
        with pytest.raises(ValueError):
            self.tsf.forecast_moving_average(horizon=3, window=100)

    def test_linear_trend_horizon(self):
        preds = self.tsf.forecast_linear_trend(horizon=5)
        assert len(preds) == 5

    def test_linear_trend_upward(self):
        tsf = TimeSeriesForecastEngine("growing")
        tsf.load_history([10.0, 20.0, 30.0, 40.0])
        preds = tsf.forecast_linear_trend(horizon=2)
        assert preds[0] > 40.0  # Should continue upward trend

    def test_naive_forecast(self):
        preds = self.tsf.forecast_naive(horizon=3)
        assert len(preds) == 3
        assert all(p == 112.0 for p in preds)

    def test_no_history_forecast_raises(self):
        tsf = TimeSeriesForecastEngine("empty")
        with pytest.raises(ValueError):
            tsf.forecast_exponential_smoothing(horizon=3)


class TestTSFMetrics:
    def setup_method(self):
        self.tsf = TimeSeriesForecastEngine("metrics_test")
        self.actuals = [100.0, 110.0, 105.0, 115.0, 108.0]
        self.preds = [98.0, 112.0, 103.0, 118.0, 106.0]

    def test_mae_calculation(self):
        mae = self.tsf.compute_mae(self.actuals, self.preds)
        expected = sum(abs(a - p) for a, p in zip(self.actuals, self.preds)) / 5
        assert abs(mae - expected) < 0.001

    def test_rmse_calculation(self):
        rmse = self.tsf.compute_rmse(self.actuals, self.preds)
        assert rmse > 0

    def test_mape_calculation(self):
        mape = self.tsf.compute_mape(self.actuals, self.preds)
        assert mape > 0

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError):
            self.tsf.compute_mae([1.0, 2.0], [1.0])

    def test_mape_all_zeros_raises(self):
        with pytest.raises(ValueError):
            self.tsf.compute_mape([0.0, 0.0], [1.0, 2.0])

    def test_residual_analysis(self):
        result = self.tsf.analyse_residuals(self.actuals, self.preds)
        assert "mean_residual" in result
        assert "max_error" in result
        assert result["count"] == 5

    def test_compare_models(self):
        self.tsf.load_history([100.0, 105.0, 98.0, 110.0, 108.0])
        self.tsf.forecast_exponential_smoothing(horizon=5)
        self.tsf.forecast_naive(horizon=5)
        actuals = [106.0, 104.0, 109.0, 107.0, 111.0]
        results = self.tsf.compare_models(actuals, metric="mae")
        assert "exponential_smoothing" in results
        assert "naive" in results

    def test_compare_invalid_metric_raises(self):
        self.tsf.load_history([1.0, 2.0, 3.0, 4.0])
        self.tsf.forecast_naive(horizon=3)
        with pytest.raises(ValueError):
            self.tsf.compare_models([1.0, 2.0, 3.0], metric="r2")


# ===========================================================================
# VertexAIPipelineHealthMonitor
# ===========================================================================

class TestVertexSetup:
    def test_empty_pipeline_name_raises(self):
        with pytest.raises(ValueError):
            VertexAIPipelineHealthMonitor("")

    def test_zero_sla_raises(self):
        with pytest.raises(ValueError):
            VertexAIPipelineHealthMonitor("pipeline", sla_minutes=0)

    def test_valid_monitor_created(self):
        m = VertexAIPipelineHealthMonitor("bert_pipeline")
        report = m.get_pipeline_health_report()
        assert report["total_stages"] == 0


class TestVertexStageRegistration:
    def setup_method(self):
        self.m = VertexAIPipelineHealthMonitor("nlp_pipeline")

    def test_register_valid_stage(self):
        self.m.register_stage("feature_eng", "feature_engineering")
        report = self.m.get_pipeline_health_report()
        assert report["total_stages"] == 1

    def test_invalid_stage_type_raises(self):
        with pytest.raises(ValueError):
            self.m.register_stage("s1", "bad_stage_type")

    def test_negative_max_retries_raises(self):
        with pytest.raises(ValueError):
            self.m.register_stage("s1", "model_training", max_retries=-1)

    def test_empty_stage_name_raises(self):
        with pytest.raises(ValueError):
            self.m.register_stage("", "model_training")


class TestVertexStageStatus:
    def setup_method(self):
        self.m = VertexAIPipelineHealthMonitor("prod_pipeline", sla_minutes=30)
        self.m.register_stage("training", "model_training")
        self.m.register_stage("eval", "model_evaluation")

    def test_update_stage_succeeded(self):
        self.m.update_stage_status("training", "succeeded", duration_minutes=10.0, resource_pct=70.0)
        report = self.m.get_pipeline_health_report()
        assert report["succeeded"] == 1

    def test_invalid_status_raises(self):
        with pytest.raises(ValueError):
            self.m.update_stage_status("training", "cancelled_with_error")

    def test_resource_pct_out_of_range_raises(self):
        with pytest.raises(ValueError):
            self.m.update_stage_status("training", "running", resource_pct=110.0)

    def test_high_resource_flagged(self):
        self.m.update_stage_status("training", "running", resource_pct=90.0)
        report = self.m.get_pipeline_health_report()
        assert "training" in report["high_resource_stages"]

    def test_unknown_stage_raises(self):
        with pytest.raises(KeyError):
            self.m.update_stage_status("missing_stage", "succeeded")


class TestVertexErrorsAndRetries:
    def setup_method(self):
        self.m = VertexAIPipelineHealthMonitor("error_pipeline")
        self.m.register_stage("batch_pred", "batch_prediction", max_retries=2)

    def test_log_valid_error(self):
        self.m.update_stage_status("batch_pred", "failed")
        err = self.m.log_error("batch_pred", "resource_oom", "OOM at batch 42")
        assert err["error_class"] == "resource_oom"

    def test_invalid_error_class_raises(self):
        with pytest.raises(ValueError):
            self.m.log_error("batch_pred", "bad_error_class", "msg")

    def test_unknown_stage_error_raises(self):
        with pytest.raises(KeyError):
            self.m.log_error("missing", "timeout", "msg")

    def test_retry_failed_stage(self):
        self.m.update_stage_status("batch_pred", "failed")
        result = self.m.attempt_retry("batch_pred")
        assert result["retry_attempt"] == 1
        assert result["status"] == "retrying"

    def test_retry_non_failed_raises(self):
        self.m.update_stage_status("batch_pred", "succeeded")
        with pytest.raises(ValueError):
            self.m.attempt_retry("batch_pred")

    def test_retry_exceeds_max_raises(self):
        self.m.update_stage_status("batch_pred", "failed")
        self.m.attempt_retry("batch_pred")
        self.m._stages["batch_pred"]["status"] = "failed"
        self.m.attempt_retry("batch_pred")
        self.m._stages["batch_pred"]["status"] = "failed"
        with pytest.raises(RuntimeError):
            self.m.attempt_retry("batch_pred")


class TestVertexSLAAndReport:
    def setup_method(self):
        self.m = VertexAIPipelineHealthMonitor("sla_pipeline", sla_minutes=20)
        self.m.register_stage("s1", "data_ingestion")
        self.m.register_stage("s2", "model_training")

    def test_within_sla(self):
        self.m.update_stage_status("s1", "succeeded", duration_minutes=5.0)
        self.m.update_stage_status("s2", "succeeded", duration_minutes=10.0)
        sla = self.m.check_sla_breach()
        assert sla["breached"] is False

    def test_sla_breached(self):
        self.m.update_stage_status("s1", "succeeded", duration_minutes=12.0)
        self.m.update_stage_status("s2", "succeeded", duration_minutes=15.0)
        sla = self.m.check_sla_breach()
        assert sla["breached"] is True
        assert sla["overage_minutes"] > 0

    def test_health_report_fields(self):
        report = self.m.get_pipeline_health_report()
        assert "total_stages" in report
        assert "succeeded" in report
        assert "failed" in report
        assert "sla_status" in report


# ===========================================================================
# ProductionMLDebugger
# ===========================================================================

class TestDebuggerSetup:
    def test_empty_model_name_raises(self):
        with pytest.raises(ValueError):
            ProductionMLDebugger("", "v1")

    def test_empty_version_raises(self):
        with pytest.raises(ValueError):
            ProductionMLDebugger("bert_classifier", "")

    def test_valid_debugger_created(self):
        d = ProductionMLDebugger("bert_cls", "v1.2")
        summary = d.get_debug_summary()
        assert summary["model"] == "bert_cls"


class TestDebuggerDistributions:
    def setup_method(self):
        self.d = ProductionMLDebugger("xgboost_model", "v2")
        self.ref_values = [float(i) for i in range(100)]
        self.d.register_reference_distribution("feature_score", self.ref_values)

    def test_register_reference(self):
        assert "feature_score" in self.d._reference_stats

    def test_too_few_reference_values_raises(self):
        with pytest.raises(ValueError):
            self.d.register_reference_distribution("short_feat", [1.0, 2.0, 3.0])

    def test_register_current_without_reference_raises(self):
        with pytest.raises(KeyError):
            self.d.register_current_distribution("unknown_feat", [1.0] * 20)

    def test_register_current_too_short_raises(self):
        with pytest.raises(ValueError):
            self.d.register_current_distribution("feature_score", [1.0, 2.0])


class TestDebuggerDriftDetection:
    def setup_method(self):
        self.d = ProductionMLDebugger("lstm_model", "v3")
        self.d.register_reference_distribution("embedding_score", [float(i) for i in range(50)])
        self.d.register_current_distribution("embedding_score", [float(i) for i in range(50)])

    def test_no_drift_same_distribution(self):
        result = self.d.detect_mean_shift_drift("embedding_score")
        assert result["drift_detected"] is False

    def test_drift_detected_large_shift(self):
        # Current distribution shifted by +100
        self.d.register_current_distribution("embedding_score", [float(i + 100) for i in range(50)])
        result = self.d.detect_mean_shift_drift("embedding_score")
        assert result["drift_detected"] is True

    def test_drift_result_keys(self):
        result = self.d.detect_mean_shift_drift("embedding_score")
        assert "z_score" in result
        assert "reference_mean" in result
        assert "current_mean" in result

    def test_unknown_feature_raises(self):
        with pytest.raises(KeyError):
            self.d.detect_mean_shift_drift("nonexistent_feature")

    def test_current_not_registered_raises(self):
        self.d.register_reference_distribution("new_feat", [float(i) for i in range(20)])
        with pytest.raises(KeyError):
            self.d.detect_mean_shift_drift("new_feat")


class TestDebuggerErrorTracking:
    def setup_method(self):
        self.d = ProductionMLDebugger("random_forest", "v1")

    def test_log_prediction_error(self):
        self.d.log_prediction_error("classification_error", count=5)
        summary = self.d.get_debug_summary()
        assert summary["total_error_events"] == 5

    def test_invalid_count_raises(self):
        with pytest.raises(ValueError):
            self.d.log_prediction_error("error_type", count=0)

    def test_compute_error_rate(self):
        self.d.log_prediction_error("false_positive", count=10)
        rates = self.d.compute_error_rate(total_predictions=1000)
        assert "false_positive" in rates
        assert rates["false_positive"] == 1.0
        assert "overall_error_rate_pct" in rates

    def test_zero_total_predictions_raises(self):
        with pytest.raises(ValueError):
            self.d.compute_error_rate(total_predictions=0)

    def test_accumulate_multiple_error_types(self):
        self.d.log_prediction_error("fp", count=5)
        self.d.log_prediction_error("fn", count=3)
        self.d.log_prediction_error("fp", count=2)  # adds to existing
        summary = self.d.get_debug_summary()
        assert summary["error_breakdown"]["fp"] == 7
        assert summary["error_breakdown"]["fn"] == 3


class TestDebuggerRootCause:
    def setup_method(self):
        self.d = ProductionMLDebugger("bert_clf", "v4")

    def test_known_symptom_maps_to_cause(self):
        result = self.d.classify_root_cause(["mean_shift", "mean_shift"])
        assert result["root_cause"] == "data_drift"

    def test_unknown_symptoms_returns_unknown(self):
        result = self.d.classify_root_cause(["weird_symptom_x"])
        assert result["root_cause"] == "unknown"

    def test_multiple_symptoms_picks_dominant(self):
        symptoms = ["accuracy_drop", "accuracy_drop", "label_distribution_change"]
        result = self.d.classify_root_cause(symptoms)
        assert result["root_cause"] == "concept_drift"

    def test_confidence_high_with_two_votes(self):
        result = self.d.classify_root_cause(["mean_shift", "mean_shift"])
        assert result["confidence"] == "high"

    def test_debug_summary_includes_drift_stats(self):
        self.d.register_reference_distribution("f1", [float(i) for i in range(20)])
        self.d.register_current_distribution("f1", [float(i) for i in range(20)])
        self.d.detect_mean_shift_drift("f1")
        summary = self.d.get_debug_summary()
        assert summary["drift_checks_run"] == 1
