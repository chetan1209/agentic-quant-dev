'''
SOME INFORMATION FROM SENTIMENT ANALYSIS IS MISSING
'''

import numpy as np

from .research_spec_models import (
    FeatureAnalysisModel,
    MicrostructureAnalysisModel,
    PredictiveModellingModel,
    RegimeAnalysisModel,
    SentimentAnalysisModel,
)


class ResearchSummarizer:
    """
    Compresses DRE structured outputs into LLM-ready summary dicts.

    Strips observation-level arrays (state sequences, cluster label arrays,
    probability matrices) whose statistical content is already captured in
    the corresponding *_summary / *_thresholds / *_metrics dicts.
    No scalar, coefficient, IC, or aggregate statistic is dropped.
    """

    def summarize(self, research_data: dict) -> dict:
        """
        research_data: the dict returned by DeterministicResearchEngine.execute()
        Keys are ResearchFamily.value strings; values are router result dicts
        containing 'status', 'method', 'analysis_class', and 'output'.

        Returns a parallel dict with the same keys but LLM-ready summary dicts
        as values (errors are passed through unchanged).
        """
        SUMMARIZERS = {
            "feature_analysis":      self._summarize_feature_analysis,
            "microstructure":        self._summarize_microstructure,
            "predictive_modelling":  self._summarize_predictive_modelling,
            "regime_analysis":       self._summarize_regime_analysis,
            "sentiment_analysis":    self._summarize_sentiment_analysis,
        }

        summary = {}
        for method_key, result in research_data.items():
            if result["status"] == "error":
                summary[method_key] = {
                    "status": "error",
                    "error": result["error"],
                }
                continue

            fn = SUMMARIZERS.get(method_key)
            if fn is None:
                summary[method_key] = {"status": "error", "error": f"No summarizer registered for: {method_key}"}
                continue

            summary[method_key] = {
                "status": "success",
                "data": fn(result["output"]),
            }

        return summary

    # ------------------------------------------------------------------ #
    # Posterior probability compaction                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compact_posterior(proba_matrix: list, label: str) -> dict:
        """
        Compacts an N × K posterior probability matrix into 6 summary statistics.
        proba_matrix: list of lists — each inner list is one observation's K probabilities.
        label: 'state' or 'component' (used for key naming).

        Returns an error dict if the matrix is empty or malformed.
        """
        # Guard: empty or malformed matrix
        if (
            not proba_matrix
            or not isinstance(proba_matrix, (list, np.ndarray))
            or not all(isinstance(row, (list, np.ndarray)) for row in proba_matrix)
        ):
            return {"error": f"empty or malformed {label} probability matrix"}

        P = np.array(proba_matrix, dtype=float)  # shape (N, K)

        if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] == 0:
            return {"error": f"empty or malformed {label} probability matrix"}

        K = P.shape[1]

        # 1. Mean posterior probability per state/component (shape K)
        mean_by_class = {f"{label}_{k}": float(P[:, k].mean()) for k in range(K)}

        # 2 & 3. Max probability per observation, then mean and median of those
        max_proba = P.max(axis=1)            # shape (N,)
        mean_max = float(max_proba.mean())
        median_max = float(np.median(max_proba))

        # 4 & 5. Shannon entropy per observation, then mean + normalized mean
        # clip to avoid log(0); entropy = -sum(p * log(p)) per row
        P_safe = np.clip(P, 1e-12, 1.0)
        entropy_per_obs = -(P_safe * np.log(P_safe)).sum(axis=1)
        mean_entropy = float(entropy_per_obs.mean())
        # Normalized entropy: H / log(K); equals 1 when perfectly uniform, 0 when certain
        max_entropy = float(np.log(K)) if K > 1 else 1.0
        mean_normalized_entropy = float(entropy_per_obs.mean() / max_entropy)

        # 6. Fraction of low-confidence assignments (max prob < 0.6)
        low_confidence_fraction = float((max_proba < 0.6).mean())

        return {
            f"mean_posterior_by_{label}": mean_by_class,
            "mean_max_probability": mean_max,
            "median_max_probability": median_max,
            "mean_entropy": mean_entropy,
            "mean_normalized_entropy": mean_normalized_entropy,
            "low_confidence_fraction": low_confidence_fraction,
        }

    # ------------------------------------------------------------------ #
    # Per-family summarizers                                               #
    # ------------------------------------------------------------------ #

    def _summarize_feature_analysis(self, output: FeatureAnalysisModel) -> dict:
        # All three dicts are already compact scalars — no arrays present.
        # ps_coef_data: {col: {pearson, spearman}}
        # quantile_analysis_data: {col: {mean_future_return, median_future_return, count, spread}}
        # cross_corr_data: {col: {future_return_lag_N: float}}
        return {
            "pearson_spearman_coefficients": output.ps_coef_data,
            "quantile_analysis": output.quantile_analysis_data,
            "cross_correlation": output.cross_corr_data,
        }

    def _summarize_microstructure(self, output: MicrostructureAnalysisModel) -> dict:
        # Already four scalars — nothing to strip.
        return {
            "kyles_lambda": output.kyles_lambda,
            "intercept": output.intercept,
            "r_squared": output.score,
            "n_obs": output.n_obs,
        }

    def _summarize_predictive_modelling(self, output: PredictiveModellingModel) -> dict:
        # RegressionModel and ClassificationModel contain only scalars and dicts.
        # proba on ClassificationModel is already a scalar (mean predicted probability).
        return {
            "linear_regression": {
                "rmse": output.linreg.rmse,
                "coefficients": output.linreg.coefficients,
                "pearson_ic": output.linreg.pearson_ic,
                "spearman_ic": output.linreg.spearman_ic,
            },
            "lasso_regression": {
                "rmse": output.lassoreg.rmse,
                "coefficients": output.lassoreg.coefficients,
                "non_zero_coefficients": output.lassoreg.non_zero_coefficients,
                "pearson_ic": output.lassoreg.pearson_ic,
                "spearman_ic": output.lassoreg.spearman_ic,
            },
            "logistic_regression": {
                "accuracy": output.logreg.accuracy,
                "precision": output.logreg.precision,
                "recall": output.logreg.recall,
                "mean_predicted_proba": output.logreg.proba,
                "roc_auc": output.logreg.roc_auc,
                "positive_rate": output.logreg.positive_scores,
            },
            "random_forest": {
                "accuracy": output.randforest.accuracy,
                "precision": output.randforest.precision,
                "recall": output.randforest.recall,
                "mean_predicted_proba": output.randforest.proba,
                "roc_auc": output.randforest.roc_auc,
                "positive_rate": output.randforest.positive_scores,
                "feature_importances": output.randforest.importance_dict,
            },
        }

    def _summarize_regime_analysis(self, output: RegimeAnalysisModel) -> dict:
        # Drop: realized_volatility_series (N floats), cluster_labels (N ints),
        #        component_labels (N ints), component_probabilities (N×K matrix),
        #        component_covariances (K covariance matrices), segment_labels (N ints),
        #        state_sequence (N ints), state_probabilities (N×K matrix).
        # Keep: all summary dicts, thresholds, centroids, scalars, BIC/AIC,
        #        transition_matrix (K×K — structurally meaningful for the LLM).
        return {
            "realized_volatility": {
                "summary": output.realized_volatility["summary"],
                "regime_thresholds": output.realized_volatility["regime_thresholds"],
            },
            "kmeans": {
                "n_clusters": output.kmeans_result["n_clusters"],
                "inertia": output.kmeans_result["inertia"],
                "cluster_centroids": output.kmeans_result["cluster_centroids"],
                "cluster_summary": output.kmeans_result["cluster_summary"],
            },
            "gmm": {
                "n_components": output.gmm_result["n_components"],
                "bic": output.gmm_result["bic"],
                "aic": output.gmm_result["aic"],
                "component_means": output.gmm_result["component_means"],
                "component_summary": output.gmm_result["component_summary"],
                "component_probability_compaction": self._compact_posterior(
                    output.gmm_result["component_probabilities"], label="component"
                ),
            },
            "change_points": {
                "signal_used": output.change_point_result["signal_used"],
                "n_breakpoints": output.change_point_result["n_breakpoints"],
                "change_points": output.change_point_result["change_points"],
                "segment_summary": output.change_point_result["segment_summary"],
            },
            "hmm": {
                "n_states": output.hmm_result["n_states"],
                "transition_matrix": output.hmm_result["transition_matrix"],
                "state_summary": output.hmm_result["state_summary"],
                "state_probability_compaction": self._compact_posterior(
                    output.hmm_result["state_probabilities"], label="state"
                ),
            },
        }

    def _summarize_sentiment_analysis(self, output: SentimentAnalysisModel) -> dict:
        # Drop: article_level_sentiment (one dict per raw article — can be hundreds).
        # Keep: summary_metrics (all aggregate stats) and time_bucket_sentiment
        #        (temporal sentiment signal — statistically meaningful for the LLM
        #        to identify sentiment momentum patterns across the trading session).
        return {
            "summary_metrics": output.summary_metrics,
            "time_bucket_sentiment": output.time_bucket_sentiment,
        }
