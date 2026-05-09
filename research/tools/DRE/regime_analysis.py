import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from .research_spec_models import RegimeAnalysisModel
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM
import ruptures as rpt


'''
PENDING:
- Optimal K selection via BIC/AIC for GMM and elbow method for K-Means
- More sophisticated HMM initialization strategies
- Rolling window regime detection for live inference

self.realized_vol_data - contains the realized volatility series and summary statistics,
including regime thresholds for bucketing into low/medium/high volatility periods.

self.hmm_data - contains HMM state sequence (Viterbi-decoded), posterior state probabilities,
transition matrix, and per-state descriptive summaries of regime variables.

self.kmeans_data - contains cluster labels, centroids (original scale), per-cluster
descriptive summaries, and inertia as a fit statistic.

self.gmm_data - contains hard component labels, soft posterior probabilities, component
means and covariances, per-component summaries, BIC, and AIC.

self.change_point_data - contains detected structural breakpoints, segment labels,
and per-segment descriptive summaries of regime variables.
'''


class RegimeAnalysis:

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df = self.df.sort_values("timestamp").reset_index(drop=True)

        self.realized_vol_data = {}
        self.hmm_data = {}
        self.kmeans_data = {}
        self.gmm_data = {}
        self.change_point_data = {}

    def _get_regime_columns(self):
        # preferred regime variables - use whichever are present in the dataframe
        candidate_cols = ["returns", "realized_volatility", "volume_imbalance", "signed_volume", "trade_intensity", "price_impact", "volatility"]
        return [col for col in candidate_cols if col in self.df.columns]

    def calculate_realized_volatility(self, window=20):
        # RV_t = sqrt(sum of squared returns over rolling window)
        squared_returns = self.df["returns"] ** 2
        rv_series = squared_returns.rolling(window=window).sum().apply(np.sqrt)
        self.df["realized_volatility"] = rv_series

        rv_clean = rv_series.dropna()

        # 33rd and 67th percentile thresholds for low/medium/high volatility bucketing
        low_thresh = rv_clean.quantile(0.33)
        high_thresh = rv_clean.quantile(0.67)

        self.realized_vol_data = {
            "realized_volatility_series": rv_series.tolist(),
            "summary": {
                "mean": rv_clean.mean(),
                "median": rv_clean.median(),
                "std": rv_clean.std(),
                "q10": rv_clean.quantile(0.10),
                "q25": rv_clean.quantile(0.25),
                "q75": rv_clean.quantile(0.75),
                "q90": rv_clean.quantile(0.90),
            },
            "regime_thresholds": {
                "low_vol_upper": low_thresh,   # below this = low vol regime
                "high_vol_lower": high_thresh,  # above this = high vol regime
            },
        }

    def fit_hmm(self, n_states=3):
        regime_cols = self._get_regime_columns()

        temp = self.df[regime_cols].dropna().copy()

        scaler = StandardScaler()
        X = scaler.fit_transform(temp)

        model = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=100, random_state=42)
        model.fit(X)

        # Viterbi decoding for most likely state sequence
        state_sequence = model.predict(X)
        state_proba = model.predict_proba(X)  # posterior probabilities per state per timestep

        temp["hmm_state"] = state_sequence

        # per-state descriptive summary in original (unscaled) feature space
        state_summary = {}
        for state in range(n_states):
            mask = temp["hmm_state"] == state
            state_df = temp[mask]
            state_summary[f"state_{state}"] = {col: state_df[col].mean() for col in regime_cols}
            state_summary[f"state_{state}"]["count"] = int(mask.sum())

        self.hmm_data = {
            "state_sequence": state_sequence.tolist(),
            "state_probabilities": state_proba.tolist(),
            "transition_matrix": model.transmat_.tolist(),
            "state_summary": state_summary,
            "n_states": n_states,
        }

    def fit_kmeans(self, n_clusters=3):
        regime_cols = self._get_regime_columns()

        temp = self.df[regime_cols].dropna().copy()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(temp)

        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        model.fit(X_scaled)

        labels = model.labels_
        temp["kmeans_cluster"] = labels

        # invert scaling on centroids so they are interpretable in original feature units
        centroids_original = scaler.inverse_transform(model.cluster_centers_)
        centroid_dict = {
            f"cluster_{i}": dict(zip(regime_cols, centroids_original[i]))
            for i in range(n_clusters)
        }

        cluster_summary = {}
        for cluster in range(n_clusters):
            mask = temp["kmeans_cluster"] == cluster
            cluster_df = temp[mask]
            cluster_summary[f"cluster_{cluster}"] = {col: cluster_df[col].mean() for col in regime_cols}
            cluster_summary[f"cluster_{cluster}"]["count"] = int(mask.sum())

        self.kmeans_data = {
            "cluster_labels": labels.tolist(),
            "cluster_centroids": centroid_dict,
            "cluster_summary": cluster_summary,
            "inertia": model.inertia_,
            "n_clusters": n_clusters,
        }

    def fit_gmm(self, n_components=3):
        regime_cols = self._get_regime_columns()

        temp = self.df[regime_cols].dropna().copy()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(temp)

        model = GaussianMixture(n_components=n_components, covariance_type="full", random_state=42)
        model.fit(X_scaled)

        hard_labels = model.predict(X_scaled)
        soft_proba = model.predict_proba(X_scaled)  # soft regime membership probabilities

        temp["gmm_component"] = hard_labels

        # component means inverted back to original scale for interpretability
        component_means = {
            f"component_{i}": dict(zip(regime_cols, scaler.inverse_transform(model.means_)[i]))
            for i in range(n_components)
        }

        component_summary = {}
        for comp in range(n_components):
            mask = temp["gmm_component"] == comp
            comp_df = temp[mask]
            component_summary[f"component_{comp}"] = {col: comp_df[col].mean() for col in regime_cols}
            component_summary[f"component_{comp}"]["count"] = int(mask.sum())
            component_summary[f"component_{comp}"]["weight"] = float(model.weights_[comp])

        self.gmm_data = {
            "component_labels": hard_labels.tolist(),
            "component_probabilities": soft_proba.tolist(),
            "component_means": component_means,
            "component_covariances": [cov.tolist() for cov in model.covariances_],
            "component_summary": component_summary,
            "n_components": n_components,
            "bic": model.bic(X_scaled),
            "aic": model.aic(X_scaled),
        }

    def detect_change_points(self, model="rbf"):
        # prefer realized volatility as signal, fall back to returns
        signal_col = "realized_volatility" if "realized_volatility" in self.df.columns else "returns"
        signal = self.df[signal_col].dropna().values

        # Pelt with BIC-like penalty - automatically determines number of breakpoints
        algo = rpt.Pelt(model=model).fit(signal)
        breakpoints = algo.predict(pen=np.log(len(signal)) * signal.var())

        # ruptures always includes the last index as a sentinel - remove it
        breakpoints_clean = [bp for bp in breakpoints if bp < len(signal)]

        # assign each observation to a segment
        segment_labels = np.zeros(len(signal), dtype=int)
        prev = 0
        for seg_idx, bp in enumerate(breakpoints_clean):
            segment_labels[prev:bp] = seg_idx
            prev = bp
        segment_labels[prev:] = len(breakpoints_clean)

        # compute per-segment summaries using regime variables
        regime_cols = self._get_regime_columns()
        valid_idx = self.df[signal_col].dropna().index
        temp = self.df.loc[valid_idx, regime_cols].copy()
        temp["segment"] = segment_labels

        n_segments = len(breakpoints_clean) + 1
        segment_summary = {}
        for seg in range(n_segments):
            mask = temp["segment"] == seg
            seg_df = temp[mask]
            segment_summary[f"segment_{seg}"] = {col: seg_df[col].mean() for col in regime_cols if col in seg_df.columns}
            segment_summary[f"segment_{seg}"]["count"] = int(mask.sum())

        self.change_point_data = {
            "signal_used": signal_col,
            "change_points": breakpoints_clean,
            "segment_labels": segment_labels.tolist(),
            "segment_summary": segment_summary,
            "n_breakpoints": len(breakpoints_clean),
        }

    def run(self) -> RegimeAnalysisModel:
        # step 1: realized volatility first - used as an input feature for all downstream methods
        self.calculate_realized_volatility()
        # step 2: cluster-based regime labeling (hard and soft)
        self.fit_kmeans()
        self.fit_gmm()
        # step 3: structural break detection
        self.detect_change_points()
        # step 4: latent-state persistence via HMM
        self.fit_hmm()

        return RegimeAnalysisModel(
            realized_volatility=self.realized_vol_data,
            kmeans_result=self.kmeans_data,
            gmm_result=self.gmm_data,
            change_point_result=self.change_point_data,
            hmm_result=self.hmm_data,
        )
