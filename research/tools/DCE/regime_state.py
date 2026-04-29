import pandas as pd
import numpy as np


'''
regime_method valid values:
- "threshold"
- "quantile_bucket"
- "sign_state"

output_type valid values:
- "string"
- "int"
- "category"
'''

class RegimeStateHandler:

    def __init__(
        self,
        df,
        source_col,
        feature_name,
        regime_method,
        output_type,
        threshold=None,
        upper_threshold=None,
        n_buckets=None,
        labels=None,
        fillna_value=None
    ):
        self.df = df
        self.source_column = source_col
        self.feature_name = feature_name
        self.regime_method = regime_method
        self.output_type = output_type
        self.threshold = threshold
        self.upper_threshold = upper_threshold
        self.n_buckets = n_buckets
        self.labels = labels
        self.fillna_value = fillna_value

    def validate_params(self):
        if not isinstance(self.source_column, str) or self.source_column not in self.df.columns:
            return False

        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False

        if self.regime_method not in ["threshold", "quantile_bucket", "sign_state"]:
            return False

        if self.output_type not in ["string", "int", "category"]:
            return False

        if self.regime_method == "threshold":
            if self.threshold is None:
                return False

        if self.regime_method == "quantile_bucket":
            if not isinstance(self.n_buckets, int) or self.n_buckets <= 0:
                return False
            if self.labels is not None and len(self.labels) != self.n_buckets:
                return False

        return True

    def compute_threshold_state(self):
        series = self.df[self.source_column]

        # 2-state case
        if self.upper_threshold is None:
            result = np.where(series < self.threshold, "low", "high")
            return pd.Series(result, index=self.df.index)

        # 3-state case
        result = np.where(
            series < self.threshold,
            "low",
            np.where(series <= self.upper_threshold, "medium", "high")
        )
        return pd.Series(result, index=self.df.index)

    def compute_quantile_bucket_state(self):
        series = self.df[self.source_column]

        if self.labels is not None:
            return pd.qcut(
                series,
                q=self.n_buckets,
                labels=self.labels,
                duplicates="drop"
            )

        return pd.qcut(
            series,
            q=self.n_buckets,
            labels=False,
            duplicates="drop"
        )

    def compute_sign_state(self):
        series = self.df[self.source_column]

        result = np.where(
            series < 0,
            "negative",
            np.where(series > 0, "positive", "zero")
        )

        return pd.Series(result, index=self.df.index)

    def cast_state_output(self, state_series):
        if self.output_type == "string":
            return state_series.astype(str)

        if self.output_type == "category":
            return state_series.astype("category")

        if self.output_type == "int":
            # Threshold regime
            if self.regime_method == "threshold":
                if self.upper_threshold is None:
                    mapping = {"low": 0, "high": 1}
                else:
                    mapping = {"low": 0, "medium": 1, "high": 2}
                return state_series.map(mapping)

            # Sign regime
            if self.regime_method == "sign_state":
                mapping = {"negative": -1, "zero": 0, "positive": 1}
                return state_series.map(mapping)

            # Quantile bucket
            if self.regime_method == "quantile_bucket":
                if self.labels is not None:
                    mapping = {label: i for i, label in enumerate(self.labels)}
                    return state_series.map(mapping)
                return state_series.astype(int)

        raise ValueError("Invalid output_type")

    def compute(self):
        if not self.validate_params():
            raise ValueError("Invalid input parameters for RegimeStateHandler")

        if self.regime_method == "threshold":
            result = self.compute_threshold_state()

        elif self.regime_method == "quantile_bucket":
            result = self.compute_quantile_bucket_state()

        elif self.regime_method == "sign_state":
            result = self.compute_sign_state()

        result = self.cast_state_output(result)

        if self.fillna_value is not None:
            result = result.fillna(self.fillna_value)

        self.df[self.feature_name] = result
        return self.df

    def validate_output(self):
        if self.regime_method == "threshold":
            expected = self.compute_threshold_state()

        elif self.regime_method == "quantile_bucket":
            expected = self.compute_quantile_bucket_state()

        elif self.regime_method == "sign_state":
            expected = self.compute_sign_state()

        expected = self.cast_state_output(expected)

        if self.fillna_value is not None:
            expected = expected.fillna(self.fillna_value)

        return expected.equals(self.df[self.feature_name])