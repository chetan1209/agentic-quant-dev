import pandas as pd


'''
window_type and fillna_method have not been implemented

valid stat_type values : "mean", "std", "sum", "min", "max", "median"
'''


class RollingStatHandler:
    def __init__(self, df, source_col, feature_name, window, stat_type, min_periods, fillna_value=None):
        self.df = df
        self.source_column = source_col
        self.feature_name = feature_name
        self.window = window
        self.stat_type = stat_type
        self.min_periods = min_periods
        self.fillna_value = fillna_value
        self.center = False

    def validate_params(self):
        if not isinstance(self.source_column, str) or self.source_column not in self.df.columns:
            return False
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False
        if not isinstance(self.window, int) or self.window <= 0:
            return False
        if self.stat_type not in ["mean", "std", "sum", "min", "max", "median"]:
            return False
        if not isinstance(self.min_periods, int) or self.min_periods <= 0 or self.min_periods > self.window:
            return False
        if self.center is not False:
            return False
        return True

    def compute_rolling_mean(self):
        return self.df[self.source_column].rolling(
            window=self.window, min_periods=self.min_periods, center=False
        ).mean()

    def compute_rolling_std(self):
        return self.df[self.source_column].rolling(
            window=self.window, min_periods=self.min_periods, center=False
        ).std()

    def compute_rolling_sum(self):
        return self.df[self.source_column].rolling(
            window=self.window, min_periods=self.min_periods, center=False
        ).sum()

    def compute_rolling_min(self):
        return self.df[self.source_column].rolling(
            window=self.window, min_periods=self.min_periods, center=False
        ).min()

    def compute_rolling_max(self):
        return self.df[self.source_column].rolling(
            window=self.window, min_periods=self.min_periods, center=False
        ).max()

    def compute_rolling_median(self):
        return self.df[self.source_column].rolling(
            window=self.window, min_periods=self.min_periods, center=False
        ).median()

    def compute(self):
        if not self.validate_params():
            raise ValueError("Invalid parameters for RollingStatHandler")

        if self.stat_type == "mean":
            result = self.compute_rolling_mean()
        elif self.stat_type == "std":
            result = self.compute_rolling_std()
        elif self.stat_type == "sum":
            result = self.compute_rolling_sum()
        elif self.stat_type == "min":
            result = self.compute_rolling_min()
        elif self.stat_type == "max":
            result = self.compute_rolling_max()
        else:
            result = self.compute_rolling_median()

        if self.fillna_value is not None:
            result = result.fillna(self.fillna_value)

        self.df[self.feature_name] = result
        return self.df
    
    def validate_output(self):
        if self.stat_type == "mean":
            expected = self.df[self.source_column].rolling(
                window=self.window, min_periods=self.min_periods, center=False
            ).mean()

        elif self.stat_type == "std":
            expected = self.df[self.source_column].rolling(
                window=self.window, min_periods=self.min_periods, center=False
            ).std()

        elif self.stat_type == "sum":
            expected = self.df[self.source_column].rolling(
                window=self.window, min_periods=self.min_periods, center=False
            ).sum()

        elif self.stat_type == "min":
            expected = self.df[self.source_column].rolling(
                window=self.window, min_periods=self.min_periods, center=False
            ).min()

        elif self.stat_type == "max":
            expected = self.df[self.source_column].rolling(
                window=self.window, min_periods=self.min_periods, center=False
            ).max()

        elif self.stat_type == "median":
            expected = self.df[self.source_column].rolling(
                window=self.window, min_periods=self.min_periods, center=False
            ).median()

        else:
            raise ValueError("Unsupported stat_type")

        if self.fillna_value is not None:
            expected = expected.fillna(self.fillna_value)

        return expected.equals(self.df[self.feature_name])