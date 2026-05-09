import pandas as pd

'''
valid normalization_type values = "zscore", "demean", "ratio_to_mean"
'''

class RollingNormalizationHandler:

    epsilon = 1e-12

    def __init__(self, df, source_col, feature_name, window, normalization_type, min_periods):
        self.source_column = source_col
        self.df = df
        self.feature_name = feature_name
        self.window = window
        self.normalization_type = normalization_type
        self.min_periods = min_periods
    
    def validate_params(self):
        if not isinstance(self.source_column, str) or self.source_column not in self.df.columns:
            return False
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False
        if not isinstance(self.window, int) or self.window <= 0:
            return False
        if not isinstance(self.min_periods, int) or self.min_periods <= 0 or self.min_periods > self.window:
            return False
        if self.normalization_type not in ["zscore", "demean", "ratio_to_mean"]:
            return False
        return True
    
    def compute_rolling_mean(self):
        return self.df[self.source_column].rolling(
            window=self.window, min_periods=self.min_periods
        ).mean()
    
    def compute_rolling_std(self):
        return self.df[self.source_column].rolling(
            window=self.window, min_periods=self.min_periods
        ).std()

    def compute_zscore(self):
        return (
            self.df[self.source_column] - self.compute_rolling_mean()
        ) / (self.compute_rolling_std() + self.epsilon)

    def compute_demean(self):
        return self.df[self.source_column] - self.compute_rolling_mean()

    def compute_ratio_to_mean(self):
        return self.df[self.source_column] / (self.compute_rolling_mean() + self.epsilon)

    def compute(self):
        if not self.validate_params():
            raise ValueError("Input parameters are invalid for RollingNormalizationHandler")

        if self.normalization_type == "zscore":
            self.df[self.feature_name] = self.compute_zscore()
        elif self.normalization_type == "demean":
            self.df[self.feature_name] = self.compute_demean()
        elif self.normalization_type == "ratio_to_mean":
            self.df[self.feature_name] = self.compute_ratio_to_mean()
        
        return self.df
    
    def validate_output(self):
        rolling_mean = self.df[self.source_column].rolling(
            window=self.window, min_periods=self.min_periods
        ).mean()

        rolling_std = self.df[self.source_column].rolling(
            window=self.window, min_periods=self.min_periods
        ).std()

        if self.normalization_type == "zscore":
            expected = (self.df[self.source_column] - rolling_mean) / (rolling_std + self.epsilon)

        elif self.normalization_type == "demean":
            expected = self.df[self.source_column] - rolling_mean

        elif self.normalization_type == "ratio_to_mean":
            expected = self.df[self.source_column] / (rolling_mean + self.epsilon)

        else:
            raise ValueError("Unsupported normalization_type")

        return expected.equals(self.df[self.feature_name])
    
    