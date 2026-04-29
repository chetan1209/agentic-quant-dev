import pandas as pd


'''
fillna_method parameter is not being used
'''


class LagShiftHandler:
    def __init__(self, df, source_col, feature_name, lag, fillna_value=None):
        self.df = df
        self.source_col = source_col
        self.feature_name = feature_name
        self.lag = lag
        self.fillna_value = fillna_value

    def validate_params(self):
        if self.source_col not in self.df.columns:
            return False
        if not isinstance(self.lag, int) or self.lag <= 0:
            return False
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False
        return True

    def compute_shift(self):
        shifted = self.df[self.source_col].shift(self.lag)

        if self.fillna_value is not None:
            shifted = shifted.fillna(self.fillna_value)

        self.df[self.feature_name] = shifted

    def compute(self):
        if not self.validate_params():
            raise ValueError("Invalid parameters for LagShiftHandler")

        self.compute_shift()
        return self.df

    def validate_output(self):
        expected = self.df[self.source_col].shift(self.lag)

        if self.fillna_value is not None:
            expected = expected.fillna(self.fillna_value)

        return expected.equals(self.df[self.feature_name])