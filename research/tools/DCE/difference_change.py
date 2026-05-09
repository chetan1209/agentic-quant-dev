import pandas as pd



'''
fillna_method parameter is not being used
'''

class DifferenceChangeHandler:
    epsilon = 1e-12

    def __init__(self, df, source_col, feature_name, lag, change_type, fillna_value=None):
        self.df = df
        self.source_column = source_col
        self.feature_name = feature_name
        self.lag = lag
        self.change_type = change_type
        self.fillna_val = fillna_value

    def validate_params(self):
        if not isinstance(self.source_column, str) or self.source_column not in self.df.columns:
            return False
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False
        if not isinstance(self.lag, int) or self.lag <= 0:
            return False
        if self.change_type not in ["absolute", "relative", "pct"]:
            return False
        return True

    def apply_fillna(self):
        if self.fillna_val is not None:
            self.df[self.feature_name] = self.df[self.feature_name].fillna(self.fillna_val)

    def compute_absolute_change(self):
        self.df[self.feature_name] = (
            self.df[self.source_column] - self.df[self.source_column].shift(self.lag)
        )

    def compute_relative_change(self):
        den = self.df[self.source_column].shift(self.lag)
        self.df[self.feature_name] = (
            (self.df[self.source_column] - den) / (den + self.epsilon)
        )

    def compute_pct_change(self):
        den = self.df[self.source_column].shift(self.lag)
        self.df[self.feature_name] = (
            self.df[self.source_column] / (den + self.epsilon)
        ) - 1

    def compute(self):
        if not self.validate_params():
            raise ValueError("Invalid parameters for DifferenceChangeHandler")

        if self.change_type == "absolute":
            self.compute_absolute_change()
        elif self.change_type == "relative":
            self.compute_relative_change()
        else:
            self.compute_pct_change()

        self.apply_fillna()
        return self.df

    def validate_output(self):
        lagged = self.df[self.source_column].shift(self.lag)

        if self.change_type == "absolute":
            expected = self.df[self.source_column] - lagged
        elif self.change_type == "relative":
            expected = (self.df[self.source_column] - lagged) / (lagged + self.epsilon)
        else:
            expected = (self.df[self.source_column] / (lagged + self.epsilon)) - 1

        if self.fillna_val is not None:
            expected = expected.fillna(self.fillna_val)

        return expected.equals(self.df[self.feature_name])