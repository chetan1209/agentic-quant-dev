import pandas as pd

'''
fillna_method has not been added

comparison_type valid values: gt, ge, lt, le, between, eq, ne
output_type valid values: int, bool
'''

class ThresholdFlagHandler:

    def __init__(self, df, source_col, feature_name, comparison_type,
                 threshold, output_type, fillna_value=None, upper_threshold=None):
        self.df = df
        self.source_column = source_col
        self.feature_name = feature_name
        self.comparison_type = comparison_type
        self.threshold = threshold
        self.output_type = output_type
        self.fillna_value = fillna_value
        self.upper_threshold = upper_threshold
    
    def validate_params(self):
        if not isinstance(self.source_column, str) or self.source_column not in self.df.columns:
            return False
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False
        if self.comparison_type not in ["gt", "ge", "lt", "le", "between", "eq", "ne"]:
            return False
        if self.output_type not in ["int", "bool"]:
            return False
        if self.comparison_type == "between" and self.upper_threshold is None:
            return False
        return True
    
    def compute_gt_flag(self):
        return self.df[self.source_column] > self.threshold
    
    def compute_ge_flag(self):
        return self.df[self.source_column] >= self.threshold
    
    def compute_lt_flag(self):
        return self.df[self.source_column] < self.threshold
    
    def compute_le_flag(self):
        return self.df[self.source_column] <= self.threshold
    
    def compute_eq_flag(self):
        return self.df[self.source_column] == self.threshold
    
    def compute_ne_flag(self):
        return self.df[self.source_column] != self.threshold
    
    def compute_between_flag(self):
        return (
            (self.df[self.source_column] >= self.threshold) &
            (self.df[self.source_column] <= self.upper_threshold)
        )
    
    def cast_flag_output(self, flag_series):
        if self.output_type == "int":
            return flag_series.astype(int)
        elif self.output_type == "bool":
            return flag_series
        else:
            raise ValueError("Output type is invalid")
    
    def compute(self):
        if not self.validate_params():
            raise ValueError("Invalid parameters for ThresholdFlagHandler")

        if self.comparison_type == "gt":
            series = self.compute_gt_flag()
        elif self.comparison_type == "ge":
            series = self.compute_ge_flag()
        elif self.comparison_type == "lt":
            series = self.compute_lt_flag()
        elif self.comparison_type == "le":
            series = self.compute_le_flag()
        elif self.comparison_type == "eq":
            series = self.compute_eq_flag()
        elif self.comparison_type == "ne":
            series = self.compute_ne_flag()
        elif self.comparison_type == "between":
            series = self.compute_between_flag()

        series = self.cast_flag_output(series)

        if self.fillna_value is not None:
            series = series.fillna(self.fillna_value)

        self.df[self.feature_name] = series
        return self.df
    
    def validate_output(self):

        if self.comparison_type == "gt":
            expected = self.df[self.source_column] > self.threshold

        elif self.comparison_type == "ge":
            expected = self.df[self.source_column] >= self.threshold

        elif self.comparison_type == "lt":
            expected = self.df[self.source_column] < self.threshold

        elif self.comparison_type == "le":
            expected = self.df[self.source_column] <= self.threshold

        elif self.comparison_type == "eq":
            expected = self.df[self.source_column] == self.threshold

        elif self.comparison_type == "ne":
            expected = self.df[self.source_column] != self.threshold

        elif self.comparison_type == "between":
            expected = (
                (self.df[self.source_column] >= self.threshold) &
                (self.df[self.source_column] <= self.upper_threshold)
            )

        else:
            raise ValueError("Unsupported comparison_type")

        expected = self.cast_flag_output(expected)

        if self.fillna_value is not None:
            expected = expected.fillna(self.fillna_value)

        return expected.equals(self.df[self.feature_name])
    

