import pandas as pd


'''
expanding type can only be one of the following : cumsum, cummax, cummin, expanding_mean, expanding_std
'''

class CumulativeExpandingHandler:


    def __init__(self, df, source_col, feature_name, expanding_type, min_periods, fillna_value):

        self.df = df
        self.source_column = source_col
        self.feature_name = feature_name
        self.expanding_type = expanding_type
        self.min_periods = min_periods
        self.fillna_value = fillna_value
    
    def validate_params(self):
        if not isinstance(self.source_column, str) or self.source_column not in self.df.columns:
            return False
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False
        if self.expanding_type not in ["cumsum", "cummax", "cummin", "expanding_mean", "expanding_std"]:
            return False
        if not isinstance(self.min_periods, int) or self.min_periods <= 0:
            return False
        return True
    
    def compute_cumsum(self):
        return self.df[self.source_column].cumsum()
    
    def compute_cummax(self):
        return self.df[self.source_column].cummax()
    
    def compute_cummin(self):
        return self.df[self.source_column].cummin()
    
    def compute_expanding_mean(self):
        return self.df[self.source_column].expanding(min_periods = self.min_periods).mean()
    
    def compute_expanding_std(self):
        return self.df[self.source_column].expanding(min_periods = self.min_periods).std()
    
    def compute(self):
        if self.validate_params() == False:
            raise ValueError("Invalid input parameters")
        if self.expanding_type == "cummax":
            self.df[self.feature_name] = self.compute_cummax()
        elif self.expanding_type == "cummin":
            self.df[self.feature_name] = self.compute_cummin()
        elif self.expanding_type == "cumsum":
            self.df[self.feature_name] = self.compute_cumsum()
        elif self.expanding_type == "expanding_mean":
            self.df[self.feature_name] = self.compute_expanding_mean()
        elif self.expanding_type == "expanding_std":
            self.df[self.feature_name] = self.compute_expanding_std()
        if self.fillna_value != None:
            self.df[self.feature_name] = self.df[self.feature_name].fillna(self.fillna_value)
        return self.df
    
    def validate_output(self):
        if self.expanding_type == "cummax":
            expected = self.df[self.source_column].cummax()

        elif self.expanding_type == "cummin":
            expected = self.df[self.source_column].cummin()

        elif self.expanding_type == "cumsum":
            expected = self.df[self.source_column].cumsum()

        elif self.expanding_type == "expanding_mean":
            expected = self.df[self.source_column].expanding(
                min_periods=self.min_periods
            ).mean()

        elif self.expanding_type == "expanding_std":
            expected = self.df[self.source_column].expanding(
                min_periods=self.min_periods
            ).std()

        else:
            raise ValueError("Unsupported expanding_type")

        if self.fillna_value is not None:
            expected = expected.fillna(self.fillna_value)

        return expected.equals(self.df[self.feature_name])

