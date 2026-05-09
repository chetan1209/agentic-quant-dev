import pandas as pd

'''

valid dependence_type methods : correlation, covariance
'''

class RollingDependenceHandler:

    def __init__(self, df, feature_name, left_input, right_input, window, dependence_type, min_periods = None, fillna_value = None):
        self.df = df
        self.feature_name = feature_name
        self.left_input = left_input
        self.right_input = right_input
        self.window = window
        self.dependence_type = dependence_type
        self.min_periods = min_periods
        self.fillna_value = fillna_value

    def validate_params(self):

        if not isinstance(self.source_column, str) or self.source_column not in self.df.columns:
            return False

        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False
        
        if not isinstance(self.left_input, str) or self.left_input not in self.df.columns:
            return False
        
        if not isinstance(self.right_input, str) or self.right_input not in self.df.columns:
            return False
        
        if not isinstance(self.window, int) or self.window <= 0:
            return False
        
        if self.dependence_type not in ["correlation", "covariance"]:
            return False
        
        return True
    
    def compute_rolling_correlation(self):

        return self.df[self.left_input].rolling(window = self.window, min_periods = self.min_periods).corr(self.df[self.right_input])
    
    def compute_rolling_covariance(self):

        return self.df[self.left_input].rolling(window = self.window, min_periods = self.min_periods).cov(self.df[self.right_input])
    

    def compute(self):

        if self.validate_params() == False:
            raise ValueError("Input parameters are not valid")
        
        if self.dependence_type == "correlation":
            series = self.compute_rolling_correlation()
        elif self.dependence_type == "covariance":
            series = self.compute_rolling_covariance()
        if self.fillna_value is not None:
            series = series.fillna(self.fillna_value)

        self.df[self.feature_name] = series
        return self.df
    
    def validate_output(self):

        if self.dependence_type == "correlation":
            required = self.left_input.rolling(window = self.window, min_periods = self.min_periods).corr(self.right_input)
        
        elif self.dependence_type == "covariance":
            required = self.left_input.rolling(window = self.window, min_periods = self.min_periods).cov(self.right_input)
        
        if self.fillna_value is not None:
            required = required.fillna(self.fillna_value)
        
        return required.equals(self.df[self.feature_name])


