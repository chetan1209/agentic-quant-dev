import pandas as pd


'''
fillna_method
'''

class AccelerationHandler:

    epsilon = 1e-12

    def __init__(self, df, feature_name, source_col, lag, change_type, fillna_value):
        self.df = df
        self.feature_name = feature_name
        self.source_column = source_col
        self.lag = lag
        self.change_type = change_type
        self.fillna_value = fillna_value
    
    def validate_params(self):
        if not isinstance(self.source_column, str) or self.source_column not in self.df.columns:
            return False
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False
        if self.lag <= 0:
            return False
        if self.change_type != "absolute" and self.change_type != "relative":
            return False
        return True
    
    def compute_first_order_change(self):

        if self.change_type == "absolute":
            return self.df[self.source_column] - self.df[self.source_column].shift(self.lag)
        
        elif self.change_type == "relative":
            return (self.df[self.source_column] - self.df[self.source_column].shift(self.lag))/(self.df[self.source_column].shift(self.lag) + self.epsilon)

    
    def compute_acceleration(self):

        computed_col = self.compute_first_order_change()
        self.df[self.feature_name] = computed_col - computed_col.shift(self.lag)
        if self.fillna_value != None:
            self.df[self.feature_name] = self.df[self.feature_name].fillna(self.fillna_value)
    
    def compute(self):

        if (self.validate_params() == False):
            raise ValueError("Invalid input parameters")
        self.compute_acceleration()
        return self.df
    
    def validate_output(self):
        lagged = self.df[self.source_column].shift(self.lag)

        # Step 1: compute first-order change
        if self.change_type == "absolute":
            first_change = self.df[self.source_column] - lagged
        elif self.change_type == "relative":
            first_change = (self.df[self.source_column] - lagged) / (lagged + self.epsilon)
        else:
            raise ValueError("Unsupported change_type")

        # Step 2: compute expected acceleration
        expected = first_change - first_change.shift(self.lag)

        # Step 3: apply fillna if required
        if self.fillna_value is not None:
            expected = expected.fillna(self.fillna_value)

        # Step 4: compare with computed column
        return expected.equals(self.df[self.feature_name])
    
