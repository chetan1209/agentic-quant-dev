import pandas as pd

'''
fillna_method has not been included

operation_type valid inputs : add, subtract, multiply, divide
'''

class InteractionHandler:

    epsilon = 1e-12

    def __init__(self, df, feature_name, left_input, right_input, operation_type, fillna_value):
        self.df = df
        self.feature_name = feature_name
        self.left_input = left_input
        self.right_input = right_input
        self.operation_type = operation_type
        self.fillna_value = fillna_value
    
    def validate_params(self):
        if not isinstance(self.left_input, str) or self.left_input not in self.df.columns:
            return False
        if not isinstance(self.right_input, str) or self.right_input not in self.df.columns:
            return False
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            return False
        if self.operation_type not in ["add", "subtract", "multiply", "divide"]:
            return False
        return True
    
    def compute_add(self):
        return self.df[self.left_input] + self.df[self.right_input]
    
    def compute_subtract(self):
        return self.df[self.left_input] - self.df[self.right_input]
    
    def compute_multiply(self):
        return self.df[self.left_input] * self.df[self.right_input]
    
    def compute_divide(self):
        return (self.df[self.left_input]/(self.df[self.right_input] + self.epsilon))
    
    def compute(self):
        if self.validate_params() == False:
            raise ValueError("Input parameter values are invalid")
        
        if self.operation_type == "add":
            self.df[self.feature_name] = self.compute_add()
        elif self.operation_type == "subtract":
            self.df[self.feature_name] = self.compute_subtract()
        elif self.operation_type == "multiply":
            self.df[self.feature_name] = self.compute_multiply()
        elif self.operation_type == "divide":
            self.df[self.feature_name] = self.compute_divide()
        if self.fillna_value is not None:
            self.df[self.feature_name] = self.df[self.feature_name].fillna(self.fillna_value)
        return self.df
    
    def validate_output(self):
        if self.operation_type == "add":
            expected = self.df[self.left_input] + self.df[self.right_input]

        elif self.operation_type == "subtract":
            expected = self.df[self.left_input] - self.df[self.right_input]

        elif self.operation_type == "multiply":
            expected = self.df[self.left_input] * self.df[self.right_input]

        elif self.operation_type == "divide":
            expected = self.df[self.left_input] / (self.df[self.right_input] + self.epsilon)

        else:
            raise ValueError("Unsupported operation_type")

        if self.fillna_value is not None:
            expected = expected.fillna(self.fillna_value)

        return expected.equals(self.df[self.feature_name])
    
